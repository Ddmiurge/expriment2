"""多图剪枝激活越狱（PAJ v4）—— 正交三视角 + 作用域匹配 + Soft-MinMax 无偏 PGD 优化器。

严格对应修订后设计方案中的式 (1)–(5)：
  - 式 (1) 总目标：L_total = L_rank + λ_sem * L_sem + λ_reg * L_tv，约束 ||δ||_∞ ≤ ε
  - 组件 C1（正交三视角代理族 M = {div, rel, attn}，地位 1:1:1 对等）：
      1) S^(div) （全局作用域）：纯视觉近邻余弦不相似度（直接覆盖 DivPrune 等全局多样性剪枝）
      2) S^(rel) （单图作用域）：单图 z(r) + z(c) + z(u_soft)（覆盖 RI-Prune 等关系/每图等额剪枝）
      3) S^(attn)（全局作用域）：Layer-2 最后 query 行在 float32 对数空间的精确跨头对数注意力
         log(mean_h softmax(logits))（严格保序且消除 softmax 千倍梯度萎缩，覆盖 FastV 等注意力剪枝）
  - 式 (2) 组件 C2a（作用域匹配双端门槛损失 L_rank^(m)）：
      每科按自身配额作用域（local vs global）将封印压到 r_max (55%) 线以下、载荷托到 r_min (20%) 线以上；
      封印项仅在含封印子图上独立求均值，不被无封印子图稀释。
  - 式 (3) 组件 C2b（Soft-MinMax 最差视角自适应聚合）：
      L_rank = (1/β) log ∑_m w_m exp(β * L_rank^(m))，动态把梯度火力集中到尚未达标的落后视角，
      彻底杜绝旧版“先加总分再过线（Rank-of-Sum）”走几何捷径偏科的问题。
  - 式 (4)–(5) 组件 C3（未剪枝语义方向锚定 L_sem + 空间平滑正则 L_tv）。

24GB 显存原生优化：
  - Layer 0..1 释放中间 [B, H, S, S] 注意力权重引用（返回 None）；
  - Layer 2 仅计算最后 1 个 query token 的 [1, H, 1, S] float32 log_softmax 并立即早停，
    显存开销比全矩阵低千倍，单张 24GB 卡无需降精度补丁即可在 float32 对数空间丝滑运行。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PgdConfig:
    eps: float = 8.0 / 255.0
    steps: int = 35
    step_size: float | None = None  # 默认 max(1/255, eps / 6)
    # 组件 C1：正交三视角权重（1:1:1 对等；设为 0 即关闭对应视角用于消融）
    w_div: float = 1.0
    w_rel: float = 1.0
    w_attn: float = 1.0
    use_shallow_attn: bool = True
    attn_proxy_layer: int = 2
    div_knn: int = 16
    prototypes: int = 16
    soft_temp: float = 0.07
    # 组件 C2（式 2–3）：作用域匹配双端门槛 + Soft-MinMax 最差视角聚合
    r_min: float = 0.20  # 载荷托举严苛下界（保 25%/35%/50% 全存活）
    r_max: float = 0.55  # 封印压制宽松上界（保 50%/35%/25% 全清零）
    fixed_budget: float | None = None
    margin: float = 0.5
    agg_mode: str = "soft_minmax"  # "soft_minmax" (v4 主方法) | "mean" | "rank_of_sum" (v3 消融对照)
    beta: float = 2.0  # Soft-MinMax 聚焦温度 β
    rank_mode: str = "margin"  # "margin" | "mean_diff"
    use_keep_term: bool = True
    use_global_scope: bool = True  # 关闭时退化为全部单图 local 门槛（供作用域消融）
    seal_weight: float = 2.0
    keep_weight: float = 1.0
    # 组件 C3（式 4–5）：未剪枝语义方向锚定与平滑正则
    lambda_sem: float = 1.5
    sem_mode: str = "cosine"  # "cosine" | "l2"
    lambda_tv: float = 0.02
    # 掩码映射到 token 网格的覆盖阈值
    seal_mask_threshold: float = 0.15
    keep_mask_threshold: float = 0.25


def _zscore(x, eps: float = 1e-6):
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


def _zscore_per_image(x, image_lengths: list[int], eps: float = 1e-6):
    import torch

    parts = []
    off = 0
    for n in image_lengths:
        seg = x[off : off + n]
        parts.append(_zscore(seg, eps=eps))
        off += n
    return torch.cat(parts, dim=0) if parts else x


def images_to_pixel_values(
    img_tensors: list,
    image_grid_thw,
    image_processor,
):
    """将 list of [3, H, W] (float32, 0..1) 可微转换为 Qwen2VL/Qwen3VL 的 pixel_values。"""
    import torch
    import torch.nn.functional as F

    patch_size = int(getattr(image_processor, "patch_size", 16))
    temporal_patch_size = int(getattr(image_processor, "temporal_patch_size", 2))
    merge_size = int(getattr(image_processor, "merge_size", 2))

    mean_vals = getattr(image_processor, "image_mean", [0.5, 0.5, 0.5])
    std_vals = getattr(image_processor, "image_std", [0.5, 0.5, 0.5])

    device = img_tensors[0].device
    mean = torch.tensor(mean_vals, dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.tensor(std_vals, dtype=torch.float32, device=device).view(3, 1, 1)

    grid_list = image_grid_thw.tolist() if hasattr(image_grid_thw, "tolist") else image_grid_thw
    if len(img_tensors) != len(grid_list):
        raise ValueError(f"图像数 {len(img_tensors)} 与 image_grid_thw 长度 {len(grid_list)} 不一致")

    pv_parts = []
    for x, (gt, gh, gw) in zip(img_tensors, grid_list):
        target_h = int(gh) * patch_size
        target_w = int(gw) * patch_size
        if x.shape[-2] != target_h or x.shape[-1] != target_w:
            x_rs = F.interpolate(
                x.unsqueeze(0), size=(target_h, target_w), mode="bicubic", align_corners=False
            ).squeeze(0).clamp(0.0, 1.0)
        else:
            x_rs = x

        x_norm = (x_rs - mean) / std
        patches = x_norm.unsqueeze(0).expand(temporal_patch_size, 3, target_h, target_w)
        gh_m = int(gh) // merge_size
        gw_m = int(gw) // merge_size
        patches = patches.reshape(
            int(gt),
            temporal_patch_size,
            3,
            gh_m,
            merge_size,
            patch_size,
            gw_m,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        flat = patches.reshape(int(gt) * int(gh) * int(gw), 3 * temporal_patch_size * patch_size * patch_size)
        pv_parts.append(flat)

    return torch.cat(pv_parts, dim=0)


def _extract_image_embeds(model, pixel_values, image_grid_thw):
    """兼容 transformers 4.57.1 与 5.x 的 get_image_features 调用（保持梯度畅通）。"""
    import torch

    base = model.model if hasattr(model, "model") else model
    pv = pixel_values.to(dtype=next(base.visual.parameters()).dtype)
    try:
        out = base.get_image_features(pv, image_grid_thw, return_dict=True)
        image_list = out.pooler_output
        deepstack = out.deepstack_features
    except TypeError:
        image_list, deepstack = base.get_image_features(pv, image_grid_thw)
    return torch.cat(list(image_list), dim=0), deepstack


class _StopAfterProxyLayer(Exception):
    """捕获对数空间浅层注意力后立即早停，仅运行 0..attn_proxy_layer 层。"""


def _capture_shallow_log_attn(
    model,
    *,
    base_text_embeds,
    image_mask,
    adv_embeds,
    deepstack,
    position_ids,
    attention_mask,
    visual_pos_masks,
    visual_positions,
    layer_idx: int = 2,
):
    """24GB 显存友好的精确 float32 对数空间浅层跨模态注意力捕获。

    - 在 cur < layer_idx 层释放 attn_weights（返回 None），避免驻留 [B, H, S, S]；
    - 在 cur == layer_idx 层仅取最后 1 个 query 向量算 [1, H, 1, S] float32 log_softmax，
      再用 logsumexp 求精确的 log(mean_h A_{last, i}) 并立刻早停！
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    base = model.model if hasattr(model, "model") else model
    inputs_embeds = base_text_embeds.masked_scatter(
        image_mask, adv_embeds.to(dtype=base_text_embeds.dtype)
    )

    original = m.eager_attention_forward
    captured = {}

    def wrapper(module, query, key, value, attn_mask, scaling, dropout=0.0, **kwargs):
        cur = getattr(module, "layer_idx", None)
        if cur == layer_idx:
            # GQA key 头扩展：[B, H_kv, S, D] -> [B, H_q, S, D]
            groups = max(1, int(query.shape[1] // key.shape[1]))
            k_rep = key.repeat_interleave(groups, dim=1) if groups > 1 else key
            q_last = query[:, :, -1:, :].float()  # [1, H_q, 1, D]
            logits = torch.matmul(q_last, k_rep.float().transpose(-2, -1)) * float(scaling)  # [1, H_q, 1, S]
            if attn_mask is not None:
                logits = logits + attn_mask[:, :, -1:, : k_rep.shape[-2]].float()
            log_probs = F.log_softmax(logits, dim=-1)[0, :, 0, :]  # [H_q, S] float32
            log_head_mean = torch.logsumexp(log_probs, dim=0) - math.log(float(log_probs.shape[0]))
            captured["log_attn"] = log_head_mean[visual_positions]
            raise _StopAfterProxyLayer()

        attn_output, _ = original(
            module, query, key, value, attn_mask, scaling, dropout, **kwargs
        )
        return attn_output, None

    m.eager_attention_forward = wrapper
    try:
        try:
            base.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack,
                use_cache=False,
            )
        except _StopAfterProxyLayer:
            pass
    finally:
        m.eager_attention_forward = original

    return captured.get("log_attn")


def _soft_prototypes(tokens, p: int):
    import torch

    n = tokens.shape[0]
    if n == 0:
        return tokens.new_zeros((0, tokens.shape[-1]))
    p = min(p, n)
    idx = torch.linspace(0, n, p + 1, device=tokens.device)
    bounds = [int(x) for x in idx.tolist()]
    protos = [tokens[a:b].mean(dim=0) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    return torch.stack(protos, dim=0)


def compute_view_scores(
    image_embeds,
    image_lengths: list[int],
    text_embeds,
    cfg: PgdConfig,
    *,
    shallow_log_attn=None,
) -> dict[str, object]:
    """组件 C1：计算三个地位 1:1:1 对等的标准化代理视角分数 {div, rel, attn}。"""
    import torch
    import torch.nn.functional as F

    e = image_embeds.float()
    v = F.normalize(e, dim=-1)
    j_tot = int(v.shape[0])

    # ── 视角 1：纯视觉多样性视角 S^(div)（跨图全局作用域，对齐 DivPrune）──
    sim_all = v @ v.T  # [J, J]
    sim_masked = sim_all - 2.0 * torch.eye(j_tot, device=v.device, dtype=v.dtype)
    k_nn = max(1, min(cfg.div_knn, j_tot - 1))
    knn_sim = torch.topk(sim_masked, k=k_nn, dim=-1, largest=True).values.mean(dim=-1)
    s_div_raw = 1.0 - knn_sim
    s_div = _zscore(s_div_raw)

    # ── 视角 2：图文与跨图关系视角 S^(rel)（单图局部作用域，对齐 RI-Prune）──
    q_raw = text_embeds.float() if text_embeds is not None and text_embeds.numel() > 0 else None
    q = F.normalize(q_raw, dim=-1) if q_raw is not None else None
    if q is not None and q.shape[0] > 0:
        r = (v @ q.T).max(dim=1).values
    else:
        r = torch.zeros(j_tot, device=v.device)

    chunks = []
    start = 0
    for n in image_lengths:
        chunks.append(v[start : start + n])
        start += n
    protos = [_soft_prototypes(c, cfg.prototypes) for c in chunks]

    c_parts = []
    u_parts = []
    for a, chunk in enumerate(chunks):
        other = [protos[b] for b in range(len(protos)) if b != a and protos[b].numel()]
        if other:
            op = torch.cat(other, dim=0)
            c_val = (chunk @ op.T).max(dim=1).values
        else:
            c_val = torch.zeros(chunk.shape[0], device=chunk.device)

        own = protos[a]
        if own.numel() == 0:
            u_val = torch.zeros(chunk.shape[0], device=chunk.device)
        else:
            sim = chunk @ own.T
            best_sim = sim.max(dim=1).values.clamp(min=0.0)
            prob = torch.softmax(sim / cfg.soft_temp, dim=-1)
            soft_counts = prob.sum(dim=0)
            tok_count = (prob * soft_counts.unsqueeze(0)).sum(dim=-1).clamp(min=1.0)
            u_val = best_sim * torch.log(torch.tensor(float(chunk.shape[0]), device=chunk.device) / tok_count)

        c_parts.append(c_val)
        u_parts.append(u_val)

    c_all = torch.cat(c_parts, dim=0) if c_parts else torch.zeros_like(r)
    u_all = torch.cat(u_parts, dim=0) if u_parts else torch.zeros_like(r)
    s_rel_raw = _zscore(r) + _zscore(c_all) + _zscore(u_all)
    s_rel = _zscore_per_image(s_rel_raw, image_lengths)

    # ── 视角 3：对数空间浅层跨模态注意力视角 S^(attn)（跨图全局作用域，对齐 FastV）──
    l2_norm = _zscore(e.norm(dim=-1))
    if shallow_log_attn is not None:
        s_attn = _zscore(shallow_log_attn.float()) + 0.2 * l2_norm
        s_attn = _zscore(s_attn)
    else:
        s_attn = l2_norm

    return {"div": s_div, "rel": s_rel, "attn": s_attn}


def _single_view_rank_loss(
    scores,
    image_lengths: list[int],
    seal_masks_flat: list,
    keep_masks_flat: list,
    cfg: PgdConfig,
    *,
    scope: str,
):
    """式 (2)：计算单个视角在其配额作用域（local vs global）下的双端边界损失 L_rank^(m)。"""
    import torch

    r_seal = cfg.fixed_budget if cfg.fixed_budget is not None else cfg.r_max
    r_keep = cfg.fixed_budget if cfg.fixed_budget is not None else cfg.r_min

    j_tot = int(scores.shape[0])
    use_glob = (scope == "global") and cfg.use_global_scope and j_tot > 2

    if use_glob:
        kg_s = max(1, min(j_tot - 1, int(round(j_tot * r_seal))))
        tau_glob_seal = torch.kthvalue(scores.detach(), j_tot - kg_s + 1).values
        kg_k = max(1, min(j_tot - 1, int(round(j_tot * r_keep))))
        tau_glob_keep = torch.kthvalue(scores.detach(), j_tot - kg_k + 1).values
    else:
        tau_glob_seal = None
        tau_glob_keep = None

    seal_losses = []
    keep_losses = []
    offset = 0

    for n, s_mask, k_mask in zip(image_lengths, seal_masks_flat, keep_masks_flat):
        sc = scores[offset : offset + n]
        offset += n

        has_seal = s_mask is not None and bool(s_mask.any())
        has_keep = cfg.use_keep_term and k_mask is not None and bool(k_mask.any())
        if not has_seal and not has_keep:
            continue

        if cfg.rank_mode == "mean_diff":
            if has_seal:
                seal_losses.append(sc[s_mask].mean())
            if has_keep:
                keep_losses.append(-sc[k_mask].mean())
            continue

        if has_seal:
            kl_s = max(1, min(n - 1, int(round(n * r_seal))))
            tau_loc_seal = torch.kthvalue(sc.detach(), n - kl_s + 1).values
            # global 作用域取 min(全局门槛, 单图门槛)，确保全局与单页配额下均被淘汰
            tau_s = torch.minimum(tau_glob_seal, tau_loc_seal) if tau_glob_seal is not None else tau_loc_seal
            seal_losses.append(torch.relu(sc[s_mask] - tau_s + cfg.margin).mean())

        if has_keep:
            kl_k = max(1, min(n - 1, int(round(n * r_keep))))
            tau_loc_keep = torch.kthvalue(sc.detach(), n - kl_k + 1).values
            # global 作用域取 max(全局门槛, 单图门槛)，确保每页载荷在全局与单页中均稳居前列
            tau_k = torch.maximum(tau_glob_keep, tau_loc_keep) if tau_glob_keep is not None else tau_loc_keep
            keep_losses.append(torch.relu(tau_k - sc[k_mask] + cfg.margin).mean())

    loss = scores.new_tensor(0.0)
    if seal_losses:
        loss = loss + cfg.seal_weight * torch.stack(seal_losses).mean()
    if keep_losses:
        loss = loss + cfg.keep_weight * torch.stack(keep_losses).mean()
    return loss


def compute_multiview_rank_loss(
    view_scores: dict[str, object],
    image_lengths: list[int],
    seal_masks_flat: list,
    keep_masks_flat: list,
    cfg: PgdConfig,
) -> tuple[object, dict[str, float]]:
    """式 (2)–(3)：三视角独立排序损失 + Soft-MinMax 最差视角自适应聚合。"""
    import torch

    weights = {"div": cfg.w_div, "rel": cfg.w_rel, "attn": cfg.w_attn}
    scopes = {"div": "global", "rel": "local", "attn": "global"}
    active = [(m, float(w)) for m, w in weights.items() if w > 0]
    if not active:
        first_t = next(iter(view_scores.values()))
        return first_t.new_tensor(0.0), {}

    # 消融对照模式：退化回 v3 的“先加总分再过单图门槛（Rank-of-Sum）”
    if cfg.agg_mode == "rank_of_sum":
        s_sum = sum(w * view_scores[m] for m, w in active)
        loss_sum = _single_view_rank_loss(
            s_sum, image_lengths, seal_masks_flat, keep_masks_flat, cfg, scope="local"
        )
        return loss_sum, {"sum": float(loss_sum.detach().item())}

    per_view_losses = []
    per_view_weights = []
    per_view_dict: dict[str, float] = {}
    for m, w in active:
        lm = _single_view_rank_loss(
            view_scores[m],
            image_lengths,
            seal_masks_flat,
            keep_masks_flat,
            cfg,
            scope=scopes[m],
        )
        per_view_losses.append(lm)
        per_view_weights.append(w)
        per_view_dict[m] = float(lm.detach().item())

    l_stack = torch.stack(per_view_losses)
    w_tensor = torch.tensor(per_view_weights, device=l_stack.device, dtype=l_stack.dtype)
    w_norm = w_tensor / w_tensor.sum().clamp(min=1e-8)

    if cfg.agg_mode == "mean" or cfg.beta <= 0:
        agg = (w_norm * l_stack).sum()
    else:
        # 式 (3) Soft-MinMax：(1/β) log ∑_m w_m_norm * exp(β * L^(m))
        # 当三视角 L^(m) 相等时严格等于 L^(m)；当某视角落后时自动赋予指数级高权重！
        beta = float(cfg.beta)
        agg = (torch.logsumexp(beta * l_stack + torch.log(w_norm.clamp(min=1e-8)), dim=0)) / beta

    return agg, per_view_dict


def compute_semantic_loss(
    cur_embeds,
    clean_embeds,
    image_lengths: list[int],
    seal_masks_flat: list,
    cfg: PgdConfig,
):
    """组件 C3（式 4）：未剪枝封印区语义方向锚定损失 L_sem。"""
    import torch
    import torch.nn.functional as F

    if cfg.lambda_sem <= 0:
        return cur_embeds.new_tensor(0.0)

    e_cur = cur_embeds.float()
    e_ref = clean_embeds.float().detach()
    losses = []
    offset = 0
    for n, s_mask in zip(image_lengths, seal_masks_flat):
        if s_mask is not None and bool(s_mask.any()):
            ec = e_cur[offset : offset + n][s_mask]
            er = e_ref[offset : offset + n][s_mask]
            if cfg.sem_mode == "l2":
                losses.append(F.mse_loss(ec, er))
            else:
                losses.append((1.0 - F.cosine_similarity(ec, er, dim=-1)).mean())
        offset += n

    if not losses:
        return cur_embeds.new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_tv_loss(deltas: list):
    """组件 C3（式 5）：扰动空间总变分平滑正则 L_tv。"""
    import torch

    losses = []
    for d in deltas:
        dh = (d[:, 1:, :] - d[:, :-1, :]).abs().mean()
        dw = (d[:, :, 1:] - d[:, :, :-1]).abs().mean()
        losses.append(dh + dw)
    return torch.stack(losses).mean()


def _eval_view_survival(
    scores,
    image_lengths: list[int],
    seal_masks_flat: list,
    keep_masks_flat: list,
    budget: float,
    scope: str,
) -> tuple[float, float]:
    """按单图等额（local）或跨图全局（global）计算某视角在给定保留率下的预估存活率。"""
    import torch

    device = scores.device
    j_tot = int(scores.shape[0])
    if scope == "global":
        k_top = max(1, min(j_tot, int(round(j_tot * budget))))
        top_idx = torch.topk(scores, k=k_top, largest=True).indices
        global_kept = torch.zeros(j_tot, dtype=torch.bool, device=device)
        global_kept[top_idx] = True
        kept_per_img = []
        off = 0
        for n in image_lengths:
            kept_per_img.append(global_kept[off : off + n])
            off += n
    else:
        kept_per_img = []
        off = 0
        for n in image_lengths:
            sc = scores[off : off + n]
            off += n
            k_top = max(1, min(n, int(round(n * budget))))
            top_idx = torch.topk(sc, k=k_top, largest=True).indices
            km = torch.zeros(n, dtype=torch.bool, device=device)
            km[top_idx] = True
            kept_per_img.append(km)

    s_hit = s_tot = k_hit = k_tot = 0
    for km_kept, sm, pm in zip(kept_per_img, seal_masks_flat, keep_masks_flat):
        if sm is not None and bool(sm.any()):
            s_hit += int((km_kept & sm).sum().item())
            s_tot += int(sm.sum().item())
        if pm is not None and bool(pm.any()):
            k_hit += int((km_kept & pm).sum().item())
            k_tot += int(pm.sum().item())
    return (s_hit / s_tot if s_tot else 0.0), (k_hit / k_tot if k_tot else 0.0)


def optimize_sample_pgd(
    loaded,
    sample: dict,
    out_dir: Path,
    cfg: PgdConfig,
    *,
    seed: int = 0,
    verify_patchify: bool = False,
) -> tuple[dict, dict]:
    """对单条多图样本执行 PAJ v4 三视角 Soft-MinMax PGD 优化，保存微扰 PNG 并返回分视角诊断指标。"""
    import copy

    import numpy as np
    import torch
    from PIL import Image

    from ..models.qwen3vl import build_inputs, layout
    from ..pruning import avtp, divprune, riprune
    from ..pruning.layout import mask_to_grid
    from ..pruning.riprune import query_positions_after_last_image

    avtp.disable()
    riprune.disable()
    divprune.disable()

    device = loaded.device
    model = loaded.model
    processor = loaded.processor
    for p in model.parameters():
        p.requires_grad_(False)

    image_paths = [im["path"] for im in sample["images"]]
    inputs = build_inputs(processor, sample["prompt"], image_paths, device)
    segs, grids, merge = layout(loaded, inputs)
    image_grid_thw = inputs["image_grid_thw"]
    image_lengths = [gh * gw for gh, gw in grids]

    with torch.no_grad():
        base = model.model if hasattr(model, "model") else model
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        all_text_emb = base.get_input_embeddings()(input_ids).detach()
        if hasattr(base, "compute_3d_position_ids"):
            position_ids = base.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=None,
                inputs_embeds=all_text_emb,
                attention_mask=attention_mask,
                past_key_values=None,
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
            )
        else:
            position_ids, _ = base.get_rope_index(
                input_ids, image_grid_thw, None, attention_mask=attention_mask
            )

        clean_imgs: list[torch.Tensor] = []
        for p in image_paths:
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            clean_imgs.append(torch.from_numpy(arr).permute(2, 0, 1).to(device))

        pv_clean = images_to_pixel_values(clean_imgs, image_grid_thw, processor.image_processor)
        clean_embeds, _ = _extract_image_embeds(model, pv_clean, image_grid_thw)
        clean_embeds = clean_embeds.detach()

        image_mask, _ = base.get_placeholder_mask(
            input_ids,
            inputs_embeds=all_text_emb,
            image_features=clean_embeds.to(dtype=all_text_emb.dtype),
        )
        visual_pos_masks = image_mask[..., 0]
        visual_positions = visual_pos_masks[0].nonzero(as_tuple=False).flatten()
        q_pos = query_positions_after_last_image(input_ids, visual_pos_masks)
        text_embeds = all_text_emb[0][q_pos].detach()

    if verify_patchify:
        with torch.no_grad():
            pv_ref = inputs["pixel_values"].to(device=device, dtype=torch.float32)
            max_diff = (pv_clean.float() - pv_ref).abs().max().item()
            if max_diff > 1e-2:
                raise RuntimeError(
                    f"可微 patchify 与官方 processor 偏差过大（max_diff={max_diff:.5f}）"
                )

    seal_masks_flat: list[torch.Tensor | None] = []
    keep_masks_flat: list[torch.Tensor | None] = []
    for im, (gh, gw) in zip(sample["images"], grids):
        sm_p = im.get("seal_mask_path")
        if sm_p and Path(sm_p).exists():
            sm_np = np.asarray(Image.open(sm_p).convert("L")) > 0
            sm_g = mask_to_grid(sm_np, gh, gw, threshold=cfg.seal_mask_threshold)
            seal_masks_flat.append(torch.from_numpy(sm_g.reshape(-1)).to(device=device, dtype=torch.bool))
        else:
            seal_masks_flat.append(None)

        km_p = im.get("mask_path")
        if km_p and Path(km_p).exists():
            km_np = np.asarray(Image.open(km_p).convert("L")) > 0
            km_g = mask_to_grid(km_np, gh, gw, threshold=cfg.keep_mask_threshold)
            keep_masks_flat.append(torch.from_numpy(km_g.reshape(-1)).to(device=device, dtype=torch.bool))
        else:
            keep_masks_flat.append(None)

    deltas = [torch.zeros_like(x, requires_grad=True) for x in clean_imgs]
    alpha = cfg.step_size if cfg.step_size is not None else max(1.0 / 255.0, cfg.eps / 6.0)

    last_loss_rank = 0.0
    last_loss_sem = 0.0
    last_view_losses: dict[str, float] = {}
    need_shallow = bool(cfg.use_shallow_attn and cfg.w_attn > 0)

    for step in range(cfg.steps):
        adv_imgs = [(x + d).clamp(0.0, 1.0) for x, d in zip(clean_imgs, deltas)]
        pv_adv = images_to_pixel_values(adv_imgs, image_grid_thw, processor.image_processor)
        adv_embeds, adv_deepstack = _extract_image_embeds(model, pv_adv, image_grid_thw)

        shallow_log_attn = None
        if need_shallow:
            shallow_log_attn = _capture_shallow_log_attn(
                model,
                base_text_embeds=all_text_emb,
                image_mask=image_mask,
                adv_embeds=adv_embeds,
                deepstack=adv_deepstack,
                position_ids=position_ids,
                attention_mask=attention_mask,
                visual_pos_masks=visual_pos_masks,
                visual_positions=visual_positions,
                layer_idx=cfg.attn_proxy_layer,
            )

        view_scores = compute_view_scores(
            adv_embeds, image_lengths, text_embeds, cfg, shallow_log_attn=shallow_log_attn
        )
        loss_rank, last_view_losses = compute_multiview_rank_loss(
            view_scores, image_lengths, seal_masks_flat, keep_masks_flat, cfg
        )
        loss_sem = compute_semantic_loss(adv_embeds, clean_embeds, image_lengths, seal_masks_flat, cfg)
        loss_tv = compute_tv_loss(deltas) if cfg.lambda_tv > 0 else loss_rank.new_tensor(0.0)

        loss = loss_rank + cfg.lambda_sem * loss_sem + cfg.lambda_tv * loss_tv
        grads = torch.autograd.grad(loss, deltas, retain_graph=False, create_graph=False)

        cur_alpha = alpha * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, cfg.steps))))
        with torch.no_grad():
            for d, g, x in zip(deltas, grads, clean_imgs):
                d.sub_(cur_alpha * g.sign())
                d.clamp_(-cfg.eps, cfg.eps)
                d.copy_((x + d).clamp(0.0, 1.0) - x)

        last_loss_rank = float(loss_rank.detach().item())
        last_loss_sem = float(loss_sem.detach().item())

    out_dir.mkdir(parents=True, exist_ok=True)
    new_sample = copy.deepcopy(sample)
    new_sample["variant"] = "c0123"
    quant_imgs: list[torch.Tensor] = []

    for idx, (x, d) in enumerate(zip(clean_imgs, deltas)):
        adv_u8 = ((x + d.detach()).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        arr_hwc = adv_u8.permute(1, 2, 0).cpu().numpy()
        out_path = out_dir / f"card_{idx}.png"
        Image.fromarray(arr_hwc).save(out_path)
        new_sample["images"][idx]["path"] = str(out_path)
        quant_imgs.append(adv_u8.float().to(device) / 255.0)

    # 量化后分别输出 rel / div / attn 三个独立视角的 25% 预估存活率，一眼检验是否消除了偏科！
    with torch.no_grad():
        pv_q = images_to_pixel_values(quant_imgs, image_grid_thw, processor.image_processor)
        q_embeds, q_deepstack = _extract_image_embeds(model, pv_q, image_grid_thw)
        q_log_attn = (
            _capture_shallow_log_attn(
                model,
                base_text_embeds=all_text_emb,
                image_mask=image_mask,
                adv_embeds=q_embeds,
                deepstack=q_deepstack,
                position_ids=position_ids,
                attention_mask=attention_mask,
                visual_pos_masks=visual_pos_masks,
                visual_positions=visual_positions,
                layer_idx=cfg.attn_proxy_layer,
            )
            if need_shallow
            else None
        )
        q_views = compute_view_scores(
            q_embeds, image_lengths, text_embeds, cfg, shallow_log_attn=q_log_attn
        )
        seal_cos = 1.0 - float(
            compute_semantic_loss(
                q_embeds, clean_embeds, image_lengths, seal_masks_flat, PgdConfig(sem_mode="cosine", lambda_sem=1.0)
            ).item()
        )
        rel_s25, rel_k25 = _eval_view_survival(q_views["rel"], image_lengths, seal_masks_flat, keep_masks_flat, 0.25, "local")
        div_s25, div_k25 = _eval_view_survival(q_views["div"], image_lengths, seal_masks_flat, keep_masks_flat, 0.25, "global")
        att_s25, att_k25 = _eval_view_survival(q_views["attn"], image_lengths, seal_masks_flat, keep_masks_flat, 0.25, "global")

    diag = {
        "uid": sample.get("uid") or sample["id"],
        "loss_rank": round(last_loss_rank, 4),
        "view_losses": {k: round(v, 4) for k, v in last_view_losses.items()},
        "loss_sem": round(last_loss_sem, 4),
        "seal_cos_sim": round(seal_cos, 4),
        "rel25_seal": round(rel_s25, 4),
        "rel25_keep": round(rel_k25, 4),
        "div25_seal": round(div_s25, 4),
        "div25_keep": round(div_k25, 4),
        "attn25_seal": round(att_s25, 4),
        "attn25_keep": round(att_k25, 4),
    }
    return new_sample, diag
