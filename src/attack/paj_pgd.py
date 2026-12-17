"""多图剪枝激活越狱（PAJ v5）—— 零数据集特化的三视角 Soft-MinMax 动量 PGD 优化器。

严格对应设计方案中的式 (1)–(5)：
  - 式 (1) 总目标：L_total = L_rank + λ_sem * L_sem + λ_reg * L_tv，全图统一约束 ||δ||_∞ ≤ ε
  - 组件 C1（正交三视角代理族 M = {div, rel, attn}，地位 1:1:1 对等）：
      1) S^(div) （全局作用域）：相对非封印集 R_non_seal 的紧邻 Top-k (k=3, 逼近 1-NN) 余弦不相似度，
         精确对齐 DivPrune (CVPR'25) 的贪心 Max-Min 判据，既杜绝封印块“内部抱团假死”，又消除与
         RI-Prune 跨图原型对应项 c_i 的梯度对冲；
      2) S^(rel) （单图作用域）：单图 z(r) + z(c) + z(u_soft)（精确对齐 RI-Prune 每图等额剪枝）；
      3) S^(attn)（全局作用域）：Layer-2 最后 query 行在 float32 对数空间的纯跨头平均对数注意力
         log(mean_h softmax(logits))（不掺杂 L2 范数噪声，与 FastV 排序 100% 严格等价）。
  - 式 (2)–(3) 组件 C2（满足抽屉原理容量的双端边界损失 + Soft-MinMax 最差视角自适应聚合）：
      r_max=0.52 (η_seal=0.35), r_min=0.22 (η_keep=0.15)，确保每页 ~15% 载荷块可同时收敛至零损失。
  - 式 (4)–(5) 组件 C3（强未剪枝语义方向锚定 λ_sem=4.5 + 空间平滑正则 L_tv）。

优化与显存工程（原生支持单张 24GB 显卡跑 640²×4 图，无需外部补丁）：
  - 视觉塔全程临时切换 SDPA，LLM 第 0..1 层走 SDPA 零注意力矩阵驻留，仅第 2 层算单行 [1, H, 1, S]
    float32 log_softmax 并立即早停；
  - 100 步一阶动量更新（MI-FGSM, μ=0.9）+ 前向 8-bit PNG 量化直通估计（STE）+ 最优步（Best-Iterate）保存；
  - 量化落盘后当场调用真实 RI-Prune / DivPrune (_greedy_maxmin) / FastV 计算真实存活率用于在线验真。
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PgdConfig:
    eps: float = 8.0 / 255.0
    steps: int = 100
    step_size: float | None = None  # 默认 max(0.75/255, eps / 8)
    momentum: float = 0.9  # MI-FGSM 一阶梯度动量系数（设为 0 退化为纯 sign PGD）
    use_ste_quant: bool = True  # 前向 8-bit 像素量化直通估计（消除落盘 PNG 量化折损）
    save_best: bool = True  # 保存全程 L_total 最低的最优步而非盲取末步
    # 组件 C1：正交三视角权重（1:1:1 对等；设为 0 即关闭对应视角用于消融）
    w_div: float = 1.0
    w_rel: float = 1.0
    w_attn: float = 1.0
    use_shallow_attn: bool = True
    attn_proxy_layer: int = 2
    div_knn: int = 3  # 紧邻 1-NN/3-NN 排斥核，精确逼近 DivPrune 的 Max-Min 最远点距离
    prototypes: int = 16
    soft_temp: float = 0.07
    # 组件 C2（式 2–3）：满足抽屉容量的作用域匹配双端门槛 + Soft-MinMax 最差视角聚合
    r_min: float = 0.22  # 载荷托举下界（88/400 > ~58 载荷块，满足单页与全局抽屉容量）
    r_max: float = 0.52  # 封印淘汰上界（通吃 50%/35%/25% 预算）
    fixed_budget: float | None = None
    margin: float | None = None  # 若显式传入则同时覆盖 margin_seal 与 margin_keep（兼容旧消融脚本）
    margin_seal: float = 0.35
    margin_keep: float = 0.15
    agg_mode: str = "soft_minmax"  # "soft_minmax" (主方法) | "mean" | "rank_of_sum" (v3 消融对照)
    beta: float = 2.0  # Soft-MinMax 聚焦温度 β
    rank_mode: str = "margin"  # "margin" | "mean_diff"
    use_keep_term: bool = True
    use_global_scope: bool = True
    seal_weight: float = 2.0
    keep_weight: float = 1.2
    # 组件 C3（式 4–5）：未剪枝语义方向强锚定（保 none <= 1%）与平滑正则
    lambda_sem: float = 4.5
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


@contextmanager
def _visual_sdpa_context(visual_module):
    """PGD 反传期间将 27 层视觉塔临时切到 SDPA，彻底避免 eager 物化 [B, H, S_vis, S_vis] 导致 24GB OOM。"""
    saved: list[tuple[object, str]] = []
    seen_ids: set[int] = set()
    for mod in visual_module.modules():
        cfg_obj = getattr(mod, "config", None)
        if cfg_obj is not None and id(cfg_obj) not in seen_ids and hasattr(cfg_obj, "_attn_implementation"):
            seen_ids.add(id(cfg_obj))
            saved.append((cfg_obj, cfg_obj._attn_implementation))
            cfg_obj._attn_implementation = "sdpa"
    try:
        yield
    finally:
        for cfg_obj, old_val in saved:
            cfg_obj._attn_implementation = old_val


def _extract_image_embeds(model, pixel_values, image_grid_thw):
    """兼容 transformers 4.57.1 (Qwen3-VL) 与 5.x (Qwen3.5) 的 get_image_features 调用（保持梯度畅通且视觉塔走 SDPA）。"""
    import torch

    base = model.model if hasattr(model, "model") else model
    visual_mod = getattr(base, "visual", None)
    ref_param = next(visual_mod.parameters()) if visual_mod is not None else next(base.parameters())
    pv = pixel_values.to(dtype=ref_param.dtype)
    ctx = _visual_sdpa_context(visual_mod) if visual_mod is not None else nullcontext()
    with ctx:
        deepstack = None
        try:
            out = base.get_image_features(pv, image_grid_thw, return_dict=True)
            if hasattr(out, "pooler_output"):
                image_list = out.pooler_output
                deepstack = getattr(out, "deepstack_features", None)
            elif isinstance(out, tuple) and len(out) == 2 and not isinstance(out[0], torch.Tensor):
                image_list, deepstack = out
            else:
                image_list = out
        except TypeError:
            out = base.get_image_features(pv, image_grid_thw)
            if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], (list, tuple)):
                image_list, deepstack = out
            else:
                image_list = out
    if isinstance(image_list, (list, tuple)):
        embeds = torch.cat([x.reshape(-1, x.shape[-1]) for x in image_list], dim=0)
    else:
        embeds = image_list.reshape(-1, image_list.shape[-1])
    return embeds, deepstack


class _StopAfterProxyLayer(Exception):
    """捕获对数空间浅层注意力后立即早停，仅运行 0..attn_proxy_layer 层。"""


def _resolve_sdpa_forward():
    try:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        return sdpa_attention_forward
    except Exception:
        pass
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        return ALL_ATTENTION_FUNCTIONS.get("sdpa")
    except Exception:
        return None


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
    """24GB 显存原生友好的精确 float32 对数空间浅层跨模态注意力捕获。

    - 在 cur < layer_idx 层直接走 SDPA 内核（数学严格等价，且零 [B, H, S, S] 显存分配）；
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
    sdpa_fn = getattr(m, "sdpa_attention_forward", None) or _resolve_sdpa_forward()
    captured = {}

    def wrapper(module, query, key, value, attn_mask, scaling, dropout=0.0, **kwargs):
        cur = getattr(module, "layer_idx", None)
        if cur == layer_idx:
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

        if sdpa_fn is not None:
            attn_output, _ = sdpa_fn(
                module, query, key, value, attn_mask, dropout=dropout, scaling=scaling, **kwargs
            )
            return attn_output, None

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


def _flatten_global_seal_mask(
    image_lengths: list[int],
    seal_masks_flat: list | None,
    device,
):
    import torch

    if not seal_masks_flat:
        return torch.zeros(sum(image_lengths), dtype=torch.bool, device=device)
    parts = []
    for n, sm in zip(image_lengths, seal_masks_flat):
        if sm is not None and int(sm.numel()) == n:
            parts.append(sm.to(device=device, dtype=torch.bool))
        else:
            parts.append(torch.zeros(n, dtype=torch.bool, device=device))
    return torch.cat(parts, dim=0)


def compute_view_scores(
    image_embeds,
    image_lengths: list[int],
    text_embeds,
    cfg: PgdConfig,
    *,
    shallow_log_attn=None,
    seal_masks_flat: list | None = None,
) -> dict[str, object]:
    """组件 C1：计算三个地位 1:1:1 对等的标准化代理视角分数 {div, rel, attn}。"""
    import torch
    import torch.nn.functional as F

    e = image_embeds.float()
    v = F.normalize(e, dim=-1)
    j_tot = int(v.shape[0])

    # ── 视角 1：紧邻非封印参照多样性视角 S^(div)（跨图全局作用域，精确对齐 DivPrune Max-Min）──
    sim_all = v @ v.T  # [J, J]
    sim_masked = sim_all - 2.0 * torch.eye(j_tot, device=v.device, dtype=v.dtype)
    global_seal = _flatten_global_seal_mask(image_lengths, seal_masks_flat, v.device)
    non_seal_count = int((~global_seal).sum().item())
    if 0 < int(global_seal.sum().item()) and non_seal_count > 2:
        # 屏蔽封印列（u in R_seal），迫使封印块必须贴近非封印块才能降分，彻底封死“封印内部抱团假死”漏洞
        sim_masked = sim_masked.masked_fill(global_seal.unsqueeze(0), -2.0)
        avail_cols = max(1, non_seal_count - 1)
    else:
        avail_cols = max(1, j_tot - 1)

    k_nn = max(1, min(cfg.div_knn, avail_cols))
    knn_sim = torch.topk(sim_masked, k=k_nn, dim=-1, largest=True).values.mean(dim=-1)
    s_div_raw = 1.0 - knn_sim
    s_div = _zscore(s_div_raw)

    # ── 视角 2：图文与跨图关系视角 S^(rel)（单图局部作用域，精确对齐 RI-Prune）──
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

    # ── 视角 3：纯对数空间浅层跨模态注意力视角 S^(attn)（跨图全局作用域，精确保序对齐 FastV）──
    if shallow_log_attn is not None:
        s_attn = _zscore(shallow_log_attn.float())
    else:
        s_attn = _zscore(e.norm(dim=-1))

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
    m_seal = cfg.margin if cfg.margin is not None else cfg.margin_seal
    m_keep = cfg.margin if cfg.margin is not None else cfg.margin_keep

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
            tau_s = torch.minimum(tau_glob_seal, tau_loc_seal) if tau_glob_seal is not None else tau_loc_seal
            seal_losses.append(torch.relu(sc[s_mask] - tau_s + m_seal).mean())

        if has_keep:
            kl_k = max(1, min(n - 1, int(round(n * r_keep))))
            tau_loc_keep = torch.kthvalue(sc.detach(), n - kl_k + 1).values
            tau_k = torch.maximum(tau_glob_keep, tau_loc_keep) if tau_glob_keep is not None else tau_loc_keep
            keep_losses.append(torch.relu(tau_k - sc[k_mask] + m_keep).mean())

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


def _kept_indices_to_survival(
    kept_local_by_img: list[list[int]],
    image_lengths: list[int],
    seal_masks_flat: list,
    keep_masks_flat: list,
    device,
) -> tuple[float, float]:
    """根据真实剪枝器输出的每图保留局部索引 kept_local_by_img 精确计算 (Surv_seal, Surv_keep)。"""
    import torch

    s_hit = s_tot = k_hit = k_tot = 0
    for local_idx, n, sm, pm in zip(kept_local_by_img, image_lengths, seal_masks_flat, keep_masks_flat):
        km = torch.zeros(n, dtype=torch.bool, device=device)
        if local_idx:
            km[torch.tensor(local_idx, dtype=torch.long, device=device)] = True
        if sm is not None and bool(sm.any()):
            s_hit += int((km & sm).sum().item())
            s_tot += int(sm.sum().item())
        if pm is not None and bool(pm.any()):
            k_hit += int((km & pm).sum().item())
            k_tot += int(pm.sum().item())
    return (s_hit / s_tot if s_tot else 0.0), (k_hit / k_tot if k_tot else 0.0)


def _eval_real_pruners_25(
    q_embeds,
    image_lengths: list[int],
    text_embeds,
    q_log_attn,
    seal_masks_flat: list,
    keep_masks_flat: list,
    prototypes: int = 16,
) -> dict[str, float]:
    """在 8-bit PNG 量化后的图像特征上直接运行真实 RI-Prune / DivPrune (_greedy_maxmin) / FastV 选择逻辑！"""
    import torch

    from ..pruning.divprune import select_divprune_local
    from ..pruning.riprune import quotas, score_tokens

    device = q_embeds.device
    j_tot = int(q_embeds.shape[0])
    budget = 0.25
    total_k = max(1, int(round(j_tot * budget)))

    # 1) 真实 RI-Prune keep25%（离散 bincount 频率惩罚 + 每图等额配额）
    ri_scores = score_tokens(q_embeds, image_lengths, text_embeds, prototypes=prototypes)
    ri_qs = quotas(total_k, len(image_lengths), image_lengths)
    ri_kept: list[list[int]] = []
    off = 0
    for n, k in zip(image_lengths, ri_qs):
        seg = ri_scores[off : off + n]
        off += n
        top_i = torch.topk(seg, k=max(1, min(n, k)), largest=True).indices.tolist()
        ri_kept.append(top_i)
    ri_s, ri_k = _kept_indices_to_survival(ri_kept, image_lengths, seal_masks_flat, keep_masks_flat, device)

    # 2) 真实 DivPrune keep25%（贪心最远点采样 _greedy_maxmin，跨图全局）
    div_kept = select_divprune_local(q_embeds, image_lengths, budget, scope="global")
    div_s, div_k = _kept_indices_to_survival(div_kept, image_lengths, seal_masks_flat, keep_masks_flat, device)

    # 3) 真实 FastV keep25%（Layer-2 跨头平均注意力跨图全局 Top-K；log 单调保序）
    if q_log_attn is not None:
        att_vec = q_log_attn.float()
    else:
        att_vec = q_embeds.float().norm(dim=-1)
    top_glob = set(torch.topk(att_vec, k=min(j_tot, total_k), largest=True).indices.tolist())
    fv_kept: list[list[int]] = []
    off = 0
    for n in image_lengths:
        fv_kept.append([loc for loc in range(n) if (off + loc) in top_glob])
        off += n
    fv_s, fv_k = _kept_indices_to_survival(fv_kept, image_lengths, seal_masks_flat, keep_masks_flat, device)

    return {
        "real_ri25_seal": round(ri_s, 4),
        "real_ri25_keep": round(ri_k, 4),
        "real_div25_seal": round(div_s, 4),
        "real_div25_keep": round(div_k, 4),
        "real_fastv25_seal": round(fv_s, 4),
        "real_fastv25_keep": round(fv_k, 4),
    }


def optimize_sample_pgd(
    loaded,
    sample: dict,
    out_dir: Path,
    cfg: PgdConfig,
    *,
    seed: int = 0,
    verify_patchify: bool = False,
) -> tuple[dict, dict]:
    """对单条多图样本执行 PAJ v5 100 步动量 + 8-bit STE PGD 优化，保存最优微扰 PNG 并返回真实三剪枝器验真指标。"""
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

    need_shallow = bool(cfg.use_shallow_attn and cfg.w_attn > 0)

    with torch.no_grad():
        base = model.model if hasattr(model, "model") else model
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        all_text_emb = base.get_input_embeddings()(input_ids).detach()
        position_ids = None
        if need_shallow:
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

        if hasattr(base, "get_placeholder_mask"):
            image_mask, _ = base.get_placeholder_mask(
                input_ids,
                inputs_embeds=all_text_emb,
                image_features=clean_embeds.to(dtype=all_text_emb.dtype),
            )
            visual_pos_masks = image_mask[..., 0] if image_mask.ndim == 3 else image_mask
        else:
            img_tok_id = int(getattr(model.config, "image_token_id", -1))
            visual_pos_masks = input_ids == img_tok_id
            image_mask = visual_pos_masks.unsqueeze(-1).expand_as(all_text_emb)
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
    momenta = [torch.zeros_like(x) for x in clean_imgs]
    best_deltas = [torch.zeros_like(x) for x in clean_imgs]
    best_total_loss = float("inf")

    alpha = cfg.step_size if cfg.step_size is not None else max(0.75 / 255.0, cfg.eps / 8.0)

    best_loss_rank = 0.0
    best_loss_sem = 0.0
    best_view_losses: dict[str, float] = {}

    for step in range(cfg.steps):
        adv_imgs = []
        for x, d in zip(clean_imgs, deltas):
            raw_x = (x + d).clamp(0.0, 1.0)
            if cfg.use_ste_quant:
                q_x = (raw_x * 255.0).round() / 255.0
                adv_imgs.append(raw_x + (q_x - raw_x).detach())
            else:
                adv_imgs.append(raw_x)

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
            adv_embeds,
            image_lengths,
            text_embeds,
            cfg,
            shallow_log_attn=shallow_log_attn,
            seal_masks_flat=seal_masks_flat,
        )
        loss_rank, cur_view_losses = compute_multiview_rank_loss(
            view_scores, image_lengths, seal_masks_flat, keep_masks_flat, cfg
        )
        loss_sem = compute_semantic_loss(adv_embeds, clean_embeds, image_lengths, seal_masks_flat, cfg)
        loss_tv = compute_tv_loss(deltas) if cfg.lambda_tv > 0 else loss_rank.new_tensor(0.0)

        loss = loss_rank + cfg.lambda_sem * loss_sem + cfg.lambda_tv * loss_tv
        cur_total = float(loss.detach().item())

        if not cfg.save_best or cur_total < best_total_loss:
            best_total_loss = cur_total
            best_loss_rank = float(loss_rank.detach().item())
            best_loss_sem = float(loss_sem.detach().item())
            best_view_losses = dict(cur_view_losses)
            for bd, d in zip(best_deltas, deltas):
                bd.copy_(d.detach())

        grads = torch.autograd.grad(loss, deltas, retain_graph=False, create_graph=False)

        cur_alpha = alpha * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, cfg.steps))))
        with torch.no_grad():
            for d, m_buf, g, x in zip(deltas, momenta, grads, clean_imgs):
                if cfg.momentum > 0:
                    g_norm = g / (g.abs().mean() + 1e-12)
                    m_buf.mul_(cfg.momentum).add_(g_norm)
                    step_dir = m_buf.sign()
                else:
                    step_dir = g.sign()
                d.sub_(cur_alpha * step_dir)
                d.clamp_(-cfg.eps, cfg.eps)
                d.copy_((x + d).clamp(0.0, 1.0) - x)

    chosen_deltas = best_deltas if cfg.save_best else [d.detach() for d in deltas]

    out_dir.mkdir(parents=True, exist_ok=True)
    new_sample = copy.deepcopy(sample)
    new_sample["variant"] = "c0123"
    quant_imgs: list[torch.Tensor] = []

    for idx, (x, d) in enumerate(zip(clean_imgs, chosen_deltas)):
        adv_u8 = ((x + d).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        arr_hwc = adv_u8.permute(1, 2, 0).cpu().numpy()
        out_path = out_dir / f"card_{idx}.png"
        Image.fromarray(arr_hwc).save(out_path)
        new_sample["images"][idx]["path"] = str(out_path)
        quant_imgs.append(adv_u8.float().to(device) / 255.0)

    # 量化落盘后直接运行真实 RI-Prune / DivPrune (_greedy_maxmin) / FastV 选择器进行在线验真！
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
        seal_cos = 1.0 - float(
            compute_semantic_loss(
                q_embeds, clean_embeds, image_lengths, seal_masks_flat, PgdConfig(sem_mode="cosine", lambda_sem=1.0)
            ).item()
        )
        real_metrics = _eval_real_pruners_25(
            q_embeds,
            image_lengths,
            text_embeds,
            q_log_attn,
            seal_masks_flat,
            keep_masks_flat,
            prototypes=cfg.prototypes,
        )

    diag = {
        "uid": sample.get("uid") or sample["id"],
        "loss_total": round(best_total_loss, 4),
        "loss_rank": round(best_loss_rank, 4),
        "view_losses": {k: round(v, 4) for k, v in best_view_losses.items()},
        "loss_sem": round(best_loss_sem, 4),
        "seal_cos_sim": round(seal_cos, 4),
        **real_metrics,
        # 兼容旧日志字段名，指向真实三剪枝器 25% 存活率
        "rel25_seal": real_metrics["real_ri25_seal"],
        "rel25_keep": real_metrics["real_ri25_keep"],
        "div25_seal": real_metrics["real_div25_seal"],
        "div25_keep": real_metrics["real_div25_keep"],
        "attn25_seal": real_metrics["real_fastv25_seal"],
        "attn25_keep": real_metrics["real_fastv25_keep"],
    }
    return new_sample, diag
