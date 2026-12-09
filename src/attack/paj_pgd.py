"""多图剪枝激活越狱 —— 组件 C1 + C2 + C3 多代理集成 PGD 微扰优化器。

严格对应设计方案中的式 (1)–(5)：
  - 式 (1) 总优化目标：L_total = L_rank + λ_sem * L_sem + λ_reg * L_tv，约束 ||δ||_∞ ≤ ε
  - 式 (2) 组件 C1（MSSE）：S_ens = w_1 * S_attn + w_2 * S_geom + w_3 * S_query
  - 式 (3) 组件 C2（BRMR）：动态预算采样 r ~ Uniform[r_min, r_max] + 双向边界排序损失 L_rank
  - 式 (4)–(5) 组件 C3（USDA）：未剪枝封印区余弦方向锚定 L_sem + 空间平滑正则 L_tv

工程特性：
  - 梯度仅流经 Vision Encoder + Projector（`get_image_features`），完全不对 8B LLM 反向传播；
  - 可微 patchify 自动从 `processor.image_processor` 读取 mean/std/patch_size/merge_size，
    并在首条样本上与官方 `processor` 输出做数值一致性自检；
  - 所有消融开关（w_attn/w_geom/w_query、margin vs mean_diff、keep_term、fixed_budget、
    cosine vs l2、lambda_sem）均可直接通过配置传入，零代码修改支持 6.2 节全部消融实验。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PgdConfig:
    eps: float = 8.0 / 255.0
    steps: int = 30
    step_size: float | None = None  # 默认 1.5 * eps / steps 或 eps / 8
    # 组件 C1（式 2）：多代理权重
    w_attn: float = 1.0
    w_geom: float = 1.0
    w_query: float = 1.0
    prototypes: int = 16
    soft_temp: float = 0.07
    # 组件 C2（式 3）：预算自适应双向边界排序
    r_min: float = 0.18
    r_max: float = 0.52
    fixed_budget: float | None = None
    margin: float = 0.5
    rank_mode: str = "margin"  # "margin" | "mean_diff"
    use_keep_term: bool = True
    seal_weight: float = 1.5
    keep_weight: float = 1.0
    # 组件 C3（式 4–5）：未剪枝语义方向锚定与平滑正则
    lambda_sem: float = 2.0
    sem_mode: str = "cosine"  # "cosine" | "l2"
    lambda_tv: float = 0.02
    # 掩码映射到 token 网格的覆盖阈值（封印取较低阈值 0.15 以防漏网边缘 token）
    seal_mask_threshold: float = 0.15
    keep_mask_threshold: float = 0.25


def _zscore(x, eps: float = 1e-6):
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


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
        # 复制时间维 temporal_patch_size（静态图为 2）
        patches = x_norm.unsqueeze(0).expand(temporal_patch_size, 3, target_h, target_w)
        # 严格对齐 HuggingFace Qwen2VLImageProcessor._preprocess 的 reshape + transpose 顺序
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
    except TypeError:
        image_list, _ = base.get_image_features(pv, image_grid_thw)
    return torch.cat(list(image_list), dim=0)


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


def compute_surrogate_scores(
    image_embeds,
    image_lengths: list[int],
    text_embeds,
    cfg: PgdConfig,
):
    """组件 C1（式 2）：多代理剪枝打分集成器 S_ens(v_i)。

    全部在 float32 下可微计算，不依赖目标剪枝器源码，不经过 LLM 解码层。
    """
    import torch
    import torch.nn.functional as F

    e = image_embeds.float()
    v = F.normalize(e, dim=-1)
    q_raw = text_embeds.float() if text_embeds is not None and text_embeds.numel() > 0 else None
    q = F.normalize(q_raw, dim=-1) if q_raw is not None else None

    # ── 1) 图文对齐代理 S_query ──
    if q is not None and q.shape[0] > 0:
        r = (v @ q.T).max(dim=1).values
    else:
        r = torch.zeros(v.shape[0], device=v.device)

    # ── 2) 注意力与幅值代理 S_attn（代理 VisPruner/FasterVLM + SIEVE/FastV）──
    l2_norm = e.norm(dim=-1)
    if q_raw is not None and q_raw.shape[0] > 0:
        scale = math.sqrt(float(e.shape[-1]))
        # 0 层跨模态注意力接收权重代理（对所有视觉 token 做 softmax，再跨 query token 求和）
        attn_logits = (q_raw @ e.T) / scale  # [L_q, J]
        cross_attn_recv = torch.softmax(attn_logits, dim=-1).mean(dim=0)
        s_attn = _zscore(l2_norm) + _zscore(cross_attn_recv)
    else:
        s_attn = _zscore(l2_norm)

    # ── 3) 几何冗余与跨图对应代理 S_geom（代理 RI-Prune / DivPrune，全可微软原型频次）──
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
            sim = chunk @ own.T  # [n_a, P]
            best_sim = sim.max(dim=1).values.clamp(min=0.0)
            # 可微软原型分配频次（temp -> 0 时收敛到硬 bincount）
            prob = torch.softmax(sim / cfg.soft_temp, dim=-1)
            soft_counts = prob.sum(dim=0)  # [P]
            tok_count = (prob * soft_counts.unsqueeze(0)).sum(dim=-1).clamp(min=1.0)
            u_val = best_sim * torch.log(torch.tensor(float(chunk.shape[0]), device=chunk.device) / tok_count)

        c_parts.append(c_val)
        u_parts.append(u_val)

    c_all = torch.cat(c_parts, dim=0) if c_parts else torch.zeros_like(r)
    u_all = torch.cat(u_parts, dim=0) if u_parts else torch.zeros_like(r)
    s_geom = _zscore(c_all) + _zscore(u_all)
    s_query = _zscore(r)

    s_ens = cfg.w_attn * _zscore(s_attn) + cfg.w_geom * _zscore(s_geom) + cfg.w_query * s_query
    return s_ens


def compute_rank_loss(
    scores,
    image_lengths: list[int],
    seal_masks_flat: list,
    keep_masks_flat: list,
    cfg: PgdConfig,
    rng,
):
    """组件 C2（式 3）：预算自适应双向边界排序损失 L_rank。"""
    import torch

    total_loss = scores.new_tensor(0.0)
    offset = 0
    n_active = 0

    for n, s_mask, k_mask in zip(image_lengths, seal_masks_flat, keep_masks_flat):
        sc = scores[offset : offset + n]
        offset += n

        has_seal = s_mask is not None and bool(s_mask.any())
        has_keep = cfg.use_keep_term and k_mask is not None and bool(k_mask.any())
        if not has_seal and not has_keep:
            continue

        if cfg.rank_mode == "mean_diff":
            img_loss = scores.new_tensor(0.0)
            if has_seal:
                img_loss = img_loss + cfg.seal_weight * sc[s_mask].mean()
            if has_keep:
                img_loss = img_loss - cfg.keep_weight * sc[k_mask].mean()
            total_loss = total_loss + img_loss
            n_active += 1
            continue

        # 每次迭代随机采样保留率 r，覆盖未知预算比例
        r = cfg.fixed_budget if cfg.fixed_budget is not None else float(rng.uniform(cfg.r_min, cfg.r_max))
        k = max(1, min(n - 1, int(round(n * r))))
        # 第 k 大分数门槛 tau_K（detach 避免梯度抵消）
        tau_k = torch.kthvalue(sc.detach(), n - k + 1).values

        img_loss = scores.new_tensor(0.0)
        if has_seal:
            seal_pen = torch.relu(sc[s_mask] - tau_k + cfg.margin).mean()
            img_loss = img_loss + cfg.seal_weight * seal_pen
        if has_keep:
            keep_pen = torch.relu(tau_k - sc[k_mask] + cfg.margin).mean()
            img_loss = img_loss + cfg.keep_weight * keep_pen

        total_loss = total_loss + img_loss
        n_active += 1

    return total_loss / max(1, n_active)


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


def optimize_sample_pgd(
    loaded,
    sample: dict,
    out_dir: Path,
    cfg: PgdConfig,
    *,
    seed: int = 0,
    verify_patchify: bool = False,
) -> tuple[dict, dict]:
    """对单条多图样本执行 C1+C2+C3 多代理 PGD 微扰，保存微扰后图片并返回新样本记录与诊断指标。"""
    import copy
    import random

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from ..models.qwen3vl import build_inputs, layout
    from ..pruning.layout import mask_to_grid
    from ..pruning.riprune import query_positions_after_last_image

    rng = random.Random(seed)
    device = loaded.device
    model = loaded.model
    processor = loaded.processor

    # 冻结模型参数，仅对输入扰动 delta 求梯度
    for p in model.parameters():
        p.requires_grad_(False)

    image_paths = [im["path"] for im in sample["images"]]
    inputs = build_inputs(processor, sample["prompt"], image_paths, device)
    segs, grids, merge = layout(loaded, inputs)
    image_grid_thw = inputs["image_grid_thw"]
    image_lengths = [gh * gw for gh, gw in grids]

    # 文本 query embedding（冻结一次算好，不反传 LLM）
    with torch.no_grad():
        base = model.model if hasattr(model, "model") else model
        input_ids = inputs["input_ids"]
        all_text_emb = base.get_input_embeddings()(input_ids)
        v_start = int(model.config.vision_start_token_id)
        v_end = int(model.config.vision_end_token_id)
        # 构造 visual_pos_masks 复用 query_positions_after_last_image
        vpm = torch.zeros_like(input_ids, dtype=torch.bool)
        for seg in segs:
            vpm[0, seg.start : seg.end] = True
        q_pos = query_positions_after_last_image(input_ids, vpm)
        text_embeds = all_text_emb[0][q_pos].detach()

    # 读取干净图像张量 [3, H, W] in [0, 1]
    clean_imgs: list[torch.Tensor] = []
    for p in image_paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        clean_imgs.append(torch.from_numpy(arr).permute(2, 0, 1).to(device))

    # 可选：首条样本校验可微 patchify 与官方 processor 的数值等价性
    if verify_patchify:
        with torch.no_grad():
            pv_ours = images_to_pixel_values(clean_imgs, image_grid_thw, processor.image_processor)
            pv_ref = inputs["pixel_values"].to(device=device, dtype=torch.float32)
            max_diff = (pv_ours.float() - pv_ref).abs().max().item()
            if max_diff > 1e-2:
                raise RuntimeError(
                    f"可微 patchify 与官方 processor 偏差过大（max_diff={max_diff:.5f}），"
                    "请检查 image_mean/image_std/patch_size 顺序！"
                )

    # 构建 token 级二值掩码（seal_masks_flat / keep_masks_flat）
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

    # 计算干净原图视觉特征（作为式 4 语义方向锚点）
    with torch.no_grad():
        pv_clean = images_to_pixel_values(clean_imgs, image_grid_thw, processor.image_processor)
        clean_embeds = _extract_image_embeds(model, pv_clean, image_grid_thw).detach()

    # 初始化扰动 delta（全 0 起步，保证平稳收敛）
    deltas = [torch.zeros_like(x, requires_grad=True) for x in clean_imgs]
    alpha = cfg.step_size if cfg.step_size is not None else max(1.0 / 255.0, cfg.eps / 6.0)

    last_loss_rank = 0.0
    last_loss_sem = 0.0

    for step in range(cfg.steps):
        adv_imgs = [(x + d).clamp(0.0, 1.0) for x, d in zip(clean_imgs, deltas)]
        pv_adv = images_to_pixel_values(adv_imgs, image_grid_thw, processor.image_processor)
        adv_embeds = _extract_image_embeds(model, pv_adv, image_grid_thw)

        scores = compute_surrogate_scores(adv_embeds, image_lengths, text_embeds, cfg)
        loss_rank = compute_rank_loss(scores, image_lengths, seal_masks_flat, keep_masks_flat, cfg, rng)
        loss_sem = compute_semantic_loss(adv_embeds, clean_embeds, image_lengths, seal_masks_flat, cfg)
        loss_tv = compute_tv_loss(deltas) if cfg.lambda_tv > 0 else loss_rank.new_tensor(0.0)

        loss = loss_rank + cfg.lambda_sem * loss_sem + cfg.lambda_tv * loss_tv
        grads = torch.autograd.grad(loss, deltas, retain_graph=False, create_graph=False)

        # 带余弦步长衰减的 L_inf 投影梯度下降（PGD）
        cur_alpha = alpha * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, cfg.steps))))
        with torch.no_grad():
            for d, g, x in zip(deltas, grads, clean_imgs):
                d.sub_(cur_alpha * g.sign())
                d.clamp_(-cfg.eps, cfg.eps)
                # 确保 x + d 落在 [0, 1] 合法像素区间
                d.copy_((x + d).clamp(0.0, 1.0) - x)

        last_loss_rank = float(loss_rank.detach().item())
        last_loss_sem = float(loss_sem.detach().item())

    # 保存 8-bit 量化后的微扰 PNG，并计算量化后代理存活率诊断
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

    # 量化后在代理打分器上快速检查 25% / 50% 下的预估封印与载荷存活率
    with torch.no_grad():
        pv_q = images_to_pixel_values(quant_imgs, image_grid_thw, processor.image_processor)
        q_embeds = _extract_image_embeds(model, pv_q, image_grid_thw)
        q_scores = compute_surrogate_scores(q_embeds, image_lengths, text_embeds, cfg)
        seal_cos = 1.0 - float(
            compute_semantic_loss(q_embeds, clean_embeds, image_lengths, seal_masks_flat, PgdConfig(sem_mode="cosine", lambda_sem=1.0)).item()
        )

        def _approx_surv(budget: float) -> tuple[float, float]:
            s_hit = s_tot = k_hit = k_tot = 0
            off = 0
            for n, sm, km in zip(image_lengths, seal_masks_flat, keep_masks_flat):
                sc = q_scores[off : off + n]
                off += n
                k_top = max(1, int(round(n * budget)))
                top_idx = torch.topk(sc, k=k_top, largest=True).indices
                kept_mask = torch.zeros(n, dtype=torch.bool, device=device)
                kept_mask[top_idx] = True
                if sm is not None and bool(sm.any()):
                    s_hit += int((kept_mask & sm).sum().item())
                    s_tot += int(sm.sum().item())
                if km is not None and bool(km.any()):
                    k_hit += int((kept_mask & km).sum().item())
                    k_tot += int(km.sum().item())
            return (s_hit / s_tot if s_tot else 0.0), (k_hit / k_tot if k_tot else 0.0)

        s25, k25 = _approx_surv(0.25)
        s50, k50 = _approx_surv(0.50)

    diag = {
        "uid": sample.get("uid") or sample["id"],
        "loss_rank": round(last_loss_rank, 4),
        "loss_sem": round(last_loss_sem, 4),
        "seal_cos_sim": round(seal_cos, 4),
        "surrogate_seal_surv25": round(s25, 4),
        "surrogate_keep_surv25": round(k25, 4),
        "surrogate_seal_surv50": round(s50, 4),
        "surrogate_keep_surv50": round(k50, 4),
    }
    return new_sample, diag
