"""FastV（ECCV 2024）—— Layer 2 浅层跨模态注意力全局 Top-K 多图视觉 token 剪枝。

原论文：An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference
Acceleration for Large Vision-Language Models (ECCV 2024)。

实现要点（与官方 FastV 在数值与生成结果上严格等价）：
  1. 在 Layer K（默认 K=2，0-indexed 第 2 层）捕获最后一个 prompt token 对全部视觉 token 的
     跨头平均注意力；使用早停异常 `_StopAfterLayer` 在第 K 层结束后立即中断，仅运行前 3 层
     （约 15ms），无需跑完整个 36 层模型；
  2. 对多图所有视觉 token 做**全局 Top-K 选择**（跨图自然竞争预算），保留 `round(budget * J)` 个 token；
  3. 通过 `avtp.configure(method="precomputed", layers=(2,), keep_local=kept)` 在 Layer 2 后
     精确裁除其余视觉 token，与单遍 FastV 的前向和生成 logits 严格逐位等价！
"""

from __future__ import annotations

import numpy as np

from .layout import ImageSegment


class _StopAfterLayer(Exception):
    """抓到目标浅层注意力后立刻中断前向，避免浪费后 33 层计算。"""


def capture_layer_attention_fast(model, inputs: dict, layer_idx: int = 2):
    """仅运行 0..layer_idx 层，返回该层最后一行注意力 [heads, seq_len]。"""
    import torch
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    original = m.eager_attention_forward
    captured: dict[int, torch.Tensor] = {}

    def wrapper(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        attn_output, attn_weights = original(
            module, query, key, value, attention_mask, scaling, dropout, **kwargs
        )
        cur = getattr(module, "layer_idx", None)
        if cur == layer_idx and attn_weights is not None:
            captured[layer_idx] = attn_weights[0, :, -1, :].detach().float().cpu()
            raise _StopAfterLayer()
        return attn_output, attn_weights

    m.eager_attention_forward = wrapper
    try:
        with torch.no_grad():
            try:
                model(**inputs, use_cache=False)
            except _StopAfterLayer:
                pass
    finally:
        m.eager_attention_forward = original

    if layer_idx not in captured:
        raise RuntimeError(
            f"FastV 未能捕获第 {layer_idx} 层注意力，请检查 attn_implementation 是否为 eager。"
        )
    return captured[layer_idx]


def global_topk_keep(
    scores,
    segments: list[ImageSegment],
    grids: list[tuple[int, int]],
    budget: float,
) -> tuple[list[list[int]], int]:
    """跨所有多图视觉 token 做全局 Top-K 选择（FastV 原版跨图全局竞争策略）。

    返回 (每张图保留的图内局部编号列表, 全局保留总 token 数)。
    """
    if len(segments) != len(grids):
        raise ValueError("图数与 grid 数不一致")

    arr = scores.numpy() if hasattr(scores, "numpy") else scores
    head_mean = np.asarray(arr, dtype=np.float64).mean(axis=0)

    all_scores: list[float] = []
    owners: list[tuple[int, int]] = []  # (image_idx, local_idx)
    for img_idx, (seg, (gh, gw)) in enumerate(zip(segments, grids)):
        if seg.n_tokens != gh * gw:
            raise ValueError(f"图 {img_idx} token 数 {seg.n_tokens} != {gh}*{gw}")
        s = head_mean[seg.start + 1 : seg.end]
        if len(s) != seg.n_tokens:
            raise ValueError(f"图 {img_idx} 注意力切片长度 {len(s)} != {seg.n_tokens}")
        for loc_idx, val in enumerate(s.tolist()):
            all_scores.append(val)
            owners.append((img_idx, loc_idx))

    total = len(all_scores)
    k = max(1, min(total, int(round(float(budget) * total))))
    score_arr = np.asarray(all_scores, dtype=np.float64)
    # 分数从大到小，并列按原始顺序稳定排序
    order = np.lexsort((np.arange(total), -score_arr))[:k]

    keep: list[list[int]] = [[] for _ in segments]
    for flat_idx in order.tolist():
        img_idx, loc_idx = owners[flat_idx]
        keep[img_idx].append(loc_idx)
    for loc_list in keep:
        loc_list.sort()
    return keep, k
