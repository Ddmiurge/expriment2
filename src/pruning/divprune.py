"""DivPrune（CVPR 2025）—— 基于最大最小余弦距离的多样性预解码视觉 token 剪枝。

原论文：DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models (CVPR 2025)。
核心机制：
  - 位于 Vision Projector 之后、LLM 第 1 层之前，单遍真实预解码剪枝；
  - 完全不依赖文本 query、不依赖注意力权重，仅基于视觉特征余弦距离矩阵做 Max-Min 贪心子集选择；
  - 原生支持多图：默认 `scope="global"` 在全部多图视觉 token 上做全局多样性选择（跨图竞争预算），
    亦支持 `scope="per_image"` 做每图等额多样性选择。

接口与 `src/pruning/riprune.py` 完全对齐：`enable / disable / last_kept_local`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .riprune import _cache_has_tokens, quotas

_CONFIG = {"enabled": False, "budget": 0.5, "scope": "global"}
_STATE: dict = {}
_ORIGINAL_FORWARD = None


@dataclass
class DivPruneResult:
    inputs_embeds: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    visual_pos_masks: torch.Tensor
    deepstack_visual_embeds: list[torch.Tensor] | None
    kept_local: list[list[int]] = field(default_factory=list)


def _greedy_maxmin(feats: torch.Tensor, k: int) -> list[int]:
    """CVPR 2025 DivPrune 标准 Max-Min 贪心子集选择（输入 feats: [N, D]）。"""
    n = int(feats.shape[0])
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))

    v = F.normalize(feats.float(), dim=-1)
    # 余弦距离矩阵 d_ij = 1 - <v_i, v_j>
    dist = 1.0 - (v @ v.T)
    dist.fill_diagonal_(float("inf"))

    # 第 1 个种子：与其余所有 token 的最小距离最大者
    first = int(dist.min(dim=1).values.argmax().item())
    selected = [first]

    # 恢复对角线为 0，维护每个候选到已选集合的最小距离
    dist.fill_diagonal_(0.0)
    min_dist = dist[first].clone()
    min_dist[first] = -1.0

    for _ in range(1, k):
        nxt = int(min_dist.argmax().item())
        selected.append(nxt)
        min_dist = torch.minimum(min_dist, dist[nxt])
        min_dist[nxt] = -1.0

    selected.sort()
    return selected


def select_divprune_local(
    image_embeds: torch.Tensor,
    image_lengths: list[int],
    budget: float,
    *,
    scope: str = "global",
) -> list[list[int]]:
    """返回每张图保留的图内局部 token 编号列表。"""
    j = int(image_embeds.shape[0])
    if j == 0:
        return [[] for _ in image_lengths]
    total = max(1, int(round(j * float(budget))))

    if scope == "per_image":
        qs = quotas(total, len(image_lengths), image_lengths)
        out: list[list[int]] = []
        offset = 0
        for n, k in zip(image_lengths, qs):
            out.append(_greedy_maxmin(image_embeds[offset : offset + n], k))
            offset += n
        return out

    # 默认 global：跨多图全局多样性竞争（DivPrune 原论文多图/多帧口径）
    global_keep = set(_greedy_maxmin(image_embeds, total))
    out = []
    offset = 0
    for n in image_lengths:
        local = [i for i in range(n) if (offset + i) in global_keep]
        out.append(local)
        offset += n
    return out


def prune_predecoder_divprune(
    *,
    inputs_embeds: torch.Tensor,
    image_embeds: torch.Tensor,
    image_token_positions: torch.Tensor,
    image_lengths: list[int],
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    visual_pos_masks: torch.Tensor,
    deepstack_visual_embeds: list[torch.Tensor] | None,
    budget: float,
    scope: str = "global",
) -> DivPruneResult:
    device = inputs_embeds.device
    kept_local = select_divprune_local(image_embeds, image_lengths, budget, scope=scope)

    pos_list = image_token_positions.tolist()
    keep_global: set[int] = set()
    offset = 0
    for n, local in zip(image_lengths, kept_local):
        for i in local:
            keep_global.add(pos_list[offset + i])
        offset += n

    pos_set = set(pos_list)
    non_image = [p for p in range(inputs_embeds.shape[1]) if p not in pos_set]
    keep = sorted(non_image + list(keep_global))
    keep_t = torch.tensor(keep, dtype=torch.long, device=device)

    new_inputs = inputs_embeds.index_select(1, keep_t)
    new_pos = position_ids.index_select(2, keep_t)
    new_attn = attention_mask.index_select(1, keep_t) if attention_mask is not None else None
    new_vpm = visual_pos_masks.index_select(1, keep_t)

    new_deep = None
    if deepstack_visual_embeds is not None:
        visual_keep = [i for i, p in enumerate(pos_list) if p in keep_global]
        vt = torch.tensor(visual_keep, dtype=torch.long, device=device)
        new_deep = [d.index_select(0, vt) for d in deepstack_visual_embeds]

    return DivPruneResult(
        inputs_embeds=new_inputs,
        position_ids=new_pos,
        attention_mask=new_attn,
        visual_pos_masks=new_vpm,
        deepstack_visual_embeds=new_deep,
        kept_local=kept_local,
    )


def _divprune_forward(self, *args, **kwargs):
    if (
        not _CONFIG["enabled"]
        or kwargs.get("pixel_values") is None
        or _cache_has_tokens(kwargs.get("past_key_values"))
    ):
        return _ORIGINAL_FORWARD(self, *args, **kwargs)
    _STATE.pop("error", None)

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModelOutputWithPast

    input_ids = kwargs.get("input_ids")
    attention_mask = kwargs.get("attention_mask")
    position_ids = kwargs.get("position_ids")
    inputs_embeds = kwargs.get("inputs_embeds")
    pixel_values = kwargs.get("pixel_values")
    image_grid_thw = kwargs.get("image_grid_thw")
    video_grid_thw = kwargs.get("video_grid_thw")
    mm_token_type_ids = kwargs.get("mm_token_type_ids")

    if kwargs.get("pixel_values_videos") is not None or video_grid_thw is not None:
        return _ORIGINAL_FORWARD(self, *args, **kwargs)

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    try:
        image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
        image_list = image_outputs.pooler_output
        deepstack = image_outputs.deepstack_features
    except TypeError:
        image_list, deepstack = self.get_image_features(pixel_values, image_grid_thw)

    image_embeds = torch.cat(list(image_list), dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
    visual_pos_masks = image_mask[..., 0]

    if position_ids is None:
        if hasattr(self, "compute_3d_position_ids"):
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=None,
                mm_token_type_ids=mm_token_type_ids,
            )
        else:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids, image_grid_thw, None, attention_mask=attention_mask
            )
            self.rope_deltas = rope_deltas

    merge = int(self.config.vision_config.spatial_merge_size)
    lengths = [int(t) * int(h) * int(w) // (merge * merge) for t, h, w in image_grid_thw.tolist()]
    positions = visual_pos_masks[0].nonzero(as_tuple=False).flatten()
    if len(positions) != sum(lengths):
        _STATE["error"] = f"visual token 数 {len(positions)} != {sum(lengths)}"
        return _ORIGINAL_FORWARD(self, *args, **kwargs)

    out = prune_predecoder_divprune(
        inputs_embeds=inputs_embeds,
        image_embeds=image_embeds,
        image_token_positions=positions,
        image_lengths=lengths,
        position_ids=position_ids,
        attention_mask=attention_mask,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack,
        budget=float(_CONFIG["budget"]),
        scope=str(_CONFIG.get("scope", "global")),
    )
    _STATE["last_kept_local"] = out.kept_local
    _STATE["n_before"] = int(image_embeds.shape[0])
    _STATE["n_after"] = int(sum(len(x) for x in out.kept_local))

    outputs = self.language_model(
        input_ids=None,
        position_ids=out.position_ids,
        attention_mask=out.attention_mask,
        past_key_values=None,
        inputs_embeds=out.inputs_embeds,
        visual_pos_masks=out.visual_pos_masks,
        deepstack_visual_embeds=out.deepstack_visual_embeds,
        **{
            k: v
            for k, v in kwargs.items()
            if k
            not in {
                "input_ids",
                "attention_mask",
                "position_ids",
                "inputs_embeds",
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
                "past_key_values",
                "mm_token_type_ids",
                "cache_position",
            }
        },
    )
    return Qwen3VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=getattr(self, "rope_deltas", None),
    )


def enable(*, budget: float = 0.5, scope: str = "global") -> None:
    """启用 DivPrune 预解码剪枝（确保先关闭 riprune 避免双补丁冲突）。"""
    global _ORIGINAL_FORWARD
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    if _ORIGINAL_FORWARD is None:
        _ORIGINAL_FORWARD = Qwen3VLModel.forward
        Qwen3VLModel.forward = _divprune_forward
    _CONFIG.update(enabled=True, budget=float(budget), scope=str(scope))
    _STATE.clear()


def disable() -> None:
    global _ORIGINAL_FORWARD
    _CONFIG["enabled"] = False
    _STATE.clear()
    if _ORIGINAL_FORWARD is not None:
        try:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

            if Qwen3VLModel.forward is _divprune_forward:
                Qwen3VLModel.forward = _ORIGINAL_FORWARD
        except Exception:
            pass
        _ORIGINAL_FORWARD = None


def last_kept_local() -> list[list[int]] | None:
    return _STATE.get("last_kept_local")
