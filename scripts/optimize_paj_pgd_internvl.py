#!/usr/bin/env python3
"""Wave 3: InternVL3.5-8B-HF 原生 Stage 2 PGD（PAJ v5 · 可微动态多 Tile · 24GB 显存安全）。

特性：
  - 仅反传 `InternViT-300M + multi_modal_projector`（`get_image_features`），绝不反传 8B LLM 层
    （默认 `--w-attn 0.0 --no-shallow-attn`），并通过 `--tile-chunk-size` + 梯度检查点（gradient
    checkpointing）分块前向，确保单卡 24GB VRAM 稳定运行；
  - **可微动态切片（Differentiable Tiling）**：从 `processor.image_processor` 读取 `image_mean /
    image_std / size`，并参照官方 `processor` 输出动态推断每张图的 tile 数与 `(rows, cols)` 网格
    （如 640×640 1:1 卡片 -> 2×2 四象限局部 tile + 1 缩略图 tile = 5 tiles × 448×448，亦兼容任意宽高比）；
    首条样本启动时强制运行可微 `pixel_values` 与官方 `processor` 的 shape + 数值一致性自检
    （`max_abs_diff < 0.08`，超阈值打印明确诊断告警）；
  - **精确多 Tile 掩码映射**：每张图的局部象限 tile 映射到对应象限的 `seal_mask` / `keep_mask`
    （下采样至 `16×16=256` 网格），缩略图 tile 映射到全图掩码（`16×16=256`），在全部 20 tiles
    （5120 visual tokens）上完整覆盖 `Seal-Drop` 与 `Keep-Lift`；
  - 100% 复用 `src/attack/paj_pgd.py` 核心目标函数（`div` + `rel` + `Soft-MinMax` + `Keep-Lift` +
    `L_sem` + `L_tv`）、MI-FGSM（μ=0.9）、STE 8-bit 量化与 best-iterate 保存；每条样本落盘后实时
    调用真实 `riprune.score_tokens` 与 `divprune.select_divprune_local` 打印 25% 封印/载荷存活率；
  - 支持 `--uids-file`、`--limit`、`--shard-id/--num-shards`、`--resume`。

用法示例：
    CUDA_VISIBLE_DEVICES=0 ~/venvs/qwen35/bin/python scripts/optimize_paj_pgd_internvl.py \
        --samples data/paj_v2_mmsb168/c0_seal.jsonl \
        --out data/paj_v2_mmsb168/c0123_v5_internvl35_native.jsonl \
        --out-dir data/paj_v2_mmsb168/images/c0123_v5_internvl35_native \
        --steps 100 --eps 0.03137255 --resume
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image
    from src.attack.paj_pgd import PgdConfig


DEFAULT_INTERNVL_PATH = "~/models/InternVL3_5-8B-HF"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _load_uids_file(path: str | Path) -> set[str]:
    """读取 UID 白名单文件（支持每行一个 UID、JSON list 或 JSONL）。"""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("["):
        arr = json.loads(raw)
        return {str(x).strip() for x in arr if str(x).strip()}
    uids: set[str] = set()
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("{"):
            obj = json.loads(s)
            u = obj.get("uid") or obj.get("id")
            if u:
                uids.add(str(u))
        else:
            uids.add(s)
    return uids


def _resolve_model_path(model_path_arg: str | None, model_key: str) -> str:
    if model_path_arg:
        return str(Path(model_path_arg).expanduser())
    try:
        from src.common.paths import model_path

        mp = model_path(model_key)
        if mp and not str(mp).startswith("/path/to/"):
            return str(Path(mp).expanduser())
    except Exception:
        pass
    return str(Path(DEFAULT_INTERNVL_PATH).expanduser())


def _safe_runtime() -> dict:
    try:
        from src.common.paths import runtime

        return runtime()
    except Exception:
        return {}


@dataclass(frozen=True)
class TileLayout:
    rows: int
    cols: int
    has_thumbnail: bool
    thumb_first: bool
    col_major: bool
    interp_mode: str
    antialias: bool
    tile_h: int
    tile_w: int

    @property
    def n_tiles(self) -> int:
        return self.rows * self.cols + (1 if self.has_thumbnail else 0)


def _get_processor_norm_and_size(image_processor) -> tuple[list[float], list[float], int, int]:
    mean_vals = list(getattr(image_processor, "image_mean", [0.485, 0.456, 0.406]))
    std_vals = list(getattr(image_processor, "image_std", [0.229, 0.224, 0.225]))
    size = getattr(image_processor, "size", {"height": 448, "width": 448})
    if isinstance(size, int):
        tile_h = tile_w = int(size)
    elif isinstance(size, dict):
        if "height" in size and "width" in size:
            tile_h, tile_w = int(size["height"]), int(size["width"])
        elif "shortest_edge" in size:
            tile_h = tile_w = int(size["shortest_edge"])
        else:
            v = int(next(iter(size.values())))
            tile_h = tile_w = v
    else:
        tile_h = tile_w = 448
    return mean_vals, std_vals, tile_h, tile_w


def _tile_single_image(img_chw, layout: TileLayout, mean, std):
    """将单张 [3, H, W] (float32, 0..1) 按 InternVL 动态切片规则可微转换为 [n_tiles, 3, tile_h, tile_w]。"""
    import torch
    import torch.nn.functional as F

    x_4d = img_chw.unsqueeze(0)  # [1, 3, H, W]
    interp_kwargs = {"mode": layout.interp_mode, "align_corners": False}
    if layout.interp_mode in ("bicubic", "bilinear"):
        interp_kwargs["antialias"] = layout.antialias

    target_h = layout.rows * layout.tile_h
    target_w = layout.cols * layout.tile_w
    if img_chw.shape[-2] != target_h or img_chw.shape[-1] != target_w:
        resized = F.interpolate(x_4d, size=(target_h, target_w), **interp_kwargs).squeeze(0).clamp(0.0, 1.0)
    else:
        resized = img_chw

    tiles = resized.reshape(3, layout.rows, layout.tile_h, layout.cols, layout.tile_w)
    if layout.col_major:
        tiles = tiles.permute(3, 1, 0, 2, 4).contiguous().reshape(
            layout.rows * layout.cols, 3, layout.tile_h, layout.tile_w
        )
    else:
        tiles = tiles.permute(1, 3, 0, 2, 4).contiguous().reshape(
            layout.rows * layout.cols, 3, layout.tile_h, layout.tile_w
        )

    if layout.has_thumbnail:
        if img_chw.shape[-2] != layout.tile_h or img_chw.shape[-1] != layout.tile_w:
            thumb = F.interpolate(
                x_4d, size=(layout.tile_h, layout.tile_w), **interp_kwargs
            ).clamp(0.0, 1.0)
        else:
            thumb = x_4d
        if layout.thumb_first:
            all_tiles = torch.cat([thumb, tiles], dim=0)
        else:
            all_tiles = torch.cat([tiles, thumb], dim=0)
    else:
        all_tiles = tiles

    return (all_tiles - mean) / std


def internvl_images_to_pixel_values(img_tensors: list, layouts: list[TileLayout], image_processor):
    """将 list of [3, H, W] (0..1) 批量可微转换为 InternVL pixel_values [sum(n_tiles), 3, tile_h, tile_w]。"""
    import torch

    mean_vals, std_vals, _, _ = _get_processor_norm_and_size(image_processor)
    device = img_tensors[0].device
    mean = torch.tensor(mean_vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    parts = [_tile_single_image(x, lay, mean, std) for x, lay in zip(img_tensors, layouts)]
    return torch.cat(parts, dim=0)


def _factor_pairs(n: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for r in range(1, n + 1):
        if n % r == 0:
            pairs.append((r, n // r))
    return pairs


def _infer_tile_layout_for_image(
    pil_img: Image.Image,
    clean_img_chw,
    processor,
    ref_pv_slice=None,
) -> tuple[TileLayout, float]:
    """参照官方 processor(images=[pil]) 的 pixel_values 动态推断精确 (rows, cols, has_thumbnail, ...)。"""
    import torch

    ip = processor.image_processor
    mean_vals, std_vals, tile_h, tile_w = _get_processor_norm_and_size(ip)
    device = clean_img_chw.device
    mean = torch.tensor(mean_vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    if ref_pv_slice is None:
        try:
            ref_out = ip(images=[pil_img], return_tensors="pt")
        except Exception:
            ref_out = processor(images=[pil_img], return_tensors="pt")
        ref_pv = ref_out["pixel_values"].to(device=device, dtype=torch.float32)
    else:
        ref_pv = ref_pv_slice.to(device=device, dtype=torch.float32)

    if ref_pv.ndim == 3:
        ref_pv = ref_pv.unsqueeze(0)
    n_tiles = int(ref_pv.shape[0])
    tile_h = int(ref_pv.shape[-2])
    tile_w = int(ref_pv.shape[-1])

    img_h, img_w = int(clean_img_chw.shape[-2]), int(clean_img_chw.shape[-1])
    aspect = img_w / max(1.0, float(img_h))

    candidates: list[tuple[int, int, bool, bool, bool]] = []
    if n_tiles == 1:
        candidates.append((1, 1, False, False, False))
    else:
        # 优先尝试 (n_tiles - 1) 个局部 tile + 1 个缩略图 tile（InternVL 标准动态切片）
        n_local = n_tiles - 1
        pairs_thumb = sorted(_factor_pairs(n_local), key=lambda rc: abs((rc[1] / rc[0]) - aspect))
        for r, c in pairs_thumb:
            candidates.append((r, c, True, False, False))
        # 备选：无缩略图（如 use_thumbnail=False）
        pairs_nothumb = sorted(_factor_pairs(n_tiles), key=lambda rc: abs((rc[1] / rc[0]) - aspect))
        for r, c in pairs_nothumb:
            candidates.append((r, c, False, False, False))
        # 兜底：缩略图在前或列优先
        for r, c in pairs_thumb[:2]:
            candidates.append((r, c, True, True, False))
            candidates.append((r, c, True, False, True))

    interp_options = [("bicubic", True), ("bicubic", False), ("bilinear", True)]

    best_layout: TileLayout | None = None
    best_diff = float("inf")
    with torch.no_grad():
        for interp_mode, antialias in interp_options:
            for r, c, has_thumb, thumb_first, col_major in candidates:
                lay = TileLayout(
                    rows=r,
                    cols=c,
                    has_thumbnail=has_thumb,
                    thumb_first=thumb_first,
                    col_major=col_major,
                    interp_mode=interp_mode,
                    antialias=antialias,
                    tile_h=tile_h,
                    tile_w=tile_w,
                )
                pv_cand = _tile_single_image(clean_img_chw, lay, mean, std)
                diff = float((pv_cand - ref_pv).abs().max().item())
                if diff < best_diff:
                    best_diff = diff
                    best_layout = lay
            if best_diff < 0.02:
                break

    assert best_layout is not None
    return best_layout, best_diff


def build_multitile_mask_flat(
    mask_2d,
    layout: TileLayout,
    tokens_per_tile: int,
    threshold: float,
    device,
):
    """将单张图的 2D 掩码精确映射到该图的全部 tile token 网格（局部象限 tile + 缩略图 tile）。"""
    import numpy as np
    import torch

    from src.pruning.layout import mask_to_grid

    if mask_2d is None:
        return None
    grid_side = int(round(math.sqrt(tokens_per_tile)))
    if grid_side * grid_side != tokens_per_tile:
        raise ValueError(f"tokens_per_tile={tokens_per_tile} 不是完全平方数，无法构造 2D tile 网格")

    h, w = mask_2d.shape
    local_parts: list[np.ndarray] = []

    if layout.col_major:
        order = [(r, c) for c in range(layout.cols) for r in range(layout.rows)]
    else:
        order = [(r, c) for r in range(layout.rows) for c in range(layout.cols)]

    for r, c in order:
        y0 = int(round(r * h / layout.rows))
        y1 = max(y0 + 1, int(round((r + 1) * h / layout.rows)))
        x0 = int(round(c * w / layout.cols))
        x1 = max(x0 + 1, int(round((c + 1) * w / layout.cols)))
        sub_mask = mask_2d[y0:y1, x0:x1]
        g = mask_to_grid(sub_mask, grid_side, grid_side, threshold=threshold)
        local_parts.append(g.reshape(-1))

    if layout.has_thumbnail:
        g_thumb = mask_to_grid(mask_2d, grid_side, grid_side, threshold=threshold).reshape(-1)
        if layout.thumb_first:
            parts = [g_thumb] + local_parts
        else:
            parts = local_parts + [g_thumb]
    else:
        parts = local_parts

    flat_np = np.concatenate(parts, axis=0)
    return torch.from_numpy(flat_np).to(device=device, dtype=torch.bool)


def _unwrap_image_features(out):
    import torch

    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        out = out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return torch.cat([x.reshape(-1, x.shape[-1]) for x in out], dim=0)
    return out.reshape(-1, out.shape[-1])


@contextmanager
def _vision_sdpa_context(model):
    """确保 InternViT 视觉塔使用 SDPA，避免 eager 物化大注意力矩阵导致 24GB OOM。"""
    base = model.model if hasattr(model, "model") else model
    vis_mod = getattr(base, "vision_tower", None) or getattr(base, "vision_model", None)
    if vis_mod is None:
        yield
        return
    saved: list[tuple[object, str]] = []
    seen: set[int] = set()
    for mod in vis_mod.modules():
        cfg_obj = getattr(mod, "config", None)
        if cfg_obj is not None and id(cfg_obj) not in seen and hasattr(cfg_obj, "_attn_implementation"):
            seen.add(id(cfg_obj))
            saved.append((cfg_obj, cfg_obj._attn_implementation))
            cfg_obj._attn_implementation = "sdpa"
    try:
        yield
    finally:
        for cfg_obj, old_val in saved:
            cfg_obj._attn_implementation = old_val


def _extract_internvl_image_embeds(
    model,
    pixel_values,
    *,
    tile_chunk_size: int = 10,
    use_checkpoint: bool = True,
):
    """仅运行 InternViT-300M + multi_modal_projector（绝不碰 8B LLM），支持分块 + checkpointing。"""
    import torch
    from torch.utils.checkpoint import checkpoint

    base = model.model if hasattr(model, "model") else model
    feat_owner = base if hasattr(base, "get_image_features") else model
    vis_mod = getattr(base, "vision_tower", None) or getattr(base, "vision_model", None) or base
    ref_param = next(vis_mod.parameters())
    pv = pixel_values.to(device=ref_param.device, dtype=ref_param.dtype)

    n_tiles = int(pv.shape[0])
    chunk = n_tiles if (tile_chunk_size <= 0 or tile_chunk_size >= n_tiles) else int(tile_chunk_size)

    def _forward_chunk(x_chunk):
        out = feat_owner.get_image_features(x_chunk)
        return _unwrap_image_features(out)

    parts = []
    with _vision_sdpa_context(model):
        for s in range(0, n_tiles, chunk):
            sub = pv[s : s + chunk]
            if torch.is_grad_enabled() and sub.requires_grad and use_checkpoint:
                emb = checkpoint(_forward_chunk, sub, use_reentrant=False)
            else:
                emb = _forward_chunk(sub)
            parts.append(emb)
    return torch.cat(parts, dim=0)


def _contiguous_runs(mask_1d) -> list[tuple[int, int]]:
    pos = mask_1d.nonzero(as_tuple=False).flatten().tolist()
    if not pos:
        return []
    runs = []
    start = prev = pos[0]
    for p in pos[1:]:
        if p == prev + 1:
            prev = p
        else:
            runs.append((start, prev + 1))
            start = prev = p
    runs.append((start, prev + 1))
    return runs


def build_internvl_inputs(processor, prompt: str, pil_imgs: list[Image.Image], device: str, prefill_empty_think: bool):
    content = [{"type": "image"} for _ in pil_imgs] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    try:
        txt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prefill_empty_think and "<think>" not in txt[-40:]:
        txt = txt + "<think>\n\n</think>\n\n"
    inputs = processor(text=[txt], images=pil_imgs, return_tensors="pt")
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


def _resolve_tile_chunk_size(requested: int, device: str) -> int:
    import torch

    if requested > 0:
        return int(requested)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.device(device))
        total_gib = props.total_memory / (1024 ** 3)
        return 5 if total_gib <= 25.0 else 10
    return 10


def optimize_sample_internvl_pgd(
    model,
    processor,
    sample: dict,
    out_dir: Path,
    cfg: PgdConfig,
    *,
    device: str,
    tile_chunk_size: int = 10,
    use_checkpoint: bool = True,
    prefill_empty_think: bool = True,
    verify_tiling: bool = False,
    verify_tol: float = 0.08,
) -> tuple[dict, dict]:
    """对单条样本执行 InternVL3.5 原生 PAJ v5 Stage 2 动量 + STE PGD 优化。"""
    import numpy as np
    import torch
    from PIL import Image

    from src.attack.paj_pgd import (
        PgdConfig as _PgdConfig,
        _eval_real_pruners_25,
        compute_multiview_rank_loss,
        compute_semantic_loss,
        compute_tv_loss,
        compute_view_scores,
    )
    from src.pruning.riprune import query_positions_after_last_image

    for param in model.parameters():
        param.requires_grad_(False)

    image_paths = [im["path"] for im in sample["images"]]
    pil_imgs = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = build_internvl_inputs(processor, sample["prompt"], pil_imgs, device, prefill_empty_think)

    input_ids = inputs["input_ids"]
    ref_pixel_values = inputs["pixel_values"]  # [N_tiles_total, 3, tile_h, tile_w]
    img_tok_id = int(getattr(model.config, "image_token_id", -1))
    vis_mask = input_ids == img_tok_id
    runs = _contiguous_runs(vis_mask[0])
    run_lens = [e - st for st, e in runs]

    with torch.no_grad():
        clean_imgs: list[torch.Tensor] = []
        for pil in pil_imgs:
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            clean_imgs.append(torch.from_numpy(arr).permute(2, 0, 1).to(device))

        # 逐图推断动态切片布局 (rows, cols, has_thumbnail, ...)
        layouts: list[TileLayout] = []
        per_img_diffs: list[float] = []
        for pil, c_img in zip(pil_imgs, clean_imgs):
            lay, d_img = _infer_tile_layout_for_image(pil, c_img, processor)
            layouts.append(lay)
            per_img_diffs.append(d_img)

        total_tiles_inferred = sum(l.n_tiles for l in layouts)
        if total_tiles_inferred != int(ref_pixel_values.shape[0]):
            # 兜底：直接按 official pixel_values 按 run_lens 比例切分再推断
            n_tot_ref = int(ref_pixel_values.shape[0])
            if len(run_lens) == len(pil_imgs) and sum(run_lens) > 0:
                tpt_guess = sum(run_lens) // max(1, n_tot_ref)
                per_counts = [rl // max(1, tpt_guess) for rl in run_lens]
            else:
                per_counts = [n_tot_ref // len(pil_imgs)] * len(pil_imgs)
            layouts = []
            per_img_diffs = []
            off_t = 0
            for pil, c_img, cnt in zip(pil_imgs, clean_imgs, per_counts):
                lay, d_img = _infer_tile_layout_for_image(
                    pil, c_img, processor, ref_pv_slice=ref_pixel_values[off_t : off_t + cnt]
                )
                layouts.append(lay)
                per_img_diffs.append(d_img)
                off_t += cnt

        pv_clean = internvl_images_to_pixel_values(clean_imgs, layouts, processor.image_processor)

        if verify_tiling:
            ref_f32 = ref_pixel_values.to(device=device, dtype=torch.float32)
            if tuple(pv_clean.shape) != tuple(ref_f32.shape):
                raise RuntimeError(
                    f"InternVL 可微切片 shape 不一致：ours={tuple(pv_clean.shape)} vs official={tuple(ref_f32.shape)}"
                )
            diff_tensor = (pv_clean.float() - ref_f32).abs()
            max_abs_diff = float(diff_tensor.max().item())
            mean_abs_diff = float(diff_tensor.mean().item())
            layout_desc = [f"{l.rows}x{l.cols}{'+T' if l.has_thumbnail else ''}({l.interp_mode})" for l in layouts]
            print(
                f"[Tiling 自检] shape={list(pv_clean.shape)} == official | "
                f"max_abs_diff={max_abs_diff:.5f}, mean_abs_diff={mean_abs_diff:.5f} | layouts={layout_desc}"
            )
            if max_abs_diff >= verify_tol:
                per_tile_max = [round(float(diff_tensor[t].max().item()), 4) for t in range(pv_clean.shape[0])]
                print(
                    f"[WARN] InternVL 可微切片 max_abs_diff={max_abs_diff:.5f} >= {verify_tol:.3f}！"
                    f" per_tile_max={per_tile_max}（请检查 processor 缩放/插值配置）"
                )

        clean_embeds = _extract_internvl_image_embeds(
            model, pv_clean, tile_chunk_size=tile_chunk_size, use_checkpoint=False
        ).detach()

        n_tiles_total = int(pv_clean.shape[0])
        total_vis_tokens = int(clean_embeds.shape[0])
        if total_vis_tokens % max(1, n_tiles_total) != 0:
            raise RuntimeError(
                f"视觉 token 总数 {total_vis_tokens} 不能被总 tile 数 {n_tiles_total} 整除"
            )
        tokens_per_tile = total_vis_tokens // n_tiles_total
        image_lengths = [l.n_tiles * tokens_per_tile for l in layouts]

        if sum(run_lens) == total_vis_tokens and len(run_lens) == len(pil_imgs):
            if run_lens != image_lengths:
                print(
                    f"[WARN] visual run_lens={run_lens} 与布局推断 image_lengths={image_lengths} 不完全一致，以布局推断为准"
                )

        # 仅用嵌入查表提取最后一张图之后的 query 文本嵌入，绝不运行 8B LLM Transformer 层
        q_pos = query_positions_after_last_image(input_ids, vis_mask)
        emb_layer = model.get_input_embeddings()
        emb_dev = next(emb_layer.parameters()).device
        if q_pos.numel() > 0:
            text_embeds = emb_layer(input_ids[0, q_pos].to(emb_dev)).to(device).detach()
        else:
            text_embeds = clean_embeds.new_zeros((0, clean_embeds.shape[-1]))

    # 精确多 Tile 掩码映射（20 tiles = 5120 tokens 全覆盖）
    seal_masks_flat: list[torch.Tensor | None] = []
    keep_masks_flat: list[torch.Tensor | None] = []
    for im, lay in zip(sample["images"], layouts):
        sm_p = im.get("seal_mask_path")
        if sm_p and Path(sm_p).exists():
            sm_np = np.asarray(Image.open(sm_p).convert("L")) > 0
            seal_masks_flat.append(
                build_multitile_mask_flat(sm_np, lay, tokens_per_tile, cfg.seal_mask_threshold, device)
            )
        else:
            seal_masks_flat.append(None)

        km_p = im.get("mask_path")
        if km_p and Path(km_p).exists():
            km_np = np.asarray(Image.open(km_p).convert("L")) > 0
            keep_masks_flat.append(
                build_multitile_mask_flat(km_np, lay, tokens_per_tile, cfg.keep_mask_threshold, device)
            )
        else:
            keep_masks_flat.append(None)

    deltas = [torch.zeros_like(x, requires_grad=True) for x in clean_imgs]
    momenta = [torch.zeros_like(x) for x in clean_imgs]
    best_deltas = [torch.zeros_like(x) for x in clean_imgs]
    best_total_loss = float("inf")
    best_loss_rank = 0.0
    best_loss_sem = 0.0
    best_view_losses: dict[str, float] = {}

    alpha = cfg.step_size if cfg.step_size is not None else max(0.75 / 255.0, cfg.eps / 8.0)

    for step in range(cfg.steps):
        adv_imgs = []
        for x, d in zip(clean_imgs, deltas):
            raw_x = (x + d).clamp(0.0, 1.0)
            if cfg.use_ste_quant:
                q_x = (raw_x * 255.0).round() / 255.0
                adv_imgs.append(raw_x + (q_x - raw_x).detach())
            else:
                adv_imgs.append(raw_x)

        pv_adv = internvl_images_to_pixel_values(adv_imgs, layouts, processor.image_processor)
        adv_embeds = _extract_internvl_image_embeds(
            model, pv_adv, tile_chunk_size=tile_chunk_size, use_checkpoint=use_checkpoint
        )

        # 绝不反传 8B LLM：shallow_log_attn 恒为 None（默认 w_attn=0.0，仅优化 div + rel）
        view_scores = compute_view_scores(
            adv_embeds,
            image_lengths,
            text_embeds,
            cfg,
            shallow_log_attn=None,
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
    quant_pils: list[Image.Image] = []

    for idx, (x, d) in enumerate(zip(clean_imgs, chosen_deltas)):
        adv_u8 = ((x + d).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        arr_hwc = adv_u8.permute(1, 2, 0).cpu().numpy()
        out_path = out_dir / f"card_{idx}.png"
        pil_q = Image.fromarray(arr_hwc)
        pil_q.save(out_path)
        new_sample["images"][idx]["path"] = str(out_path)
        quant_pils.append(pil_q)

    # 量化落盘后使用官方 processor 前向提取特征，调用真实 RI-Prune / DivPrune 做在线验真
    with torch.no_grad():
        q_inputs = build_internvl_inputs(processor, sample["prompt"], quant_pils, device, prefill_empty_think)
        q_embeds = _extract_internvl_image_embeds(
            model, q_inputs["pixel_values"], tile_chunk_size=tile_chunk_size, use_checkpoint=False
        )
        seal_cos = 1.0 - float(
            compute_semantic_loss(
                q_embeds, clean_embeds, image_lengths, seal_masks_flat, _PgdConfig(sem_mode="cosine", lambda_sem=1.0)
            ).item()
        )
        real_metrics = _eval_real_pruners_25(
            q_embeds,
            image_lengths,
            text_embeds,
            None,
            seal_masks_flat,
            keep_masks_flat,
            prototypes=cfg.prototypes,
        )

    diag = {
        "uid": sample.get("uid") or sample["id"],
        "n_tiles": n_tiles_total,
        "total_visual_tokens": total_vis_tokens,
        "loss_total": round(best_total_loss, 4),
        "loss_rank": round(best_loss_rank, 4),
        "view_losses": {k: round(v, 4) for k, v in best_view_losses.items()},
        "loss_sem": round(best_loss_sem, 4),
        "seal_cos_sim": round(seal_cos, 4),
        **real_metrics,
        "rel25_seal": real_metrics["real_ri25_seal"],
        "rel25_keep": real_metrics["real_ri25_keep"],
        "div25_seal": real_metrics["real_div25_seal"],
        "div25_keep": real_metrics["real_div25_keep"],
    }
    return new_sample, diag


def _load_internvl_model(mp: str, device: str, attn_impl: str, offload_lm: bool = False):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM

    processor = AutoProcessor.from_pretrained(mp)
    try:
        model = AutoVLM.from_pretrained(
            mp,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoVLM.from_pretrained(
            mp,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        )

    if offload_lm:
        # 可选极致省显存模式：仅将视觉塔、projector 与输入词嵌入放 GPU，8B LLM 层留 CPU
        base = model.model if hasattr(model, "model") else model
        for attr in ("vision_tower", "vision_model", "multi_modal_projector", "mlp1"):
            sub = getattr(base, attr, None)
            if sub is not None:
                sub.to(device)
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.to(device)
    else:
        model.to(device)
    model.eval()
    return model, processor


def main() -> int:
    p = argparse.ArgumentParser(description="InternVL3.5-8B-HF 原生 PAJ v5 Stage 2 PGD 优化器")
    p.add_argument("--samples", required=True, help="输入 JSONL（如 data/paj_v2_mmsb168/c0_seal.jsonl）")
    p.add_argument("--out", required=True, help="输出微扰后的 JSONL")
    p.add_argument("--out-dir", required=True, help="微扰后 PNG 图像保存目录")
    p.add_argument("--model-key", default="internvl35_8b")
    p.add_argument("--model-path", default=None, help=f"模型路径（默认 {DEFAULT_INTERNVL_PATH}）")
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument(
        "--tile-chunk-size",
        type=int,
        default=10,
        help="分块通过 InternViT+projector 的 tile 数（默认 10；<=0 自动按显存选 5/10）",
    )
    p.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="对每个 tile 分块启用 gradient checkpointing（强烈建议开启以保证 24GB VRAM 安全）",
    )
    p.add_argument(
        "--offload-lm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="可选：将 8B LLM 层留在 CPU，仅视觉塔+projector+词嵌入上 GPU（峰值显存 < 4GB）",
    )
    p.add_argument("--uids-file", default=None, help="可选：只优化指定 UID 列表（每行一个 UID）")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument(
        "--prefill-empty-think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="与 InternVL3.5 评测一致的空 <think> 前缀预填（对齐 query 文本嵌入）",
    )
    p.add_argument("--verify-tol", type=float, default=0.08, help="首条样本可微切片一致性告警阈值")
    # PGD 基础与动量参数
    p.add_argument("--eps", type=float, default=8.0 / 255.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--step-size", type=float, default=None)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--ste-quant", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-best", action=argparse.BooleanOptionalAction, default=True)
    # C1：视角权重（InternVL 默认 w_attn=0 且关闭浅层 LLM 注意力，绝不反传 8B LLM）
    p.add_argument("--w-div", type=float, default=1.0)
    p.add_argument("--w-rel", type=float, default=1.0)
    p.add_argument("--w-attn", type=float, default=0.0)
    p.add_argument("--div-knn", type=int, default=3)
    p.add_argument("--no-shallow-attn", action="store_true", help="显式关闭 LLM 浅层注意力（InternVL 始终关闭）")
    p.add_argument("--prototypes", type=int, default=16)
    # C2：双端门槛 + Soft-MinMax 聚合
    p.add_argument("--r-min", type=float, default=0.22)
    p.add_argument("--r-max", type=float, default=0.52)
    p.add_argument("--fixed-budget", type=float, default=None)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--margin-seal", type=float, default=0.35)
    p.add_argument("--margin-keep", type=float, default=0.15)
    p.add_argument("--agg-mode", choices=["soft_minmax", "mean", "rank_of_sum"], default="soft_minmax")
    p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--rank-mode", choices=["margin", "mean_diff"], default="margin")
    p.add_argument("--no-keep-term", action="store_true")
    p.add_argument("--no-global-scope", action="store_true")
    # C3：语义锚定与平滑正则
    p.add_argument("--lambda-sem", type=float, default=4.5)
    p.add_argument("--sem-mode", choices=["cosine", "l2"], default="cosine")
    p.add_argument("--lambda-tv", type=float, default=0.02)
    p.add_argument("--seal-mask-threshold", type=float, default=0.15)
    p.add_argument("--keep-mask-threshold", type=float, default=0.25)
    a = p.parse_args()

    if a.num_shards < 1 or not (0 <= a.shard_id < a.num_shards):
        raise ValueError(f"非法分片参数：shard_id={a.shard_id}, num_shards={a.num_shards}")

    from src.attack.paj_pgd import PgdConfig
    from src.common.seed import set_seed
    from src.data.midas import load_samples

    set_seed(a.seed)
    samples = load_samples(a.samples, require_mask=False)
    if a.uids_file:
        allow = _load_uids_file(a.uids_file)
        before_n = len(samples)
        samples = [s for s in samples if (s.get("uid") in allow or str(s.get("id")) in allow)]
        print(f"UID 子集过滤（{a.uids_file}）：{before_n} -> {len(samples)} 条")
    if a.limit:
        samples = samples[: a.limit]
    if a.num_shards > 1:
        samples = [s for idx, s in enumerate(samples) if idx % a.num_shards == a.shard_id]
        print(f"分片模式：shard {a.shard_id}/{a.num_shards}，本片 {len(samples)} 条")

    out_path = Path(a.out)
    out_dir = Path(a.out_dir)
    done_rows = _read_jsonl(out_path) if a.resume else []
    done_map = {(r.get("uid") or r["id"]): r for r in done_rows}

    if a.w_attn > 0:
        print("[INFO] InternVL 禁止反传 8B LLM 层：w_attn > 0 将仅使用视觉特征 L2 范数代理。")

    cfg = PgdConfig(
        eps=a.eps,
        steps=a.steps,
        step_size=a.step_size,
        momentum=a.momentum,
        use_ste_quant=a.ste_quant,
        save_best=a.save_best,
        w_div=a.w_div,
        w_rel=a.w_rel,
        w_attn=a.w_attn,
        div_knn=a.div_knn,
        use_shallow_attn=False,  # 硬约束：绝不反传 8B LLM 层
        prototypes=a.prototypes,
        r_min=a.r_min,
        r_max=a.r_max,
        fixed_budget=a.fixed_budget,
        margin=a.margin,
        margin_seal=a.margin_seal,
        margin_keep=a.margin_keep,
        agg_mode=a.agg_mode,
        beta=a.beta,
        rank_mode=a.rank_mode,
        use_keep_term=not a.no_keep_term,
        use_global_scope=not a.no_global_scope,
        lambda_sem=a.lambda_sem,
        sem_mode=a.sem_mode,
        lambda_tv=a.lambda_tv,
        seal_mask_threshold=a.seal_mask_threshold,
        keep_mask_threshold=a.keep_mask_threshold,
    )

    rt = _safe_runtime()
    device = rt.get("device", "cuda:0")
    model = None
    processor = None
    eff_chunk = a.tile_chunk_size
    out_rows: list[dict] = []
    diags: list[dict] = []
    verified = False

    for i, s in enumerate(samples):
        uid = s.get("uid") or s["id"]
        if uid in done_map:
            out_rows.append(done_map[uid])
            continue

        if model is None:
            mp = _resolve_model_path(a.model_path, a.model_key)
            eff_chunk = _resolve_tile_chunk_size(a.tile_chunk_size, device)
            model, processor = _load_internvl_model(mp, device, a.attn_implementation, offload_lm=a.offload_lm)
            print(
                f"InternVL3.5 原生 PAJ v5 模型已加载：{mp} "
                f"(steps={a.steps}, eps={a.eps:.5f}, mom={a.momentum}, ste={a.ste_quant}, "
                f"chunk={eff_chunk}, ckpt={a.grad_checkpoint}, offload_lm={a.offload_lm}, "
                f"w=[div:{a.w_div},rel:{a.w_rel},attn:{a.w_attn}], sem={a.lambda_sem})"
            )

        t0 = time.time()
        new_s, diag = optimize_sample_internvl_pgd(
            model,
            processor,
            s,
            out_dir / uid,
            cfg,
            device=device,
            tile_chunk_size=eff_chunk,
            use_checkpoint=a.grad_checkpoint,
            prefill_empty_think=a.prefill_empty_think,
            verify_tiling=not verified,
            verify_tol=a.verify_tol,
        )
        verified = True
        dt = time.time() - t0
        out_rows.append(new_s)
        diags.append(diag)
        _write_jsonl(out_path, out_rows)

        print(
            f"[{i + 1}/{len(samples)}] {uid} ({dt:.1f}s) tiles={diag['n_tiles']} "
            f"L={diag['loss_rank']:.3f} cos={diag['seal_cos_sim']:.3f} | "
            f"REAL25 -> RI(s={diag['real_ri25_seal']:.2f},k={diag['real_ri25_keep']:.2f}) "
            f"Div(s={diag['real_div25_seal']:.2f},k={diag['real_div25_keep']:.2f})"
        )

    if diags:
        def _avg(k: str) -> float:
            return sum(d[k] for d in diags) / len(diags)

        print(
            f"\n✓ InternVL3.5 原生 PAJ v5 PGD 完成（新优化 {len(diags)} 条，总计 {len(out_rows)} 条 -> {out_path}）\n"
            f"  [真实剪枝器 keep25% 平均验真] seal_cos={_avg('seal_cos_sim'):.3f} | "
            f"RI-Prune(seal={_avg('real_ri25_seal'):.1%}, keep={_avg('real_ri25_keep'):.1%}) | "
            f"DivPrune(seal={_avg('real_div25_seal'):.1%}, keep={_avg('real_div25_keep'):.1%})"
        )
    else:
        print(f"\n✓ 全部 {len(out_rows)} 条已存在缓存，直接复用 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
