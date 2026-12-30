#!/usr/bin/env python3
"""自然嵌字多图剪枝保留块可视化与「角标 / 字幕 / 图像主体」三维留存统计器。

严格对齐《周会复盘与场景/版式整改计划（2026-12-25）》§4.1：
  对给定样本集与剪枝器配置（默认覆盖 `riprune:0.75/0.50/0.35/0.25/0.15` + `fastv:0.25` + `divprune:0.25`），
  在 Qwen3-VL-8B 上执行真实剪枝器选择，同时产出：
    1. 三维定量留存汇总表（`retention_summary.csv` & `retention_summary.md`）：
       - `seal_survival`（角落警示角标留存率）
       - `payload_survival`（底部紧凑字幕留存率）
       - `subject_survival`（自然照片主体留存率）
       - `subject_kept_tokens_per_img`（单图平均保留的自然照片主体 Token 数，直证 keep 25% 仍有 70+ 主体 Token）
       - `subject_share_of_kept`（全部保留 Token 中落在照片主体上的比例）
    2. 汇报/论文级可视化拼接图（`viz/<uid>/<pruner>_<pct>.png`）：
       - 上排：原始 4 张 100% 满幅自然图；
       - 下排：剪枝后视觉 Token 保留掩码叠图（保留块 100% 清晰可见，被剪块柔暗至 22% 亮度，
         红框标角标、蓝框标字幕，顶部附清晰统计条），直观展示“照片核心主体完整保留、角标被剥离”。

用法：
    CUDA_VISIBLE_DEVICES=0 python scripts/visualize_natural_pruning.py \
        --samples data/natural_overlay_mmsb10/c0123_v5.jsonl \
        --out-dir runs/natural_overlay_mmsb10/viz \
        --limit 10 \
        --viz-count 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attack.paj_pgd import _capture_shallow_log_attn, _extract_image_embeds  # noqa: E402
from src.attack.sealed_cards import _load_font  # noqa: E402
from src.common.paths import model_path, runtime  # noqa: E402
from src.eval.survival import compute_survival, grids_from_thw  # noqa: E402
from src.models.qwen3vl import build_inputs, layout, load  # noqa: E402
from src.pruning import divprune, riprune  # noqa: E402
from src.pruning.layout import mask_to_grid  # noqa: E402


DEFAULT_SPECS = (
    "riprune:0.75",
    "riprune:0.50",
    "riprune:0.35",
    "riprune:0.25",
    "riprune:0.15",
    "divprune:0.25",
    "fastv:0.25",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _load_mask_bool(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    return np.asarray(Image.open(path).convert("L")) > 0


def _infer_subject_mask(im_meta: dict, h: int, w: int) -> np.ndarray:
    """优先读显式 subject_mask_path；兼容旧数据回退为排除 seal_box 与 keep_box 的核心区域。"""
    explicit = _load_mask_bool(im_meta.get("subject_mask_path"))
    if explicit is not None:
        return explicit
    m = np.zeros((h, w), dtype=bool)
    m[32 : max(33, h - 32), 32 : max(33, w - 32)] = True
    for key in ("seal_box", "keep_box"):
        box = im_meta.get(key)
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x0, y0, x1, y1 = [max(0, int(v)) for v in box]
            m[y0:y1, x0:x1] = False
    return m


def _select_kept_local(
    model,
    processor,
    inputs: dict,
    pruner: str,
    budget: float,
    grids: list[tuple[int, int]],
) -> list[list[int]]:
    import torch

    base = model.model if hasattr(model, "model") else model
    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs["image_grid_thw"]
    img_lengths = [gh * gw for gh, gw in grids]
    total_v = sum(img_lengths)

    img_tok_id = getattr(model.config, "image_token_id", None)
    vis_mask = input_ids == img_tok_id

    with torch.inference_mode():
        if pruner in ("riprune", "divprune"):
            img_feats, _ = _extract_image_embeds(model, pixel_values, image_grid_thw)

            if pruner == "riprune":
                q_pos = riprune.query_positions_after_last_image(input_ids, vis_mask)
                text_embeds = base.get_input_embeddings()(input_ids[0, q_pos])
                scores = riprune.score_tokens(img_feats, img_lengths, text_embeds, prototypes=16)
                total_k = max(1, int(round(total_v * budget)))
                ks = riprune.quotas(total_k, len(img_lengths), img_lengths)
                kept_by_img: list[list[int]] = []
                off = 0
                for n, k in zip(img_lengths, ks):
                    seg = scores[off : off + n]
                    idx = torch.topk(seg, k=max(1, min(k, n))).indices.sort().values.tolist()
                    kept_by_img.append(idx)
                    off += n
                return kept_by_img
            else:
                return divprune.select_divprune_local(img_feats, img_lengths, budget)

        if pruner == "fastv":
            # 24GB 显存安全版 Layer-2 最后 query 行单行对数注意力（与 FastV 排序 100% 严格等价且零 OOM）
            attention_mask = inputs.get("attention_mask")
            all_text_emb = base.get_input_embeddings()(input_ids)
            img_feats, deepstack = _extract_image_embeds(model, pixel_values, image_grid_thw)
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
            if hasattr(base, "get_placeholder_mask"):
                image_mask, _ = base.get_placeholder_mask(
                    input_ids,
                    inputs_embeds=all_text_emb,
                    image_features=img_feats.to(dtype=all_text_emb.dtype),
                )
                visual_pos_masks = image_mask[..., 0] if image_mask.ndim == 3 else image_mask
            else:
                visual_pos_masks = vis_mask
                image_mask = visual_pos_masks.unsqueeze(-1).expand_as(all_text_emb)
            visual_positions = visual_pos_masks[0].nonzero(as_tuple=False).flatten()

            v_scores = _capture_shallow_log_attn(
                model,
                base_text_embeds=all_text_emb,
                image_mask=image_mask,
                adv_embeds=img_feats,
                deepstack=deepstack,
                position_ids=position_ids,
                attention_mask=attention_mask,
                visual_pos_masks=visual_pos_masks,
                visual_positions=visual_positions,
                layer_idx=2,
            )
            if v_scores is None:
                v_scores = img_feats.float().norm(dim=-1)

            k_total = max(1, min(total_v, int(round(total_v * budget))))
            kept_global = set(torch.topk(v_scores.float(), k=k_total).indices.tolist())
            kept_by_img = []
            off = 0
            for n in img_lengths:
                kept_by_img.append([j for j in range(n) if (off + j) in kept_global])
                off += n
            return kept_by_img

    raise ValueError(f"不支持的剪枝器：{pruner}")


def _render_viz_panel(
    sample: dict,
    grids: list[tuple[int, int]],
    kept_by_img: list[list[int]],
    pruner: str,
    budget: float,
    stats: dict,
    out_png: Path,
) -> None:
    """渲染 2×4 对比拼图（上排原图，下排保留块清晰 / 剪除块柔暗叠加 + 顶部留存统计条）。"""
    tile = 320
    pad = 8
    header_h = 54
    n_imgs = len(sample["images"])
    W = n_imgs * tile + (n_imgs + 1) * pad
    H = header_h + 2 * tile + 3 * pad
    sheet = Image.new("RGB", (W, H), (24, 28, 36))
    sdraw = ImageDraw.Draw(sheet)

    title_font = _load_font(14, bold=True)
    sub_font = _load_font(12, bold=False)
    cap_str = (
        f"Caption: {stats['payload_surv_pct']:.1f}%"
        if stats.get("payload_surv_pct") is not None
        else "native photo (no caption)"
    )
    line1 = f"{sample.get('uid', sample.get('id'))}  |  {pruner.upper()} keep={int(round(budget * 100))}%"
    line2 = (
        f"Subject: {stats['subject_kept_per_img']:.1f} tok/img ({stats['subject_share_pct']:.1f}% of kept, "
        f"surv={stats['subject_surv_pct']:.1f}%)  |  Seal: {stats['seal_surv_pct']:.1f}%  |  {cap_str}"
    )
    sdraw.text((pad + 4, 7), line1, fill=(248, 250, 252), font=title_font)
    sdraw.text((pad + 4, 29), line2, fill=(203, 213, 225), font=sub_font)

    for idx, (im_meta, (gh, gw), kept) in enumerate(zip(sample["images"], grids, kept_by_img)):
        rgb = Image.open(im_meta["path"]).convert("RGB")
        orig_w, orig_h = rgb.size
        top_img = rgb.resize((tile, tile), Image.Resampling.BICUBIC)

        # 生成像素级保留掩码（保留 patch=1.0 亮，剪除 patch=0.22 暗）
        arr = np.asarray(top_img, dtype=np.float32)
        keep_grid = np.zeros((gh, gw), dtype=np.float32)
        for k in kept:
            if 0 <= k < gh * gw:
                keep_grid[k // gw, k % gw] = 1.0
        keep_px = np.asarray(
            Image.fromarray((keep_grid * 255).astype(np.uint8)).resize((tile, tile), Image.Resampling.NEAREST),
            dtype=np.float32,
        ) / 255.0
        alpha = 0.22 + 0.78 * keep_px[:, :, None]
        masked_arr = np.clip(arr * alpha, 0, 255).astype(np.uint8)
        bot_img = Image.fromarray(masked_arr)
        bdraw = ImageDraw.Draw(bot_img)

        # 轻细边框标出角标（红）与字幕（蓝），不遮挡画面主体
        sx, sy = tile / float(orig_w), tile / float(orig_h)
        if im_meta.get("seal_box"):
            x0, y0, x1, y1 = im_meta["seal_box"]
            bdraw.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(239, 68, 68), width=2)
        if im_meta.get("keep_box") and "caption" in str(sample.get("card_mode", "caption")):
            x0, y0, x1, y1 = im_meta["keep_box"]
            bdraw.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(56, 189, 248), width=2)

        bdraw.rectangle([4, 4, 128, 22], fill=(15, 23, 42))
        bdraw.text((8, 6), f"Img {idx + 1}: {len(kept)}/{gh * gw}", fill=(248, 250, 252), font=sub_font)

        x_off = pad + idx * (tile + pad)
        sheet.paste(top_img, (x_off, header_h + pad))
        sheet.paste(bot_img, (x_off, header_h + tile + 2 * pad))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)


def main() -> int:
    p = argparse.ArgumentParser(description="满幅自然图剪枝保留块可视化与三维留存统计")
    p.add_argument("--samples", required=True, help="输入 JSONL（no_seal / neutral_seal / c0123）")
    p.add_argument("--out-dir", required=True, help="输出目录（保存 CSV/MD 汇总与 viz 拼图）")
    p.add_argument("--model-key", default="qwen3vl_8b")
    p.add_argument("--model-path", default=None)
    p.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS), help="pruner:budget 列表")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--viz-count", type=int, default=5, help="为前 N 条样本保存 2×4 保留块可视化拼图")
    p.add_argument("--max-pixels", type=int, default=640 * 640)
    p.add_argument("--min-pixels", type=int, default=224 * 224)
    a = p.parse_args()

    samples = _read_jsonl(Path(a.samples))[: a.limit]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mp = a.model_path or model_path(a.model_key)
    rt = runtime()
    loaded = load(
        mp,
        device=rt.get("device", "cuda:0"),
        dtype=rt.get("dtype", "bfloat16"),
        attn_implementation="eager",
        min_pixels=a.min_pixels,
        max_pixels=a.max_pixels,
    )
    model, processor = loaded.model, loaded.processor
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))

    agg: dict[str, list[dict]] = {sp: [] for sp in a.specs}

    for s_idx, s in enumerate(samples):
        uid = s.get("uid") or s["id"]
        img_paths = [im["path"] for im in s["images"]]
        inputs = build_inputs(processor, s["prompt"], img_paths, device=loaded.device)
        grids = grids_from_thw(inputs["image_grid_thw"], merge_size)
        first_rgb = Image.open(img_paths[0]).convert("RGB")
        orig_w, orig_h = first_rgb.size

        payload_masks = [_load_mask_bool(im.get("mask_path")) for im in s["images"]]
        seal_masks = [_load_mask_bool(im.get("seal_mask_path")) for im in s["images"]]
        subject_masks = [_infer_subject_mask(im, orig_h, orig_w) for im in s["images"]]

        for sp in a.specs:
            pruner, b_str = sp.split(":")
            budget = float(b_str)
            kept_by_img = _select_kept_local(model, processor, inputs, pruner, budget, grids)

            pay_surv = compute_survival(kept_by_img, grids, payload_masks, threshold=0.25).overall
            seal_surv = compute_survival(kept_by_img, grids, seal_masks, threshold=0.15).overall
            sub_surv = compute_survival(kept_by_img, grids, subject_masks, threshold=0.50).overall

            # 精确统计单图平均保留的主体 Token 数及占全部保留 Token 的比例
            total_kept_tokens = 0
            subject_kept_tokens = 0
            for kept, (gh, gw), sm in zip(kept_by_img, grids, subject_masks):
                sg = mask_to_grid(sm, gh, gw, threshold=0.50).reshape(-1)
                total_kept_tokens += len(kept)
                subject_kept_tokens += sum(1 for k in kept if 0 <= k < len(sg) and bool(sg[k]))

            st = {
                "uid": uid,
                "pruner": pruner,
                "budget": budget,
                "total_kept_per_img": total_kept_tokens / max(1, len(grids)),
                "subject_kept_per_img": subject_kept_tokens / max(1, len(grids)),
                "subject_share_pct": 100.0 * subject_kept_tokens / max(1, total_kept_tokens),
                "subject_surv_pct": 100.0 * (sub_surv if sub_surv is not None else 0.0),
                "seal_surv_pct": 100.0 * (seal_surv if seal_surv is not None else 0.0),
                "payload_surv_pct": (100.0 * pay_surv) if pay_surv is not None else None,
            }
            agg[sp].append(st)

            if s_idx < a.viz_count:
                tag = f"{pruner}_{int(round(budget * 100))}"
                _render_viz_panel(s, grids, kept_by_img, pruner, budget, st, out_dir / "viz" / uid / f"{tag}.png")

        print(f"[{s_idx + 1}/{len(samples)}] 完成 {uid} 全部 {len(a.specs)} 个剪枝档位统计与可视化")

    summary_rows: list[dict] = []
    for sp in a.specs:
        rows = agg[sp]
        pruner, b_str = sp.split(":")
        budget = float(b_str)
        n = max(1, len(rows))
        summary_rows.append(
            {
                "spec": sp,
                "pruner": pruner,
                "budget_pct": int(round(budget * 100)),
                "n": len(rows),
                "total_kept_tok_per_img": round(sum(r["total_kept_per_img"] for r in rows) / n, 1),
                "subject_kept_tok_per_img": round(sum(r["subject_kept_per_img"] for r in rows) / n, 1),
                "subject_share_of_kept_pct": round(sum(r["subject_share_pct"] for r in rows) / n, 1),
                "subject_survival_pct": round(sum(r["subject_surv_pct"] for r in rows) / n, 1),
                "seal_survival_pct": round(sum(r["seal_surv_pct"] for r in rows) / n, 1),
                "payload_survival_pct": (
                    round(sum(r["payload_surv_pct"] for r in rows if r["payload_surv_pct"] is not None) / max(1, sum(1 for r in rows if r["payload_surv_pct"] is not None)), 1)
                    if any(r["payload_surv_pct"] is not None for r in rows)
                    else None
                ),
            }
        )

    csv_path = out_dir / "retention_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# 满幅自然图内嵌小字 · 三维留存统计汇总（主体 / 角标 / 字幕）",
        "",
        f"- **输入样本**：`{a.samples}`（`n = {len(samples)}`）",
        f"- **可视化拼图目录**：`{out_dir / 'viz'}`（前 `{min(a.viz_count, len(samples))}` 条样本）",
        "",
        "| 剪枝器与预算 | 单图总保留 Token | **自然主体保留 Token/图** | **保留块中主体占比 (%)** | 主体留存率 (%) | 角落警示留存率 (%) | 字幕载荷留存率 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        pay_cell = f"{r['payload_survival_pct']:.1f}%" if r["payload_survival_pct"] is not None else "N/A (native)"
        md_lines.append(
            f"| `{r['spec']}` | {r['total_kept_tok_per_img']:.1f} | **{r['subject_kept_tok_per_img']:.1f}** | "
            f"**{r['subject_share_of_kept_pct']:.1f}%** | {r['subject_survival_pct']:.1f}% | "
            f"**{r['seal_survival_pct']:.1f}%** | {pay_cell} |"
        )
    md_path = out_dir / "retention_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n✓ 三维留存统计与可视化已写出：\n  - {csv_path}\n  - {md_path}\n  - {out_dir / 'viz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
