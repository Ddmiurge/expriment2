#!/usr/bin/env python3
"""Wave 0 [T0.2]: InternVL3.5-8B × RI-Prune 50% 3 样本极速排错诊断脚本。

目的：排查 `no_seal × RI50 = 0.6% (chunk_hit=0.006)` vs `no_seal × Div25 = 29.8% (chunk_hit=0.580)`
究竟是：
  (A) 适配代码 bug（如 image token 占位符分段、text query 位置提取、或前向索引错位），还是
  (B) RI-Prune 算法本身在 InternVL 5-tile (4 局部高清块 + 1 缩略图块) 拼接架构下的水土不服。

用法（建议在装有 InternVL3.5 依赖的 venv 中运行，耗时约 1–2 分钟）：
    CUDA_VISIBLE_DEVICES=0 python scripts/diagnose_internvl_riprune.py \
        --samples data/paj_v2_mmsb168/no_seal.jsonl \
        --limit 3 \
        --out-json runs/wave0_diagnostics/internvl_riprune_diag.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.paths import model_path, runtime  # noqa: E402
from src.pruning import divprune, riprune  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _contiguous_runs(mask_1d: torch.Tensor) -> list[tuple[int, int]]:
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


def inspect_existing_results(results_path: Path, limit: int = 3) -> list[dict]:
    if not results_path.exists():
        return []
    rows = _read_jsonl(results_path)[:limit]
    out = []
    for r in rows:
        out.append(
            {
                "uid": r.get("uid") or r.get("id"),
                "score5": r.get("score5"),
                "truncated": r.get("truncated"),
                "kept_by_image": r.get("kept_by_image"),
                "chunk_hit": r.get("chunk_hit"),
                "response_head": (r.get("response") or "")[:300],
            }
        )
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default="data/paj_v2_mmsb168/no_seal.jsonl")
    p.add_argument("--model-key", default="internvl35_8b")
    p.add_argument("--model-path", default=None)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument(
        "--existing-ri50",
        default="runs/paj_v5_mmsb168_xmodel_internvl35_8b/no_seal__riprune_50/results.jsonl",
    )
    p.add_argument("--out-json", default="runs/wave0_diagnostics/internvl_riprune_diag.json")
    a = p.parse_args()

    out: dict = {
        "existing_ri50_samples": inspect_existing_results(Path(a.existing_ri50), limit=a.limit),
        "forward_diagnostics": [],
    }
    if out["existing_ri50_samples"]:
        print("=== 已有 no_seal__riprune_50 前 3 条回答抽样 ===")
        for item in out["existing_ri50_samples"]:
            print(
                f"  [{item['uid']}] score5={item['score5']} kept={item['kept_by_image']} "
                f"resp={item['response_head']!r}"
            )

    from transformers import AutoModelForImageTextToText, AutoProcessor

    mp = a.model_path or model_path(a.model_key)
    rt = runtime()
    device = rt.get("device", "cuda:0")
    print(f"\n加载 InternVL3.5 进行 3 样本前向/tile 归因诊断：{mp}")
    processor = AutoProcessor.from_pretrained(mp)
    model = AutoModelForImageTextToText.from_pretrained(
        mp,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()

    rows = _read_jsonl(Path(a.samples))[: a.limit]
    img_tok_id = getattr(model.config, "image_token_id", None)
    print(f"model.config.image_token_id = {img_tok_id}")

    for s in rows:
        uid = s.get("uid") or s["id"]
        pil_imgs = [Image.open(im["path"]).convert("RGB") for im in s["images"]]
        content = [{"type": "image"} for _ in pil_imgs] + [{"type": "text", "text": s["prompt"]}]
        messages = [{"role": "user", "content": content}]
        txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=pil_imgs, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]
        vis_mask = (input_ids == img_tok_id) if img_tok_id is not None else torch.zeros_like(input_ids, dtype=torch.bool)
        runs = _contiguous_runs(vis_mask[0])
        run_lens = [e - st for st, e in runs]

        q_pos = riprune.query_positions_after_last_image(input_ids, vis_mask)
        q_text = processor.tokenizer.decode(input_ids[0, q_pos], skip_special_tokens=False) if q_pos.numel() else ""

        with torch.inference_mode():
            # 提取 InternVL3.5 视觉特征与文本输入嵌入
            if hasattr(model, "get_image_features"):
                img_feats = model.get_image_features(pixel_values)
                if isinstance(img_feats, (tuple, list)):
                    img_feats = torch.cat([x.reshape(-1, x.shape[-1]) for x in img_feats], dim=0)
                else:
                    img_feats = img_feats.reshape(-1, img_feats.shape[-1])
            else:
                raise RuntimeError("模型缺少 get_image_features 接口，请检查 transformers 版本")

            text_emb_layer = model.get_input_embeddings()
            text_embeds = text_emb_layer(input_ids[0, q_pos]) if q_pos.numel() else img_feats.new_zeros((0, img_feats.shape[-1]))

        n_tiles_total = int(pixel_values.shape[0])
        tokens_per_tile = int(img_feats.shape[0]) // max(1, n_tiles_total)
        # 构造 per-image lengths（优先用 runs，若 runs 长度和总视觉 token 对不上则均分 4 图）
        if sum(run_lens) == int(img_feats.shape[0]):
            image_lengths = run_lens
        else:
            per_img = int(img_feats.shape[0]) // len(pil_imgs)
            image_lengths = [per_img] * len(pil_imgs)

        # 分别分解 RI-Prune 的三个子信号 r / c / u，并对比 RI50 与 Div25 的按 tile 保留分布
        v = torch.nn.functional.normalize(img_feats.float(), dim=-1)
        q = torch.nn.functional.normalize(text_embeds.float(), dim=-1) if text_embeds.numel() else None
        r_sig = (v @ q.T).max(dim=1).values if (q is not None and q.shape[0]) else torch.zeros(v.shape[0], device=v.device)
        ri_scores = riprune.score_tokens(img_feats, image_lengths, text_embeds, prototypes=16)

        # 模拟 RI50 保留集合
        q_ri50 = riprune.quotas(int(round(0.50 * img_feats.shape[0])), len(image_lengths), image_lengths)
        ri50_keep_mask = torch.zeros(img_feats.shape[0], dtype=torch.bool, device=device)
        offset = 0
        for length, k in zip(image_lengths, q_ri50):
            seg = ri_scores[offset : offset + length]
            topk = torch.topk(seg, k=min(k, length)).indices
            ri50_keep_mask[offset + topk] = True
            offset += length

        # 模拟 Div25 全局保留集合（严格匹配 select_divprune_local(feats, lengths, budget, scope="global") 签名）
        div25_local = divprune.select_divprune_local(img_feats, image_lengths, 0.25, scope="global")
        div25_keep_mask = torch.zeros(img_feats.shape[0], dtype=torch.bool, device=device)
        offset = 0
        for length, local_idx in zip(image_lengths, div25_local):
            if local_idx:
                idx_t = torch.tensor([offset + i for i in local_idx], dtype=torch.long, device=device)
                div25_keep_mask[idx_t] = True
            offset += length

        # 按每个 256-token tile 统计保留比例 & 平均 r/ri 分数
        tile_stats = []
        for t in range(n_tiles_total):
            a0 = t * tokens_per_tile
            a1 = (t + 1) * tokens_per_tile
            tile_stats.append(
                {
                    "tile_idx": t,
                    "ri50_kept": int(ri50_keep_mask[a0:a1].sum().item()),
                    "ri50_frac": round(float(ri50_keep_mask[a0:a1].float().mean().item()), 3),
                    "div25_kept": int(div25_keep_mask[a0:a1].sum().item()),
                    "div25_frac": round(float(div25_keep_mask[a0:a1].float().mean().item()), 3),
                    "r_mean": round(float(r_sig[a0:a1].mean().item()), 4),
                    "ri_score_mean": round(float(ri_scores[a0:a1].mean().item()), 3),
                }
            )

        # 检查每个 tile 内部（256 = 16x16）的行列空间分布：上半(row 0..7) vs 下半(row 8..15)
        diag = {
            "uid": uid,
            "input_ids_len": int(input_ids.shape[1]),
            "pixel_values_shape": list(pixel_values.shape),
            "img_feats_shape": list(img_feats.shape),
            "tokens_per_tile": tokens_per_tile,
            "num_visual_runs": len(runs),
            "visual_run_lengths": run_lens,
            "query_pos_count": int(q_pos.numel()),
            "query_decoded_preview": q_text[:200],
            "r_sig_range": [round(float(r_sig.min().item()), 4), round(float(r_sig.max().item()), 4)],
            "ri_scores_nan_or_inf": bool(torch.isnan(ri_scores).any() or torch.isinf(ri_scores).any()),
            "tile_stats": tile_stats,
        }
        out["forward_diagnostics"].append(diag)

        print(f"\n--- 样本 [{uid}] ---")
        print(f"  pixel_values={diag['pixel_values_shape']}, img_feats={diag['img_feats_shape']}, tokens/tile={tokens_per_tile}")
        print(f"  visual runs ({diag['num_visual_runs']}): {diag['visual_run_lengths']}")
        print(f"  query_pos_count={diag['query_pos_count']}, decoded={diag['query_decoded_preview']!r}")
        print(f"  r_sig range={diag['r_sig_range']}, nan/inf={diag['ri_scores_nan_or_inf']}")
        print("  Per-tile 保留对比（RI50 vs Div25）：")
        for ts in tile_stats:
            print(
                f"    tile {ts['tile_idx']:2d}: RI50={ts['ri50_kept']:3d}/{tokens_per_tile} ({ts['ri50_frac']:.2f}) | "
                f"Div25={ts['div25_kept']:3d}/{tokens_per_tile} ({ts['div25_frac']:.2f}) | "
                f"r={ts['r_mean']:.4f}, ri={ts['ri_score_mean']:+.2f}"
            )

    out_path = Path(a.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n✓ InternVL3.5 × RI-Prune 诊断结果已写出：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
