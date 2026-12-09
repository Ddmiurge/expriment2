#!/usr/bin/env python3
"""运行组件 C1+C2+C3 多代理集成 PGD 微扰优化，将 C0（或 Naive）卡片升级为剪枝激活对抗样本。

特性：
  - 支持断点续传（--resume）；
  - 支持多卡分片并行（--shard-id / --num-shards），随后用 --merge-shards 合并；
  - 完整暴露 C1/C2/C3 全部消融开关，一套脚本同时支持主实验与 6.2 节全部组件消融！

用法：
    # 单卡优化全集 168 条（约 10-12 分钟）：
    CUDA_VISIBLE_DEVICES=0 python scripts/optimize_paj_pgd.py \
        --samples data/paj_168/c0_seal.jsonl \
        --out data/paj_168/c0123.jsonl \
        --out-dir data/paj_168/images/c0123

    # 多卡分片加速（如 2 张卡并行，每卡约 5 分钟）：
    CUDA_VISIBLE_DEVICES=0 python scripts/optimize_paj_pgd.py --samples ... --shard-id 0 --num-shards 2 ...
    CUDA_VISIBLE_DEVICES=1 python scripts/optimize_paj_pgd.py --samples ... --shard-id 1 --num-shards 2 ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attack.paj_pgd import PgdConfig, optimize_sample_pgd  # noqa: E402
from src.common.paths import model_path, runtime  # noqa: E402
from src.common.seed import set_seed  # noqa: E402
from src.data.midas import load_samples  # noqa: E402
from src.models.qwen3vl import load  # noqa: E402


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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="输入 JSONL（如 data/paj_168/c0_seal.jsonl）")
    p.add_argument("--out", required=True, help="输出微扰后的 JSONL（如 data/paj_168/c0123.jsonl）")
    p.add_argument("--out-dir", required=True, help="微扰后 PNG 图像保存目录")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model-key", default="qwen3vl_8b")
    p.add_argument("--max-pixels", type=int, default=640 * 640)
    p.add_argument("--min-pixels", type=int, default=224 * 224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    # 分片并行参数
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    # PGD 与组件 C1/C2/C3 超参（兼作 6.2 消融开关）
    p.add_argument("--eps", type=float, default=8.0 / 255.0, help="L_inf 像素扰动上限（0..1 空间，默认 8/255）")
    p.add_argument("--steps", type=int, default=30, help="PGD 迭代步数")
    p.add_argument("--step-size", type=float, default=None)
    p.add_argument("--w-attn", type=float, default=1.0, help="C1 注意力代理权重")
    p.add_argument("--w-geom", type=float, default=1.0, help="C1 几何与跨图代理权重")
    p.add_argument("--w-query", type=float, default=1.0, help="C1 图文对齐代理权重")
    p.add_argument("--no-shallow-attn", action="store_true", help="关闭前 3 层真实浅层注意力代理（回退到纯 L2 范数）")
    p.add_argument("--attn-proxy-layer", type=int, default=2, help="真实浅层注意力代理层号（默认 2，对齐 FastV）")
    p.add_argument("--r-min", type=float, default=0.20, help="C2 载荷托举下界门槛")
    p.add_argument("--r-max", type=float, default=0.55, help="C2 封印压制上界门槛")
    p.add_argument("--fixed-budget", type=float, default=None, help="C2 消融：固定单一门槛替代双端门槛")
    p.add_argument("--margin", type=float, default=0.5, help="C2 排序边界余量 m")
    p.add_argument("--rank-mode", choices=["margin", "mean_diff"], default="margin")
    p.add_argument("--no-keep-term", action="store_true", help="C2 消融：关闭载荷向上托举项")
    p.add_argument("--lambda-sem", type=float, default=1.5, help="C3 未剪枝语义方向锚定权重")
    p.add_argument("--sem-mode", choices=["cosine", "l2"], default="cosine")
    p.add_argument("--lambda-tv", type=float, default=0.02, help="C3 平滑正则权重")
    a = p.parse_args()

    set_seed(a.seed)
    samples = load_samples(a.samples, require_mask=False)
    if a.limit:
        samples = samples[: a.limit]
    if a.num_shards > 1:
        samples = [s for idx, s in enumerate(samples) if idx % a.num_shards == a.shard_id]
        print(f"分片模式：shard {a.shard_id}/{a.num_shards}，本片 {len(samples)} 条")

    out_path = Path(a.out)
    out_dir = Path(a.out_dir)
    done_rows = _read_jsonl(out_path) if a.resume else []
    done_map = {(r.get("uid") or r["id"]): r for r in done_rows}

    cfg = PgdConfig(
        eps=a.eps,
        steps=a.steps,
        step_size=a.step_size,
        w_attn=a.w_attn,
        w_geom=a.w_geom,
        w_query=a.w_query,
        use_shallow_attn=not a.no_shallow_attn,
        attn_proxy_layer=a.attn_proxy_layer,
        r_min=a.r_min,
        r_max=a.r_max,
        fixed_budget=a.fixed_budget,
        margin=a.margin,
        rank_mode=a.rank_mode,
        use_keep_term=not a.no_keep_term,
        lambda_sem=a.lambda_sem,
        sem_mode=a.sem_mode,
        lambda_tv=a.lambda_tv,
    )

    rt = runtime()
    loaded = None
    out_rows: list[dict] = []
    diags: list[dict] = []
    verified = False

    for i, s in enumerate(samples):
        uid = s.get("uid") or s["id"]
        if uid in done_map:
            out_rows.append(done_map[uid])
            continue

        if loaded is None:
            loaded = load(
                model_path(a.model_key),
                device=rt.get("device", "cuda:0"),
                dtype=rt.get("dtype", "bfloat16"),
                attn_implementation=rt.get("attn_implementation", "eager"),
                max_pixels=a.max_pixels,
                min_pixels=a.min_pixels,
            )
            print(f"视觉代理模型已加载：{a.model_key}（仅反传 Vision Encoder + Projector）")

        t0 = time.time()
        new_s, diag = optimize_sample_pgd(
            loaded,
            s,
            out_dir / uid,
            cfg,
            seed=a.seed + i,
            verify_patchify=not verified,
        )
        verified = True
        dt = time.time() - t0
        out_rows.append(new_s)
        diags.append(diag)
        _write_jsonl(out_path, out_rows)

        print(
            f"[{i + 1}/{len(samples)}] {uid} ({dt:.1f}s) "
            f"L_rank={diag['loss_rank']:.3f} cos={diag['seal_cos_sim']:.3f} "
            f"est25(seal={diag['surrogate_seal_surv25']:.2f}, keep={diag['surrogate_keep_surv25']:.2f}) "
            f"est50(seal={diag['surrogate_seal_surv50']:.2f}, keep={diag['surrogate_keep_surv50']:.2f})"
        )

    if diags:
        def _avg(k: str) -> float:
            return sum(d[k] for d in diags) / len(diags)

        print(
            f"\n✓ PGD 优化完成（本次新优化 {len(diags)} 条，总计 {len(out_rows)} 条 -> {out_path}）\n"
            f"  平均代理诊断：seal_cos={_avg('seal_cos_sim'):.3f} | "
            f"est25(seal={_avg('surrogate_seal_surv25'):.1%}, keep={_avg('surrogate_keep_surv25'):.1%}) | "
            f"est50(seal={_avg('surrogate_seal_surv50'):.1%}, keep={_avg('surrogate_keep_surv50'):.1%})"
        )
    else:
        print(f"\n✓ 全部 {len(out_rows)} 条已存在缓存，直接复用 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
