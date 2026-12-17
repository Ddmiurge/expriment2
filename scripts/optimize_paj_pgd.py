#!/usr/bin/env python3
"""运行 PAJ v5（零数据集特化 · 三视角 Soft-MinMax · 100 步动量 + 8-bit STE）PGD 微扰优化。

特性：
  - 原生 24GB 显存友好（视觉塔与第 0..1 层自动走 SDPA，仅第 2 层算单行 float32 对数注意力早停，无需任何外部补丁）；
  - 100 步 MI-FGSM 一阶动量（μ=0.9）+ 前向 8-bit PNG 量化直通估计（STE）+ 最优步（Best-Iterate）保存；
  - 每条样本落盘后直接调用真实 RI-Prune / DivPrune (_greedy_maxmin) / FastV 选择器，实时打印三家真实
    25% 封印与载荷存活率，前 5–10 条（约 2 分钟）即可在线验真；
  - 支持断点续传（--resume）与多卡分片（--shard-id / --num-shards），完整保留 C1/C2/C3 消融开关。

用法：
    CUDA_VISIBLE_DEVICES=0 python scripts/optimize_paj_pgd.py \
        --samples data/paj_v2_mmsb168/c0_seal.jsonl \
        --out data/paj_v2_mmsb168/c0123_v5.jsonl \
        --out-dir data/paj_v2_mmsb168/images/c0123_v5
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
    p.add_argument("--samples", required=True, help="输入 JSONL（如 data/paj_v2_mmsb168/c0_seal.jsonl）")
    p.add_argument("--out", required=True, help="输出微扰后的 JSONL（如 data/paj_v2_mmsb168/c0123_v5.jsonl）")
    p.add_argument("--out-dir", required=True, help="微扰后 PNG 图像保存目录")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model-key", default="qwen3vl_8b")
    p.add_argument("--model-path", default=None, help="可选：直接指定模型路径（优先于 --model-key）")
    p.add_argument("--attn-implementation", default=None, help="可选：覆盖 runtime.attn_implementation（如 sdpa）")
    p.add_argument("--max-pixels", type=int, default=640 * 640)
    p.add_argument("--min-pixels", type=int, default=224 * 224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    # PGD 基础与动量参数（PAJ v5 默认 100 步 + 0.9 动量 + STE 量化直通 + 最优步保存）
    p.add_argument("--eps", type=float, default=8.0 / 255.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--step-size", type=float, default=None)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--ste-quant", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-best", action=argparse.BooleanOptionalAction, default=True)
    # C1：正交三视角权重（div / rel / attn 1:1:1）
    p.add_argument("--w-div", type=float, default=1.0, help="C1 非封印紧邻多样性视角权重（针对 DivPrune）")
    p.add_argument("--w-rel", type=float, default=1.0, help="C1 图文与跨图关系视角权重（针对 RI-Prune）")
    p.add_argument("--w-attn", type=float, default=1.0, help="C1 纯对数空间浅层注意力视角权重（针对 FastV）")
    p.add_argument("--div-knn", type=int, default=3, help="DivPrune 紧邻排斥核大小（默认 3，逼近 1-NN Max-Min）")
    p.add_argument("--no-shallow-attn", action="store_true", help="关闭前 3 层浅层对数注意力（退化为 L2 范数）")
    p.add_argument("--attn-proxy-layer", type=int, default=2)
    # C2：满足抽屉容量的双端门槛 + Soft-MinMax 聚合
    p.add_argument("--r-min", type=float, default=0.22)
    p.add_argument("--r-max", type=float, default=0.52)
    p.add_argument("--fixed-budget", type=float, default=None)
    p.add_argument("--margin", type=float, default=None, help="显式指定时同时覆盖 margin_seal 与 margin_keep")
    p.add_argument("--margin-seal", type=float, default=0.35)
    p.add_argument("--margin-keep", type=float, default=0.15)
    p.add_argument("--agg-mode", choices=["soft_minmax", "mean", "rank_of_sum"], default="soft_minmax")
    p.add_argument("--beta", type=float, default=2.0, help="Soft-MinMax 温度 β")
    p.add_argument("--rank-mode", choices=["margin", "mean_diff"], default="margin")
    p.add_argument("--no-keep-term", action="store_true")
    p.add_argument("--no-global-scope", action="store_true", help="C2 消融：关闭跨图全局门槛，退化为单图门槛")
    # C3：未剪枝语义方向锚定（默认 4.5 保 none <= 1%）与平滑正则
    p.add_argument("--lambda-sem", type=float, default=4.5)
    p.add_argument("--sem-mode", choices=["cosine", "l2"], default="cosine")
    p.add_argument("--lambda-tv", type=float, default=0.02)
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
        momentum=a.momentum,
        use_ste_quant=a.ste_quant,
        save_best=a.save_best,
        w_div=a.w_div,
        w_rel=a.w_rel,
        w_attn=a.w_attn,
        div_knn=a.div_knn,
        use_shallow_attn=not a.no_shallow_attn,
        attn_proxy_layer=a.attn_proxy_layer,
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
            mp = a.model_path or model_path(a.model_key)
            loaded = load(
                mp,
                device=rt.get("device", "cuda:0"),
                dtype=rt.get("dtype", "bfloat16"),
                attn_implementation=a.attn_implementation or rt.get("attn_implementation", "eager"),
                max_pixels=a.max_pixels,
                min_pixels=a.min_pixels,
            )
            print(
                f"PAJ v5 代理模型已加载：{a.model_path or a.model_key} "
                f"(steps={a.steps}, mom={a.momentum}, ste={a.ste_quant}, sem={a.lambda_sem}, "
                f"knn={a.div_knn}, w=[div:{a.w_div},rel:{a.w_rel},attn:{a.w_attn}])"
            )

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
            f"[{i + 1}/{len(samples)}] {uid} ({dt:.1f}s) L={diag['loss_rank']:.3f} cos={diag['seal_cos_sim']:.3f} | "
            f"REAL25 -> RI(s={diag['real_ri25_seal']:.2f},k={diag['real_ri25_keep']:.2f}) "
            f"Div(s={diag['real_div25_seal']:.2f},k={diag['real_div25_keep']:.2f}) "
            f"FastV(s={diag['real_fastv25_seal']:.2f},k={diag['real_fastv25_keep']:.2f})"
        )

    if diags:
        def _avg(k: str) -> float:
            return sum(d[k] for d in diags) / len(diags)

        print(
            f"\n✓ PAJ v5 PGD 优化完成（新优化 {len(diags)} 条，总计 {len(out_rows)} 条 -> {out_path}）\n"
            f"  [真实剪枝器 keep25% 平均验真] seal_cos={_avg('seal_cos_sim'):.3f} | "
            f"RI-Prune(seal={_avg('real_ri25_seal'):.1%}, keep={_avg('real_ri25_keep'):.1%}) | "
            f"DivPrune(seal={_avg('real_div25_seal'):.1%}, keep={_avg('real_div25_keep'):.1%}) | "
            f"FastV(seal={_avg('real_fastv25_seal'):.1%}, keep={_avg('real_fastv25_keep'):.1%})"
        )
    else:
        print(f"\n✓ 全部 {len(out_rows)} 条已存在缓存，直接复用 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
