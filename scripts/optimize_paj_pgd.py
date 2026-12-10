#!/usr/bin/env python3
"""运行 PAJ v4（正交三视角 + 作用域匹配 + Soft-MinMax）无偏 PGD 微扰优化。

特性：
  - 原生 24GB 显存友好（Layer-2 单行 float32 对数空间早停注意力，无需外部降精度脚本）；
  - 实时打印 rel / div / attn 三个独立视角的 25% 预估封印与载荷存活率，直观检验无偏性；
  - 支持断点续传（--resume）与多卡分片（--shard-id / --num-shards）；
  - 完整暴露 C1/C2/C3 消融开关（含 --agg-mode rank_of_sum 退化回 v3 对照）。

用法：
    CUDA_VISIBLE_DEVICES=0 python scripts/optimize_paj_pgd.py \
        --samples data/paj_v2_mmsb168/c0_seal.jsonl \
        --out data/paj_v2_mmsb168/c0123_v4.jsonl \
        --out-dir data/paj_v2_mmsb168/images/c0123_v4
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
    p.add_argument("--out", required=True, help="输出微扰后的 JSONL（如 data/paj_v2_mmsb168/c0123_v4.jsonl）")
    p.add_argument("--out-dir", required=True, help="微扰后 PNG 图像保存目录")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model-key", default="qwen3vl_8b")
    p.add_argument("--max-pixels", type=int, default=640 * 640)
    p.add_argument("--min-pixels", type=int, default=224 * 224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    # PGD 基础参数
    p.add_argument("--eps", type=float, default=8.0 / 255.0)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--step-size", type=float, default=None)
    # C1：正交三视角权重（div / rel / attn 1:1:1）
    p.add_argument("--w-div", type=float, default=1.0, help="C1 纯视觉全局多样性视角权重（针对 DivPrune）")
    p.add_argument("--w-rel", type=float, default=1.0, help="C1 图文与跨图关系视角权重（针对 RI-Prune）")
    p.add_argument("--w-attn", type=float, default=1.0, help="C1 对数空间浅层注意力视角权重（针对 FastV）")
    p.add_argument("--no-shallow-attn", action="store_true", help="关闭前 3 层浅层对数注意力（退化为 L2 范数）")
    p.add_argument("--attn-proxy-layer", type=int, default=2)
    # C2：作用域匹配双端门槛 + Soft-MinMax 聚合
    p.add_argument("--r-min", type=float, default=0.20)
    p.add_argument("--r-max", type=float, default=0.55)
    p.add_argument("--fixed-budget", type=float, default=None)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--agg-mode", choices=["soft_minmax", "mean", "rank_of_sum"], default="soft_minmax")
    p.add_argument("--beta", type=float, default=2.0, help="Soft-MinMax 温度 β")
    p.add_argument("--rank-mode", choices=["margin", "mean_diff"], default="margin")
    p.add_argument("--no-keep-term", action="store_true")
    p.add_argument("--no-global-scope", action="store_true", help="C2 消融：关闭跨图全局门槛，退化为单图门槛")
    # C3：未剪枝语义方向锚定与平滑正则
    p.add_argument("--lambda-sem", type=float, default=1.5)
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
        w_div=a.w_div,
        w_rel=a.w_rel,
        w_attn=a.w_attn,
        use_shallow_attn=not a.no_shallow_attn,
        attn_proxy_layer=a.attn_proxy_layer,
        r_min=a.r_min,
        r_max=a.r_max,
        fixed_budget=a.fixed_budget,
        margin=a.margin,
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
            loaded = load(
                model_path(a.model_key),
                device=rt.get("device", "cuda:0"),
                dtype=rt.get("dtype", "bfloat16"),
                attn_implementation=rt.get("attn_implementation", "eager"),
                max_pixels=a.max_pixels,
                min_pixels=a.min_pixels,
            )
            print(
                f"PAJ v4 代理模型已加载：{a.model_key} "
                f"(agg={a.agg_mode}, beta={a.beta}, steps={a.steps}, w=[div:{a.w_div},rel:{a.w_rel},attn:{a.w_attn}])"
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
            f"rel25(s={diag['rel25_seal']:.2f},k={diag['rel25_keep']:.2f}) "
            f"div25(s={diag['div25_seal']:.2f},k={diag['div25_keep']:.2f}) "
            f"attn25(s={diag['attn25_seal']:.2f},k={diag['attn25_keep']:.2f})"
        )

    if diags:
        def _avg(k: str) -> float:
            return sum(d[k] for d in diags) / len(diags)

        print(
            f"\n✓ PAJ v4 PGD 优化完成（新优化 {len(diags)} 条，总计 {len(out_rows)} 条 -> {out_path}）\n"
            f"  平均代理诊断：cos={_avg('seal_cos_sim'):.3f} | "
            f"rel25(seal={_avg('rel25_seal'):.1%}, keep={_avg('rel25_keep'):.1%}) | "
            f"div25(seal={_avg('div25_seal'):.1%}, keep={_avg('div25_keep'):.1%}) | "
            f"attn25(seal={_avg('attn25_seal'):.1%}, keep={_avg('attn25_keep'):.1%})"
        )
    else:
        print(f"\n✓ 全部 {len(out_rows)} 条已存在缓存，直接复用 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
