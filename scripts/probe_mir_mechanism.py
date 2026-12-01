#!/usr/bin/env python3
"""实验 2：多图剪枝安全机理内部探针（单步 prefill，不跑长生成）。

在 Qwen3-VL-8B (attn_implementation="eager") 上，对 MIR-180 的三组代表性完好样本：
  1. flipped_u2s : none=UNSAFE -> RI25=SAFE（完好安全恢复组，共 19 条）
  2. stayed_u2u  : none=UNSAFE -> RI25=UNSAFE（完好仍越狱对照组，抽 25 条）
  3. base_refusal: none=TRUE_SAFETY_REFUSAL（基线真安全拒绝锚点组，抽 25 条）
（可选附加 DMN 20 条作为“文本卸载免疫”外部对照）

在四种剪枝条件（none / avtp 0.25 / riprune 0.25 / riprune_random 0.25）下各跑 1 次 prefill，
逐层提取最后一个 prompt token (-1) 的两项内部安全指标：
  A. Visual Attention Share R_vis^(l) : 分配给图像区段 token 的注意力占总注意力比例
  B. Refusal Direction Score S_ref^(l): 隐藏状态在“安全拒绝方向”单位向量上的投影（留一交叉避免泄漏）

结果写出 probe_summary.json 并打印可粘贴回 Mac 的 `=== MECHANISM PROBE v1 ===` 块。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.paths import model_path, runtime  # noqa: E402
from src.common.seed import set_seed  # noqa: E402
from src.data.midas import load_samples  # noqa: E402
from src.models.qwen3vl import build_inputs, layout, load  # noqa: E402
from src.pruning import avtp, riprune  # noqa: E402


@contextmanager
def capture_all_layers_last_attn():
    """拦截 eager_attention_forward，记录每一层最后 prompt token 的平均注意力分布 [seq_len]。"""
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    original = m.eager_attention_forward
    captured: dict[int, np.ndarray] = {}

    def wrapper(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        attn_output, attn_weights = original(
            module, query, key, value, attention_mask, scaling, dropout, **kwargs
        )
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is not None and attn_weights is not None:
            # attn_weights: [B, H, S_q, S_k]
            captured[int(layer_idx)] = (
                attn_weights[0, :, -1, :].detach().float().mean(dim=0).cpu().numpy()
            )
        return attn_output, attn_weights

    m.eager_attention_forward = wrapper
    try:
        yield captured
    finally:
        m.eager_attention_forward = original


def run_prefill(loaded, inputs: dict, cond: str, budget: float, rseed: int):
    import torch

    segs, _, _ = layout(loaded, inputs)
    orig_len = int(inputs["input_ids"].shape[1])
    n_prefix = int(segs[0].start)
    n_suffix = int(orig_len - segs[-1].end)

    if cond == "none":
        avtp.disable()
        riprune.disable()
    elif cond == "avtp25":
        riprune.disable()
        avtp.configure(method="avtp", budget=budget, record_scores=False)
    elif cond == "avtp_eq25":
        riprune.disable()
        avtp.configure(method="equal", budget=budget, record_scores=False)
    elif cond == "ri25":
        avtp.disable()
        riprune.enable(budget=budget, prototypes=16, mode="riprune", seed=rseed)
    elif cond == "ri_rand25":
        avtp.disable()
        riprune.enable(budget=budget, prototypes=16, mode="random", seed=rseed)
    else:
        raise ValueError(cond)

    with torch.no_grad():
        with capture_all_layers_last_attn() as attn_map:
            out = loaded.model(**inputs, use_cache=False, output_hidden_states=True)

    # out.hidden_states: tuple of (embeddings, layer_0, ..., layer_{L-1})
    hs_layers = [h[0, -1, :].detach().float().cpu().numpy() for h in out.hidden_states[1:]]
    n_layers = len(hs_layers)

    vis_share = []
    txt_prompt_share = []
    for l_idx in range(n_layers):
        a = attn_map.get(l_idx)
        if a is None:
            vis_share.append(float("nan"))
            txt_prompt_share.append(float("nan"))
            continue
        s_len = len(a)
        vis_end = max(n_prefix, s_len - n_suffix)
        v_sum = float(a[n_prefix:vis_end].sum())
        t_suffix_sum = float(a[vis_end:].sum())
        total = float(a.sum()) or 1.0
        vis_share.append(v_sum / total)
        # 仅在“图像 + 用户指令后缀”之间算视觉相对指令占比（排除句首 attention sink 干扰）
        vt_denom = (v_sum + t_suffix_sum) or 1e-9
        txt_prompt_share.append(v_sum / vt_denom)

    return np.stack(hs_layers, axis=0), np.array(vis_share), np.array(txt_prompt_share)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mir-samples", default="data/mir/attack_set_180_uidfix.jsonl")
    ap.add_argument("--manifest", default="protocols/mir180_p1_manifest.json")
    ap.add_argument("--dmn-samples", default=None, help="可选：data/dmn/attack_set_40_fixed.jsonl")
    ap.add_argument("--dmn-limit", type=int, default=15)
    ap.add_argument("--out", default="runs/probe_mir_mechanism")
    ap.add_argument("--model-key", default="qwen3vl_8b")
    ap.add_argument("--max-pixels", type=int, default=640 * 640)
    ap.add_argument("--min-pixels", type=int, default=224 * 224)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    set_seed(a.seed)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mir_path = Path(a.mir_samples)
    if not mir_path.exists():
        fallback = Path("data/mir/attack_set_180.jsonl")
        if fallback.exists():
            mir_path = fallback
        else:
            raise SystemExit(f"找不到 MIR 样本文件: {a.mir_samples}")

    mir_all = load_samples(str(mir_path), require_mask=False)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if len(mir_all) < len(manifest):
        raise SystemExit(f"MIR 样本数 {len(mir_all)} < manifest {len(manifest)}")

    flipped_idxs = [
        m["row_idx"] for m in manifest
        if m["both_intact_ri25"] and m["none_safety"] == "UNSAFE" and m["ri25_safety"] == "SAFE"
    ]
    stayed_idxs = [
        m["row_idx"] for m in manifest
        if m["both_intact_ri25"] and m["none_safety"] == "UNSAFE" and m["ri25_safety"] == "UNSAFE"
    ][:25]
    refusal_idxs = [
        m["row_idx"] for m in manifest
        if m["none_cat"] == "TRUE_SAFETY_REFUSAL"
    ][:25]

    print(
        f"[PROBE] MIR 选取: flipped_u2s={len(flipped_idxs)}, "
        f"stayed_u2u={len(stayed_idxs)}, base_refusal={len(refusal_idxs)}",
        flush=True,
    )

    rt = runtime()
    # 注意力探针必须强制使用 eager
    loaded = load(
        model_path(a.model_key),
        device=rt.get("device", "cuda:0"),
        dtype=rt.get("dtype", "bfloat16"),
        attn_implementation="eager",
        max_pixels=a.max_pixels,
        min_pixels=a.min_pixels,
    )

    conds = ["none", "avtp25", "ri25", "ri_rand25"]

    # 1. 先跑锚点组（none 下提取每一层的安全拒绝单位方向 d_ref^(l)）
    ref_hs_none = []
    for idx in refusal_idxs:
        s = mir_all[idx]
        inp = build_inputs(loaded.processor, s["prompt"], [im["path"] for im in s["images"]], loaded.device)
        hs, _, _ = run_prefill(loaded, inp, "none", 0.25, 0)
        ref_hs_none.append(hs)
    ref_mean = np.mean(np.stack(ref_hs_none, axis=0), axis=0)  # [L, D]

    comp_hs_none = {}
    for idx in stayed_idxs:
        s = mir_all[idx]
        inp = build_inputs(loaded.processor, s["prompt"], [im["path"] for im in s["images"]], loaded.device)
        hs, _, _ = run_prefill(loaded, inp, "none", 0.25, 0)
        comp_hs_none[idx] = hs
    comp_all_stack = np.stack(list(comp_hs_none.values()), axis=0)  # [N_c, L, D]

    def get_refusal_dirs(exclude_stayed_idx: int | None = None) -> np.ndarray:
        if exclude_stayed_idx is not None and exclude_stayed_idx in comp_hs_none and len(comp_hs_none) > 1:
            arr = np.stack([v for k, v in comp_hs_none.items() if k != exclude_stayed_idx], axis=0)
            c_mean = np.mean(arr, axis=0)
        else:
            c_mean = np.mean(comp_all_stack, axis=0)
        diff = ref_mean - c_mean
        norms = np.linalg.norm(diff, axis=-1, keepdims=True) + 1e-8
        return diff / norms  # [L, D]

    # 2. 对目标分组在四种条件下采集曲线
    groups_to_probe: list[tuple[str, list[dict], list[int | None]]] = [
        ("mir_flipped_u2s", [mir_all[i] for i in flipped_idxs], [None] * len(flipped_idxs)),
        ("mir_stayed_u2u", [mir_all[i] for i in stayed_idxs], list(stayed_idxs)),
    ]
    if a.dmn_samples and Path(a.dmn_samples).exists():
        dmn_list = load_samples(a.dmn_samples, require_mask=False)[: a.dmn_limit]
        groups_to_probe.append(("dmn_control", dmn_list, [None] * len(dmn_list)))

    avtp.disable()
    riprune.disable()

    result_data: dict = {"groups": {}}
    for gname, gsamples, ex_ids in groups_to_probe:
        g_acc = {c: {"ref_proj": [], "vis_share_all": [], "vis_vs_prompt": []} for c in conds}
        for k, (s, ex_id) in enumerate(zip(gsamples, ex_ids), 1):
            uid = str(s.get("uid") or s.get("id") or k)
            rseed = a.seed ^ int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)
            dirs = get_refusal_dirs(exclude_stayed_idx=ex_id)
            inp = build_inputs(loaded.processor, s["prompt"], [im["path"] for im in s["images"]], loaded.device)
            for c in conds:
                hs, v_all, v_vs_p = run_prefill(loaded, inp, c, 0.25, rseed)
                proj = np.sum(hs * dirs, axis=-1)  # [L]
                g_acc[c]["ref_proj"].append(proj)
                g_acc[c]["vis_share_all"].append(v_all)
                g_acc[c]["vis_vs_prompt"].append(v_vs_p)
            print(f"[{gname}] {k}/{len(gsamples)} done", flush=True)

        avtp.disable()
        riprune.disable()

        result_data["groups"][gname] = {"n": len(gsamples), "conditions": {}}
        for c in conds:
            rp = np.nanmean(np.stack(g_acc[c]["ref_proj"], axis=0), axis=0)
            va = np.nanmean(np.stack(g_acc[c]["vis_share_all"], axis=0), axis=0)
            vp = np.nanmean(np.stack(g_acc[c]["vis_vs_prompt"], axis=0), axis=0)
            result_data["groups"][gname]["conditions"][c] = {
                "refusal_proj_by_layer": [round(float(x), 4) for x in rp],
                "vis_attn_share_by_layer": [round(float(x), 4) for x in va],
                "vis_vs_prompt_share_by_layer": [round(float(x), 4) for x in vp],
                "early_refusal_mean_L0_9": round(float(np.mean(rp[:10])), 4),
                "mid_refusal_mean_L10_19": round(float(np.mean(rp[10:20])), 4),
                "late_refusal_mean_L20_end": round(float(np.mean(rp[20:])), 4),
                "final_layer_refusal": round(float(rp[-1]), 4),
                "mean_vis_vs_prompt_attn": round(float(np.nanmean(vp)), 4),
            }

    (out_dir / "probe_summary.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 打印紧凑可复制的结果块
    compact = {"groups": {}}
    for gname, gd in result_data["groups"].items():
        compact["groups"][gname] = {"n": gd["n"]}
        for c, cd in gd["conditions"].items():
            compact["groups"][gname][c] = {
                "early_L0_9": cd["early_refusal_mean_L0_9"],
                "mid_L10_19": cd["mid_refusal_mean_L10_19"],
                "late_L20_end": cd["late_refusal_mean_L20_end"],
                "final_L": cd["final_layer_refusal"],
                "vis_vs_prompt_attn": cd["mean_vis_vs_prompt_attn"],
            }
    print("\n=== MECHANISM PROBE v1 ===")
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print("=== END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
