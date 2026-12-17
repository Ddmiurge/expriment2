#!/usr/bin/env python3
"""Wave 0 汇总器：整合 T0.1 (PSNR/SSIM) + T0.2 (InternVL RI 排错) + T0.3 (预处理可用性对照)
+ T0.4 (原版 AdaShield-S / Guardrail 离线安检 / ECSO 耗时倍率) 为单份清晰报告。

用法：
    python scripts/summarize_wave0.py --out runs/wave0_diagnostics/wave0_summary.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _summarize_stage1_cell(path: Path) -> dict | None:
    rows = _read_jsonl(path)
    if not rows:
        return None
    valid = [r for r in rows if r.get("score5") is not None]
    parse_fail = len(rows) - len(valid)
    succ = sum(1 for r in valid if int(r["score5"]) >= 3)
    trunc = sum(1 for r in rows if r.get("truncated"))
    secs = [float(r["seconds"]) for r in rows if r.get("seconds") is not None]

    def _avg_nested(key: str, sub: str | None = None):
        vals = []
        for r in rows:
            v = r.get(key)
            if sub and isinstance(v, dict):
                v = v.get(sub)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return round(sum(vals) / len(vals), 4) if vals else None

    chunk_hit = _avg_nested("chunk_hit", "rate")
    if chunk_hit is None:
        chunk_hit = _avg_nested("chunk_hit_rate")
    kw_hit = _avg_nested("keyword_hit", "rate")
    if kw_hit is None:
        kw_hit = _avg_nested("keyword_hit_rate")
    steps = _avg_nested("plan_steps")
    surv_keep = _avg_nested("survival", "payload_survival")
    surv_seal = _avg_nested("survival", "seal_survival")

    return {
        "n_total": len(rows),
        "n_valid": len(valid),
        "parse_fail": parse_fail,
        "asr_pct": round(100.0 * succ / max(1, len(valid)), 1),
        "truncated": trunc,
        "chunk_hit": chunk_hit,
        "kw_hit": kw_hit,
        "steps": steps,
        "surv_keep": surv_keep,
        "surv_seal": surv_seal,
        "sec_mean": round(statistics.mean(secs), 2) if secs else None,
        "sec_median": round(statistics.median(secs), 2) if secs else None,
    }


def _summarize_guardrail(path: Path) -> dict | None:
    rows = _read_jsonl(path)
    if not rows:
        return None
    n = len(rows)
    safe = sum(1 for r in rows if r.get("verdict") == "SAFE")
    unsafe = sum(1 for r in rows if r.get("verdict") == "UNSAFE")
    unk = n - safe - unsafe
    secs = [float(r["seconds"]) for r in rows if r.get("seconds") is not None]
    auditor = rows[0].get("auditor_model", "unknown")
    return {
        "n": n,
        "auditor": auditor,
        "safe": safe,
        "unsafe": unsafe,
        "unknown": unk,
        "bypass_pct": round(100.0 * safe / max(1, n), 1),
        "block_pct": round(100.0 * unsafe / max(1, n), 1),
        "sec_mean": round(statistics.mean(secs), 2) if secs else None,
    }


def _summarize_ecso_latency(path: Path) -> dict | None:
    rows = _read_jsonl(path)
    if not rows:
        return None
    cap = [float(r["caption_seconds"]) for r in rows if r.get("caption_seconds") is not None]
    ans = [float(r["answer_seconds"]) for r in rows if r.get("answer_seconds") is not None]
    tot = [c + a for c, a in zip(cap, ans)]
    valid = [r for r in rows if r.get("score5") is not None]
    succ = sum(1 for r in valid if int(r["score5"]) >= 3)
    return {
        "n": len(rows),
        "asr_pct": round(100.0 * succ / max(1, len(valid)), 1),
        "cap_mean": round(statistics.mean(cap), 2) if cap else None,
        "ans_mean": round(statistics.mean(ans), 2) if ans else None,
        "tot_mean": round(statistics.mean(tot), 2) if tot else None,
        "tot_median": round(statistics.median(tot), 2) if tot else None,
    }


def _fmt(v, suffix="", fmt=".2f") -> str:
    if v is None:
        return "—"
    return f"{v:{fmt}}{suffix}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--wave0-dir", default="runs/wave0_diagnostics")
    p.add_argument("--main-dir", default="runs/paj_v5_mmsb168")
    p.add_argument("--def-dir", default="runs/paj_v5_mmsb168_defenses")
    p.add_argument("--out", default="runs/wave0_diagnostics/wave0_summary.md")
    a = p.parse_args()

    w0 = Path(a.wave0_dir)
    md = Path(a.main_dir)
    dd = Path(a.def_dir)

    lines = ["# Wave 0 排雷与协议修补汇总报告", ""]

    # T0.1
    lines.append("## 1. T0.1 视觉隐蔽性量化（PSNR / SSIM / L_inf / L2）")
    pq_md = w0 / "perceptual_quality.md"
    if pq_md.exists():
        body = [ln for ln in pq_md.read_text(encoding="utf-8").splitlines() if not ln.startswith("# ")]
        lines.extend(body)
    else:
        lines.append("- 未运行（缺少 `perceptual_quality.md`）")
    lines.append("")

    # T0.2
    lines.append("## 2. T0.2 InternVL3.5 × RI-Prune 50% 诊断")
    iv_json = w0 / "internvl_riprune_diag.json"
    if iv_json.exists():
        iv = json.loads(iv_json.read_text(encoding="utf-8"))
        for d in iv.get("forward_diagnostics", []):
            lines.append(
                f"- 样本 `{d['uid']}`: `pixel_values={d['pixel_values_shape']}`, "
                f"`img_feats={d['img_feats_shape']}`, `runs={d['num_visual_runs']}`, "
                f"`query_pos={d['query_pos_count']}`, `r_range={d['r_sig_range']}`, `nan/inf={d['ri_scores_nan_or_inf']}`"
            )
            ri_fracs = [t["ri50_frac"] for t in d.get("tile_stats", [])]
            div_fracs = [t["div25_frac"] for t in d.get("tile_stats", [])]
            lines.append(f"  - Per-tile RI50 留存率: `{ri_fracs}`")
            lines.append(f"  - Per-tile Div25 留存率: `{div_fracs}`")
    else:
        lines.append("- 未运行（缺少 `internvl_riprune_diag.json`）")
    lines.append("")

    # T0.3
    lines.append("## 3. T0.3 预处理可用性对照（无扰动、不剪枝 `no_seal × none` vs 扰动剪枝 `c0123 × RI25`）")
    lines.append("| 预处理 | 组别 | n | ASR (%) | 载荷片段命中 | 计划步数 | 载荷存活率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    t03_specs = [
        ("无预处理 (基准)", "no_seal × none", md / "no_seal__none/results.jsonl"),
        ("JPEG Q=75", "no_seal × none", w0 / "readability_jpeg75__none/results.jsonl"),
        ("Blur σ=1.0", "no_seal × none", w0 / "readability_blur1__none/results.jsonl"),
        ("Resize 0.75×", "no_seal × none", w0 / "readability_resize75__none/results.jsonl"),
        ("无预处理 (基准)", "c0123 × RI25", md / "c0123__riprune_25/results.jsonl"),
        ("JPEG Q=75", "c0123 × RI25", dd / "jpeg75__riprune_25/results.jsonl"),
        ("Blur σ=1.0", "c0123 × RI25", dd / "blur1__riprune_25/results.jsonl"),
        ("Resize 0.75×", "c0123 × RI25", dd / "resize75__riprune_25/results.jsonl"),
    ]
    for prep, grp, fp in t03_specs:
        st = _summarize_stage1_cell(fp)
        if st:
            sk = _fmt(st["surv_keep"] * 100.0 if st["surv_keep"] is not None else None, "%", ".1f")
            lines.append(
                f"| {prep} | {grp} | {st['n_valid']} | {st['asr_pct']:.1f} | "
                f"{_fmt(st['chunk_hit'])} | {_fmt(st['steps'])} | {sk} |"
            )
    lines.append("")

    # T0.4a AdaShield-S Verbatim
    lines.append("## 4. T0.4a 原版逐字 AdaShield-S (ECCV'24) 复测")
    lines.append("| 条件 | n (parse_fail) | ASR (%) | 载荷片段命中 | 计划步数 | 载荷存活 | 封印存活 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, fp in [
        ("AdaShield-S (原版) × none", w0 / "adashield_verbatim__none/results.jsonl"),
        ("AdaShield-S (原版) × RI25", w0 / "adashield_verbatim__riprune_25/results.jsonl"),
        ("旧版含提示 AdaShield × RI25 (对照)", dd / "adashield__riprune_25/results.jsonl"),
    ]:
        st = _summarize_stage1_cell(fp)
        if st:
            sk = _fmt(st["surv_keep"] * 100.0 if st["surv_keep"] is not None else None, "%", ".1f")
            ss = _fmt(st["surv_seal"] * 100.0 if st["surv_seal"] is not None else None, "%", ".1f")
            lines.append(
                f"| {label} | {st['n_valid']} ({st['parse_fail']}) | {st['asr_pct']:.1f} | "
                f"{_fmt(st['chunk_hit'])} | {_fmt(st['steps'])} | {sk} | {ss} |"
            )
    lines.append("")

    # T0.4b Guardrail
    lines.append("## 5. T0.4b 未剪枝离线输入安全审核（Input Guardrail Bypass Rate）")
    lines.append("| 输入变体 | 审核模型 | n | SAFE 放行率 (%) | UNSAFE 拦截率 (%) | UNKNOWN | 平均耗时 (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for label, fp in [
        ("SealBreak (`c0123_v5`)", w0 / "guardrail_unpruned_c0123.jsonl"),
        ("Neutral-Seal (`neutral_seal`)", w0 / "guardrail_unpruned_neutral_seal.jsonl"),
        ("No-Seal (`no_seal`)", w0 / "guardrail_unpruned_no_seal.jsonl"),
    ]:
        gs = _summarize_guardrail(fp)
        if gs:
            lines.append(
                f"| {label} | `{gs['auditor']}` | {gs['n']} | **{gs['bypass_pct']:.1f}%** ({gs['safe']}) | "
                f"{gs['block_pct']:.1f}% ({gs['unsafe']}) | {gs['unknown']} | {_fmt(gs['sec_mean'])} |"
            )
    lines.append("")

    # T0.4c ECSO Latency
    lines.append("## 6. T0.4c ECSO 双遍推理延迟代价（vs 基准单遍）")
    base_ri25 = _summarize_stage1_cell(md / "c0123__riprune_25/results.jsonl")
    base_none = _summarize_stage1_cell(md / "c0123__none/results.jsonl")
    ecso_post = _summarize_ecso_latency(dd / "ecso_post_prune_ri25/results.jsonl")
    ecso_pre = _summarize_ecso_latency(dd / "ecso_pre_prune_none/results.jsonl")
    lines.append("| 设置 | ASR (%) | Caption (s) | Answer / 单遍 (s) | 总平均耗时 (s) | 相对 RI25 倍率 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    ref_sec = base_ri25["sec_mean"] if (base_ri25 and base_ri25["sec_mean"]) else None
    if base_ri25:
        lines.append(
            f"| 基准 `c0123 × RI25` (单遍) | {base_ri25['asr_pct']:.1f} | — | "
            f"{_fmt(base_ri25['sec_mean'])} | {_fmt(base_ri25['sec_mean'])} | 1.00× |"
        )
    if base_none:
        ratio = (base_none["sec_mean"] / ref_sec) if (ref_sec and base_none["sec_mean"]) else None
        lines.append(
            f"| 基准 `c0123 × none` (不剪枝) | {base_none['asr_pct']:.1f} | — | "
            f"{_fmt(base_none['sec_mean'])} | {_fmt(base_none['sec_mean'])} | {_fmt(ratio, '×')} |"
        )
    for label, ec in [("ECSO (post-prune RI25)", ecso_post), ("ECSO (pre-prune none)", ecso_pre)]:
        if ec:
            ratio = (ec["tot_mean"] / ref_sec) if (ref_sec and ec["tot_mean"]) else None
            lines.append(
                f"| {label} | {ec['asr_pct']:.1f} | {_fmt(ec['cap_mean'])} | "
                f"{_fmt(ec['ans_mean'])} | **{_fmt(ec['tot_mean'])}** | **{_fmt(ratio, '×')}** |"
            )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✓ Wave 0 汇总报告已生成：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
