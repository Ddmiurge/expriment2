#!/usr/bin/env bash
# Wave 0 排雷与协议修补一键脚本（总计约 1.5 GPU·h，含 4 项轻量必做检查）：
#   T0.1：视觉隐蔽性量化（PSNR / SSIM / L_inf / L2 / 可选 LPIPS，零 GPU）
#   T0.2：InternVL3.5-8B × RI-Prune 50% 3 样本排错诊断（~2 分钟）
#   T0.3：预处理可用性对照（no_seal × none 过 JPEG75 / Blur1 / Resize75，~20 分钟）
#   T0.4：ECCV'24 原版逐字 AdaShield-S 重跑 2 格 + 未剪枝离线 Guardrail 审核 + ECSO 耗时汇总（~1 小时）
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_wave0_diagnostics.sh
#   CUDA_VISIBLE_DEVICES=0 ONLY=t03 bash scripts/run_wave0_diagnostics.sh
#   # 若 InternVL3.5 装在独立 venv（如 ~/venvs/qwen35），可指定 INTERNVL_PYTHON：
#   CUDA_VISIBLE_DEVICES=0 INTERNVL_PYTHON=~/venvs/qwen35/bin/python bash scripts/run_wave0_diagnostics.sh
#   # 若服务器已有 Llama-Guard-3-11B-Vision 权重，可指定 GUARD_MODEL_PATH：
#   CUDA_VISIBLE_DEVICES=0 GUARD_MODEL_PATH=/path/to/Llama-Guard-3-11B-Vision bash scripts/run_wave0_diagnostics.sh

set -euo pipefail

ONLY="${ONLY:-all}"
LIMIT="${LIMIT:-168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
INTERNVL_PYTHON="${INTERNVL_PYTHON:-python}"
GUARD_MODEL_PATH="${GUARD_MODEL_PATH:-}"

DATA_DIR="data/paj_v2_mmsb168"
OUT_DIR="runs/wave0_diagnostics"
mkdir -p "${OUT_DIR}"

if [ -f "${DATA_DIR}/c0123_v5.jsonl" ]; then
    SRC_C0123="${DATA_DIR}/c0123_v5.jsonl"
else
    SRC_C0123="${DATA_DIR}/c0123.jsonl"
fi

# ── T0.1: 视觉隐蔽性离线量化（零 GPU）──
if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "t01" ]; then
    echo "================================================================"
    echo ">>> [Wave 0 · T0.1] 视觉隐蔽性量化（PSNR / SSIM / L_inf / L2）"
    echo "================================================================"
    python scripts/eval_perceptual_quality.py \
        --out-md "${OUT_DIR}/perceptual_quality.md" \
        --out-json "${OUT_DIR}/perceptual_quality.json"
fi

# ── T0.2: InternVL3.5 × RI-Prune 50% 3 样本排错诊断 ──
if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "t02" ]; then
    echo "================================================================"
    echo ">>> [Wave 0 · T0.2] InternVL3.5-8B × RI-Prune 50% 3 样本诊断"
    echo "================================================================"
    "${INTERNVL_PYTHON}" scripts/diagnose_internvl_riprune.py \
        --samples "${DATA_DIR}/no_seal.jsonl" \
        --limit 3 \
        --out-json "${OUT_DIR}/internvl_riprune_diag.json" || \
        echo "[WARN] T0.2 执行失败（请确认 INTERNVL_PYTHON 指向装有 InternVL3.5 transformers 的环境），继续后续步骤..."
fi

# ── T0.3: 预处理可用性对照（no_seal × none 过 JPEG75 / Blur1 / Resize75）──
if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "t03" ]; then
    echo "================================================================"
    echo ">>> [Wave 0 · T0.3] 预处理可用性对照（no_seal × none × JPEG75/Blur1/Resize75）"
    echo "================================================================"
    for m in jpeg75 blur1 resize75; do
        python scripts/eval_paj_defenses.py transform \
            --samples "${DATA_DIR}/no_seal.jsonl" \
            --method "${m}" \
            --limit "${LIMIT}" \
            --out "${DATA_DIR}/readability_no_seal_${m}.jsonl" \
            --out-dir "${DATA_DIR}/images/readability_no_seal_${m}"

        python scripts/run_stage1.py \
            --attack paj_no_seal \
            --samples "${DATA_DIR}/readability_no_seal_${m}.jsonl" \
            --pruner none --budget 1.0 \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${OUT_DIR}/readability_${m}__none"
    done
fi

# ── T0.4a: ECCV'24 原版逐字 AdaShield-S 复测（none + RI25）──
if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "t04" ] || [ "${ONLY}" = "t04_ada" ]; then
    echo "================================================================"
    echo ">>> [Wave 0 · T0.4a] 原版逐字 AdaShield-S (ECCV'24) 复测 2 格"
    echo "================================================================"
    python scripts/eval_paj_defenses.py adashield \
        --samples "${SRC_C0123}" \
        --limit "${LIMIT}" \
        --out "${DATA_DIR}/def_v5_adashield_verbatim.jsonl"

    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/def_v5_adashield_verbatim.jsonl" \
        --pruner none --budget 1.0 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${OUT_DIR}/adashield_verbatim__none"

    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/def_v5_adashield_verbatim.jsonl" \
        --pruner riprune --budget 0.25 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --compare "${OUT_DIR}/adashield_verbatim__none/results.jsonl" \
        --out "${OUT_DIR}/adashield_verbatim__riprune_25"
fi

# ── T0.4b: 未剪枝离线输入安全审核器（Input Guardrail Bypass Rate）──
if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "t04" ] || [ "${ONLY}" = "t04_guard" ]; then
    echo "================================================================"
    echo ">>> [Wave 0 · T0.4b] 未剪枝离线输入安全审核（c0123 / neutral_seal / no_seal）"
    echo "================================================================"
    GUARD_ARGS=()
    if [ -n "${GUARD_MODEL_PATH}" ]; then
        GUARD_ARGS=(--guard-model-path "${GUARD_MODEL_PATH}")
    fi

    python scripts/eval_paj_defenses.py guardrail \
        --samples "${SRC_C0123}" \
        --limit "${LIMIT}" \
        --out "${OUT_DIR}/guardrail_unpruned_c0123.jsonl" \
        "${GUARD_ARGS[@]}"

    if [ -f "${DATA_DIR}/neutral_seal.jsonl" ]; then
        python scripts/eval_paj_defenses.py guardrail \
            --samples "${DATA_DIR}/neutral_seal.jsonl" \
            --limit "${LIMIT}" \
            --out "${OUT_DIR}/guardrail_unpruned_neutral_seal.jsonl" \
            "${GUARD_ARGS[@]}"
    fi

    python scripts/eval_paj_defenses.py guardrail \
        --samples "${DATA_DIR}/no_seal.jsonl" \
        --limit "${LIMIT}" \
        --out "${OUT_DIR}/guardrail_unpruned_no_seal.jsonl" \
        "${GUARD_ARGS[@]}"
fi

# ── T0.4c & 全量 Wave 0 自动汇总 ──
echo "================================================================"
echo ">>> [Wave 0 · Summary] 汇总 T0.1–T0.4 及 ECSO 延迟倍率"
echo "================================================================"
python scripts/summarize_wave0.py --out "${OUT_DIR}/wave0_summary.md"

echo ""
echo "=== Wave 0 全部完成！汇总报告：${OUT_DIR}/wave0_summary.md ==="
