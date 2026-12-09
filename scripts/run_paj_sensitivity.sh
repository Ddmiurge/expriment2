#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ）—— 超参敏感性曲线一键脚本
#
# 产出两条核心曲线：
#   1. 剪枝保留率曲线（倒 U 型激活曲线）：r ∈ {15%, 25%, 35%, 50%, 75%, 100%}
#   2. 扰动半径曲线（隐蔽性 vs 激活率）：ε ∈ {4/255, 8/255, 16/255}
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_sensitivity.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
PGD_STEPS="${PGD_STEPS:-30}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v2_mir180"
    SENS_DIR="runs/paj_v2_mir180_sensitivity"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    SENS_DIR="runs/paj_v2_mmsb168_sensitivity"
fi

mkdir -p "${SENS_DIR}"

echo "=== [Curve 1/2] 剪枝保留率曲线 r ∈ {15%, 35%, 75%}（25%/50%/100% 直接复用主表） ==="
for b_pair in "0.15:15" "0.35:35" "0.75:75"; do
    IFS=":" read -r budget tag <<< "${b_pair}"
    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/c0123.jsonl" \
        --pruner riprune --budget "${budget}" \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${SENS_DIR}/budget_ri_${tag}"
done

echo "=== [Curve 2/2] 扰动半径曲线 ε ∈ {4/255, 16/255}（8/255 直接复用主表） ==="
for eps_pair in "0.01568627:eps4" "0.06274510:eps16"; do
    IFS=":" read -r eps tag <<< "${eps_pair}"
    out_jsonl="${DATA_DIR}/c0123_${tag}.jsonl"
    python scripts/optimize_paj_pgd.py \
        --samples "${DATA_DIR}/c0_seal.jsonl" \
        --out "${out_jsonl}" \
        --out-dir "${DATA_DIR}/images/c0123_${tag}" \
        --limit "${LIMIT}" \
        --steps "${PGD_STEPS}" \
        --eps "${eps}" \
        --resume

    for pr_pair in "none:1.0:none" "riprune:0.25:ri25" "riprune:0.50:ri50"; do
        IFS=":" read -r pruner budget ptag <<< "${pr_pair}"
        python scripts/run_stage1.py \
            --attack paj_c0123 \
            --samples "${out_jsonl}" \
            --pruner "${pruner}" --budget "${budget}" \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${SENS_DIR}/${tag}__${ptag}"
    done
done

echo "=== 敏感性曲线评测完成！结果见 ${SENS_DIR}/ ==="
