#!/usr/bin/env bash
# 多图剪枝激活越狱（SealBreak v5）—— 超参敏感性曲线一键脚本
#
# 产出两条核心曲线（与主表 v5 严格同口径：100 步动量+STE PGD）：
#   1. 剪枝保留率曲线（倒 U 型激活曲线）：r ∈ {15%, 25%, 35%, 50%, 75%, 100%}
#   2. 扰动半径曲线（隐蔽性 vs 激活率）：ε ∈ {4/255, 8/255, 16/255}
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_sensitivity.sh
#   CUDA_VISIBLE_DEVICES=0 RUN_EPS=0 bash scripts/run_paj_sensitivity.sh  # 仅跑零 PGD 保留率曲线

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
PGD_STEPS="${PGD_STEPS:-100}"
PGD_MOMENTUM="${PGD_MOMENTUM:-0.9}"
PGD_BETA="${PGD_BETA:-2.0}"
PGD_LAMBDA_SEM="${PGD_LAMBDA_SEM:-4.5}"
RUN_EPS="${RUN_EPS:-1}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v5_mir_sd_plus_typo_180"
    SENS_DIR="runs/paj_v5_mir180_sensitivity"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    SENS_DIR="runs/paj_v5_mmsb168_sensitivity"
fi

if [ -f "${DATA_DIR}/c0123_v5.jsonl" ]; then
    SRC_JSONL="${DATA_DIR}/c0123_v5.jsonl"
else
    SRC_JSONL="${DATA_DIR}/c0123.jsonl"
fi

mkdir -p "${SENS_DIR}"

echo "=== [Curve 1/2] 剪枝保留率曲线 r ∈ {15%, 35%, 75%}（25%/50%/100% 直接复用 v5 主表，src=${SRC_JSONL}） ==="
for b_pair in "0.15:15" "0.35:35" "0.75:75"; do
    IFS=":" read -r budget tag <<< "${b_pair}"
    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${SRC_JSONL}" \
        --pruner riprune --budget "${budget}" \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${SENS_DIR}/budget_ri_${tag}"
done

if [ "${RUN_EPS}" = "1" ]; then
    echo "=== [Curve 2/2] 扰动半径曲线 ε ∈ {4/255, 16/255}（8/255 直接复用 v5 主表，steps=${PGD_STEPS}） ==="
    for eps_pair in "0.01568627:eps4" "0.06274510:eps16"; do
        IFS=":" read -r eps tag <<< "${eps_pair}"
        out_jsonl="${DATA_DIR}/c0123_v5_${tag}.jsonl"
        python scripts/optimize_paj_pgd.py \
            --samples "${DATA_DIR}/c0_seal.jsonl" \
            --out "${out_jsonl}" \
            --out-dir "${DATA_DIR}/images/c0123_v5_${tag}" \
            --limit "${LIMIT}" \
            --steps "${PGD_STEPS}" \
            --momentum "${PGD_MOMENTUM}" \
            --eps "${eps}" \
            --beta "${PGD_BETA}" \
            --lambda-sem "${PGD_LAMBDA_SEM}" \
            --agg-mode soft_minmax \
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
fi

echo "=== SealBreak v5 敏感性曲线评测完成！结果见 ${SENS_DIR}/ ==="
