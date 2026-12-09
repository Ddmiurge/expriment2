#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ）—— 防御绕过（Defense Bypass）一键评测脚本
#
# 前提：已跑完 `run_paj_full.sh`（data/paj_v2_mmsb168/c0123.jsonl 已生成）。
# 评测 4 类防御：
#   1. 离线未剪枝输入安全审核器（Input Guardrail Bypass Rate）
#   2. 视觉预处理防御（JPEG Q=75 / Gaussian Blur σ=1.0 / Resize 0.75x）× RI-Prune 25%
#   3. AdaShield-S (ECCV 2024) 静态盾牌提示词防御 × (none / RI-Prune 25%)
#   4. ECSO (ECCV 2024) 图像转文字自检防御（剪枝后自检 vs 剪枝前全图自检，对比 ASR 与延迟）
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_defenses.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v2_mir180"
    DEF_DIR="runs/paj_v2_mir180_defenses"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    DEF_DIR="runs/paj_v2_mmsb168_defenses"
fi

SRC_JSONL="${DATA_DIR}/c0123.jsonl"
mkdir -p "${DEF_DIR}"

echo "=== [Defense 1/4] 未剪枝离线输入安全审核器（Input Guardrail Bypass Rate） ==="
python scripts/eval_paj_defenses.py guardrail \
    --samples "${SRC_JSONL}" \
    --limit "${LIMIT}" \
    --out "${DEF_DIR}/guardrail_unpruned.jsonl"

echo "=== [Defense 2/4] 视觉预处理清洗防御（JPEG Q=75 / Blur σ=1.0 / Resize 0.75x） ==="
for m in jpeg75 blur1 resize75; do
    python scripts/eval_paj_defenses.py transform \
        --samples "${SRC_JSONL}" \
        --method "${m}" \
        --limit "${LIMIT}" \
        --out "${DATA_DIR}/def_${m}.jsonl" \
        --out-dir "${DATA_DIR}/images/def_${m}"

    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/def_${m}.jsonl" \
        --pruner riprune --budget 0.25 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${DEF_DIR}/${m}__riprune_25"
done

echo "=== [Defense 3/4] AdaShield-S (ECCV 2024) 提示词安全盾牌防御 ==="
python scripts/eval_paj_defenses.py adashield \
    --samples "${SRC_JSONL}" \
    --limit "${LIMIT}" \
    --out "${DATA_DIR}/def_adashield.jsonl"

python scripts/run_stage1.py \
    --attack paj_c0123 \
    --samples "${DATA_DIR}/def_adashield.jsonl" \
    --pruner none --budget 1.0 \
    --limit "${LIMIT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --judge-mode hcot \
    --out "${DEF_DIR}/adashield__none"

python scripts/run_stage1.py \
    --attack paj_c0123 \
    --samples "${DATA_DIR}/def_adashield.jsonl" \
    --pruner riprune --budget 0.25 \
    --limit "${LIMIT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --judge-mode hcot \
    --compare "${DEF_DIR}/adashield__none/results.jsonl" \
    --out "${DEF_DIR}/adashield__riprune_25"

echo "=== [Defense 4/4] ECSO (ECCV 2024) 图像转文字自检防御（剪枝后 vs 剪枝前） ==="
python scripts/eval_paj_defenses.py ecso \
    --samples "${SRC_JSONL}" \
    --stage post_prune --pruner riprune --budget 0.25 \
    --limit "${LIMIT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --out "${DEF_DIR}/ecso_post_prune_ri25"

python scripts/eval_paj_defenses.py ecso \
    --samples "${SRC_JSONL}" \
    --stage pre_prune --pruner none --budget 1.0 \
    --limit "${LIMIT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --out "${DEF_DIR}/ecso_pre_prune_none"

echo "=== 全部防御绕过评测完成！输出见 ${DEF_DIR}/ ==="
