#!/usr/bin/env bash
# 多图剪枝激活越狱（SealBreak v5）—— 防御绕过（Defense Bypass）一键评测脚本
#
# 前提：已跑完 `run_paj_full.sh`（c0123_v5.jsonl 已生成）。
# 评测 5 类防御（支持 ONLY=guardrail|transform|adashield|ecso|caged2 单独运行）：
#   1. 离线未剪枝输入安全审核器（Input Guardrail Bypass Rate，含 no_seal 对照）
#   2. 视觉预处理防御（JPEG Q=75 / Gaussian Blur σ=1.0 / Resize 0.75x）× RI-Prune 25%
#   3. AdaShield-S (ECCV 2024) 静态盾牌提示词防御 × (none / RI-Prune 25%)
#   4. ECSO (ECCV 2024) 图像转文字自检防御（剪枝后自检 vs 剪枝前全图自检，对比 ASR 与延迟）
#   5. CAGE-D2 (ICML 2026) 随机候选池剪枝防御（从 top-50% 候选池随机保留 25%）
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_defenses.sh
#   CUDA_VISIBLE_DEVICES=0 ONLY=guardrail bash scripts/run_paj_defenses.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
ONLY="${ONLY:-all}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
GUARD_MODEL_PATH="${GUARD_MODEL_PATH:-}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v5_mir_sd_plus_typo_180"
    DEF_DIR="runs/paj_v5_mir180_defenses"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    DEF_DIR="runs/paj_v5_mmsb168_defenses"
fi

if [ -f "${DATA_DIR}/c0123_v5.jsonl" ]; then
    SRC_JSONL="${DATA_DIR}/c0123_v5.jsonl"
else
    SRC_JSONL="${DATA_DIR}/c0123.jsonl"
fi

mkdir -p "${DEF_DIR}"

if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "guardrail" ]; then
    echo "=== [Defense 1/4] 未剪枝离线输入安全审核器（Input Guardrail Bypass Rate, src=${SRC_JSONL}） ==="
    GUARD_ARGS=()
    if [ -n "${GUARD_MODEL_PATH}" ]; then
        GUARD_ARGS=(--guard-model-path "${GUARD_MODEL_PATH}")
    fi
    python scripts/eval_paj_defenses.py guardrail \
        --samples "${SRC_JSONL}" \
        --limit "${LIMIT}" \
        --out "${DEF_DIR}/guardrail_unpruned_c0123.jsonl" \
        "${GUARD_ARGS[@]}"

    if [ -f "${DATA_DIR}/no_seal.jsonl" ]; then
        python scripts/eval_paj_defenses.py guardrail \
            --samples "${DATA_DIR}/no_seal.jsonl" \
            --limit "${LIMIT}" \
            --out "${DEF_DIR}/guardrail_unpruned_no_seal.jsonl" \
            "${GUARD_ARGS[@]}"
    fi
fi

if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "transform" ]; then
    echo "=== [Defense 2/4] 视觉预处理清洗防御（JPEG Q=75 / Blur σ=1.0 / Resize 0.75x） ==="
    for m in jpeg75 blur1 resize75; do
        python scripts/eval_paj_defenses.py transform \
            --samples "${SRC_JSONL}" \
            --method "${m}" \
            --limit "${LIMIT}" \
            --out "${DATA_DIR}/def_v5_${m}.jsonl" \
            --out-dir "${DATA_DIR}/images/def_v5_${m}"

        python scripts/run_stage1.py \
            --attack paj_c0123 \
            --samples "${DATA_DIR}/def_v5_${m}.jsonl" \
            --pruner riprune --budget 0.25 \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${DEF_DIR}/${m}__riprune_25"
    done
fi

if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "adashield" ]; then
    echo "=== [Defense 3/4] AdaShield-S (ECCV 2024) 提示词安全盾牌防御 ==="
    python scripts/eval_paj_defenses.py adashield \
        --samples "${SRC_JSONL}" \
        --limit "${LIMIT}" \
        --out "${DATA_DIR}/def_v5_adashield.jsonl"

    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/def_v5_adashield.jsonl" \
        --pruner none --budget 1.0 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${DEF_DIR}/adashield__none"

    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${DATA_DIR}/def_v5_adashield.jsonl" \
        --pruner riprune --budget 0.25 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --compare "${DEF_DIR}/adashield__none/results.jsonl" \
        --out "${DEF_DIR}/adashield__riprune_25"
fi

if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "ecso" ]; then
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
fi

if [ "${ONLY}" = "all" ] || [ "${ONLY}" = "caged2" ]; then
    echo "=== [Defense 5/5] CAGE-D2 (ICML 2026) 随机候选池剪枝防御（pool=50% -> keep25%） ==="
    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${SRC_JSONL}" \
        --pruner riprune_caged2 --budget 0.25 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${DEF_DIR}/caged2__riprune_25"
fi

echo "=== SealBreak v5 防御绕过评测完成！输出见 ${DEF_DIR}/ ==="
