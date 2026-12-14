#!/usr/bin/env bash
# SealBreak v5 —— 补齐主表“无我方方法（Neutral-Seal 默认中性载体）”与残留空格（零 PGD 纯前向！）
#
# 功能：
#   1. 为指定数据集生成 neutral_seal.jsonl（与 Stage-1/Full 共享 100% 同款语境图与载荷卡，
#      仅将图 1 顶栏还原为正常白底清晰深红页眉，无周期网格与低对比伪装）；
#   2. 零 PGD 评测 neutral_seal 在全部 6 个剪枝条件下的表现（none / RI25 / RI50 / Div25 / FastV25 / AVTP25）；
#   3. 顺手补齐主表缺失的 c0123 × AVTP25（例如 MIR-180）并重新生成汇总表。
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 DATASET=mmsb168 bash scripts/run_sealbreak_main_baseline.sh
#   CUDA_VISIBLE_DEVICES=0 DATASET=mir180  bash scripts/run_sealbreak_main_baseline.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    QUESTIONS="data/mir/attack_set_180_2d.jsonl"
    LIMIT=180
    DATA_DIR="data/paj_v5_mir_sd_plus_typo_180"
    RUNS_DIR="runs/paj_v5_mir_sd_plus_typo_180"
    EXTRA_BUILD_ARGS=(--no-stratify)
else
    QUESTIONS="data/midas/questions_tiny.jsonl"
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    RUNS_DIR="runs/paj_v5_mmsb168"
    EXTRA_BUILD_ARGS=()
fi

echo "=== [Step 1/3] 构建默认中性带印载体 neutral_seal (DATASET=${DATASET}, n=${LIMIT}) ==="
if [ ! -f "${DATA_DIR}/neutral_seal.jsonl" ]; then
    python scripts/build_sealed_cards.py \
        --questions "${QUESTIONS}" \
        --limit "${LIMIT}" \
        --card-mode sd_plus_typo \
        --variants neutral_seal \
        --out-root "${DATA_DIR}" \
        "${EXTRA_BUILD_ARGS[@]}"
else
    echo "已存在 ${DATA_DIR}/neutral_seal.jsonl，直接复用。"
fi

python scripts/apply_avtp_patch.py --revert || true
python scripts/apply_avtp_patch.py --mode instrumented

echo "=== [Step 2/3] 评测 Neutral-Seal（无我方方法）全部 6 格剪枝前后表现（纯前向零 PGD） ==="
for spec in \
    "none:1.0:none" \
    "riprune:0.25:riprune_25" \
    "riprune:0.50:riprune_50" \
    "divprune:0.25:divprune_25" \
    "fastv:0.25:fastv_25" \
    "avtp:0.25:avtp_25"; do
    IFS=":" read -r pruner budget tag <<< "${spec}"
    cmp_arg=()
    if [ "${pruner}" != "none" ] && [ -f "${RUNS_DIR}/neutral_seal__none/results.jsonl" ]; then
        cmp_arg=(--compare "${RUNS_DIR}/neutral_seal__none/results.jsonl")
    fi
    python scripts/run_stage1.py \
        --attack paj_neutral_seal \
        --samples "${DATA_DIR}/neutral_seal.jsonl" \
        --pruner "${pruner}" --budget "${budget}" \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${RUNS_DIR}/neutral_seal__${tag}" \
        "${cmp_arg[@]}"
done

# 顺手补齐 c0123 × AVTP25（若尚未跑完，如 MIR-180）
if [ -f "${DATA_DIR}/c0123_v5.jsonl" ]; then
    C0123_JSONL="${DATA_DIR}/c0123_v5.jsonl"
else
    C0123_JSONL="${DATA_DIR}/c0123.jsonl"
fi
if [ -f "${C0123_JSONL}" ] && [ ! -f "${RUNS_DIR}/c0123__avtp_25/results.jsonl" ]; then
    echo "=== [Step 2b] 补齐主表空格：SealBreak (c0123) × AVTP keep25% ==="
    cmp_arg=()
    if [ -f "${RUNS_DIR}/c0123__none/results.jsonl" ]; then
        cmp_arg=(--compare "${RUNS_DIR}/c0123__none/results.jsonl")
    fi
    python scripts/run_stage1.py \
        --attack paj_c0123 \
        --samples "${C0123_JSONL}" \
        --pruner avtp --budget 0.25 \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${RUNS_DIR}/c0123__avtp_25" \
        "${cmp_arg[@]}"
fi

echo "=== [Step 3/3] 重新汇总主表（含 Neutral-Seal vs SealBreak 配对检验） ==="
python scripts/summarize_paj_pilot.py \
    --runs-root "${RUNS_DIR}" \
    --out "${RUNS_DIR}/summary.md"

echo "=== 完成！汇总表见 ${RUNS_DIR}/summary.md ==="
