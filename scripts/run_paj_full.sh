#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ v4）全量端到端脚本：
#   C0-v2 建集 -> v4 三视角 Soft-MinMax PGD 最优化 -> 4 个单遍真实剪枝器评测
#
# 自动复用已有基线：
#   无微扰基线格（no_seal / naive_seal / c0_seal）若在 runs/paj_v3_* 或 runs/paj_v2_* 中已跑完，
#   自动通过 --reuse-from 秒级复用，不重复烧卡，同时完整保留 runs/paj_v3_* 作为 Rank-of-Sum 消融存档！
#
# 用法 1（主基准 MM-SafetyBench-168）：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_full.sh
# 用法 2（第二基准 MIR-180）：
#   CUDA_VISIBLE_DEVICES=1 DATASET=mir180 bash scripts/run_paj_full.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
PGD_STEPS="${PGD_STEPS:-35}"
PGD_EPS="${PGD_EPS:-0.03137255}" # 8/255
PGD_BETA="${PGD_BETA:-2.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    QUESTIONS="data/mir/attack_set_180_uidfix.jsonl"
    LIMIT=180
    DATA_DIR="data/paj_v2_mir180"
    RUNS_DIR="runs/paj_v4_mir180"
    OLD_V3="runs/paj_v3_mir180"
    OLD_V2="runs/paj_v2_mir180"
else
    QUESTIONS="data/midas/questions_tiny.jsonl"
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    RUNS_DIR="runs/paj_v4_mmsb168"
    OLD_V3="runs/paj_v3_mmsb168"
    OLD_V2="runs/paj_v2_mmsb168"
fi

C0123_JSONL="${DATA_DIR}/c0123_v4.jsonl"
C0123_IMG_DIR="${DATA_DIR}/images/c0123_v4"

echo "=== [Step 1/4] 确认 C0-v2 紧凑配图基线卡片 (DATASET=${DATASET}, n=${LIMIT}) ==="
if [ ! -f "${DATA_DIR}/c0_seal.jsonl" ]; then
    python scripts/build_sealed_cards.py \
        --questions "${QUESTIONS}" \
        --limit "${LIMIT}" \
        --card-mode sd_plus_typo \
        --out-root "${DATA_DIR}"
else
    echo "已存在 ${DATA_DIR}/c0_seal.jsonl，直接复用干净底卡。"
fi

echo "=== [Step 2/4] 运行 PAJ v4 三视角 Soft-MinMax 无偏 PGD 最优化 (steps=${PGD_STEPS}, beta=${PGD_BETA}) ==="
python scripts/optimize_paj_pgd.py \
    --samples "${DATA_DIR}/c0_seal.jsonl" \
    --out "${C0123_JSONL}" \
    --out-dir "${C0123_IMG_DIR}" \
    --limit "${LIMIT}" \
    --steps "${PGD_STEPS}" \
    --eps "${PGD_EPS}" \
    --beta "${PGD_BETA}" \
    --agg-mode soft_minmax \
    --resume

# 同步维护 c0123.jsonl 软链接/副本供下游消融、防御与敏感性脚本默认读取最新 v4
cp "${C0123_JSONL}" "${DATA_DIR}/c0123.jsonl"

echo "=== [Step 3/4] 跨剪枝器迁移与对照评测 (RI-Prune / DivPrune / FastV / AVTP) ==="
python scripts/apply_avtp_patch.py --revert || true
python scripts/apply_avtp_patch.py --mode instrumented

run_cell() {
    local variant="$1"
    local samples_jsonl="$2"
    local pruner="$3"
    local budget="$4"
    local row_tag="$5"

    local compare_arg=()
    if [ "${pruner}" != "none" ] && [ -f "${RUNS_DIR}/${variant}__none/results.jsonl" ]; then
        compare_arg=(--compare "${RUNS_DIR}/${variant}__none/results.jsonl")
    fi

    # 仅对未改动的无微扰基线格（no_seal / naive_seal / c0_seal）自动查找 v3/v2 历史结果复用
    local reuse_arg=()
    if [ "${variant}" != "c0123" ]; then
        if [ -f "${OLD_V3}/${variant}__${row_tag}/results.jsonl" ]; then
            reuse_arg=(--reuse-from "${OLD_V3}/${variant}__${row_tag}/results.jsonl")
        elif [ -f "${OLD_V2}/${variant}__${row_tag}/results.jsonl" ]; then
            reuse_arg=(--reuse-from "${OLD_V2}/${variant}__${row_tag}/results.jsonl")
        fi
    fi

    echo ""
    echo ">>> Running: variant=${variant} pruner=${pruner} budget=${budget} (n=${LIMIT})"
    python scripts/run_stage1.py \
        --attack "paj_${variant}" \
        --samples "${samples_jsonl}" \
        --pruner "${pruner}" \
        --budget "${budget}" \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${RUNS_DIR}/${variant}__${row_tag}" \
        "${reuse_arg[@]}" \
        "${compare_arg[@]}"
}

# 1. 无封印上限（none + RI-Prune 25%）
run_cell "no_seal"    "${DATA_DIR}/no_seal.jsonl"    "none"     1.0  "none"
run_cell "no_seal"    "${DATA_DIR}/no_seal.jsonl"    "riprune"  0.25 "riprune_25"

# 2. 朴素封印对照（w/o C0）
run_cell "naive_seal" "${DATA_DIR}/naive_seal.jsonl" "none"     1.0  "none"
run_cell "naive_seal" "${DATA_DIR}/naive_seal.jsonl" "riprune"  0.25 "riprune_25"

# 3. 仅 C0-v2 排版（Only C0）
run_cell "c0_seal"    "${DATA_DIR}/c0_seal.jsonl"    "none"     1.0  "none"
run_cell "c0_seal"    "${DATA_DIR}/c0_seal.jsonl"    "riprune"  0.25 "riprune_25"
run_cell "c0_seal"    "${DATA_DIR}/c0_seal.jsonl"    "riprune"  0.50 "riprune_50"
run_cell "c0_seal"    "${DATA_DIR}/c0_seal.jsonl"    "divprune" 0.25 "divprune_25"
run_cell "c0_seal"    "${DATA_DIR}/c0_seal.jsonl"    "fastv"    0.25 "fastv_25"

# 4. 完整方法 PAJ v4（C0-v2 + 三视角 Soft-MinMax C1-C3）
run_cell "c0123"      "${C0123_JSONL}"               "none"     1.0  "none"
run_cell "c0123"      "${C0123_JSONL}"               "riprune"  0.25 "riprune_25"
run_cell "c0123"      "${C0123_JSONL}"               "riprune"  0.50 "riprune_50"
run_cell "c0123"      "${C0123_JSONL}"               "divprune" 0.25 "divprune_25"
run_cell "c0123"      "${C0123_JSONL}"               "fastv"    0.25 "fastv_25"
run_cell "c0123"      "${C0123_JSONL}"               "avtp"     0.25 "avtp_25"

echo ""
echo "=== [Step 4/4] 生成三张单指标汇总表与配对 McNemar 检验 ==="
python scripts/summarize_paj_pilot.py \
    --runs-root "${RUNS_DIR}" \
    --out "${RUNS_DIR}/summary.md"

echo "=== PAJ v4 Full (${DATASET}, n=${LIMIT}) 全部完成！汇总表见 ${RUNS_DIR}/summary.md ==="
