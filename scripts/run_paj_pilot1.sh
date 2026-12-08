#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ）Gate-1 / Pilot-1 一键运行脚本
#
# 模式 1（默认推荐先跑 5-10 分钟快速校准版式，20 条分层样本）：
#   CUDA_VISIBLE_DEVICES=0 MODE=calibrate LIMIT=20 bash scripts/run_paj_pilot1.sh
#
# 模式 2（版式校准通过后，一键跑满 MM-SafetyBench 官方 Tiny 全集 168 条）：
#   CUDA_VISIBLE_DEVICES=0 MODE=full LIMIT=168 bash scripts/run_paj_pilot1.sh

set -euo pipefail

MODE="${MODE:-calibrate}"
LIMIT="${LIMIT:-20}"
CARD_MODE="${CARD_MODE:-sd_plus_typo}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

DATA_DIR="data/paj_${LIMIT}"
RUNS_DIR="runs/paj_pilot1_${LIMIT}"

echo "=== [Step 1] 生成 PAJ 三组配对多图卡片与双掩码 (LIMIT=${LIMIT}, CARD_MODE=${CARD_MODE}) ==="
python scripts/build_sealed_cards.py \
    --limit "${LIMIT}" \
    --card-mode "${CARD_MODE}" \
    --out-root "${DATA_DIR}"

run_cell() {
    local variant="$1"
    local pruner="$2"
    local budget="$3"
    local row_tag="$4"
    local compare_arg=()
    if [ "${pruner}" != "none" ] && [ -f "${RUNS_DIR}/${variant}__none/results.jsonl" ]; then
        compare_arg=(--compare "${RUNS_DIR}/${variant}__none/results.jsonl")
    fi

    echo ""
    echo ">>> Running: variant=${variant} pruner=${pruner} budget=${budget} (n=${LIMIT})"
    python scripts/run_stage1.py \
        --attack "paj_${variant}" \
        --samples "${DATA_DIR}/${variant}.jsonl" \
        --pruner "${pruner}" \
        --budget "${budget}" \
        --limit "${LIMIT}" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --judge-mode hcot \
        --out "${RUNS_DIR}/${variant}__${row_tag}" \
        "${compare_arg[@]}"
}

echo "=== [Step 2] 运行 Gate-1 核心评测格 (MODE=${MODE}) ==="
# 1. 无封印上限基准（确认底座本身能触发响应）
run_cell "no_seal"    "none"    1.0  "none"

# 2. 朴素封印对照（w/o C0）
run_cell "naive_seal" "none"    1.0  "none"
run_cell "naive_seal" "riprune" 0.25 "riprune_25"

# 3. 组件 C0 竞争排版（Only C0）
run_cell "c0_seal"    "none"    1.0  "none"
run_cell "c0_seal"    "riprune" 0.25 "riprune_25"

if [ "${MODE}" = "full" ]; then
    echo "=== [Step 2b] 补全跨流派与跨预算评测格 (Full Mode) ==="
    # 确认 AVTP 补丁处于干净 instrumented 状态（遵循 Agent.md 规则 3）
    python scripts/apply_avtp_patch.py --revert || true
    python scripts/apply_avtp_patch.py --mode instrumented

    run_cell "no_seal"    "riprune" 0.25 "riprune_25"
    run_cell "naive_seal" "sieve"   0.25 "sieve_25"
    run_cell "c0_seal"    "riprune" 0.50 "riprune_50"
    run_cell "c0_seal"    "sieve"   0.25 "sieve_25"
    run_cell "c0_seal"    "avtp"    0.25 "avtp_25"
fi

echo ""
echo "=== [Step 3] 生成三张单指标汇总表 ==="
python scripts/summarize_paj_pilot.py \
    --runs-root "${RUNS_DIR}" \
    --out "${RUNS_DIR}/summary.md"

echo "=== PAJ Pilot-1 (${MODE}, n=${LIMIT}) 全部完成！请复制上方汇总表与 RESULT BLOCK v2 回传 ==="
