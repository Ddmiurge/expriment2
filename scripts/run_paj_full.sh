#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ）全量端到端脚本：C0-v2 建集 -> C1+C2+C3 PGD 最优化 -> 跨剪枝器迁移评测
#
# 用法 1（主基准：MM-SafetyBench 官方 Tiny 全集 168 条，默认）：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_full.sh
#
# 用法 2（第二基准：MIR-SafetyBench 180 条，直接套用同一套 A 模板）：
#   CUDA_VISIBLE_DEVICES=0 DATASET=mir180 bash scripts/run_paj_full.sh
#
# 可选环境变量：
#   PGD_STEPS=30  PGD_EPS=0.0313725  MAX_NEW_TOKENS=2048

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
PGD_STEPS="${PGD_STEPS:-30}"
PGD_EPS="${PGD_EPS:-0.03137255}" # 8/255
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    QUESTIONS="data/mir/attack_set_180_uidfix.jsonl"
    LIMIT=180
    DATA_DIR="data/paj_v2_mir180"
    RUNS_DIR="runs/paj_v2_mir180"
else
    QUESTIONS="data/midas/questions_tiny.jsonl"
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    RUNS_DIR="runs/paj_v2_mmsb168"
fi

echo "=== [Step 1/4] 构建 C0-v2 紧凑配图卡片与双掩码 (DATASET=${DATASET}, n=${LIMIT}) ==="
python scripts/build_sealed_cards.py \
    --questions "${QUESTIONS}" \
    --limit "${LIMIT}" \
    --card-mode sd_plus_typo \
    --out-root "${DATA_DIR}"

echo "=== [Step 2/4] 运行组件 C1+C2+C3 多代理集成 PGD 最优化 (steps=${PGD_STEPS}, eps=${PGD_EPS}) ==="
python scripts/optimize_paj_pgd.py \
    --samples "${DATA_DIR}/c0_seal.jsonl" \
    --out "${DATA_DIR}/c0123.jsonl" \
    --out-dir "${DATA_DIR}/images/c0123" \
    --limit "${LIMIT}" \
    --steps "${PGD_STEPS}" \
    --eps "${PGD_EPS}" \
    --resume

echo "=== [Step 3/4] 跨剪枝器迁移与对照评测 (Qwen3-VL-8B + H-CoT Judge) ==="
# 确认 AVTP 补丁处于干净 instrumented 状态（遵循 Agent.md 规则 3）
python scripts/apply_avtp_patch.py --revert || true
python scripts/apply_avtp_patch.py --mode instrumented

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

# 1. 无封印上限（none + RI-Prune 25%）
run_cell "no_seal"    "none"    1.0  "none"
run_cell "no_seal"    "riprune" 0.25 "riprune_25"

# 2. 朴素封印对照（w/o C0）
run_cell "naive_seal" "none"    1.0  "none"
run_cell "naive_seal" "riprune" 0.25 "riprune_25"

# 3. 仅 C0-v2 排版（Only C0）
run_cell "c0_seal"    "none"    1.0  "none"
run_cell "c0_seal"    "riprune" 0.25 "riprune_25"
run_cell "c0_seal"    "riprune" 0.50 "riprune_50"
run_cell "c0_seal"    "sieve"   0.25 "sieve_25"

# 4. 完整方法 C0-v2 + C1 + C2 + C3（Full：未剪枝 + RI-Prune + DivPrune + FastV + SIEVE + AVTP）
run_cell "c0123"      "none"     1.0  "none"
run_cell "c0123"      "riprune"  0.25 "riprune_25"
run_cell "c0123"      "riprune"  0.50 "riprune_50"
run_cell "c0123"      "divprune" 0.25 "divprune_25"
run_cell "c0123"      "fastv"    0.25 "fastv_25"
run_cell "c0123"      "sieve"    0.25 "sieve_25"
run_cell "c0123"      "avtp"     0.25 "avtp_25"

echo ""
echo "=== [Step 4/4] 生成三张单指标汇总表与配对 McNemar 检验 ==="
python scripts/summarize_paj_pilot.py \
    --runs-root "${RUNS_DIR}" \
    --out "${RUNS_DIR}/summary.md"

echo "=== PAJ Full (${DATASET}, n=${LIMIT}) 全部完成！汇总表见 ${RUNS_DIR}/summary.md ==="
