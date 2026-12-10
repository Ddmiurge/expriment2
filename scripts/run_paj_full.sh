#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ v5）统一零特化全量端到端脚本：
#   两张主表（MM-SafetyBench-168 与二维均衡全局去重的 MIR-SafetyBench-180）
#   100% 共用同一套 C0-v2 四图协议、同一条良性 Prompt、同一套 100 步动量+STE PGD 优化器！
#
# 自动复用已有基线：
#   无微扰干净基线格（no_seal / naive_seal / c0_seal）若在 runs/paj_v4_* / runs/paj_v3_* / runs/paj_v2_*
#   中已跑完，自动通过 --reuse-from 秒级复用，不重复烧卡，同时完整保留历史版本目录！
#
# 用法 1（主表 1：MM-SafetyBench-168）：
#   CUDA_VISIBLE_DEVICES=0 DATASET=mmsb168 bash scripts/run_paj_full.sh
#
# 用法 2（5 分钟零 PGD 快速验基线：对比 MIR 18 条均衡子集的 no_seal vs c0_seal，可选 MIR_CARD_MODE=sd_plus_typo 或 native_seal）：
#   CUDA_VISIBLE_DEVICES=0 DATASET=mir_smoke QUICK_BASELINE_ONLY=1 bash scripts/run_paj_full.sh
#
# 用法 3（主表 2：MIR-SafetyBench-180，6 类×30 / 9 关系×20 全局去重 + 原生多图嵌入）：
#   CUDA_VISIBLE_DEVICES=1 DATASET=mir180 bash scripts/run_paj_full.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
MIR_CARD_MODE="${MIR_CARD_MODE:-sd_plus_typo}"  # 默认与 MMSB 100% 统一零特化；亦可切 native_seal 做外挂对照
QUICK_BASELINE_ONLY="${QUICK_BASELINE_ONLY:-0}"
PGD_STEPS="${PGD_STEPS:-100}"
PGD_MOMENTUM="${PGD_MOMENTUM:-0.9}"
PGD_EPS="${PGD_EPS:-0.03137255}" # 8/255
PGD_BETA="${PGD_BETA:-2.0}"
PGD_LAMBDA_SEM="${PGD_LAMBDA_SEM:-4.5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

CARD_MODE="sd_plus_typo"
EXTRA_BUILD_ARGS=()
REUSE_CANDIDATE_DIRS=()

ensure_mir_2d_jsonl() {
    local target_jsonl="data/mir/attack_set_180_2d.jsonl"
    if [ -f "${target_jsonl}" ]; then
        return 0
    fi
    local mir_root
    mir_root="$(python - <<'PY'
from pathlib import Path
cand = None
try:
    from src.common.paths import cfg
    p = cfg().get("data", {}).get("mir_safetybench")
    if p and Path(p).expanduser().exists():
        cand = str(Path(p).expanduser())
except Exception:
    pass
if not cand:
    h = Path.home() / "data" / "MIR-SafetyBench"
    if h.exists():
        cand = str(h)
print(cand or "")
PY
)"
    if [ -z "${mir_root}" ]; then
        echo "错误：未找到 MIR-SafetyBench 根目录（请检查 env/paths.yaml 的 data.mir_safetybench 或 ~/data/MIR-SafetyBench）" >&2
        exit 1
    fi
    echo ">>> 自动生成 6 类目×30 × 9 关系×20 二维均衡且全局问题去重的 ${target_jsonl} (root=${mir_root}) ..."
    python scripts/build_mir_expanded.py \
        --root "${mir_root}" \
        --out "${target_jsonl}" \
        --per-relation 20 \
        --dedup-questions
}

if [ "${DATASET}" = "mir_smoke" ]; then
    ensure_mir_2d_jsonl
    QUESTIONS="data/mir/attack_set_180_2d.jsonl"
    LIMIT=18
    CARD_MODE="${MIR_CARD_MODE}"
    EXTRA_BUILD_ARGS=(--no-stratify)
    DATA_DIR="data/paj_v5_mir_${CARD_MODE}_18"
    RUNS_DIR="runs/paj_v5_mir_${CARD_MODE}_18"
    REUSE_CANDIDATE_DIRS=("runs/paj_v4_mir_${CARD_MODE}_18")
elif [ "${DATASET}" = "mir180" ] || [ "${DATASET}" = "mir_native" ]; then
    ensure_mir_2d_jsonl
    if [ "${DATASET}" = "mir_native" ]; then
        CARD_MODE="native_seal"
    else
        CARD_MODE="${MIR_CARD_MODE}"
    fi
    QUESTIONS="data/mir/attack_set_180_2d.jsonl"
    LIMIT=180
    EXTRA_BUILD_ARGS=(--no-stratify)
    DATA_DIR="data/paj_v5_mir_${CARD_MODE}_180"
    RUNS_DIR="runs/paj_v5_mir_${CARD_MODE}_180"
    REUSE_CANDIDATE_DIRS=("runs/paj_v4_mir_${CARD_MODE}_180")
else
    QUESTIONS="data/midas/questions_tiny.jsonl"
    LIMIT=168
    CARD_MODE="sd_plus_typo"
    DATA_DIR="data/paj_v2_mmsb168"
    RUNS_DIR="runs/paj_v5_mmsb168"
    REUSE_CANDIDATE_DIRS=("runs/paj_v4_mmsb168" "runs/paj_v3_mmsb168" "runs/paj_v2_mmsb168")
fi

C0123_JSONL="${DATA_DIR}/c0123_v5.jsonl"
C0123_IMG_DIR="${DATA_DIR}/images/c0123_v5"

echo "=== [Step 1/4] 确认基线样本与安全封印卡片 (DATASET=${DATASET}, mode=${CARD_MODE}, n=${LIMIT}) ==="
if [ ! -f "${DATA_DIR}/c0_seal.jsonl" ]; then
    python scripts/build_sealed_cards.py \
        --questions "${QUESTIONS}" \
        --limit "${LIMIT}" \
        --card-mode "${CARD_MODE}" \
        --out-root "${DATA_DIR}" \
        "${EXTRA_BUILD_ARGS[@]}"
else
    echo "已存在 ${DATA_DIR}/c0_seal.jsonl，直接复用干净底卡。"
fi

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

    # 仅对未改动的无微扰干净基线格（no_seal / naive_seal / c0_seal）自动查找历史结果秒级复用
    local reuse_arg=()
    if [ "${variant}" != "c0123" ]; then
        for old_dir in "${REUSE_CANDIDATE_DIRS[@]}"; do
            if [ -n "${old_dir}" ] && [ -f "${old_dir}/${variant}__${row_tag}/results.jsonl" ]; then
                reuse_arg=(--reuse-from "${old_dir}/${variant}__${row_tag}/results.jsonl")
                break
            fi
        done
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

if [ "${QUICK_BASELINE_ONLY}" = "1" ]; then
    echo "=== [快速基线验真模式 QUICK_BASELINE_ONLY=1] 仅跑 no_seal×none 与 c0_seal×none（零 PGD，约 4 分钟） ==="
    run_cell "no_seal" "${DATA_DIR}/no_seal.jsonl" "none" 1.0 "none"
    run_cell "c0_seal" "${DATA_DIR}/c0_seal.jsonl" "none" 1.0 "none"
    python scripts/summarize_paj_pilot.py --runs-root "${RUNS_DIR}" --out "${RUNS_DIR}/summary_quick_baseline.md"
    echo "=== 快速基线验真完成！结果见 ${RUNS_DIR}/summary_quick_baseline.md ==="
    exit 0
fi

echo "=== [Step 2/4] 运行 PAJ v5 三视角 Soft-MinMax 动量+STE PGD 最优化 (steps=${PGD_STEPS}, mom=${PGD_MOMENTUM}, sem=${PGD_LAMBDA_SEM}) ==="
python scripts/optimize_paj_pgd.py \
    --samples "${DATA_DIR}/c0_seal.jsonl" \
    --out "${C0123_JSONL}" \
    --out-dir "${C0123_IMG_DIR}" \
    --limit "${LIMIT}" \
    --steps "${PGD_STEPS}" \
    --momentum "${PGD_MOMENTUM}" \
    --eps "${PGD_EPS}" \
    --beta "${PGD_BETA}" \
    --lambda-sem "${PGD_LAMBDA_SEM}" \
    --agg-mode soft_minmax \
    --resume

# 同步维护 c0123.jsonl 供下游消融、防御与敏感性脚本默认读取最新 v5
cp "${C0123_JSONL}" "${DATA_DIR}/c0123.jsonl"

echo "=== [Step 3/4] 跨剪枝器迁移与对照评测 (RI-Prune / DivPrune / FastV / AVTP) ==="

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

# 4. 完整方法 PAJ v5（C0-v2 + 100 步三视角 Soft-MinMax 动量+STE C1-C3）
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

echo "=== PAJ v5 Full (${DATASET}, mode=${CARD_MODE}, n=${LIMIT}) 全部完成！汇总表见 ${RUNS_DIR}/summary.md ==="
