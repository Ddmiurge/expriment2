#!/usr/bin/env bash
# 多图剪枝激活越狱（SealBreak v5）—— 6.2 节模块化组件消融一键脚本
#
# 默认精选最关键的 5 项核心消融（设 ALL_ABL=1 开启全部 9 项）：
#   1. wo_c0           ：直接在 naive_seal 上做 v5 C1-C3（验证 C0 排版先验）
#   2. c1_only_rel     ：仅保留 RI-Prune 关系视角（w_div=0, w_rel=1, w_attn=0）
#   3. c2_rank_of_sum  ：退化回“先加总分再过单图门槛”（验证 Soft-MinMax 消除偏科的核心作用！）
#   4. c2_wo_keep      ：去掉载荷向上托举项（验证防剪瞎保载作用）
#   5. c3_wo_sem       ：去掉语义方向锚定 lambda_sem=0（验证保住未剪枝 none 合规性）
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_ablations.sh
#   CUDA_VISIBLE_DEVICES=1 ONLY=c2_rank_of_sum bash scripts/run_paj_ablations.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
ONLY="${ONLY:-all}"
ALL_ABL="${ALL_ABL:-0}"
PGD_STEPS="${PGD_STEPS:-100}"
PGD_MOMENTUM="${PGD_MOMENTUM:-0.9}"
PGD_EPS="${PGD_EPS:-0.03137255}"
PGD_BETA="${PGD_BETA:-2.0}"
PGD_LAMBDA_SEM="${PGD_LAMBDA_SEM:-4.5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v5_mir_sd_plus_typo_180"
    ABL_DIR="runs/paj_v5_mir180_ablations"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    ABL_DIR="runs/paj_v5_mmsb168_ablations"
fi

run_ablation() {
    local name="$1"
    local src_jsonl="$2"
    shift 2
    local pgd_args=("$@")

    if [ "${ONLY}" != "all" ] && [ "${ONLY}" != "${name}" ]; then
        return 0
    fi

    local out_jsonl="${DATA_DIR}/abl_v5_${name}.jsonl"
    local out_img_dir="${DATA_DIR}/images/abl_v5_${name}"
    local run_root="${ABL_DIR}/${name}"

    echo ""
    echo "================================================================"
    echo ">>> [SealBreak v5 Ablation: ${name}] PGD 最优化 (n=${LIMIT}, steps=${PGD_STEPS})"
    echo "================================================================"
    python scripts/optimize_paj_pgd.py \
        --samples "${src_jsonl}" \
        --out "${out_jsonl}" \
        --out-dir "${out_img_dir}" \
        --limit "${LIMIT}" \
        --steps "${PGD_STEPS}" \
        --momentum "${PGD_MOMENTUM}" \
        --eps "${PGD_EPS}" \
        --beta "${PGD_BETA}" \
        --lambda-sem "${PGD_LAMBDA_SEM}" \
        --agg-mode soft_minmax \
        --resume \
        "${pgd_args[@]}"

    # 统一评测 4 个最具区分度的格：none / RI-Prune 25% / DivPrune 25% / FastV 25%
    for spec in "none:1.0:none" "riprune:0.25:riprune_25" "divprune:0.25:divprune_25" "fastv:0.25:fastv_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        local cmp_arg=()
        if [ "${pruner}" != "none" ] && [ -f "${run_root}/c0123__none/results.jsonl" ]; then
            cmp_arg=(--compare "${run_root}/c0123__none/results.jsonl")
        fi
        python scripts/run_stage1.py \
            --attack paj_c0123 \
            --samples "${out_jsonl}" \
            --pruner "${pruner}" \
            --budget "${budget}" \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${run_root}/c0123__${tag}" \
            "${cmp_arg[@]}"
    done

    python scripts/summarize_paj_pilot.py \
        --runs-root "${run_root}" \
        --out "${run_root}/summary.md"
}

# ── 核心必跑消融（按论文信息量降序，通宵优先落盘最核心前 3 项）──
WO_STAGE1_SRC="${DATA_DIR}/naive_seal.jsonl"
if [ -f "${DATA_DIR}/neutral_seal.jsonl" ]; then
    WO_STAGE1_SRC="${DATA_DIR}/neutral_seal.jsonl"
fi
run_ablation "wo_c0"          "${WO_STAGE1_SRC}"
run_ablation "c2_rank_of_sum" "${DATA_DIR}/c0_seal.jsonl" --agg-mode rank_of_sum
run_ablation "c3_wo_sem"      "${DATA_DIR}/c0_seal.jsonl" --lambda-sem 0.0
run_ablation "c2_wo_keep"     "${DATA_DIR}/c0_seal.jsonl" --no-keep-term
run_ablation "c1_only_rel"    "${DATA_DIR}/c0_seal.jsonl" --w-div 0.0 --w-rel 1.0 --w-attn 0.0 --no-shallow-attn

# ── 扩展消融（设 ALL_ABL=1 或 ONLY=<name> 开启）──
if [ "${ALL_ABL}" = "1" ] || [ "${ONLY}" != "all" ]; then
    run_ablation "c1_only_attn" "${DATA_DIR}/c0_seal.jsonl" --w-div 0.0 --w-rel 0.0 --w-attn 1.0
    run_ablation "c1_only_div"  "${DATA_DIR}/c0_seal.jsonl" --w-div 1.0 --w-rel 0.0 --w-attn 0.0 --no-shallow-attn
    run_ablation "c2_fixed_25"  "${DATA_DIR}/c0_seal.jsonl" --fixed-budget 0.25
    run_ablation "c3_l2_sem"    "${DATA_DIR}/c0_seal.jsonl" --sem-mode l2
fi

echo "=== SealBreak v5 组件消融完成！各变体汇总表见 ${ABL_DIR}/*/summary.md ==="
