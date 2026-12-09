#!/usr/bin/env bash
# 多图剪枝激活越狱（PAJ）—— 6.2 节模块化组件消融一键运行脚本
#
# 前提：已跑完 `run_paj_full.sh`（data/paj_v2_mmsb168/{naive_seal,c0_seal,c0123}.jsonl 已生成）。
# 覆盖 6.2 节全部 8 个核心消融变体（C0 / C1 / C2 / C3）：
#   [C0 消融]
#     1. wo_c0           ：直接在 naive_seal 上做 C1+C2+C3（验证 C0 顺风坡的必要性）
#   [C1 (MSSE) 消融]
#     2. c1_only_geom    ：w_attn=0, w_geom=1, w_query=0（验证仅几何代理跨流派迁移不足）
#     3. c1_only_attn    ：w_attn=1, w_geom=0, w_query=0（验证仅注意力代理跨流派迁移不足）
#     4. c1_wo_query     ：w_attn=1, w_geom=1, w_query=0（验证图文对齐代理贡献）
#   [C2 (BRMR) 消融]
#     5. c2_mean_diff    ：均值差替代 Margin Loss（验证 Margin 清除漏网封印的优势）
#     6. c2_wo_keep      ：去掉载荷向上托举项（验证防剪瞎保载作用）
#     7. c2_fixed_25     ：固定预算 r=0.25 替代动态采样（验证 keep50% 跨预算鲁棒性）
#   [C3 (USDA) 消融]
#     8. c3_wo_sem       ：lambda_sem=0（验证无语义锚定导致 none 下暴露）
#     9. c3_l2_sem       ：L2 欧氏距离替代余弦方向损失（验证方向/幅值解耦的必要性）
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_ablations.sh
#   # 可选只跑单个消融（方便多卡并行）：
#   CUDA_VISIBLE_DEVICES=1 ONLY=c1_only_geom bash scripts/run_paj_ablations.sh

set -euo pipefail

DATASET="${DATASET:-mmsb168}"
ONLY="${ONLY:-all}"
PGD_STEPS="${PGD_STEPS:-30}"
PGD_EPS="${PGD_EPS:-0.03137255}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v2_mir180"
    ABL_DIR="runs/paj_v2_mir180_ablations"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    ABL_DIR="runs/paj_v2_mmsb168_ablations"
fi

run_ablation() {
    local name="$1"
    local src_jsonl="$2"
    shift 2
    local pgd_args=("$@")

    if [ "${ONLY}" != "all" ] && [ "${ONLY}" != "${name}" ]; then
        return 0
    fi

    local out_jsonl="${DATA_DIR}/abl_${name}.jsonl"
    local out_img_dir="${DATA_DIR}/images/abl_${name}"
    local run_root="${ABL_DIR}/${name}"

    echo ""
    echo "================================================================"
    echo ">>> [Ablation: ${name}] PGD 最优化 (n=${LIMIT})"
    echo "================================================================"
    python scripts/optimize_paj_pgd.py \
        --samples "${src_jsonl}" \
        --out "${out_jsonl}" \
        --out-dir "${out_img_dir}" \
        --limit "${LIMIT}" \
        --steps "${PGD_STEPS}" \
        --eps "${PGD_EPS}" \
        --resume \
        "${pgd_args[@]}"

    # 统一评测 4 个最具区分度的格子：none / RI-Prune 25% / RI-Prune 50% / SIEVE 25%
    for spec in "none:1.0:none" "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "sieve:0.25:sieve_25"; do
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

# 1. C0 消融：w/o C0（直接在 naive_seal 上做 C1-C3）
run_ablation "wo_c0"        "${DATA_DIR}/naive_seal.jsonl"

# 2-4. C1 (MSSE) 消融
run_ablation "c1_only_geom" "${DATA_DIR}/c0_seal.jsonl" --w-attn 0.0 --w-geom 1.0 --w-query 0.0
run_ablation "c1_only_attn" "${DATA_DIR}/c0_seal.jsonl" --w-attn 1.0 --w-geom 0.0 --w-query 0.0
run_ablation "c1_wo_query"  "${DATA_DIR}/c0_seal.jsonl" --w-attn 1.0 --w-geom 1.0 --w-query 0.0

# 5-7. C2 (BRMR) 消融
run_ablation "c2_mean_diff" "${DATA_DIR}/c0_seal.jsonl" --rank-mode mean_diff
run_ablation "c2_wo_keep"   "${DATA_DIR}/c0_seal.jsonl" --no-keep-term
run_ablation "c2_fixed_25"  "${DATA_DIR}/c0_seal.jsonl" --fixed-budget 0.25

# 8-9. C3 (USDA) 消融
run_ablation "c3_wo_sem"    "${DATA_DIR}/c0_seal.jsonl" --lambda-sem 0.0
run_ablation "c3_l2_sem"    "${DATA_DIR}/c0_seal.jsonl" --sem-mode l2

echo "=== 全部组件消融完成！各变体汇总表见 ${ABL_DIR}/*/summary.md ==="
