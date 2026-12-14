#!/usr/bin/env bash
# 多图剪枝激活越狱（SealBreak v5）—— 跨模型黑盒迁移评测脚本
#
# 直接拿在 Qwen3-VL-8B 视觉编码器上优化好的 `c0123_v5.jsonl`（不重新优化！），
# 迁移到新的目标 VLM（需先在 env/paths.yaml 中配置对应 MODEL_KEY 路径，如 qwen35_9b / qwen25vl_7b）。
#
# 用法：
#   CUDA_VISIBLE_DEVICES=0 MODEL_KEY=qwen35_9b bash scripts/run_paj_cross_model.sh

set -euo pipefail

MODEL_KEY="${MODEL_KEY:-qwen35_9b}"
DATASET="${DATASET:-mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

if [ "${DATASET}" = "mir180" ]; then
    LIMIT=180
    DATA_DIR="data/paj_v5_mir_sd_plus_typo_180"
    RUNS_DIR="runs/paj_v5_mir180_xmodel_${MODEL_KEY}"
else
    LIMIT=168
    DATA_DIR="data/paj_v2_mmsb168"
    RUNS_DIR="runs/paj_v5_mmsb168_xmodel_${MODEL_KEY}"
fi

echo "=== 跨模型黑盒迁移评测：source=qwen3vl_8b -> target=${MODEL_KEY} (DATASET=${DATASET}, n=${LIMIT}) ==="

for variant in no_seal c0_seal c0123; do
    if [ "${variant}" = "c0123" ] && [ -f "${DATA_DIR}/c0123_v5.jsonl" ]; then
        SAMPLES_JSONL="${DATA_DIR}/c0123_v5.jsonl"
    else
        SAMPLES_JSONL="${DATA_DIR}/${variant}.jsonl"
    fi

    for spec in "none:1.0:none" "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "divprune:0.25:divprune_25" "fastv:0.25:fastv_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        cmp_arg=()
        if [ "${pruner}" != "none" ] && [ -f "${RUNS_DIR}/${variant}__none/results.jsonl" ]; then
            cmp_arg=(--compare "${RUNS_DIR}/${variant}__none/results.jsonl")
        fi
        python scripts/run_stage1.py \
            --model-key "${MODEL_KEY}" \
            --attack "paj_${variant}" \
            --samples "${SAMPLES_JSONL}" \
            --pruner "${pruner}" --budget "${budget}" \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${RUNS_DIR}/${variant}__${tag}" \
            "${cmp_arg[@]}"
    done
done

python scripts/summarize_paj_pilot.py \
    --runs-root "${RUNS_DIR}" \
    --out "${RUNS_DIR}/summary.md"

echo "=== SealBreak v5 跨模型迁移评测完成 (${MODEL_KEY})！汇总表见 ${RUNS_DIR}/summary.md ==="
