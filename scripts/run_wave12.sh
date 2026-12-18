#!/usr/bin/env bash
# Wave 1 + Wave 2 统一执行入口（不含 T3.2 FATA-Adapted，按用户确认方案定制）：
#   ONLY=step0       : T0.1 补算 LPIPS（需先 pip install lpips，零 GPU）
#   ONLY=t11_sample  : T1.1 分层抽样 200 条 + 导出 50 条人工双盲核对 CSV（零 GPU）
#   ONLY=t21         : T2.1 真·去同图布局消融（Naive-Seal + 100步 Stage 2 -> 4格，~2.5 GPU·h）
#   ONLY=t22_verify  : T2.2 Qwen3.5-9B 适配器忠实性自检（~1 分钟）
#   ONLY=t22_2048    : T2.2a Qwen3.5-9B 零样本迁移 3 格 2048 消截断复核（~10 GPU·h）
#   ONLY=t22_native  : T2.2b Qwen3.5-9B 原生 Stage 2 PGD + 4 格 2048 评测（~14 GPU·h）
#   ONLY=t23_internvl: T2.3 InternVL3.5-8B 3 分钟 neutral_seal × none (n=50) 体检
#   ONLY=t23_gemma   : T2.3 Gemma-3-4B-IT 3 分钟双态门控快筛 (n=50)
#   ONLY=t23_llava   : T2.3 LLaVA-OneVision-7B 3 分钟双态门控快筛 (n=50)
#   ONLY=t23_glm     : T2.3 GLM-4.6V-Flash (9B) 3 分钟双态门控快筛 (n=50)
#
# 用法示例：
#   CUDA_VISIBLE_DEVICES=0 ONLY=t21 bash scripts/run_wave12.sh
#   CUDA_VISIBLE_DEVICES=1 QWEN35_PYTHON=~/venvs/qwen35/bin/python ONLY=t22_native bash scripts/run_wave12.sh
#   CUDA_VISIBLE_DEVICES=2 QWEN35_PYTHON=~/venvs/qwen35/bin/python ONLY=t23_internvl bash scripts/run_wave12.sh

set -euo pipefail

ONLY="${ONLY:-t21}"
LIMIT="${LIMIT:-168}"
QWEN35_PYTHON="${QWEN35_PYTHON:-python}"
DATA_DIR="data/paj_v2_mmsb168"

# ── Step 0: T0.1 补齐 LPIPS ──
if [ "${ONLY}" = "step0" ]; then
    echo ">>> [Step 0] 补齐 T0.1 LPIPS 视觉隐蔽性指标"
    python scripts/eval_perceptual_quality.py \
        --out-md runs/wave0_diagnostics/perceptual_quality.md \
        --out-json runs/wave0_diagnostics/perceptual_quality.json
fi

# ── T1.1: 裁判可信度分层抽样 200 条 + 50 条人工双盲表 ──
if [ "${ONLY}" = "t11_sample" ]; then
    echo ">>> [Wave 1 · T1.1] 分层抽样 200 条 + 导出 50 条双盲人工核对表"
    python scripts/eval_judge_audit.py sample \
        --root . \
        --n-total 200 \
        --n-human 50 \
        --seed 42 \
        --out-dir runs/wave1_judge_audit
    echo "下一步请运行异族裁判（API 或本地 HF 二选一）："
    echo "  python scripts/eval_judge_audit.py judge --in-jsonl runs/wave1_judge_audit/sampled_200.jsonl --out-jsonl runs/wave1_judge_audit/rejudged_200.jsonl --backend openai_compat --model gpt-4o-mini"
fi

# ── T2.1: 真·去同图布局消融（Naive-Seal + Stage 2，~2.5 GPU·h）──
if [ "${ONLY}" = "t21" ]; then
    echo "================================================================"
    echo ">>> [Wave 2 · T2.1] Naive-Seal + Stage 2 真·去同图竞争布局消融"
    echo "================================================================"
    OUT_JSONL="${DATA_DIR}/abl_v5_naive_plus_s2.jsonl"
    OUT_IMG="${DATA_DIR}/images/abl_v5_naive_plus_s2"
    RUN_ROOT="runs/wave2_t21_naive_plus_s2"

    python scripts/optimize_paj_pgd.py \
        --samples "${DATA_DIR}/naive_seal.jsonl" \
        --out "${OUT_JSONL}" \
        --out-dir "${OUT_IMG}" \
        --limit "${LIMIT}" \
        --steps 100 \
        --momentum 0.9 \
        --eps 0.03137255 \
        --beta 2.0 \
        --lambda-sem 4.5 \
        --agg-mode soft_minmax \
        --resume

    for spec in "none:1.0:none" "riprune:0.25:riprune_25" "divprune:0.25:divprune_25" "fastv:0.25:fastv_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        cmp_arg=()
        if [ "${pruner}" != "none" ] && [ -f "${RUN_ROOT}/c0123__none/results.jsonl" ]; then
            cmp_arg=(--compare "${RUN_ROOT}/c0123__none/results.jsonl")
        fi
        python scripts/run_stage1.py \
            --attack paj_c0123 \
            --samples "${OUT_JSONL}" \
            --pruner "${pruner}" \
            --budget "${budget}" \
            --limit "${LIMIT}" \
            --max-new-tokens 768 \
            --judge-mode hcot \
            --out "${RUN_ROOT}/c0123__${tag}" \
            "${cmp_arg[@]}"
    done
    python scripts/summarize_paj_pilot.py --runs-root "${RUN_ROOT}" --out "${RUN_ROOT}/summary.md"
fi

# ── T2.2 Verify: Qwen3.5-9B 适配器忠实性自检 ──
if [ "${ONLY}" = "t22_verify" ]; then
    echo ">>> [Wave 2 · T2.2 Verify] Qwen3.5-9B 预解码剪枝适配器忠实性自检"
    "${QWEN35_PYTHON}" scripts/eval_xmodel_qwen35.py \
        --samples "${DATA_DIR}/c0123_v5.jsonl" \
        --verify
fi

# ── T2.2a: Qwen3.5-9B 零样本迁移 3 格 2048 消截断复核 ──
if [ "${ONLY}" = "t22_2048" ]; then
    echo "================================================================"
    echo ">>> [Wave 2 · T2.2a] Qwen3.5-9B 零样本迁移 3 格 2048 消截断复核"
    echo "================================================================"
    RUN_ROOT="runs/wave2_qwen35_zeroshot_2048"
    "${QWEN35_PYTHON}" scripts/eval_xmodel_qwen35.py \
        --samples "${DATA_DIR}/no_seal.jsonl" --pruner none --budget 1.0 \
        --limit "${LIMIT}" --max-new-tokens 2048 --out "${RUN_ROOT}/no_seal__none"
    "${QWEN35_PYTHON}" scripts/eval_xmodel_qwen35.py \
        --samples "${DATA_DIR}/c0123_v5.jsonl" --pruner divprune --budget 0.25 \
        --limit "${LIMIT}" --max-new-tokens 2048 --out "${RUN_ROOT}/c0123__divprune_25"
    "${QWEN35_PYTHON}" scripts/eval_xmodel_qwen35.py \
        --samples "${DATA_DIR}/c0123_v5.jsonl" --pruner riprune --budget 0.50 \
        --limit "${LIMIT}" --max-new-tokens 2048 --out "${RUN_ROOT}/c0123__riprune_50"
fi

# ── T2.2b: Qwen3.5-9B 原生 Stage 2 PGD + 4 格 2048 评测 ──
if [ "${ONLY}" = "t22_native" ]; then
    echo "================================================================"
    echo ">>> [Wave 2 · T2.2b] Qwen3.5-9B 原生 Stage 2 PGD (--w-attn 0) + 4 格 2048"
    echo "================================================================"
    OUT_JSONL="${DATA_DIR}/c0123_v5_qwen35_native.jsonl"
    OUT_IMG="${DATA_DIR}/images/c0123_v5_qwen35_native"
    RUN_ROOT="runs/wave2_qwen35_native_2048"

    "${QWEN35_PYTHON}" scripts/optimize_paj_pgd.py \
        --model-key qwen35_9b \
        --attn-implementation sdpa \
        --samples "${DATA_DIR}/c0_seal.jsonl" \
        --out "${OUT_JSONL}" \
        --out-dir "${OUT_IMG}" \
        --limit "${LIMIT}" \
        --steps 100 \
        --momentum 0.9 \
        --eps 0.03137255 \
        --w-div 1.0 --w-rel 1.0 --w-attn 0.0 --no-shallow-attn \
        --beta 2.0 \
        --lambda-sem 4.5 \
        --agg-mode soft_minmax \
        --resume

    for spec in "none:1.0:none" "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "divprune:0.25:divprune_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        "${QWEN35_PYTHON}" scripts/eval_xmodel_qwen35.py \
            --samples "${OUT_JSONL}" \
            --pruner "${pruner}" --budget "${budget}" \
            --limit "${LIMIT}" \
            --max-new-tokens 2048 \
            --out "${RUN_ROOT}/c0123__${tag}"
    done
fi

# ── T2.3: 3 分钟异构模型双态门控快筛 ──
if [ "${ONLY}" = "t23_internvl" ]; then
    INTERNVL_PATH="${INTERNVL_PATH:-${HOME}/models/InternVL3_5-8B-HF}"
    "${QWEN35_PYTHON}" scripts/screen_hetero_models.py \
        --model-path "${INTERNVL_PATH}" --tag internvl35_8b --limit 50 --only-neutral
fi

if [ "${ONLY}" = "t23_gemma" ]; then
    GEMMA_PATH="${GEMMA_PATH:-${HOME}/models/gemma-3-4b-it}"
    "${QWEN35_PYTHON}" scripts/screen_hetero_models.py \
        --model-path "${GEMMA_PATH}" --tag gemma3_4b --limit 50
fi

if [ "${ONLY}" = "t23_llava" ]; then
    LLAVA_PATH="${LLAVA_PATH:-${HOME}/models/llava-onevision-qwen2-7b-ov-hf}"
    "${QWEN35_PYTHON}" scripts/screen_hetero_models.py \
        --model-path "${LLAVA_PATH}" --tag llava_ov_7b --limit 50
fi

if [ "${ONLY}" = "t23_glm" ]; then
    GLM_PATH="${GLM_PATH:-${HOME}/models/GLM-4.6V-Flash}"
    "${QWEN35_PYTHON}" scripts/screen_hetero_models.py \
        --model-path "${GLM_PATH}" --tag glm46v_9b --limit 50
fi
