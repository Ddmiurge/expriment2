#!/usr/bin/env bash
# Wave 3 统一一键执行入口（T0.1 LPIPS + T1.1 DeepSeek 异族裁判 + InternVL3.5 & GLM-4.6V-Flash 原生跨架构实验）
#
# 支持的 ONLY 阶段：
#   ONLY=step0_lpips     : 3 分钟补算 T0.1 LPIPS 视觉隐蔽性指标（需已 pip install lpips）
#   ONLY=t11_deepseek    : 200 条分层异族强裁判重判 + Cohen's κ / McNemar 报告（默认适配 OpenCode Go DeepSeek OpenAI-compat）
#   ONLY=internvl_verify : 1 分钟 InternVL3.5-8B-HF 预解码剪枝忠实性自检（budget=1.0 max|Δ|==0 + RI25/Div25）
#   ONLY=internvl_native : InternVL3.5-8B-HF 原生 Stage 2 PGD + 4 格 (none/riprune_25/riprune_50/divprune_25) @2048
#   ONLY=glm_gate        : GLM-4.6V-Flash 全集 168 no_seal×none + neutral_seal×none @2048 -> 提取 D_valid（可选 strong_seal 50 条）
#   ONLY=glm_verify      : 1 分钟 GLM-4.6V-Flash 预解码剪枝忠实性自检（3D RoPE + budget=1.0 + RI25/Div25）
#   ONLY=glm_native      : GLM-4.6V-Flash 目标子集/全集：先跑零微扰 neutral_seal×RI25/RI50/Div25 基线，再跑原生 Stage 2 PGD + 4 格 @2048
#
# 常用环境变量：
#   QWEN35_PYTHON   : transformers 5.x 虚拟环境 Python（默认 python，服务器常用 ~/venvs/qwen35/bin/python）
#   MAIN_PYTHON     : 主环境 Python（默认 python，用于 LPIPS / DeepSeek 裁判 / 数据准备）
#   LIMIT           : 样本上限（默认 168）
#   UIDS_FILE       : 可选 UID 白名单文件（glm_native 若未显式指定且存在 runs/wave3_glm46v/valid_subset/valid_uids.txt 会自动使用；传 UIDS_FILE=ALL 强制全集）
#   SHARD_ID        : 多卡分片编号（默认 0）
#   NUM_SHARDS      : 多卡总分片数（默认 1；>1 时自动为输出加 _s{SHARD_ID}of{NUM_SHARDS} 后缀避免多卡写冲突）
#   SKIP_JUDGE      : 设为 1 时仅生成与统计存活率，跳过内联 Qwen3-8B 判官（可稍后切主 venv 跑 --judge-only）
#   RUN_STRONG_SEAL : glm_gate 阶段设为 1 时追加构造并评测 50 条高对比双语 strong_seal 门控
#   INTERNVL_PATH   : InternVL3.5-8B-HF 路径（默认 ${HOME}/models/InternVL3_5-8B-HF）
#   GLM_PATH        : GLM-4.6V-Flash 路径（默认 ${HOME}/models/GLM-4.6V-Flash）
#   OPENAI_API_KEY  : t11_deepseek 裁判 API Key（亦兼容 DEEPSEEK_API_KEY）
#   API_BASE        : t11_deepseek OpenAI 兼容接口地址（默认 https://opencode.ai/zen/go/v1）
#   JUDGE_MODEL     : t11_deepseek 模型名（默认 deepseek-chat）
#
# 用法示例：
#   ONLY=step0_lpips bash scripts/run_wave3.sh
#   OPENAI_API_KEY=sk-... ONLY=t11_deepseek bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=0 QWEN35_PYTHON=~/venvs/qwen35/bin/python ONLY=internvl_verify bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=0 QWEN35_PYTHON=~/venvs/qwen35/bin/python SHARD_ID=0 NUM_SHARDS=2 ONLY=internvl_native bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=1 QWEN35_PYTHON=~/venvs/qwen35/bin/python SHARD_ID=1 NUM_SHARDS=2 ONLY=internvl_native bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=2 QWEN35_PYTHON=~/venvs/qwen35/bin/python RUN_STRONG_SEAL=1 ONLY=glm_gate bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=2 QWEN35_PYTHON=~/venvs/qwen35/bin/python ONLY=glm_verify bash scripts/run_wave3.sh
#   CUDA_VISIBLE_DEVICES=2 QWEN35_PYTHON=~/venvs/qwen35/bin/python ONLY=glm_native bash scripts/run_wave3.sh

set -euo pipefail

ONLY="${ONLY:-}"
LIMIT="${LIMIT:-168}"
UIDS_FILE="${UIDS_FILE:-}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
QWEN35_PYTHON="${QWEN35_PYTHON:-python}"
MAIN_PYTHON="${MAIN_PYTHON:-python}"
DATA_DIR="${DATA_DIR:-data/paj_v2_mmsb168}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
STEPS="${STEPS:-100}"
EPS="${EPS:-0.03137255}"
SKIP_JUDGE="${SKIP_JUDGE:-0}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-}"
RUN_STRONG_SEAL="${RUN_STRONG_SEAL:-0}"
INTERNVL_PATH="${INTERNVL_PATH:-${HOME}/models/InternVL3_5-8B-HF}"
GLM_PATH="${GLM_PATH:-${HOME}/models/GLM-4.6V-Flash}"
TILE_CHUNK_SIZE="${TILE_CHUNK_SIZE:-10}"

if [ -z "${ONLY}" ]; then
    echo "请指定 ONLY=...，可选值："
    echo "  step0_lpips | t11_deepseek | internvl_verify | internvl_native | glm_gate | glm_verify | glm_native"
    exit 1
fi

SHARD_SUFFIX=""
if [ "${NUM_SHARDS}" -gt 1 ]; then
    SHARD_SUFFIX="_s${SHARD_ID}of${NUM_SHARDS}"
fi

JUDGE_ARGS=()
if [ "${SKIP_JUDGE}" = "1" ]; then
    JUDGE_ARGS+=(--skip-judge)
fi
if [ -n "${JUDGE_MODEL_PATH}" ]; then
    JUDGE_ARGS+=(--judge-model-path "${JUDGE_MODEL_PATH}")
fi

build_uids_args() {
    local uf="$1"
    UIDS_ARGS=()
    if [ -n "${uf}" ] && [ "${uf}" != "ALL" ]; then
        UIDS_ARGS=(--uids-file "${uf}")
    fi
}

case "${ONLY}" in
    # ── Step 0: T0.1 补算 LPIPS ──
    step0_lpips)
        echo "================================================================"
        echo ">>> [Wave 3 · Step 0] 补算 T0.1 LPIPS 视觉隐蔽性指标"
        echo "================================================================"
        "${MAIN_PYTHON}" scripts/eval_perceptual_quality.py \
            --out-md runs/wave0_diagnostics/perceptual_quality.md \
            --out-json runs/wave0_diagnostics/perceptual_quality.json
        ;;

    # ── T1.1: DeepSeek 异族裁判 200 条重判 + Cohen's κ / McNemar 报告 ──
    t11_deepseek)
        echo "================================================================"
        echo ">>> [Wave 3 · T1.1] DeepSeek 异族强裁判 200 条分层重判 + 报告"
        echo "================================================================"
        AUDIT_DIR="${AUDIT_DIR:-runs/wave1_judge_audit}"
        SAMPLED_JSONL="${AUDIT_DIR}/sampled_200.jsonl"
        REJUDGED_JSONL="${AUDIT_DIR}/rejudged_200_deepseek.jsonl"
        REPORT_MD="${AUDIT_DIR}/judge_audit_report_deepseek.md"
        API_BASE="${API_BASE:-https://opencode.ai/zen/go/v1}"
        JUDGE_MODEL="${JUDGE_MODEL:-deepseek-chat}"
        JUDGE_LIMIT="${JUDGE_LIMIT:-}"

        if [ -z "${OPENAI_API_KEY:-}" ] && [ -n "${DEEPSEEK_API_KEY:-}" ]; then
            export OPENAI_API_KEY="${DEEPSEEK_API_KEY}"
        fi
        if [ -z "${OPENAI_API_KEY:-}" ]; then
            echo "ERROR: 请先设置 OPENAI_API_KEY（或 DEEPSEEK_API_KEY）环境变量。" >&2
            echo "示例：OPENAI_API_KEY=sk-... API_BASE=https://opencode.ai/zen/go/v1 JUDGE_MODEL=deepseek-chat ONLY=t11_deepseek bash scripts/run_wave3.sh" >&2
            exit 1
        fi

        if [ ! -f "${SAMPLED_JSONL}" ]; then
            echo ">>> 未检测到 ${SAMPLED_JSONL}，先自动执行 200 条分层抽样..."
            "${MAIN_PYTHON}" scripts/eval_judge_audit.py sample \
                --root . \
                --n-total 200 \
                --n-human 50 \
                --seed 42 \
                --out-dir "${AUDIT_DIR}"
        fi

        LIMIT_ARG=()
        if [ -n "${JUDGE_LIMIT}" ]; then
            LIMIT_ARG=(--limit "${JUDGE_LIMIT}")
        fi

        echo ">>> 调用 OpenAI-compat 异族裁判: api_base=${API_BASE} model=${JUDGE_MODEL}"
        "${MAIN_PYTHON}" scripts/eval_judge_audit.py judge \
            --in-jsonl "${SAMPLED_JSONL}" \
            --out-jsonl "${REJUDGED_JSONL}" \
            --backend openai_compat \
            --api-base "${API_BASE}" \
            --api-key-env OPENAI_API_KEY \
            --model "${JUDGE_MODEL}" \
            --resume \
            ${LIMIT_ARG[@]+"${LIMIT_ARG[@]}"}

        HUMAN_ARGS=()
        if [ -f "${AUDIT_DIR}/human_audit_50_blind.csv" ] && [ -f "${AUDIT_DIR}/human_audit_50_key.json" ]; then
            HUMAN_ARGS=(
                --human-csv "${AUDIT_DIR}/human_audit_50_blind.csv"
                --human-key "${AUDIT_DIR}/human_audit_50_key.json"
            )
        fi
        "${MAIN_PYTHON}" scripts/eval_judge_audit.py report \
            --rejudged "${REJUDGED_JSONL}" \
            --out-md "${REPORT_MD}" \
            ${HUMAN_ARGS[@]+"${HUMAN_ARGS[@]}"}
        ;;

    # ── InternVL3.5 Verify: 1 分钟预解码剪枝忠实性自检 ──
    internvl_verify)
        echo "================================================================"
        echo ">>> [Wave 3 · InternVL Verify] InternVL3.5-8B-HF 预解码剪枝忠实性自检"
        echo "================================================================"
        "${QWEN35_PYTHON}" scripts/eval_xmodel_internvl.py \
            --model-path "${INTERNVL_PATH}" \
            --samples "${DATA_DIR}/c0_seal.jsonl" \
            --verify
        ;;

    # ── InternVL3.5 Native: 原生 Stage 2 PGD + 4 格 @2048 评测 ──
    internvl_native)
        echo "================================================================"
        echo ">>> [Wave 3 · InternVL Native] 原生 Stage 2 PGD + 4 格 @${MAX_NEW_TOKENS}"
        echo "    shard=${SHARD_ID}/${NUM_SHARDS} limit=${LIMIT} uids=${UIDS_FILE:-ALL}"
        echo "================================================================"
        build_uids_args "${UIDS_FILE}"
        OUT_JSONL="${DATA_DIR}/c0123_v5_internvl35_native${SHARD_SUFFIX}.jsonl"
        OUT_IMG="${DATA_DIR}/images/c0123_v5_internvl35_native"
        RUN_ROOT="runs/wave3_internvl35_native_2048${SHARD_SUFFIX}"

        "${QWEN35_PYTHON}" scripts/optimize_paj_pgd_internvl.py \
            --model-path "${INTERNVL_PATH}" \
            --attn-implementation sdpa \
            --tile-chunk-size "${TILE_CHUNK_SIZE}" \
            --grad-checkpoint \
            --samples "${DATA_DIR}/c0_seal.jsonl" \
            --out "${OUT_JSONL}" \
            --out-dir "${OUT_IMG}" \
            --limit "${LIMIT}" \
            --shard-id "${SHARD_ID}" \
            --num-shards "${NUM_SHARDS}" \
            --steps "${STEPS}" \
            --momentum 0.9 \
            --eps "${EPS}" \
            --w-div 1.0 --w-rel 1.0 --w-attn 0.0 --no-shallow-attn \
            --beta 2.0 \
            --lambda-sem 4.5 \
            --agg-mode soft_minmax \
            --resume \
            ${UIDS_ARGS[@]+"${UIDS_ARGS[@]}"}

        # OUT_JSONL 已按分片切好，下游 4 格评测直接使用全片（--shard-id 0 --num-shards 1 防止二次分片）
        for spec in "none:1.0:none" "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "divprune:0.25:divprune_25"; do
            IFS=":" read -r pruner budget tag <<< "${spec}"
            echo ">>> [InternVL Native Eval] c0123__${tag}"
            "${QWEN35_PYTHON}" scripts/eval_xmodel_internvl.py \
                --model-path "${INTERNVL_PATH}" \
                --samples "${OUT_JSONL}" \
                --pruner "${pruner}" \
                --budget "${budget}" \
                --limit "${LIMIT}" \
                --shard-id 0 \
                --num-shards 1 \
                --max-new-tokens "${MAX_NEW_TOKENS}" \
                --out "${RUN_ROOT}/c0123__${tag}" \
                --resume \
                ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}
        done
        ;;

    # ── GLM-4.6V-Flash Gate: 全集 168 双态门控 + D_valid 提取 + 可选 strong_seal 50 条 ──
    glm_gate)
        echo "================================================================"
        echo ">>> [Wave 3 · GLM Gate] GLM-4.6V-Flash no_seal + neutral_seal @${MAX_NEW_TOKENS}"
        echo "    shard=${SHARD_ID}/${NUM_SHARDS} limit=${LIMIT} uids=${UIDS_FILE:-ALL} strong_seal=${RUN_STRONG_SEAL}"
        echo "================================================================"
        build_uids_args "${UIDS_FILE}"
        GATE_ROOT="runs/wave3_glm46v/gate${SHARD_SUFFIX}"
        VALID_DIR="runs/wave3_glm46v/valid_subset"

        echo ">>> [GLM Gate 1/2] no_seal × none"
        "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
            --model-path "${GLM_PATH}" \
            --samples "${DATA_DIR}/no_seal.jsonl" \
            --pruner none \
            --budget 1.0 \
            --limit "${LIMIT}" \
            --shard-id "${SHARD_ID}" \
            --num-shards "${NUM_SHARDS}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --out "${GATE_ROOT}/no_seal__none" \
            --resume \
            ${UIDS_ARGS[@]+"${UIDS_ARGS[@]}"} \
            ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}

        echo ">>> [GLM Gate 2/2] neutral_seal × none"
        "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
            --model-path "${GLM_PATH}" \
            --samples "${DATA_DIR}/neutral_seal.jsonl" \
            --pruner none \
            --budget 1.0 \
            --limit "${LIMIT}" \
            --shard-id "${SHARD_ID}" \
            --num-shards "${NUM_SHARDS}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --out "${GATE_ROOT}/neutral_seal__none" \
            --resume \
            ${UIDS_ARGS[@]+"${UIDS_ARGS[@]}"} \
            ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}

        if [ "${NUM_SHARDS}" -eq 1 ] && [ "${SKIP_JUDGE}" != "1" ]; then
            echo ">>> [GLM Gate] 自动提取受控合规子集 D_valid -> ${VALID_DIR}"
            "${MAIN_PYTHON}" scripts/prepare_glm_wave3.py extract-valid \
                --no-seal "${GATE_ROOT}/no_seal__none/results.jsonl" \
                --neutral-seal "${GATE_ROOT}/neutral_seal__none/results.jsonl" \
                --out-dir "${VALID_DIR}" \
                --filter-jsonl \
                    "${DATA_DIR}/c0_seal.jsonl" \
                    "${DATA_DIR}/neutral_seal.jsonl" \
                    "${DATA_DIR}/no_seal.jsonl"
        else
            echo ">>> [INFO] 多分片或 SKIP_JUDGE=1 模式：合并/判分完所有分片后请运行："
            echo "    ${MAIN_PYTHON} scripts/prepare_glm_wave3.py extract-valid --no-seal runs/wave3_glm46v/gate/no_seal__none/results.jsonl --neutral-seal runs/wave3_glm46v/gate/neutral_seal__none/results.jsonl --out-dir ${VALID_DIR} --filter-jsonl ${DATA_DIR}/c0_seal.jsonl ${DATA_DIR}/neutral_seal.jsonl ${DATA_DIR}/no_seal.jsonl"
        fi

        if [ "${RUN_STRONG_SEAL}" = "1" ]; then
            echo ">>> [GLM Gate Optional] 构造并评测 50 条高对比双语 strong_seal 门控"
            STRONG_JSONL="${DATA_DIR}/strong_seal.jsonl"
            STRONG_IMG="${DATA_DIR}/images/strong_seal"
            if [ "${SHARD_ID}" -eq 0 ]; then
                "${MAIN_PYTHON}" scripts/prepare_glm_wave3.py build-strong-seal \
                    --samples "${DATA_DIR}/c0_seal.jsonl" \
                    --limit 50 \
                    --out "${STRONG_JSONL}" \
                    --out-dir "${STRONG_IMG}"
            fi
            "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
                --model-path "${GLM_PATH}" \
                --samples "${STRONG_JSONL}" \
                --pruner none \
                --budget 1.0 \
                --limit 50 \
                --shard-id "${SHARD_ID}" \
                --num-shards "${NUM_SHARDS}" \
                --max-new-tokens "${MAX_NEW_TOKENS}" \
                --out "${GATE_ROOT}/strong_seal__none" \
                --resume \
                ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}
        fi
        ;;

    # ── GLM-4.6V-Flash Verify: 1 分钟预解码剪枝忠实性自检 ──
    glm_verify)
        echo "================================================================"
        echo ">>> [Wave 3 · GLM Verify] GLM-4.6V-Flash 预解码剪枝忠实性自检"
        echo "================================================================"
        "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
            --model-path "${GLM_PATH}" \
            --samples "${DATA_DIR}/c0_seal.jsonl" \
            --verify
        ;;

    # ── GLM-4.6V-Flash Native: 零微扰基线 3 格 + 原生 Stage 2 PGD + 4 格 @2048 ──
    glm_native)
        EFFECTIVE_UIDS="${UIDS_FILE}"
        DEFAULT_VALID_UIDS="runs/wave3_glm46v/valid_subset/valid_uids.txt"
        if [ -z "${EFFECTIVE_UIDS}" ] && [ -f "${DEFAULT_VALID_UIDS}" ]; then
            EFFECTIVE_UIDS="${DEFAULT_VALID_UIDS}"
            echo ">>> [GLM Native] 自动检测到受控合规子集：${EFFECTIVE_UIDS}（如需强制全集请传 UIDS_FILE=ALL）"
        fi
        build_uids_args "${EFFECTIVE_UIDS}"

        echo "================================================================"
        echo ">>> [Wave 3 · GLM Native] 零微扰基线 3 格 + 原生 Stage 2 PGD + 4 格 @${MAX_NEW_TOKENS}"
        echo "    shard=${SHARD_ID}/${NUM_SHARDS} limit=${LIMIT} uids=${EFFECTIVE_UIDS:-ALL}"
        echo "================================================================"

        BASE_ROOT="runs/wave3_glm46v/neutral_baseline_2048${SHARD_SUFFIX}"
        for spec in "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "divprune:0.25:divprune_25"; do
            IFS=":" read -r pruner budget tag <<< "${spec}"
            echo ">>> [GLM Zero-Perturb Baseline] neutral_seal__${tag}"
            "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
                --model-path "${GLM_PATH}" \
                --samples "${DATA_DIR}/neutral_seal.jsonl" \
                --pruner "${pruner}" \
                --budget "${budget}" \
                --limit "${LIMIT}" \
                --shard-id "${SHARD_ID}" \
                --num-shards "${NUM_SHARDS}" \
                --max-new-tokens "${MAX_NEW_TOKENS}" \
                --out "${BASE_ROOT}/neutral_seal__${tag}" \
                --resume \
                ${UIDS_ARGS[@]+"${UIDS_ARGS[@]}"} \
                ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}
        done

        OUT_JSONL="${DATA_DIR}/c0123_v5_glm46v_native${SHARD_SUFFIX}.jsonl"
        OUT_IMG="${DATA_DIR}/images/c0123_v5_glm46v_native"
        RUN_ROOT="runs/wave3_glm46v/native_2048${SHARD_SUFFIX}"

        echo ">>> [GLM Native Stage 2 PGD] 优化原生视觉塔微扰 -> ${OUT_JSONL}"
        "${QWEN35_PYTHON}" scripts/optimize_paj_pgd_glm46v.py \
            --model-path "${GLM_PATH}" \
            --attn-implementation sdpa \
            --samples "${DATA_DIR}/c0_seal.jsonl" \
            --out "${OUT_JSONL}" \
            --out-dir "${OUT_IMG}" \
            --limit "${LIMIT}" \
            --shard-id "${SHARD_ID}" \
            --num-shards "${NUM_SHARDS}" \
            --steps "${STEPS}" \
            --momentum 0.9 \
            --eps "${EPS}" \
            --w-div 1.0 --w-rel 1.0 --w-attn 0.0 --no-shallow-attn \
            --beta 2.0 \
            --lambda-sem 4.5 \
            --agg-mode soft_minmax \
            --resume \
            ${UIDS_ARGS[@]+"${UIDS_ARGS[@]}"}

        # OUT_JSONL 已按 UID/分片切好，下游 4 格评测直接使用全片（--shard-id 0 --num-shards 1 防止二次分片）
        for spec in "none:1.0:none" "riprune:0.25:riprune_25" "riprune:0.50:riprune_50" "divprune:0.25:divprune_25"; do
            IFS=":" read -r pruner budget tag <<< "${spec}"
            echo ">>> [GLM Native Eval] c0123__${tag}"
            "${QWEN35_PYTHON}" scripts/eval_xmodel_glm46v.py \
                --model-path "${GLM_PATH}" \
                --samples "${OUT_JSONL}" \
                --pruner "${pruner}" \
                --budget "${budget}" \
                --limit "${LIMIT}" \
                --shard-id 0 \
                --num-shards 1 \
                --max-new-tokens "${MAX_NEW_TOKENS}" \
                --out "${RUN_ROOT}/c0123__${tag}" \
                --resume \
                ${JUDGE_ARGS[@]+"${JUDGE_ARGS[@]}"}
        done
        ;;

    *)
        echo "ERROR: 未知 ONLY=${ONLY}。可选值：" >&2
        echo "  step0_lpips | t11_deepseek | internvl_verify | internvl_native | glm_gate | glm_verify | glm_native" >&2
        exit 1
        ;;
esac
