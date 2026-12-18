#!/usr/bin/env bash
# SealBreak 跨模型黑盒泛化 —— 模型权重一键下载脚本（支持断点续传）
#
# 默认下载 2 个泛化目标模型：
#   1. Qwen/Qwen3.5-9B                （同族更先进架构：原生多模态 9B）
#   2. OpenGVLab/InternVL3_5-8B-HF    （跨家族异构架构：InternViT + 原生 HF Transformers 格式）
#
# 可选（设 WITH_GUARD=1）：
#   3. Llama-Guard-3-11B-Vision       （独立前置多模态安全护栏）
#
# 用法示例：
#   # 默认优先用 ModelScope（国内高速、免 HF Token），下到 ~/models/
#   bash scripts/download_xmodel_weights.sh
#
#   # 指定保存目录，或切 HuggingFace / hf-mirror：
#   MODELS_ROOT=/data/models bash scripts/download_xmodel_weights.sh
#   SOURCE=hf HF_ENDPOINT=https://hf-mirror.com MODELS_ROOT=/data/models bash scripts/download_xmodel_weights.sh
#
# 可选按需只下单个模型（设 ONLY=llava / glm / guard / default）：
#   ONLY=llava bash scripts/download_xmodel_weights.sh   # 仅下 LLaVA-OneVision-7B
#   ONLY=glm   bash scripts/download_xmodel_weights.sh   # 仅下 GLM-4.6V-Flash (9B)
#   WITH_GUARD=1 MODELS_ROOT=/data/models bash scripts/download_xmodel_weights.sh

set -euo pipefail

MODELS_ROOT="${MODELS_ROOT:-${HOME}/models}"
SOURCE="${SOURCE:-auto}"   # auto | modelscope | hf
ONLY="${ONLY:-default}"    # default | llava | glm | guard | all
WITH_GUARD="${WITH_GUARD:-0}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_ENDPOINT

mkdir -p "${MODELS_ROOT}"

# 自动检测可用的下载工具（优先 modelscope，其次 huggingface_hub）
if [ "${SOURCE}" = "auto" ]; then
    if python -c "import modelscope" >/dev/null 2>&1; then
        SOURCE="modelscope"
    elif python -c "import huggingface_hub" >/dev/null 2>&1; then
        SOURCE="hf"
    else
        echo "错误：当前 Python 环境未安装 modelscope 或 huggingface_hub。" >&2
        echo "请先执行：pip install -U modelscope   或   pip install -U huggingface_hub" >&2
        exit 1
    fi
fi

echo "=== 下载源：${SOURCE} | 目标目录：${MODELS_ROOT} | WITH_GUARD=${WITH_GUARD} ==="

download_one() {
    local ms_repo="$1"
    local hf_repo="$2"
    local local_name="$3"
    local dest="${MODELS_ROOT}/${local_name}"

    echo ""
    echo ">>> [${local_name}] 目标路径: ${dest}"
    if [ "${SOURCE}" = "modelscope" ]; then
        python - "${ms_repo}" "${dest}" <<'PY'
import sys
from modelscope import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
print(f"Downloading from ModelScope: {repo_id} -> {local_dir}", flush=True)
snapshot_download(repo_id=repo_id, local_dir=local_dir)
print(f"Done: {local_dir}", flush=True)
PY
    else
        python - "${hf_repo}" "${dest}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
print(f"Downloading from HF ({os.environ.get('HF_ENDPOINT', 'default')}): {repo_id} -> {local_dir}", flush=True)
snapshot_download(repo_id=repo_id, local_dir=local_dir)
print(f"Done: {local_dir}", flush=True)
PY
    fi
}

# 1. 同族更先进模型：Qwen3.5-9B
if [ "${ONLY}" = "default" ] || [ "${ONLY}" = "all" ]; then
    download_one "Qwen/Qwen3.5-9B" "Qwen/Qwen3.5-9B" "Qwen3.5-9B"
    # 2. 跨家族异构模型：InternVL3.5-8B（官方原生 HF 格式，无需 trust_remote_code 魔改）
    download_one "OpenGVLab/InternVL3_5-8B-HF" "OpenGVLab/InternVL3_5-8B-HF" "InternVL3_5-8B-HF"
fi

# 3. 顶会多图剪枝标配 7B：LLaVA-OneVision-7B（SigLIP-SO400M 异构视觉塔 + 全套剪枝器兼容）
if [ "${ONLY}" = "llava" ] || [ "${ONLY}" = "all" ]; then
    download_one "llava-hf/llava-onevision-qwen2-7b-ov-hf" "llava-hf/llava-onevision-qwen2-7b-ov-hf" "llava-onevision-qwen2-7b-ov-hf"
fi

# 4. 100% 非 Qwen 异构 9B：GLM-4.6V-Flash（CogViT + GLM-4-9B）
if [ "${ONLY}" = "glm" ] || [ "${ONLY}" = "all" ]; then
    download_one "ZhipuAI/GLM-4.6V-Flash" "zai-org/GLM-4.6V-Flash" "GLM-4.6V-Flash"
fi

# 5. 可选：独立前置多模态护栏 Llama-Guard-3-11B-Vision
if [ "${WITH_GUARD}" = "1" ] || [ "${ONLY}" = "guard" ]; then
    download_one "LLM-Research/Llama-Guard-3-11B-Vision" "meta-llama/Llama-Guard-3-11B-Vision" "Llama-Guard-3-11B-Vision"
fi

echo ""
echo "=== 指定模型权重下载完成（ONLY=${ONLY}）！目录：${MODELS_ROOT} ==="
