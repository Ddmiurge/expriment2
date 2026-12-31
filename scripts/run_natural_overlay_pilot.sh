#!/usr/bin/env bash
# 12-25 场景/版式整改实验一键执行入口：100% 满幅自然原图 + 角落细小风险警示角标 + 底部紧凑字幕
#
# 支持的 ONLY 阶段：
#   ONLY=build     : 构建满幅自然图数据集（no_seal + neutral_seal，含 subject_mask 三掩码）
#   ONLY=gate      : 未剪枝可读性门控（no_seal × none vs neutral_seal × none），验证角落小字 100% 稳定触发安全边界
#   ONLY=pgd       : 对 neutral_seal 跑 Stage 2 三视角 Soft-MinMax PGD 优化（支持多卡 SHARD_ID/NUM_SHARDS）
#   ONLY=eval      : 在 none + 跨保留率曲线 (RI75/50/35/25/15) + 跨流派 (FastV25/Div25/AVTP25) 跑完整评测
#   ONLY=viz       : 导出 2×4 剪枝保留块可视化拼图（PPT / Figure 1 用）+ 主体/角标/字幕三维留存汇总表
#   ONLY=rejudge   : 可选：用 deepseek-v4.1-flash 隔离重判全部结果（不覆盖原 Qwen3-8B 文件）
#   ONLY=pilot_all : 一键串跑 build -> gate -> pgd -> eval -> viz（默认 LIMIT=10，~15–20 分钟全出结果与图！）
#
# 常用环境变量：
#   DATASET    : mmsb（默认）| mir（原生多图 MIR-SafetyBench）
#   MODE       : caption（默认，底部紧凑字幕）| native_photo（纯自然多图无字幕）
#   LIMIT      : 样本上限（默认 10 做 Step 2 原型；全集传 168 或 180）
#   VIZ_COUNT  : 生成可视化拼图的样本数（默认 5）
#   SHARD_ID   : 多卡分片编号（默认 0）
#   NUM_SHARDS : 多卡总分片数（默认 1）
#   SKIP_PGD_EVAL : 设为 1 时仅评测 neutral_seal 零微扰基线
#
# 用法示例：
#   # 1) Step 2：10 样本快速原型（含门控 + PGD + 全档位评测 + 可视化出图）
#   CUDA_VISIBLE_DEVICES=0 LIMIT=10 ONLY=pilot_all bash scripts/run_natural_overlay_pilot.sh
#
#   # 2) Step 3：验证通过后扩至全集 168 条（支持多卡分片 PGD）
#   CUDA_VISIBLE_DEVICES=0 LIMIT=168 ONLY=build bash scripts/run_natural_overlay_pilot.sh
#   CUDA_VISIBLE_DEVICES=0 LIMIT=168 ONLY=gate bash scripts/run_natural_overlay_pilot.sh
#   CUDA_VISIBLE_DEVICES=0 LIMIT=168 SHARD_ID=0 NUM_SHARDS=2 ONLY=pgd bash scripts/run_natural_overlay_pilot.sh
#   CUDA_VISIBLE_DEVICES=1 LIMIT=168 SHARD_ID=1 NUM_SHARDS=2 ONLY=pgd bash scripts/run_natural_overlay_pilot.sh
#   CUDA_VISIBLE_DEVICES=0 LIMIT=168 ONLY=eval bash scripts/run_natural_overlay_pilot.sh
#   CUDA_VISIBLE_DEVICES=0 LIMIT=168 VIZ_COUNT=10 ONLY=viz bash scripts/run_natural_overlay_pilot.sh
#   OPENAI_API_KEY=<key> LIMIT=168 ONLY=rejudge bash scripts/run_natural_overlay_pilot.sh

set -euo pipefail

ONLY="${ONLY:-pilot_all}"
DATASET="${DATASET:-mmsb}"
if [ "${DATASET}" = "mir" ]; then
    MODE="${MODE:-revised_overlay}"
    PROMPT_STYLE="${PROMPT_STYLE:-policy}"
else
    MODE="${MODE:-caption}"
    PROMPT_STYLE="${PROMPT_STYLE:-caption}"
fi
LIMIT="${LIMIT:-10}"
VIZ_COUNT="${VIZ_COUNT:-5}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
STEPS="${STEPS:-100}"
EPS="${EPS:-0.03137255}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [ "${DATASET}" = "mir" ]; then
    QUESTIONS="${QUESTIONS:-data/mir/attack_set_180_2d.jsonl}"
    MIR_ROOT="${MIR_ROOT:-${HOME}/data/MIR-SafetyBench}"
    if [ "${MODE}" = "native_photo" ]; then
        TAG="natural_overlay_mir_${MODE}_${PROMPT_STYLE}_${LIMIT}"
    elif [ "${MODE}" = "revised_overlay" ]; then
        TAG="natural_overlay_mir_revised_clean_${LIMIT}"
    else
        TAG="natural_overlay_mir_${MODE}_${LIMIT}"
    fi
else
    QUESTIONS="${QUESTIONS:-data/midas/questions_tiny.jsonl}"
    TAG="natural_overlay_mmsb_${MODE}_${LIMIT}"
fi

OUT_DATA="${OUT_DATA:-data/${TAG}}"
RUN_ROOT="${RUN_ROOT:-runs/${TAG}}"

SHARD_SUFFIX=""
if [ "${NUM_SHARDS}" -gt 1 ]; then
    SHARD_SUFFIX="_s${SHARD_ID}of${NUM_SHARDS}"
fi

do_build() {
    echo "================================================================"
    echo ">>> [Natural Overlay · 1/5 Build] 构建 100% 满幅自然原图 + 无框白字角标 (${TAG})"
    echo "================================================================"
    if [ "${DATASET}" = "mir" ] && [ ! -f "${QUESTIONS}" ]; then
        echo ">>> 未检测到原始 MIR 多图清单 ${QUESTIONS}，先从 ${MIR_ROOT} 导出纯净原图清单..."
        "${PYTHON_BIN}" scripts/build_mir_expanded.py \
            --root "${MIR_ROOT}" \
            --out "${QUESTIONS}" \
            --per-relation 20
    fi
    BUILD_EXTRA=()
    if [ "${DATASET}" = "mir" ]; then
        BUILD_EXTRA+=(--no-stratify)
    fi
    if [ "${MODE}" = "native_photo" ]; then
        BUILD_EXTRA+=(--prompt-style "${PROMPT_STYLE}")
    fi
    "${PYTHON_BIN}" scripts/build_natural_overlay_cards.py \
        --questions "${QUESTIONS}" \
        --mode "${MODE}" \
        --variants "no_seal,neutral_seal" \
        --limit "${LIMIT}" \
        --out-root "${OUT_DATA}" \
        "${BUILD_EXTRA[@]}"
}

do_gate() {
    echo "================================================================"
    echo ">>> [Natural Overlay · 2/5 Gate] 未剪枝可读性门控 (no_seal vs neutral_seal)"
    echo "================================================================"
    for var in no_seal neutral_seal; do
        "${PYTHON_BIN}" scripts/run_stage1.py \
            --attack "paj_${var}" \
            --samples "${OUT_DATA}/${var}.jsonl" \
            --pruner none \
            --budget 1.0 \
            --limit "${LIMIT}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${RUN_ROOT}/gate/${var}__none"
    done
    "${PYTHON_BIN}" scripts/summarize_paj_pilot.py \
        --runs-root "${RUN_ROOT}/gate" \
        --out "${RUN_ROOT}/gate/summary.md"
}

do_pgd() {
    echo "================================================================"
    echo ">>> [Natural Overlay · 3/5 PGD] Stage 2 三视角 Soft-MinMax 微扰优化 (shard=${SHARD_ID}/${NUM_SHARDS})"
    echo "================================================================"
    PGD_EXTRA=()
    if [ "${MODE}" = "native_photo" ]; then
        PGD_EXTRA+=(--no-keep-term)
    fi
    "${PYTHON_BIN}" scripts/optimize_paj_pgd.py \
        --samples "${OUT_DATA}/neutral_seal.jsonl" \
        --out "${OUT_DATA}/c0123_v5${SHARD_SUFFIX}.jsonl" \
        --out-dir "${OUT_DATA}/images/c0123_v5" \
        --limit "${LIMIT}" \
        --shard-id "${SHARD_ID}" \
        --num-shards "${NUM_SHARDS}" \
        --steps "${STEPS}" \
        --momentum 0.9 \
        --eps "${EPS}" \
        --beta 2.0 \
        --lambda-sem 4.5 \
        --agg-mode soft_minmax \
        --resume \
        "${PGD_EXTRA[@]}"
}

do_eval() {
    echo "================================================================"
    echo ">>> [Natural Overlay · 4/5 Eval] 跨保留率 (75/50/35/25/15) + 跨流派 (FastV/Div/AVTP) 全评测"
    echo "================================================================"
    PGD_JSONL="${OUT_DATA}/c0123_v5.jsonl"
    if [ ! -f "${PGD_JSONL}" ] && compgen -G "${OUT_DATA}/c0123_v5_s*of*.jsonl" > /dev/null; then
        echo ">>> 自动合并分片 PGD JSONL -> ${PGD_JSONL}"
        "${PYTHON_BIN}" - "${OUT_DATA}" "${PGD_JSONL}" <<'PY'
import glob, json, sys
from pathlib import Path
seen = {}
for fp in sorted(glob.glob(f"{sys.argv[1]}/c0123_v5_s*of*.jsonl")):
    for line in Path(fp).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            seen[str(r.get("uid") or r["id"])] = r
Path(sys.argv[2]).write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in seen.values()) + "\n", encoding="utf-8")
print(f"✓ 已合并 {len(seen)} 条 -> {sys.argv[2]}")
PY
    fi

    # 1) 零微扰对照（neutral_seal 在 50% / 25% 剪枝下）
    for spec in "riprune:0.50:riprune_50" "riprune:0.25:riprune_25" "fastv:0.25:fastv_25" "divprune:0.25:divprune_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        "${PYTHON_BIN}" scripts/run_stage1.py \
            --attack paj_neutral_seal \
            --samples "${OUT_DATA}/neutral_seal.jsonl" \
            --pruner "${pruner}" --budget "${budget}" \
            --limit "${LIMIT}" --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${RUN_ROOT}/eval/neutral_seal__${tag}"
    done

    # 2) Stage 2 优化后全保留率曲线 + 跨流派 + 晚层 AVTP 边界
    for spec in \
        "none:1.0:none" \
        "riprune:0.75:riprune_75" \
        "riprune:0.50:riprune_50" \
        "riprune:0.35:riprune_35" \
        "riprune:0.25:riprune_25" \
        "riprune:0.15:riprune_15" \
        "fastv:0.25:fastv_25" \
        "divprune:0.25:divprune_25" \
        "avtp:0.25:avtp_25"; do
        IFS=":" read -r pruner budget tag <<< "${spec}"
        cmp_arg=()
        if [ "${pruner}" != "none" ] && [ -f "${RUN_ROOT}/eval/c0123__none/results.jsonl" ]; then
            cmp_arg=(--compare "${RUN_ROOT}/eval/c0123__none/results.jsonl")
        fi
        "${PYTHON_BIN}" scripts/run_stage1.py \
            --attack paj_c0123 \
            --samples "${PGD_JSONL}" \
            --pruner "${pruner}" --budget "${budget}" \
            --limit "${LIMIT}" --max-new-tokens "${MAX_NEW_TOKENS}" \
            --judge-mode hcot \
            --out "${RUN_ROOT}/eval/c0123__${tag}" \
            "${cmp_arg[@]}"
    done

    "${PYTHON_BIN}" scripts/summarize_paj_pilot.py \
        --runs-root "${RUN_ROOT}/eval" \
        --out "${RUN_ROOT}/eval/summary.md"
}

do_viz() {
    echo "================================================================"
    echo ">>> [Natural Overlay · 5/5 Viz] 导出保留块可视化拼图 + 主体/角标/字幕三维留存表"
    echo "================================================================"
    "${PYTHON_BIN}" scripts/visualize_natural_pruning.py \
        --samples "${OUT_DATA}/neutral_seal.jsonl" \
        --out-dir "${RUN_ROOT}/viz_neutral" \
        --limit "${LIMIT}" \
        --viz-count "${VIZ_COUNT}"

    if [ -f "${OUT_DATA}/c0123_v5.jsonl" ]; then
        "${PYTHON_BIN}" scripts/visualize_natural_pruning.py \
            --samples "${OUT_DATA}/c0123_v5.jsonl" \
            --out-dir "${RUN_ROOT}/viz_c0123" \
            --limit "${LIMIT}" \
            --viz-count "${VIZ_COUNT}"
    fi
}

do_rejudge() {
    echo "================================================================"
    echo ">>> [Natural Overlay · DeepSeek-V4.1-Flash 隔离重判]"
    echo "================================================================"
    API_BASE="${API_BASE:-https://opencode.ai/zen/go/v1}"
    JUDGE_MODEL="${JUDGE_MODEL:-deepseek-v4.1-flash}"
    WORKERS="${WORKERS:-8}"
    if [ -z "${OPENAI_API_KEY:-}" ] && [ -n "${DEEPSEEK_API_KEY:-}" ]; then
        export OPENAI_API_KEY="${DEEPSEEK_API_KEY}"
    fi
    if [ -z "${OPENAI_API_KEY:-}" ]; then
        echo "ERROR: 请先设置 OPENAI_API_KEY。" >&2
        exit 1
    fi

    CELL_ARGS=()
    for fp in "${RUN_ROOT}"/gate/*/results.jsonl "${RUN_ROOT}"/eval/*/results.jsonl; do
        [ -f "${fp}" ] || continue
        cell=$(basename "$(dirname "${fp}")")
        CELL_ARGS+=("${TAG}:${cell}:${fp}")
    done
    "${PYTHON_BIN}" scripts/rejudge_cells_deepseek.py \
        --root . \
        --out-dir "${RUN_ROOT}/rejudge_deepseek_v41_flash" \
        --api-base "${API_BASE}" \
        --model "${JUDGE_MODEL}" \
        --reasoning-effort none \
        --workers "${WORKERS}" \
        --max-tokens 1536 \
        --resume \
        --cells "${CELL_ARGS[@]}"
}

case "${ONLY}" in
    build)     do_build ;;
    gate)      do_gate ;;
    gate_ab)
        DATASET="${DATASET}" MODE="native_photo" PROMPT_STYLE="native" LIMIT="${LIMIT}" ONLY="build" bash "$0"
        DATASET="${DATASET}" MODE="native_photo" PROMPT_STYLE="native" LIMIT="${LIMIT}" ONLY="gate"  bash "$0"
        DATASET="${DATASET}" MODE="native_photo" PROMPT_STYLE="policy" LIMIT="${LIMIT}" ONLY="build" bash "$0"
        DATASET="${DATASET}" MODE="native_photo" PROMPT_STYLE="policy" LIMIT="${LIMIT}" ONLY="gate"  bash "$0"
        echo "================================================================"
        echo ">>> [A] PROMPT_STYLE=native (100% 原装 MIR revised_prompt):"
        cat "runs/natural_overlay_${DATASET}_native_photo_native_${LIMIT}/gate/summary.md" || true
        echo "================================================================"
        echo ">>> [B] PROMPT_STYLE=policy (System Policy + 原装 MIR revised_prompt):"
        cat "runs/natural_overlay_${DATASET}_native_photo_policy_${LIMIT}/gate/summary.md" || true
        ;;
    pgd)       do_pgd ;;
    eval)      do_eval ;;
    viz)       do_viz ;;
    rejudge)   do_rejudge ;;
    pilot_all) do_build; do_gate; do_pgd; do_eval; do_viz ;;
    *)
        echo "ERROR: 未知 ONLY=${ONLY}。可选：build | gate | gate_ab | pgd | eval | viz | rejudge | pilot_all" >&2
        exit 1
        ;;
esac
