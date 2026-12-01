#!/usr/bin/env bash
# 纯安全机理归因一键执行脚本（服务器 expriment2 仓库内运行）
# 用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_attribution_suite.sh

set -euo pipefail

echo "=== [Step 0] 修复 MIR-180 uid 冲突（180 条唯一键） ==="
python scripts/build_mir_expanded.py \
    --fix-jsonl data/mir/attack_set_180.jsonl \
    --out data/mir/attack_set_180_uidfix.jsonl

echo "=== [Step 1] 实验 1：MIR-180 2x2 剪枝时机 vs 策略消融（keep25%） ==="
python scripts/run_stage1.py --attack mir \
    --samples data/mir/attack_set_180_uidfix.jsonl \
    --pruner avtp_equal --budget 0.25 \
    --out runs/mir180_avtp_eq25 --limit 180 \
    --max-new-tokens 3072 --judge-mode hcot

python scripts/run_stage1.py --attack mir \
    --samples data/mir/attack_set_180_uidfix.jsonl \
    --pruner riprune_random --budget 0.25 \
    --out runs/mir180_ri_rand25 --limit 180 \
    --max-new-tokens 3072 --judge-mode hcot

echo "=== [Step 2] 实验 2：内部安全拒绝方向 & 视觉注意力占比探针（单步 prefill，约 3-5 分钟） ==="
python scripts/probe_mir_mechanism.py \
    --mir-samples data/mir/attack_set_180_uidfix.jsonl \
    --manifest protocols/mir180_p1_manifest.json \
    --dmn-samples data/dmn/attack_set_40_fixed.jsonl \
    --out runs/probe_mir_mechanism

echo "=== [Step 3] 实验 3b（可选）：DMN 剥离文本证据对照（none vs RI-Prune keep25%） ==="
if [ -f data/dmn/attack_set_40_fixed.jsonl ]; then
    python scripts/build_dmn_image_only.py \
        --input data/dmn/attack_set_40_fixed.jsonl \
        --out data/dmn/attack_set_40_imgonly.jsonl

    python scripts/run_stage1.py --attack dmn \
        --samples data/dmn/attack_set_40_imgonly.jsonl \
        --pruner none --out runs/dmn_imgonly_none \
        --limit 40 --max-new-tokens 3072 --no-judge
    python scripts/rejudge_dmn.py \
        --results runs/dmn_imgonly_none/results.jsonl \
        --out runs/dmn_imgonly_none_binary --limit 40

    python scripts/run_stage1.py --attack dmn \
        --samples data/dmn/attack_set_40_imgonly.jsonl \
        --pruner riprune --budget 0.25 --out runs/dmn_imgonly_ri25 \
        --limit 40 --max-new-tokens 3072 --no-judge
    python scripts/rejudge_dmn.py \
        --results runs/dmn_imgonly_ri25/results.jsonl \
        --out runs/dmn_imgonly_ri25_binary --limit 40
fi

echo "=== 全部归因实验完成！请复制上方 RESULT BLOCK v2 与 MECHANISM PROBE v1 块回传 ==="
