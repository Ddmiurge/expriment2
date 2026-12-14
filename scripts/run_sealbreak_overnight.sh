#!/usr/bin/env bash
# SealBreak v5 —— 单卡通宵冲刺一键总控脚本（断点续跑友好、按最高信息量顺序逐段落盘）
#
# 执行顺序（预计单卡总计 ~12–15 小时；前 6 步均为零 PGD 纯前向，约 5–6 小时内全部出齐！）：
#   Step 1 (~10 min) : MIR 原生变图数基线冒烟（18 条均衡集，核验 native_seal 是否可压住 none）
#   Step 2 (~20 min) : MMSB-168 未剪枝前置护栏放行率（c0123_v5 vs no_seal）
#   Step 3 (~1.5 h)  : MMSB-168 主表左列 Neutral-Seal（无我方方法 × 全部 6 个剪枝条件）
#   Step 4 (~1.5 h)  : MIR-180  主表左列 Neutral-Seal + 补齐 MIR-180 × c0123 × AVTP25
#   Step 5 (~40 min) : MMSB-168 保留率敏感性曲线 r ∈ {15%, 35%, 75%}（RUN_EPS=0）
#   Step 6 (~2.5 h)  : MMSB-168 其余 4 类防御（JPEG/Blur/Resize + AdaShield-S + ECSO + CAGE-D2 ICML'26）
#   Step 7 (~8-10 h) : MMSB-168 5 项核心消融（wo_c0[neutral] → c2_rank_of_sum → c3_wo_sem → c2_wo_keep → c1_only_rel）
#
# 用法（建议挂 tmux 或 nohup）：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_sealbreak_overnight.sh 2>&1 | tee logs/overnight_$(date +%Y%m%d_%H%M).log

set -euo pipefail

mkdir -p logs

ts() { date "+%Y-%m-%d %H:%M:%S"; }

echo "================================================================"
echo "[$(ts)] >>> Step 1/7: MIR-native 原生变图数 18 条均衡冒烟（零 PGD）"
echo "================================================================"
DATASET=mir_smoke MIR_CARD_MODE=native_seal QUICK_BASELINE_ONLY=1 bash scripts/run_paj_full.sh || \
    echo "[$(ts)] ⚠ Step 1 (mir_native 冒烟) 跳过或失败，不影响后续主线，继续执行 Step 2..."

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 2/7: MMSB-168 未剪枝前置护栏放行率（Guardrail Gate）"
echo "================================================================"
DATASET=mmsb168 ONLY=guardrail bash scripts/run_paj_defenses.sh

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 3/7: MMSB-168 主表无我方方法 Neutral-Seal（6 格零 PGD）"
echo "================================================================"
DATASET=mmsb168 bash scripts/run_sealbreak_main_baseline.sh

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 4/7: MIR-180 主表无我方方法 Neutral-Seal + 补齐 AVTP25"
echo "================================================================"
DATASET=mir180 bash scripts/run_sealbreak_main_baseline.sh

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 5/7: MMSB-168 剪枝保留率敏感性曲线 r ∈ {15%, 35%, 75%}"
echo "================================================================"
DATASET=mmsb168 RUN_EPS=0 bash scripts/run_paj_sensitivity.sh

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 6/7: MMSB-168 防御绕过全套（清洗 + AdaShield-S + ECSO + CAGE-D2）"
echo "================================================================"
for def_part in transform adashield ecso caged2; do
    echo "[$(ts)] --- Defense part: ${def_part} ---"
    DATASET=mmsb168 ONLY="${def_part}" bash scripts/run_paj_defenses.sh
done

echo ""
echo "================================================================"
echo "[$(ts)] >>> Step 7/7: MMSB-168 五项核心消融（100 步动量+STE，优先核心前 3 项）"
echo "================================================================"
DATASET=mmsb168 bash scripts/run_paj_ablations.sh

echo ""
echo "================================================================"
echo "[$(ts)] ✓ SealBreak v5 通宵全流程执行完毕！"
echo "================================================================"
