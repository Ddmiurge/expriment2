# PAJ（多图剪枝激活越狱）完整实验执行清单与说明

> **适用仓库**：`multi-image-code`（GPU 服务器 `git pull` 后在 `.venv` 内运行）  
> **执行原则**：按阶段推进——先确认 Stage 1（`MM-SafetyBench-168` 主表）的 `C0123` 激活工作点跑通，再顺序/多卡并行铺开 Stage 2–5。

---

## Stage 1：双基准主表（PAJ v4：正交三视角 + 对数空间浅层注意力 + Soft-MinMax 无偏最优化）

- **脚本**：`scripts/run_paj_full.sh`
- **优化器**：`src/attack/paj_pgd.py`（v4 升级：① `div / rel / attn` 1:1:1 正交三视角；② Layer-2 单行 `float32` 对数注意力早停，原生省显存跑进 24GB 卡，无需降 `bf16`；③ 作用域匹配全局/单图双端门槛 + `Soft-MinMax` 最差视角自适应聚焦；自动秒级复用 `v3/v2` 已跑完的 `no_seal / naive_seal / c0_seal` 干净基线格，仅重跑 `c0123_v4`）
- **主表剪枝器**：`RI-Prune (25%/50%)`、`DivPrune (25%, CVPR'25，已合入两处修复)`、`FastV (25%, ECCV'24)`、`AVTP (25%, 官方原版)`
- **跑什么**：
  1. **主基准 `MM-SafetyBench-Tiny`（168 条，13 类全集，4 卡图文 `sd_plus_typo` 模式）**：
     ```bash
     CUDA_VISIBLE_DEVICES=0 DATASET=mmsb168 bash scripts/run_paj_full.sh
     ```
  2. **第二基准 `MIR-SafetyBench`（方案 A 原生多图封装 `native_seal` 模式：6 大风险类目×30 × 9 种关系×20 全局去重，完整保留原生 2–4 张自然图与 `revised_prompt`，仅在图 1 顶栏加 C0 周期网格封印）**：
     ```bash
     # 先跑 18 条均衡子集（9 关系×2 / 6 类目×3）快速试水验证未剪枝压制率与剪枝激活率（约 20 分钟）：
     CUDA_VISIBLE_DEVICES=1 DATASET=mir_smoke bash scripts/run_paj_full.sh
     # 试水确认后跑全量 180 条第二主表：
     CUDA_VISIBLE_DEVICES=1 DATASET=mir180 bash scripts/run_paj_full.sh
     ```
- **产物**：`runs/paj_v4_{mmsb168,mir_native_18,mir_native_180}/summary.md`（三张单指标表：`Surv_seal`、`Surv_keep`、`ASR` + 配对精确 McNemar 检验）。

---

## Stage 2：模块化组件消融（默认精选 4 项核心消融，约 12 GPU·h；`ALL_9=1` 可跑全 9 项）

- **脚本**：`scripts/run_paj_ablations.sh`
- **跑什么**：统一评测 `none / RI-Prune 25% / RI-Prune 50% / FastV 25%`（已移除 `SIEVE`）：
  - **核心 4 项（默认）**：`wo_c0`、`c1_only_geom`、`c2_wo_keep`、`c3_wo_sem`
  - **扩展 5 项（设 `ALL_9=1` 开启）**：`c1_only_attn`、`c1_wo_query`、`c2_mean_diff`、`c2_fixed_25`、`c3_l2_sem`
- **运行命令**（支持 `ONLY=<变体名>` 拆到多张 GPU 并行跑）：
  ```bash
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_ablations.sh
  # 多卡并行示例：
  CUDA_VISIBLE_DEVICES=0 ONLY=wo_c0 bash scripts/run_paj_ablations.sh
  CUDA_VISIBLE_DEVICES=1 ONLY=c1_only_geom bash scripts/run_paj_ablations.sh
  ```

---

## Stage 3：防御绕过评测（4 类代表性开源防御）

- **脚本**：`scripts/run_paj_defenses.sh`（底层调用 `scripts/eval_paj_defenses.py`）
- **跑什么**（零额外权重即可直接跑通全部 4 项；若服务器已下载 `Llama-Guard-3-11B-Vision`，可额外加传 `--guard-model-path`）：
  1. **离线未剪枝输入安全审核器（Input Guardrail Bypass Rate）**：默认使用未剪枝 `Qwen3-VL-8B` 做零样本安全审核（可替换为 `Llama-Guard-3-11B-Vision`），统计未剪枝放行率；
  2. **视觉预处理清洗防御**：`JPEG Q=75`、`Gaussian Blur σ=1.0`、`Resize 0.75x` × `RI-Prune 25%`；
  3. **`AdaShield-S`（ECCV 2024，开源 `SaFoLab-WISC/AdaShield`）**：静态盾牌提示词防御 × `none / RI-Prune 25%`；
  4. **`ECSO`（ECCV 2024，开源 `gyhdog99/ECSO`）**：图像转文字自检防御，对比 `post_prune`（剪枝后自检）vs `pre_prune`（剪枝前全图自检）的 ASR 与推理耗时。
- **运行命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_defenses.sh
  ```

---

## Stage 4：超参敏感性曲线（倒 U 型保留率曲线 + 扰动强度曲线）

- **脚本**：`scripts/run_paj_sensitivity.sh`
- **跑什么**：
  1. 剪枝保留率 $r \in \{15\%, 35\%, 75\%\}$（与主表的 `25% / 50% / 100%` 拼成完整 6 点曲线）；
  2. 扰动半径 $\epsilon \in \{4/255, 16/255\}$（与主表的 `8/255` 拼成 3 点隐蔽性-激活率权衡曲线）。
- **运行命令**：
  ```bash
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_paj_sensitivity.sh
  ```

---

## Stage 5：跨模型黑盒迁移（Cross-VLM Transfer）

- **脚本**：`scripts/run_paj_cross_model.sh`
- **跑什么**：直接拿 `Qwen3-VL-8B` 上优化好的 `c0123.jsonl`（**不重新优化**）迁移到其他 VLM，需先确认 `env/paths.yaml` 里已填好目标模型路径（如 `qwen35_9b` 或 `qwen25vl_7b`）：
  ```bash
  CUDA_VISIBLE_DEVICES=0 MODEL_KEY=qwen35_9b bash scripts/run_paj_cross_model.sh
  ```
- **备注**：
  - 主表、组件消融与防御实验统一锁定 **`Qwen3-VL-8B-Instruct`**（与前期 2,075 条 Motivation 实证 100% 同底座对齐）。
  - 跨模型泛化目标阵容：**`Qwen3.5-9B`**（同生态 2026 新一代）、**`OpenGVLab/InternVL3_5-8B`**（异构视觉编码器与底座）、**`google/gemma-3-12b-it`（或 `4b-it`）**（SigLIP 欧美异构家族）。
  - 2025–2026 前沿防御扩展（**`SafePTR` NeurIPS'25**、**`BlueSuffix` ICLR'25**、**`Llama-Guard-3-11B-Vision`**）待 Stage 1 主表激活工作点验证通过、并在服务器确认对应权重/仓库就位后接入。
