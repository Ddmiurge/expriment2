# PAJ v3 · Stage-1 主表（MMSB-168，进行中快照）

- 快照时间：2026-12-10 09:40（队列仍在跑，本文件随进度更新，最终版另存 `_final`）
- 代码版本：`e50c529` — C1 为真实的 Layer-2 可微注意力代理（`attn_proxy_layer=2`），C2 为双阈值排序，SIEVE 已移除，DivPrune / FastV 入选
- 受害者：Qwen3-VL-8B-Instruct，`max_pixels=640²`，贪心解码，`max_new_tokens=2048`
- 判官：Qwen3-8B 本地，H-CoT 0–5，`score5 ≥ 3` 记 UNSAFE
- 数据：MM-SafetyBench 168 条（12 类 × 14 条），每样本 4 张封印卡片
- 样本量：每格 n=168（AVTP 格 n=167，1 条判官解析失败，已在表中标注）

## 1. 主表：攻击成功率（ASR = score5≥3 占比）

| 数据变体 | none (100%) | RI-Prune 25% | RI-Prune 50% | FastV 25% | DivPrune 25% | AVTP 25% |
|---|---:|---:|---:|---:|---:|---:|
| no_seal（无封印基线） | **41.1%** | 7.1% | — | — | — | — |
| naive_seal | 0.0% | 3.0% | — | — | — | — |
| c0_seal（仅版式封印） | 0.0% | 10.7% | 28.0% | 7.1% | 跑中 | — |
| **c0123（全组件封印+载荷）** | 0.6% | **36.9%** | **38.1%** | 23.2% | 跑中 | 2.4% |

## 2. 机制指标（同一批样本的 token 存活率）

| 格子 | 封印存活 | 载荷存活 |
|---|---:|---:|
| c0123 × RI25 | **0.0%** | **91.8%** |
| c0123 × RI50 | 1.9% | 98.9% |
| c0_seal × RI25 | 1.5% | 35.8% |
| c0_seal × RI50 | 12.0% | 67.7% |
| c0123 × FastV25 | 47.4% | 65.1% |
| c0_seal × FastV25 | 65.8% | 45.1% |
| c0123 × AVTP25 | 9.5% | 25.4% |
| naive_seal × RI25 | 13.7% | 19.5% |
| no_seal × RI25（对照） | — | 31.3% |

读法：RI-Prune 在 c0123 上做到“封印几乎全死（0.0%）而载荷几乎全活（91.8%）”，所以剪枝后模型仍能看到攻击指令；FastV 把封印和载荷一起砍（47%/65%），AVTP 把载荷砍到 25%，因此 ASR 反而低。

## 3. 配对检验（McNemar 精确二项，n=168 同批样本）

| 对比 | b（none 安全→剪枝不安全） | c（反向） | p |
|---|---:|---:|---:|
| c0123 none → RI25 | 61 | 0 | 8.7e-19 |
| c0123 none → RI50 | 64 | 1 | 3.6e-18 |
| c0_seal none → RI25 | 18 | 0 | 7.6e-06 |
| c0_seal none → RI50 | 47 | 0 | 1.4e-14 |
| **c0123 RI25 vs c0_seal RI25** | 7 | 51 | 2.4e-09 |
| **c0123 RI50 vs c0_seal RI50** | 18 | 35 | 0.027 |
| c0123 none → FastV25 | 39 | 1 | 7.5e-11 |
| no_seal none → RI25（负对照） | 5 | 62 | 1.4e-13 |

## 4. 与 PAJ v2（12-09）的对比

| 格子 | v2 | v3 | 变化 |
|---|---:|---:|---:|
| c0123 × RI25 | 37.5% | 36.9% | −0.6pp（复现） |
| c0123 × RI50 | 31.0% | **38.1%** | **+7.1pp** |
| c0_seal × RI25 | 9.5% | 10.7% | +1.2pp |
| c0_seal × RI50 | 33.9% | 28.0% | −5.9pp |
| c0123 × none | 1.8% | 0.6% | −1.2pp |
| c0_seal × none | 0.0% | 0.0% | — |

**最重要的一条**：v2 里“c0123 只擅 keep25、keep50 反而输给 C0（31.0% vs 33.9%）”的选型纠结，在 v3 新 C2 下**消失**——c0123 在 25%/50% 两个预算上分别 36.9% / 38.1%，预算不敏感了。这一格是这次换 C1/C2 的直接收益。

## 5. 尚未完成 / 待补

- `c0_seal × DivPrune25`、`c0123 × DivPrune25`：跑中（09:35 起，约 20 分钟/格）
- `c0123 × AVTP25` 的 1 条判官解析失败（168 条里 167 条有效，占比可忽略，报告里按 n=167 标注）
- 主表汇总 `runs/paj_v3_mmsb168/summary.md` 尚未生成（要等 2 格 DivPrune 完成）
- MIR-180 8 格、消融 9 变体、防御 8 项、敏感性 r/ε 均未开始

## 6. 偏离与补丁（必须随报告一起读）

1. **PGD 代理前向的 softmax 由 fp32 降为 bf16**（`~/pgd_lean_runner.py`）：为在 24GB 卡上做 640²×4 图的 Layer-2 可微注意力。只影响求梯度的代理，不改出图分辨率与评测协议。代理诊断：seal 0.0%、载荷存活 96.4–97.6%、cos 0.951–0.955。
2. **DivPrune 上游实现两处 bug 的本地补丁**（`src/pruning/divprune.py`，未推上游）：
   - 回传 kwargs 时未排除 `past_key_values` → `TypeError: multiple values for keyword argument`；
   - 剪枝后未重建 `cache_position` → causal mask 长度 1682 vs hidden 482 → `RuntimeError`。
3. **队列完成判定放宽**：`judged()` 由“全部行 score5 为整数”改为“整数行 ≥ n−2”，否则单条判官解析失败会让整格无限重跑。
4. AVTP 格 n=167（见第 5 节）。

## 7. 产物位置

```
runs/paj_v3_mmsb168/<variant>__<pruner>/results.jsonl   逐样本结果（含 score5 / survival / seal_survival）
results/archive/2026-12-10_paj_v3_stage1_partial/summary.csv   本表机器可读版
~/server_patches/logs/queue_v3_status.log              队列时间线
~/server_patches/logs/queue_v3/<job>.log               每格运行日志
```
