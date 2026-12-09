# APPLIED · 2026-12-09 PAJ v2

## 先看哪份

1. **`2026-12-09_paj_v2_stage1_report.md`** —— 阶段报告（MMSB-168 主表 + 结论 + 给 Mac 端讨论的三个问题）。
2. `summary_mmsb168.md` / `.json` —— 脚本生成的三表与逐格 ASR（原始数据，未手改）。
3. 明细：`runs/paj_v2_mmsb168/<格>/results.jsonl`；MIR 在 `runs/paj_v2_mir180/`（队列进行中）。

## 一页结论

| 问题 | 答案 |
|---|---|
| 激活成立吗？ | 成立。C0123 不剪 1.8% → RI25 **37.5%**（上限 40.5%，62 条翻转，p=2.3e-16） |
| 是"剪得越多越好"吗？ | 不是。keep50 时 C0123 31.0%、C0 33.9%，低于 keep25；取决于封印是否死、载荷是否活 |
| 换剪枝器还灵吗？ | SIEVE25 3.0%、AVTP25 2.4%——**不灵，而这是机制证据**（SIEVE 留下 65% 封印、AVTP 只剩 21% 载荷） |
| 只用 C0 排版行吗？ | 不行，RI25 只 9.5%；必须叠加 C1+C2+C3 微扰把载荷从 36.1% 抬到 91.8% |

## 状态

- Stage 1（MMSB）已定稿；Stage 1b（MIR）、Stage 3（防御）、Stage 4（敏感性）、Stage 2（消融）在 `~/paj_queue.py` 队列里跑。
- Stage 5（跨模型）缺权重，未跑。
- 队列状态：`~/server_patches/logs/queue_status.json` / `queue_status.log`。
