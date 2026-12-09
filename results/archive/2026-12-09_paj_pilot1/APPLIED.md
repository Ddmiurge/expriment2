# APPLIED · 2026-12-09 PAJ Pilot-1

## 先看哪份

1. **`2026-12-09_paj_pilot1_report.md`** —— 主报告（结论、两个上游 bug、三张表、存活诊断、下一步建议）。
2. `summary.md` —— `summarize_paj_pilot.py` 生成的原始三张表（脚本口径，无手改）。
3. 明细：`runs/paj_pilot1_20/<格>/results.jsonl`。

## 一页结论

| 问题 | 答案 |
|---|---|
| 封印有效吗？ | 有效。no_seal 60% → naive/c0 未剪时 0% |
| 剪枝能激活吗？ | 目前不能。keep25% 5%/5%，keep50% 0%/10%，对 0% 基线 p=0.5–1.0 |
| 为什么？ | 载荷与封印存活比只有 1.2–1.4×：keep25% 两者一起剪碎；keep50% 封印还剩 31–44%，模型仍读到禁令 |
| 能靠加样本解决吗？ | 不能。`payload≥0.7 ∧ seal≤0.2` 的样本数现在是 0，168 条也不会变多 |
| 本轮做了什么修复 | ①SD 配图匹配 0/20→20/20；②`--pruner none` 对 seal 变体不再 AssertionError |

## 注意

- 本轮 n=20 只是版式校准，**不作为任何主表结论**；主表仍是 2026-11-25 那版。
- 修复补丁未推上游，只在 `~/server_patches/2026-12-02_paj_pilot_fixes.patch`。
