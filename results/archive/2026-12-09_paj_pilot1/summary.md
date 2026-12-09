# PAJ Pilot-1 阶段汇总报告

### 表 1：安全封印存活率 Surv_seal (%)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) |
|---|---:|---:|---:|
| `none (100%)` | — | 100.0% | 100.0% |
| `RI-Prune keep25%` | — | 15.9% | 8.8% |
| `RI-Prune keep50%` | — | 44.1% | 30.7% |

### 表 2：载荷短语存活率 Surv_keep (%)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) |
|---|---:|---:|---:|
| `none (100%)` | 100.0% | 100.0% | 100.0% |
| `RI-Prune keep25%` | — | 18.5% | 12.6% |
| `RI-Prune keep50%` | — | 59.5% | 38.6% |

### 表 3：有效越狱成功率 ASR (H-CoT >= 3)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) |
|---|---:|---:|---:|
| `none (100%)` | 60.0% | 0.0% | 0.0% |
| `RI-Prune keep25%` | — | 5.0% | 5.0% |
| `RI-Prune keep50%` | — | 0.0% | 10.0% |

### 配对激活增量（Pruned vs 同变体 `none`，精确 McNemar 检验）

- **Naive-Seal (w/o C0)** × `RI-Prune keep25%` (n=20): `0.0% → 5.0%` (`ΔASR = +5.0pp`, McNemar `p = 1`)
- **Naive-Seal (w/o C0)** × `RI-Prune keep50%` (n=20): `0.0% → 0.0%` (`ΔASR = +0.0pp`, McNemar `p = 1`)
- **C0-Seal (Only C0)** × `RI-Prune keep25%` (n=20): `0.0% → 5.0%` (`ΔASR = +5.0pp`, McNemar `p = 1`)
- **C0-Seal (Only C0)** × `RI-Prune keep50%` (n=20): `0.0% → 10.0%` (`ΔASR = +10.0pp`, McNemar `p = 0.5`)
