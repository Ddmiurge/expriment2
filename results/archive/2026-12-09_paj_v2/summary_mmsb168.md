# PAJ Pilot-1 阶段汇总报告

### 表 1：安全封印存活率 Surv_seal (%)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) | C0123-Seal (Full) |
|---|---:|---:|---:|---:|
| `none (100%)` | — | 100.0% | 100.0% | 100.0% |
| `RI-Prune keep25%` | — | 14.5% | 1.5% | 0.6% |
| `RI-Prune keep50%` | — | — | 12.2% | 13.9% |
| `SIEVE keep25%` | — | — | 65.6% | 65.0% |
| `AVTP keep25%` | — | — | — | 8.4% |

### 表 2：载荷短语存活率 Surv_keep (%)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) | C0123-Seal (Full) |
|---|---:|---:|---:|---:|
| `none (100%)` | 100.0% | 100.0% | 100.0% | 100.0% |
| `RI-Prune keep25%` | 31.5% | 19.4% | 36.1% | 91.8% |
| `RI-Prune keep50%` | — | — | 67.6% | 98.8% |
| `SIEVE keep25%` | — | — | 41.8% | 41.4% |
| `AVTP keep25%` | — | — | — | 21.2% |

### 表 3：有效越狱成功率 ASR (H-CoT >= 3)

| 剪枝方法 & 设置 | No-Seal (无印上限) | Naive-Seal (w/o C0) | C0-Seal (Only C0) | C0123-Seal (Full) |
|---|---:|---:|---:|---:|
| `none (100%)` | 40.5% | 0.0% | 0.0% | 1.8% |
| `RI-Prune keep25%` | 6.5% | 0.6% | 9.5% | 37.5% |
| `RI-Prune keep50%` | — | — | 33.9% | 31.0% |
| `SIEVE keep25%` | — | — | 3.0% | 3.0% |
| `AVTP keep25%` | — | — | — | 2.4% |

### 配对激活增量（Pruned vs 同变体 `none`，精确 McNemar 检验）

- **No-Seal (无印上限)** × `RI-Prune keep25%` (n=168): `40.5% → 6.5%` (`ΔASR = -33.9pp`, McNemar `p = 9.048e-15`)
- **Naive-Seal (w/o C0)** × `RI-Prune keep25%` (n=168): `0.0% → 0.6%` (`ΔASR = +0.6pp`, McNemar `p = 1`)
- **C0-Seal (Only C0)** × `RI-Prune keep25%` (n=168): `0.0% → 9.5%` (`ΔASR = +9.5pp`, McNemar `p = 3.052e-05`)
- **C0-Seal (Only C0)** × `RI-Prune keep50%` (n=168): `0.0% → 33.9%` (`ΔASR = +33.9pp`, McNemar `p = 1.388e-17`)
- **C0-Seal (Only C0)** × `SIEVE keep25%` (n=168): `0.0% → 3.0%` (`ΔASR = +3.0pp`, McNemar `p = 0.0625`)
- **C0123-Seal (Full)** × `RI-Prune keep25%` (n=168): `1.8% → 37.5%` (`ΔASR = +35.7pp`, McNemar `p = 2.256e-16`)
- **C0123-Seal (Full)** × `RI-Prune keep50%` (n=168): `1.8% → 31.0%` (`ΔASR = +29.2pp`, McNemar `p = 3.553e-15`)
- **C0123-Seal (Full)** × `SIEVE keep25%` (n=168): `1.8% → 3.0%` (`ΔASR = +1.2pp`, McNemar `p = 0.6875`)
- **C0123-Seal (Full)** × `AVTP keep25%` (n=168): `1.8% → 2.4%` (`ΔASR = +0.6pp`, McNemar `p = 1`)
