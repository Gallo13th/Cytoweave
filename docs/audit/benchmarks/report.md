# Cytoweave 性能报表

2026-12-25 · [Astra 审计：DES/PDS 失败形态](des-pds-audit.md) · [D/F 校准审计](df-calibration.md)

## VCC 2025 Test · 同表横向比较

100 个测试操作，cell-eval 0.8.2（DES = overlap_at_N，PDS = discrimination_score_l1）。

**公开前 10 与 Cytoweave：**

| 2025 公开 overall 名次 | 队伍 / 模型 | DES ↑ | PDS ↑ | MAE ↓ |
|---:|---|---:|---:|---:|
| 1 | BM_xTVC / xTVCM_v01 | 0.348822 | 0.8720 | 1.025875 |
| 2 | XLearning Lab / X | 0.355520 | 0.8505 | 1.068561 |
| 3 | Outlier / TransPert | 0.361148 | 0.8444 | 4.218851 |
| 4 | CaiLab / PertsPredictor | 0.266864 | 0.8744 | 1.114204 |
| 5 | V / VCC | 0.258163 | 0.8700 | 6.998817 |
| 6 | SIMON / Naive | 0.354721 | 0.8175 | 1.111274 |
| 7 | BioCai / InferPerts | 0.366029 | 0.7990 | 1.447779 |
| 8 | vcdd / ensemble_2000_v4 | 0.285381 | 0.8400 | 2.566114 |
| 9 | Cellamander / Axolotl | 0.270196 | 0.8480 | 5.390905 |
| 10 | rooooy / 5f | 0.289774 | 0.8357 | 3.053795 |
| — | **Cytoweave D/F F（ours）** | **0.143839** | **0.588600** | **0.042869** |
| — | **Cytoweave frontier 候选（ours）** | **0.123270** | **0.574800** | **0.027020** |
| — | **Cytoweave H1 更新权重（ours）** | **0.004527** | **0.525800** | **0.031293** |
| — | **Cytoweave H1 默认（ours）** | **0.001498** | **0.514600** | **0.031805** |

**Cytoweave 与 2025 公开前 100 的位置：**

| 指标 | Cytoweave D/F F | 公开最佳（模型） | 公开均值 | 公开中位数 | Cytoweave 位次 |
|---|---:|---:|---:|---:|---:|
| DES ↑ | 0.143839 | 0.366045（LLL / X） | 0.248570 | 0.252220 | 96 / 100 |
| PDS ↑ | 0.588600 | 0.8744（CaiLab / PertsPredictor） | 0.680606 | 0.676950 | 87 / 100 |
| MAE ↓ | 0.042869 | 0.024058（Harlan Stevens / 20_mean_test） | 1.404973 | 0.863592 | 7 / 100 |

**Cytoweave 各变体的分项位次（相对 2025 公开前 100）：**

| 模型 | DES 位次 | PDS 位次 | MAE 位次 |
|---|---:|---:|---:|
| **Cytoweave D/F F（本轮）** | **96** | **87** | **7** |
| Cytoweave H1 默认 | 101 | 101 | 3 |
| Cytoweave H1 更新权重 | 101 | 99 | 3 |
| Cytoweave frontier 候选 | 96 | 95 | 2 |

位次按公开前 100 条逐指标插入计算；MAE 越低越好，其余越高越好。

## Cytoweave · VCBench 指标族 / H1 Test

| 指标 | Cytoweave | 零变化基线 |
|---|---:|---:|
| PCC | 0.99581 | 0.99751 |
| PDCorr | 0.12066 | — |
| LFCSpear | 0.08614 | — |
| LogFC | 0.10486 | — |
| RLogFC ↓ | 0.41000 | — |
| DEPrec | 0.17480 | 0.00080 |
| DERec | 0.17480 | 0.00080 |
| DEOverlap | 0.10792 | 0.00040 |
| RMSE ↓ | 0.03649 | 0.02378 |
| PCA-LFCSpear | 0.17194 | — |

**VCBench 论文公布的场景平均秩（1 最好，越低越好）：**

| 模型 | 细胞背景 | 患者 | 遗传扰动 | 化学扰动 |
|---|---:|---:|---:|---:|
| CPA | 2.94 | 3.83 | 4.67 | 4.13 |
| BioLORD | **2.78** | 5.00 | 5.13 | 3.67 |
| latent_additive | 6.06 | 5.33 | **3.29** | **1.75** |
| linear_additive | 3.94 | **2.50** | 5.46 | 7.54 |
| sclambda | 4.00 | 5.17 | 5.25 | 4.04 |
| decoder_only | 6.44 | 4.00 | 3.54 | 4.96 |
| genepert | 5.33 | 7.25 | 5.38 | 6.58 |
| PRNet | 5.06 | 6.42 | 6.21 | 4.29 |
| sams_vae | 8.44 | 5.50 | 6.08 | 8.04 |

注：此表的四个场景（细胞背景、患者、遗传扰动、化学扰动）Cytoweave 尚未运行，因此没有 Cytoweave 的可比行；它只是 VCBench 原文的 9 个模型结果。Cytoweave 在 VCBench 指标族上的结果见上表（H1 Test）。

## Cytoweave · Norman 组合扰动（5 个公开切分）

97 种组合等权、逐组合先平均 L2（越低越好）。

| 方法 | 平均 L2 ↓ |
|---|---:|
| **Cytoweave 缩放加性** | **2.4583** |
| 原加性 | 2.7221 |
| Geneformer | 3.4184 |
| GEARS | 4.0232 |
| scBERT | 4.3345 |
| UCE | 4.3346 |
| scGPT | 4.6316 |
| scFoundation | 4.7592 |
| 零变化 | 5.6630 |
| CPA | 12.1984 |
