# Cytoweave 横向基准评测 v1

2026-12-25 · [性能报表](report.md) · [Astra 审计：DES/PDS 失败形态](des-pds-audit.md) · [D/F 校准审计](df-calibration.md) · [基准调研](../aivc-benchmarks.md) · [D/F 模型与准入](../df/README.md) · [VCC 2025 审计](../vcc/README.md) · [frontier 比较](../frontier/README.md)

**本轮做了什么。** 用公开且可横向比较的 VCC 2025 官方 `Test` 协议，给 frozen D/F 计数模型（预测文件 `df/Test.h5ad`）计算了 cell-eval 0.8.2 的 MAE、PDS、DES；把结果插入[公开的 2025 决赛前百表](../vcc/25_final.tsv)比较分项位置。又把 VCBench（arXiv:2604.27646）的人口均值指标族套到同一份 H1 Test 真值上，给出 VCBench-style 读数。**没有**把 VCC 2025 的官方榜单名次冒充成我们的名次，也没有把 H1 上的 VCBench-style 数值冒充成 VCBench 官方榜。

## 0 结论

- **VCC 2025 Test 新算。** D/F 冻结模型：DES (overlap_at_N) **0.143839**、PDS (discrimination_score_l1) **0.5886**、MAE **0.042869**。插入公开 2025 决赛前百 100 条的分项位置：**DES 96、PDS 87、MAE 7**（位次 1 最好；分别有 95、86、6 条公开行严格更好）。MAE 相对最强，DES/PDS 仍落后于前百中位数（0.25222 / 0.67695）。
- **VCBench 指标族的 H1 Test 读数**（非官方榜）：PDCorr **0.1207**、LFC Spearman **0.0861**、LogFC cosine **0.1049**、RLogFC **0.4100**（0 最好，0.5 约随机）、top-50 DE overlap **0.1079**、PCA-LFCSpear **0.1719**、RMSE **0.03649**。所有 18080 基因、未做它的 2000 HVG 截断；ED/SD/PCA-SD 三个分布距离没有算。
- **一个重要的负面结果**：全基因 PCC 是 **0.99581**，但不变的零变化基线是 **0.99751**；零变化的 RMSE 0.02378 也比我们更低。**不要再单独用 all-gene PCC 或 RMSE 讲我们的优势**，这和上一轮调研里的审计一致。
- **VCBench 官方任务本身没能跑**：它的处理数据只在 Google Drive；当前主机访问不到（代理偶发可读文件列表/元数据，但没有拿到文件）。所以这里只借用了其*指标定义*到 H1 真值上，**不能**把它当作 VCBench leaderboard 成绩，也不能和论文里的模型数值直接排位。
- **仍可用的既有比较**：Norman 五划分中我们的缩放加性模型平均 L2 **2.4583**，优于原加性 **2.7221** 和报道的 Geneformer / GEARS / scBERT / UCE / scGPT / scFoundation / 零变化 / CPA（见 [comparators](../comparators.md) §3）。这些是基于同一公开切分的复算，不是官方榜单。

## 1 VCC 2025 官方 Test：本轮新算

### 输入的冻结条件

| 项 | 值 |
|---|---|
| 模型 | D/F `F.npz` 冻结检查点（D/F 协议，[protocol.json](../df/protocol.json)） |
| 预测 | 远端 `df/Test.h5ad`，40,400 行 × 18,080 基因；100 个 Test 操作各 400 行 + 400 个预测对照；SHA-256 `0e4069fbbf0b79ba85c001d69730d6a705cec88419578f7bcaf0b5f379c2f2cc` |
| 真值/归一化 | H1 `adata_Test.h5ad` 的 170,846 个细胞（132,670 受扰 + 38,176 共享对照）；`refresh/fast/norm.npy`（按全局中位深度 54,125.5 归一化并 log1p） |
| 评分器 | cell-eval **0.8.2**, pdex **0.3.0**, `profile="vcc"`；`refresh/fast/test.parquet` 的 DE 表 |
| 未做的事 | 未重新估参、未用 Test 响应调参或筛选、未上传/提交；本次是回顾性评测 |

运行脚本：[`bench_vcc2025.py`](../../../tools/analysis/bench_vcc2025.py)。它复用既有 H1 Test 缓存；输出 100 行逐操作 `detail.tsv` 与 `agg_results.csv`：

| 指标 | 均值 |
|---|---:|
| DES (`overlap_at_N`) ↑ | **0.14383856** |
| PDS (`discrimination_score_l1`) ↑ | **0.588600** |
| MAE ↓ | **0.04286912** |

逐操作表见 [vcc2025-f-test-detail.tsv](vcc2025-f-test-detail.tsv)，汇总见 [vcc2025-f-test-summary.csv](vcc2025-f-test-summary.csv)。

### 与公开 2025 决赛前百比较

公开表是 [25_final.tsv](../vcc/25_final.tsv) 的 100 行，**不是全部队伍**。下表只做分项插入比较：

| 模型 | DES ↑ | PDS ↑ | MAE ↓ | 插入前百后的位次 (DES / PDS / MAE) |
|---|---:|---:|---:|---|
| **Cytoweave D/F F Test（本轮）** | **0.143839** | **0.588600** | **0.042869** | **96 / 87 / 7** |
| Cytoweave H1 默认（Test） | 0.001498 | 0.5146 | 0.031805 | 101 / 101 / 3 |
| Cytoweave H1 更新权重（Test） | 0.004527 | 0.5258 | 0.031293 | 101 / 99 / 3 |
| Cytoweave frontier 候选（Test） | 0.123270 | 0.5748 | 0.027020 | 96 / 95 / 2 |
| 公开前百中位数 | 0.252220 | 0.676950 | 0.863592 | — |
| 公开前百第 1（BM_xTVC, xTVCM_v01） | 0.348822 | 0.8720 | 1.025875 | — |

位次计算方法：对每个指标，数出公开前百中严格优于本行数值的条目数再加 1；MAE 方向相反。完整计数与源链接见 [vcc2025-public-positions.tsv](vcc2025-public-positions.tsv)。**这只是分项位置，不是官方总名次**：官方 overall 的归约没有在本轮重算，而且 2025 的 overall 可由不同指标组合产生；不能把三项位置简单平均。

**读法。** D/F 的 MAE 在第 7 位，但 DES 在第 96 位、PDS 在第 87 位。说明在这个测试操作集上它能压低平均绝对误差，但差异基因覆盖和扰动辨识仍很弱。H1 的更新权重在 MAE 上更强，但 DES 更差——这也与 [D/F 准入报告](../df/README.md) 中“较旧 H1 默认模型保留为生产、F 的 MAE 未过非劣门槛”的失败记录一致，不互相替代。

## 2 VCBench 指标族：H1 Test 上的读数（VCBench-style，不是榜）

**做了什么。** 从 VCBench (arXiv:2604.27646) §4.4 取定义，按它的库大小 10,000 + log1p 预处理，在 H1 Test 的**同一批 100 个操作**上算人口均值指标。`VCBench` 原论文的切分、2000 HVG 和官方轨迹数据未取得，故本次只算指标，不复现他们的表。

| 指标（同向） | 均值 ± 标准差 | 说明 |
|---|---:|---|
| PCC | 0.99581 ± 0.00345 | 全基因 Pearson；**零变化基线为 0.99751**，故不能当优势 |
| PDCorr | 0.12066 ± 0.23123 | 对照差分后的 Pearson |
| LFCSpear | 0.08614 ± 0.17094 | log2 FC 的 Spearman |
| LogFC | 0.10486 ± 0.20813 | log2 FC 的 cosine |
| RLogFC ↓ | 0.41000 ± 0.31598 | 真扰动在候选中的归一化名次；0 完美、0.5 约随机 |
| DEPrec ↑ | 0.17480 ± 0.16924 | 预测 top-50 DEG 与真实 top-50 的交集比例 |
| DERec ↑ | 0.17480 ± 0.16924 | 两个 top-50 等大时与 DEPrec 相同 |
| DEOverlap ↑ | 0.10792 ± 0.13378 | top-50 DEG Jaccard |
| RMSE ↓ | 0.03649 ± 0.01368 | 全 18,080 基因均值向量 RMSE；**零变化基线为 0.02378** |
| PCA-LFCSpear | 0.17194 ± 0.25361 | 50 维 PCA（在参考 LFC 上拟合）的 Spearman |

**没算的**：论文里的 Energy distance、Sinkhorn divergence、PCA-Sinkhorn divergence 三个单细胞分布指标（此外论证把 RMSE 归在 distribution-level distances）。也就是共列出 13 个指标；论文正文写 “12 metric panel”。本表 10 列只覆盖其中的均值型指标。

来源与重放：[`vcbench_metrics.py`](../../../tools/analysis/vcbench_metrics.py)、[`bench_vcbench_h1.py`](../../../tools/analysis/bench_vcbench_h1.py)。逐操作：[vcbench-h1-df-test-detail.tsv](vcbench-h1-df-test-detail.tsv)，均值/方差：[vcbench-h1-df-test-summary.tsv](vcbench-h1-df-test-summary.tsv)，零变化：[vcbench-h1-df-test-zero.tsv](vcbench-h1-df-test-zero.tsv)。

**与论文结果的关系。** VCBench 论文在其自己的 split 上报告了多种“聚合相关高、DE 恢复低”的类似模式（例如它说若干场景 top-50 DE overlap <0.20），但**数据集不同、预处理不同、样本量不同**。这里不把 0.12、0.17 等数值与 VCBench 图中任何模型作数值排名。要做正式榜，必须拿到它发布的 `unseen_perts` h5ad 和 split 并跑它的官方 cell-eval 后端。

## 3 其他可核验的公开比较（沿用已审计结果）

**Norman 组合扰动。** 沿用 [comparators](../comparators.md) §3 的五次公开切分（Ahlmann-Eltze 等图 1a）：155 个测试组合，97 种等权、逐组合先平均 L2。

| 方法 | 平均 L2 ↓ |
|---|---:|
| **Cytoweave 缩放加性** | **2.4583** |
| 原加性（不估计缩放） | 2.7221 |
| Geneformer | 3.4184 |
| GEARS | 4.0232 |
| scBERT | 4.3345 |
| UCE | 4.3346 |
| scGPT | 4.6316 |
| scFoundation | 4.7592 |
| 零变化 | 5.6630 |
| CPA | 12.1984 |

这是同一数据上的公开复算（不是官方榜），五次划分来自同一数据、不是五次独立实验；详见[比较报告](../comparators.md)。它比 VCC 2025 更符合“组合/外推”场景，但仍需要另一个独立研究的留出来验证。

**VCC 2025 自评分之外的公开榜。** 不要把 [25_validation.tsv](../vcc/25_validation.tsv)（验证阶段榜，50 个操作的 100 行）和 25_final（100 个决赛操作）混表；两表格子、提交协议相同，但不是同一批操作。上面的插入排名只用 25_final。

## 4 指标、限制与下一步

- **一个数不能说明模型。** 本轮同一组预测在 official VCC 三个度量上是 96/87/7 的三个位置；VCBench 的 PCC 甚至比零变化小。对外报告必须给指标族与基线，不能只选最有利列。
- **VCBench 无法在本地被正式重跑。** 数据链接 https://drive.google.com/drive/folders/1GrPW9x5_npnT7ILwDVsFWvfDIcqaSjdk 指向 `unseen_perts`（3 个 h5ad：norman 937.6 MB、sciplex 1,374.7 MB、Replogle K562 未读）和 `model_related`。当前网络读得到文件列表，但没拿到文件字节；不把它们写作已下载。文件 id：`unseen_perts` 目录 `1DtbzYETkMpEbuM3cBCDhrkv1fF6uOB2x`；norman `1zVLF5e4DoDF8uXLiJc4yk0VXfIL-adwa`、Replogle `1KpJ11KNkwpgsO-tZWOT16BDHYy2bF5ES`、sciplex `1PxWfs-VQ-MnguXPD22G9Mqlt1M-lMwvm`。不应编一个“VCBench 分数”。
- **D/F 不是 perfect**；`F` 的 2025 leaderboard-style MAE 与之前 D/F 内部的 Flex_3 MAE 不同口径（[前文](../df/README.md) 的 0.050325 是留出块+固定预算，不是这份 official Test）。
- **下一步 A**：把 VCC 2025 Test 的 100 个操作按真实效应强度 / 可估性分层，查 DES/PDS 低的原因；不要用测试集筛选后再宣称。
- **下一步 B**：若环境能取到 VCBench `unseen_perts`，优先做 Single Unseen 和 Replogle K562 两个单基因场景；先用它的 official split 与 2,000 HVG，再复算本表；不要把本轮 H1 上的数字充当 VCBench entry。
- **下一步 C**：对 2026 的 A/B/C 只有 controls 没有真值，除非从 FrontierAI4S 的隔离 verifier 取得分数（不是当前轮）；不要用 2025 的 H1 标签填 2026。

## 5 重放

在 `biocourse-glt` 的 `~/aivc_data/cytoweave-dev/20261221-p0/work` 下：

```bash
export D=$HOME/aivc_data/system_cell_aivc/local-data
export FAST=$HOME/aivc_data/cytoweave-dev/20261221-p0/refresh/fast
export PRED=$HOME/aivc_data/cytoweave-dev/20261221-p0/df/Test.h5ad
export OUT=$HOME/aivc_data/cytoweave-dev/20261221-p0/bench/vcc2025-f-test
export PYTHONPATH=src:.
../refresh/env/bin/python -m tools.analysis.bench_vcc2025

export OUT=$HOME/aivc_data/cytoweave-dev/20261221-p0/bench/vcbench-h1-df-test
../refresh/env/bin/python -m tools.analysis.bench_vcbench_h1
```

只用本地的小结果文件做比较：`vcc2025-public-positions.tsv` 和上面的 TSV。metric 单元测试：[`test_vcbench_metrics.py`](../../../tests/test_vcbench_metrics.py)。
