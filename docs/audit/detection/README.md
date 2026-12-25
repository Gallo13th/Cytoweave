# 四十八、单细胞检测概率与跨背景验证

[上一版响应模型](../../math/47-perturbation-atlas.md) · [800 条逐操作分数](detect-targets.tsv) · [配对区间](detect-gains.tsv) · [检测概率诊断](detection-check.tsv) · [独立研究](wtc-transfer.tsv)

## 从平均响应到细胞

记 $p_{0g}$ 为 H1 训练对照的检测率，$h_{pg}$ 为上一版对数响应预测。检测事件只指观测计数大于零，不能直接当作转录开关。以等效检测强度 $a=-\log(1-p)$ 建模，假定扰动使强度乘以 $\exp(\beta h)$。由零事件概率得到

$$\hat p_{pg}=1-(1-p_{0g})^{\exp(\beta_g h_{pg})}.$$

这是工作假设，不要求表达计数本身服从 Poisson。固定 $\beta=1$ 是单位斜率模型。训练时按每组 $(k+0.5)/(n+1)$ 平滑检测率，$k$ 是阳性细胞数。按对照检测率 0.01、0.05、0.2、0.5、0.85、0.98 分层，仅在 [0.001,0.999] 内的非靶点坐标拟合。令 $y$ 是实测两组 log1p 每百万组计数之差，$r=\log(a_p/a_0)$，每层取 $\max(0,\sum yr/\sum y^2)$。极端丰度沿用端点层斜率。[七个参数](slopes.tsv)从 4.859 到 0.768。此回归描述同一矩阵派生的两个量之间的关联，预测时只能输入外推的 $h$。

对 400 个模板，每基因用均匀随机数取 $k_g=\lfloor400\hat p_g+U_g\rfloor$。按原计数降序、并列随机取前 $k_g$ 个细胞，形成支持集 $A$。每个阳性位置先分配一个计数。对原模板池的基因总计数做上一章的指数倾斜得 $M_g$，将 $(M_g-k_g)_+$ 在阳性位置按 $\max(1,X_{ig})$ 比例分配。随后按行重标到剩余深度 $L_i-\sum_g A_{ig}$，空权重在阳性位置均分。使用上一章的累计舍入后加回 $A$。行深度和每列阳性数均逐项验证，若不可行则停止。列总量只近似满足。

[分层模型记录](elastic-changes.tsv)每操作平均约 63147 个零位置转为阳性，16883 个阳性转零。列总量绝对偏差之和占总量 0.383%。另见[固定斜率](unit-changes.tsv)与[仅通路](elastic_path-changes.tsv)。相同模板、排序和随机数有助于配对比较。与上一版相比同时改变了支持集和正计数分配，不能单独归因于其中一项。

## H1 回顾实验

原始计数重算的分组总和与已存聚合数据完全一致。训练、验证、测试分区的 38176 个对照条码全部重合。只按操作留出，不把对照算成三次重复。预测冻结后，在原测试面板重放 cell-eval 0.8.2 和 pdex 0.3.0。

| 模型 | DES ↑ | 去掉直接命中贡献 | MAE ↓ | PDS ↑ | 平均显著数 | 调用量上界 |
|---|---:|---:|---:|---:|---:|---:|
| 旧联合生成 both | .017969 | .010792 | .033396 | .5215 | 70.71 | .188809 |
| 新生成仅通路 elastic_path | .043324 | .036147 | .029345 | .5178 | 443.07 | .456288 |
| 联合固定斜率 unit | .055786 | .048609 | .029415 | .5217 | 568.27 | .494132 |
| 联合分层 elastic | .055235 | .048058 | .029395 | .5218 | 559.97 | .491228 |

- 相对旧联合模型，分层模型 DES 增益 .037266，95% 面板内区间 [.031927,.042526]，80 胜 18 平 2 负。全部增益来自非直接命中。MAE 降低 .004001 [.003557,.004427]。PDS 增益 .0003 [−.0145,.0163]。
- 固定新生成方式与分层参数，加入两份外部图谱后 DES 提高 .011911，PDS 提高 .0040，MAE 略差。相对固定斜率，分层仅改善 MAE 约 .000020，DES 差异区间跨零。维持候选分支，不替换旧默认模型。配对重抽 5000 次，种子 42，未考虑多次探索和生成种子差异。
- 同[真实拆分](../atlas/sampling.tsv)的 73 项中，分层模型平均检出 531 个，仍低于真实两组的 857 和 898。当前 DES 已远低于自身调用量上界，应检查新增调用的身份与排序。
- 与[2025 官方公开前百](../vcc/25_final.tsv)直接比较，分层模型的 MAE 仅有 1 条更好，PDS 有 98 条更好，DES 有 100 条更好。不能由此确定总名次。

### 检测率本身

只比较非直接靶点，分层模型验证与测试 RMSE 为 .027156、.027057，零变化为 .027619、.027513。检测率 MAE 分别 .012213、.012390，均略差于零变化 .012107、.012241。这里的 MAE 与比赛全基因组表达误差不同。诊断表中 conditional_ 使用实测响应作为输入，只用于检查观测关系。测试集条件分层 RMSE .016225，条件单位斜率 .015037。实测响应替换预测值带来明显变化，提示需要改进上游响应，但这两个统计量来自同一数据，不构成可达性保证。

## WTC 多能干细胞独立研究

[GSE176038](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176038) 的四个 D0 iPSC WTC 文库。六份文件已在远端校验，[地址](urls)与[指纹](wtc.sha256)可复核。表达矩阵有 60497 行、63011 个条码，包含非整数，只用是否非零。按条码对齐，保留最大分配计数至少 5 且占总分配量至少 80% 的细胞，共 53392 个。90% 的敏感性分析保留 47556 个。此为本次分析规则，未复刻原作者分配。

对每个操作，以条码后缀分池，减去同池 NTC 检测率，再按操作在各池的细胞数加权。取唯一同名基因并剔除当前靶点，每项 16991 个坐标。用 14 个共有训练操作拟合 $\gamma=\operatorname{clip}_{[0,1]}(\sum xy/\sum x^2)$，其中 $x$ 为 WTC 检测率变化，$y$ 为 H1 平滑检测率变化。验证 2 项，测试 4 项。该数据未输入上方 H1 比赛重放。

主分析系数 .37825，测试平均 MSE 从直接迁移 .001801 降至 .001372，零变化 .001374。只有 EP300 优于零变化，BRPF1 极接近，MED23 与 RRM2 均退步。90% 时系数 .34280，测试平均 MSE .001372。操作太少，不能声称普遍获益。Feng 及 KOLF2.1J 的[镜像清单](https://huggingface.co/datasets/Boom5426/iPSC-CRISPRi-PerturbSeq/blob/main/README.md)可查，实际下载接口超时或拒绝访问，未计入。

## 远端重放

沿用[图谱实验](../atlas/README.md)目录、环境和输入，FAST 为原始评分目录，CAL 为上版含 updated 的目录。H1 预测需要先生成 path.npz、both.npz，比较还需前轮全部评分输出。WTC 下载在空目录执行。

~~~bash
export PYTHONPATH="$REPO/src:$REPO" OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 POLARS_MAX_THREADS=4
for s in Training Validation Test fit; do python -m tools.analysis.h1_detect_fit "$s" || exit 1; done
for m in unit elastic elastic_path; do python -m tools.analysis.vcc_tilt "$m" "$FAST" || exit 1; done
python -m tools.analysis.h1_detect_check
python -m tools.analysis.vcc_compare "$FAST" "$CAL" --detection
mkdir -p wtc
(cd wtc && while read -r url; do curl -fsSLO "$url" || exit 1; done < "$REPO/docs/audit/detection/urls" && sha256sum -c "$REPO/docs/audit/detection/wtc.sha256") || exit 1
python -m tools.analysis.wtc_detection
~~~

[参数估计](../../../tools/analysis/h1_detect_fit.py) · [生成算法](../../../src/cytoweave/detection.py) · [检测率验证](../../../tools/analysis/h1_detect_check.py) · [WTC 迁移](../../../tools/analysis/wtc_detection.py)
