# 参赛模型的数据如何用于 Cytoweave

[数学推导](../../math/47-perturbation-atlas.md) · [逐条来源索引](sources-by-entry.tsv) · [操作覆盖](coverage.tsv) · [拟合权重](weights.json) · [上版 H1 结果](../vcc/README.md)

## 哪些训练信息有据可查

根据 [Arc 2025 赛后报告](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up) 和 [Arc 2026 赛后报告](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up) 整理。2026 主办方未要求队伍公开代码和权重。下表区分模型预训练、训练用实验数据和推理时参考。最后一列是本项目的取舍。

| 队伍与模型 | 可核实的信息 | 可用于约束的量 |
|---|---|---|
| 2025 BM_xTVC，xTVCM_v01 | 改进 scFoundation 的单细胞预训练、蛋白表征、公开扰动数据子集、训练集差异频率和均值。具体子集未列全 | 按表达丰度和测序深度建检测概率，训练折内估计响应频率。不能拿原始 scFoundation 总规模代替参赛训练规模 |
| 2025 XLearning Lab，X | ESM-2 蛋白向量、聚合对照和 UMI 信息 | 优先用已知同源关系、GO/KEGG 和结构域作相似度。仅对注释稀缺的操作考虑冻结向量的增量验证 |
| 2025 Outlier，TransPert | 多背景组表达和 Wilcoxon 检验摘要，后续校准幅度 | 直接利用同操作响应、测量误差和方向，按来源留出评估 |
| 2025 Altos Labs，cleopatra | 约七百万细胞，含公开数据、挑战训练集和内部筛选，另做面向任务的微调 | 公共对照提供异质性模板。内部筛选样本清单未知，不能主张已复现 |
| 2026 Illumina AI，CellularAI | Illumina 图谱加 iPSC、多能干细胞和 CD4 数据。用统计汇总、随机效应和对照适配。2025 与 Replogle 还用于开发验证 | 优先匹配多能干细胞来源，给跨实验异质性设独立方差，保留对照差异。开发验证数据单列 |
| 2026 FlowState，flowstate | 128 项研究、222 个数据集、86 种背景。公开单细胞筛选和 ENCODE、LINCS 等 bulk 资源，未使用已有预训练模型 | 本次接入其中的 Replogle/Nadig 和 Orion 数据家族。bulk 约束群体响应，不能识别单细胞协方差 |
| 2026 X-team，X-101 | X-Cell 在超过 3700 万细胞上训练，含内部 Pisces 和外部筛选。另用参考 CRISPRi 结果与对照校准 | 显式区分逐细胞对数均值和群体计数取对数。Orion 与 Pisces 分开登记，不推定能访问内部数据 |

[逐条索引生成脚本](../../../tools/analysis/vcc_inventory.py)读取已锁定的公开榜单快照。含决赛公开前百、Generalist 25 行和次年决赛 807 行，分表计数，队伍可能重复。去除 Generalist 导入占位符后，三表有非空说明的行分别为 6、0、342。organizer 为赛后报告明确列出的来源或输入，mentions 为简介关键词，包含背景和方法名称，可能只是比较、否定或引用。两者为空表示未知。索引不据此判断训练合规性，也未将参赛描述用作拟合特征。

## 实际接入与优先级

1. [Replogle–Nadig](https://huggingface.co/datasets/arcinstitute/PIE_replogle_nadig_essential) 和 [X-Atlas/Orion](https://huggingface.co/datasets/arcinstitute/PIE_x_atlas_orion) 均使用服务器已存的 PIE 摘要，按[固定版本与哈希](../../math/transfer-sources.tsv)复核。前者在四个背景提供 5459 行操作摘要，后者在两个背景提供 13284 行。匹配 H1 前区分 Orion 的基因符号与 Ensembl ID，去掉重复映射。二者的 delta_p 保留原始标度，未假定数值与 H1 完全一致。Orion 数据卡标有 CC BY-NC-SA 4.0，生产使用前需另行核对许可。本地仅保存审计结果与代码。
2. [Nourreddine 等的 KOLF2.1J](https://www.nature.com/articles/s41587-026-03199-w) 和 [Feng 等的多能干细胞研究](https://doi.org/10.1016/j.xgen.2025.101076) 与 H1 的细胞背景更接近。KOLF2.1J 论文给出 [Figshare 数据](https://doi.org/10.25452/figshare.plus.27261219)，本次元数据接口返回 403，未将其计入训练。获取后先核对细胞系、操作、批次、对照和与挑战的样本重叠，再比较新增来源对基线残差的解释力。
3. [GSE314342](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314342) 已核对 GEO 系列元数据。不同供体、静息与刺激状态、群体与单细胞表须分层。可以估计供体间方差和状态交互，未混入本次 H1 训练。对 [Illumina 图谱](https://www.illumina.com/areas-of-interest/genomics-in-drug-development/cell-atlas.html) 与其他内部数据不假定已授权或已取得。

### 新数据准入判据

同一研究经过不同数据库转存只计一个实验来源。预先记录研究、背景、操作手段、时间、对照、表达单位、可测基因轴和版本。先按研究留出，在来源内按操作留出。只有对照的图谱可估计模板分布和测量噪声，有逐操作结果的来源才可参与响应系数拟合。多种干预手段不能共用未经验证的幅度。缺失受检标记时拒绝用零替代。源模型权重学习和参赛指标标准化分开进行。

## 消融结果

在 H1 的 150 个训练操作上估计单一直接靶点项 −2.63384，其余基因按通路留一预测再拟合外部残差。PIE 单独权重 0.47658，Orion 单独权重 0.27712，联合为 0.44937 和 0.22306。对应的训练覆盖分别为 44 和 68 项，重叠 22 项。拟合权重在测试表达打分前写入文件。历史测试结果已公开并参与开发判断，属于回顾实验。

每种设置按同一随机种子构造 100 × 400 个预测细胞和 400 个训练对照，使用 cell-eval 0.8.2、pdex 0.3.0 与既有同一份真实 DE 表。对比上版训练细胞混合与四种新设置。表中间接命中只从 DES 分子扣除自身靶点，分母和截断长度保持原值，不是重新遮蔽后打分。

| 设置 | DES ↑ | 间接命中 ↑ | MAE ↓ | PDS ↑ | 平均显著调用数 | DES 调用量上界 |
|---|---:|---:|---:|---:|---:|---:|
| 上版 updated | 0.004527 | 0.004527 | 0.031293 | 0.5258 | 26.56 | 0.109925 |
| 新生成器 path | 0.012362 | 0.005185 | 0.033448 | 0.5188 | 30.58 | 0.152154 |
| path + Replogle–Nadig | 0.017730 | 0.010554 | 0.033350 | 0.5218 | 68.49 | 0.170490 |
| path + Orion | 0.013264 | 0.006088 | 0.033515 | 0.5188 | 36.16 | 0.180140 |
| 联合 both | 0.017969 | 0.010792 | 0.033396 | 0.5215 | 70.71 | 0.188809 |

[500 条操作级结果](targets.tsv)逐一复算 DES，与评分器一致。[配对收益](gains.tsv)以改善为正，按操作配对重抽 5000 次，种子 42。分层共享对照且仅用一个生成种子，区间只描述给定面板，没有做多重检验校正。

* 新生成器相对上版的 DES 提高 0.007835，其中约 0.007177 来自自身靶点命中。四套新生成器全部 100 项命中自身靶点，上版没有。新旧还改变了响应尺度和模板，不能把全部变化归因于一种机制。
* 同一生成器下，联合外部数据比 path 增加 DES 0.005607，95% 区间 [0.003424, 0.008220]。整个增量来自非靶点。PDS 提高 0.0027 [0.0001, 0.0071]，MAE 改善 0.000052 [−0.000025, 0.000136]。相对上版，联合 MAE 反而增加 0.002103，PDS 下降 0.0043。保留原默认模型。
* 相对只用 Replogle–Nadig，联合 DES 只增加 0.000239 [−0.000212, 0.000737]，MAE 增加 0.000046，PDS 略降。没有充分证据说明继续增加 Orion 权重有益。

### 哪些操作贡献了增量

以下分层按外部覆盖预先可见。均为联合模型减 path 的同向收益，MAE 以误差下降为正。这里 pie 表示 Replogle–Nadig，Orion 也采用 PIE 数据格式。

| 来源覆盖 | 操作数 | DES 提高 | MAE 改善 | PDS 提高 | DES 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| 仅 Replogle–Nadig | 16 | 0.023535 | 0.000477 | 0.015625 | 16 / 0 / 0 |
| 仅 Orion | 36 | 0.001111 | −0.000122 | −0.001111 | 15 / 21 / 0 |
| 两者都有 | 11 | 0.013103 | 0.000177 | 0.005455 | 10 / 1 / 0 |
| 均无 | 37 | 0 | 0 | 0 | 0 / 37 / 0 |

63 个有外部覆盖的操作中，HMGCS1、RRM2、OSTC 的 DES 增量最大，分别约 0.07159、0.06150、0.04179。其余 37 项的三项原始分和命中数逐项相同。覆盖集合并非随机分配，组间差异不构成某一来源更可靠的因果证明。下一轮应在训练折内学来源是否启用，冻结后换未用研究验证。

### 调用量为什么偏少

[真实抽样诊断](sampling.tsv)中，73 个操作有至少 800 个实测细胞。每项取两组互不重叠的 400 个细胞，配各自 400 个互斥对照。每组分别平均检出 857.44、897.92 个显著基因，共同检出 581.85 个。两组相对全量实测的 DES 为 0.15164 和 0.15844，彼此作为参考的 DES 为 0.64060 和 0.62419。完整参考包含这些抽样，故这些值不作独立上界。

在相同 73 项上，联合模型平均仅检出 62.81 个，DES 0.01776。预测和实测取样数量相同，仍有明显差距。模板倾斜固定了每个细胞的非零基因支持，不能生成新的表达检测事件。现有结果尚不能区分效应过度收缩、零比例约束与其他分布偏差的各自贡献。

## 重放

工作目录在 biocourse-glt 的 ~/aivc_data/cytoweave-dev/20261221-p0/bounds/transfer。沿用[上一轮环境](../../math/phase2-environment.txt)、[H1 预测和原始计数](../vcc/README.md)。REPO 为代码树，D 为远端 local-data，FAST 为原评分目录，CAL 为包含 updated 目录的上版输出，SNAP 为含 old.html 和 final.json 的已锁定原始榜单目录。以空目录重放，保留大矩阵在远端。

~~~bash
export PYTHONPATH="$REPO/src:$REPO" NUMBA_NUM_THREADS=6 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1
(cd "$D" && sha256sum -c "$REPO/docs/audit/atlas/input.sha256")
python -m tools.analysis.vcc_inventory "$SNAP"
python -m tools.analysis.vcc_sources
for m in path pie orion both; do
  python -m tools.analysis.vcc_tilt "$m" "$FAST" || exit 1
done
python -m tools.analysis.vcc_compare "$FAST" "$CAL"
python -m tools.analysis.h1_sampling "$FAST"
~~~

[参数拟合](../../../tools/analysis/vcc_sources.py) · [细胞生成](../../../tools/analysis/vcc_tilt.py) · [消融与区间](../../../tools/analysis/vcc_compare.py) · [抽样](../../../tools/analysis/h1_sampling.py) · [附加输入指纹](input.sha256)
