# 十四、人类 IFN‑β 响应的跨研究清单与验证约定

[数学依据](13-transfer.md) · [原有 PBMC 例](06-replicates.md) · [核验程序](../../tools/analysis/screen_studies.py) · [矩阵测试](../../tests/test_study_screen.py)

2026-12-15。首轮限定人类外周血来源的 B 细胞与 CD14 单核细胞，优先沿用 [Reactome R-HSA-909733](https://release.reactome.org/content/detail/R-HSA-909733)。下列清单来自 GEO 系列与样本元数据。属有目的的候选筛选，未作穷尽检索。尚未读取外部组间表达差或按成绩筛选条件。

## 14.1 数据单位和可比范围

| 来源 | 在本轮中的角色 | 样本与边界 |
|---|---|---|
| [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) · PRJNA381100 | 已分析的开发集 | 系列 5 个 GSM，取 batch 2 两个混样文库，8 位 SLE 供体，PBMC 中 6 h IFN‑β 与 6 h 对照。供体来自解混元数据 |
| [GSE306664](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306664) · PRJNA1303123 | 外部迁移候选 | 系列 131 个 GSM。HIRIS‑Atlas 的 5 位健康供体，选刺激前富集的 B 细胞和单核细胞，21 h IFN‑β 与同期未刺激，共 20 个已标注 H5。固定 RNA 探针平台。按 GEO 数据集计，不假设已有独立论文 |
| [GSE226572](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226572) · PRJNA940710 | 多时长候选，仅收元数据 | [原始论文](https://pubmed.ncbi.nlm.nih.gov/38118407/)涉及疾病队列，该子系列的处理实验为健康供体 PBMC。24 个 GSM、3 位供体。共同培养总时长 36 h，刺激持续时间变化。无 6 h 或 21 h 实测 |
| [GSE226601](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226601) | 去重 | GSE226572 的父系列，包含相同样本，不能再记一项独立研究 |

**处理不可互换。** [HIRIS 样本记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9205455)标注 100 units/mL，[多时长样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7079700)标注 1000 U/mL。后者的 0 h 表示未刺激时长，不能理解为刚开始培养时的初态。前者的 PBMC 子集有其他干预，不能用 IFN‑α 替代 IFN‑β。不同 BioProject 是来源线索，仍要核查原始文库、供体及重复发表关系。跨项目匿名供体身份尚未证实完全无重叠。

| GSE226572 供体 | 未刺激记录数 | 实有刺激时长（小时） |
|---|---:|---|
| D34 | 2 | 2、4、8、12、24、36 |
| D38 | 2 | 1、2、4、12、24、36 |
| D39 | 2 | 1、2、4、12、24、36 |

只从系列摘要看会误以为三人都有全部时点。两份 0 h 的独立层级待核实，不能算成两人。4 h 与 8 h 仅有一个供体同时具备，两者之间的插值不能充当实测的 6 h 外部验证。

## 14.2 首轮冻结迁移协议

1. **任务。** 源研究为 GSE96583，目标为 GSE306664。先问在开发集估计的类型差异能否改善另一研究上的跨类型均值。允许知道平台基因表和既有细胞标签。供体背景、时长和富集方式同时变化，结果只代表该方向的联合迁移。
2. **标签。** 源取 B cells、CD14+ Monocytes。目标先按 GSM 的 Bcell 或 Monocyte 分组，再分别限定作者 celltype.l1 为 B、celltype.l2 为 CD14 Mono。每位供体每类两臂均须至少 25 列有效标注，覆盖不足整对报告。主分析只用两类齐全的供体，若未满 5 人另报缺失原因。细胞标签由表达得到，可能受处理影响。
3. **读出。** 两平台所有矩阵的唯一 Ensembl ID 交集作深度分母，禁止用处理后表达强弱决定交集。按供体、类型和条件汇总计数后求 $\log_2(1+10^6 N_g/\sum_{h\in U}N_h)$，再作处理减对照。分母为零则停止对应单位评分。按原通路表取可测成员，缺失不补零。原平台全深度只作敏感性对照。
4. **候选与基线。** 从源 8 位供体重建共同分母。主基线为每基因两种类型和供体等权均值，主候选为该基因同类型供体均值。另报零变化与[原收缩规则](../../src/cytoweave/replicate_risk.py)，收缩仅使用源研究的两类样本，必须与同类型均值直接比较。所有预测在目标响应汇总前写表并保存摘要。禁止用目标均值调平移、选阈值、缩放或换基因。
5. **验收。** 主指标为共同面板内基因、两类、供体逐层等权 MSE 后开方。沿用 RMSE 降低至少 10%、至少 75% 供体严格改善的描述性门槛。五人完整时要求至少四人改善。给出每位供体和每类的分解。每个供体类型内的 Spearman 为次指标，使用平均秩，常量时记缺失并报告数量。两类均值只在同一研究中比较，不把上千项基因读出当独立供体。
6. **独立性。** 对同一外部研究，即使 5 位供体全部改善，在独立、无平局、胜负等概率的假设下，双侧精确符号检验最小概率也为 $2/2^5=0.0625$。所以本轮只能检验迁移方向与幅度。未来增加独立来源后以研究为外层留出单位，按[第十三章](13-transfer.md)执行。优先寻找同为混合 PBMC、6 h、同处理及同期对照的队列，其次寻找能连通多个时点的独立研究。

## 14.3 复核清单

原始输入在 local-data/study-screen，开发集映射沿用 local-data/replicate-study。下列命令从仓库根目录运行。元数据步骤需要 NumPy，矩阵步骤另用 h5py。将三个系列的 GEO SOFT 文本分别保存为系列号加 .txt 和 .samples。前者请求 targ=self，后者为 targ=gsm，均采用 form=text 和 view=full，例如 [GSE306664 的 GSM 元数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306664&targ=gsm&form=text&view=full)。

~~~bash
python tools/analysis/screen_studies.py local-data/study-screen --metadata-only
# 将 screen.tsv 中 selected=1 的公开文件按原文件名放入 h5 子目录
python tools/analysis/screen_studies.py local-data/study-screen
~~~

程序核对每系列的 GSM 集合、供体条件完整性、H5 内部样本 ID、CSC 结构、计数格式、条形码及基因 ID。screen.tsv 记录三系列全部 160 项，selected 只表示是否纳入本次 H5 下载。matrices.tsv 记录矩阵尺寸、标签数和本地 SHA-256。common.tsv 和 pathway.tsv 分别记录共同分母与通路覆盖。哈希用于锁定本次副本，不代表发布方签名。

## 14.4 本次矩阵核验

[20 个文件的 GEO 来源及 SHA-256](hiris-sha256.tsv)已由独立摘要工具生成，并由核验程序逐项复算。各文件具有相同的 18,082 个有序特征 ID。全体 246,159 列中，225,909 列符合指定标签。下表的最小值按单个 GSM 计算。

| 富集类别 | 处理 | 全部条形码 | 符合标签 | 单个样本最少符合数 |
|---|---|---:|---:|---:|
| B 细胞 | 对照 | 53,263 | 51,369 | 9,073 |
| B 细胞 | IFN‑β | 66,250 | 63,809 | 9,970 |
| 单核细胞 | 对照 | 54,785 | 49,022 | 977 |
| 单核细胞 | IFN‑β | 71,861 | 61,709 | 8,235 |

五位供体均满足标签数量下限。上述列数不证明细胞独立，也未检查每个供体条件的共同分母是否非零。两平台共同基因 17,700 个。原通路已映射的 76 项中有 67 项可共同评分。HLA-A、HLA-B、HLA-C、HLA-E、HLA-F、HLA-G、IFNA10、IFNA17、RPS27A 未按原 ID 匹配。缺失集中于部分家族，后续结论限于可见子集。未使用这些外部矩阵计算表达响应或选择模型。
