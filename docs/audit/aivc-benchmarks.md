# AIVC 公开模型论文的评测基准调研

2026-12-25 · [数据访问](../vcc-access.md) · [2026 验证控制包](vcc26/README.md) · [27 类任务目录](challenge-coverage.md) · [论文复核](paper-support.md) · [Cytoweave 横评 v1](benchmarks/README.md)

**范围。** 查“现在公开的 AIVC/虚拟细胞模型论文实际用了哪些 benchmark、怎么切分、报哪些指标、我们能不能照着评”。这是一份面向评测设计的调研，不是系统综述，也不是对榜单成绩的复算。对所有候选只读摘要/正文，不把“摘要称”写成“已验证”。

## 0 结论先行

1. **公开 AIVC 评测有三层，不能混成一张表。** 第一层是 Arc Virtual Cell Challenge：2025 用 H1 的 150/50/100 个操作和 cell-eval（MAE、PDS、DES），2026 改为六个未见背景的 300 靶零样本任务和 cell-eval2 六项分。第二层是论文里的通用泛化套件：PerturBench、VCBench、scPerturBench、Science Advances 的系统比较等，主要用 Norman、Adamson、Replogle、sci-Plex、Tahoe-100M。第三层是效度审计与指标校正：全基因 Pearson、AUC-PR、PDS 的定义和样本量/来源混杂都会改变结论。
2. **现在最常被引用的“独立 benchmark”仍然是 Norman 双扰动、Adamson、Replogle K562/RPE1、sci-Plex 和 Tahoe-100M。** PerturBench（6 套数据、协变量迁移 + 组合预测）、VCBench（7 套 scPerturb 数据、3 类场景、12 项指标）、scPerturBench（27 方法、29 数据集、6 指标）和 Science Advances 的系统比较（13 方法、25 数据集、24 指标）是这些数据的标准化包装。**可以直接复用的新基准很多，但都需要按我们的原始计数/单操作对象重新对齐，不能直接横比论文分数。**
3. **不能只看全基因 Pearson 或单个 MSE。** 2025 的 cell-eval 用 MAE/PDS/DES 是为了避免“预测不动”看起来很好；2026 的六项分又拆成 PDS、MSE、NMAE、FIDELITY、REACH、JACCARD。多篇 2025–2026 的审计论文说明：all-gene Pearson 由绝大多数不变基因主导，simple linear/additive baseline 经常很强，in-distribution 分数不能推出跨背景或跨研究的迁移，train/eval 数据集重叠和切分方式本身就能翻转排名（Ahlmann-Eltze 2025；Denvis 2026；Systema 2025；Adv Sci 2026）。
4. **对我们的最低可执行矩阵**是：H1 官方 VCC 2025 作为冻结锚点；Norman 五划分作为组合 OOD 锚点；再加一个外部泛化套件（首选 PerturBench 的基因扰动子集或 VCBench 的 unseen-perturbation 场景）。2026 的验证期 controls 已核验（A/B/C），但没有真值，只能做输入和格式检查，不能算出比赛分数。
5. **建议写进评测报告的指标顺序**：先报 $\Delta$ 空间/差异表达指标（pΔ、DES、DE overlap、PDS），再报分布距离（E-distance、Sinkhorn）和 MAE/MSE；all-gene Pearson 只作兼容性附带值。每个结论都要有零变化、训练均值、加性/线性基线和冻结的配对检验。

## 1 检索参数

- 检索日期：2026-12-25；时间窗：主要 2024-01-01 至 2026-12-25，经典方法与资源追溯到 2023 年。
- 源：arXiv API、PubMed E-utilities（摘要另取 Europe PMC）、Crossref（DOI/卷期核对）。OpenAlex 与 Semantic Scholar 对本机 IP 返回 HTTP 429，未用其去重或计数；bioRxiv 全文被限流（429/1015），State/Stack/PIE 的摘要通过 bioRxiv API 或 Crossref 核对。
- 去重后按标题/摘要筛过约 266 条记录（arXiv 196 个唯一 ID + PubMed 70 个唯一 ID），最后保留 25 条评测/指标/审计条目和 8 篇模型论文。**没有做 PRISMA 式双人筛选，也没有把“没返回”当作“不存在”。**

> 计数：hits 266 · screened 266 · included 33（25 条基准/指标 + 8 篇模型）；上表是实际发起的主要查询，DOI 级核验另用 Crossref/Europe PMC。

| 源 | 查询（原文） | 命中 |
|---|---|---:|
| arXiv | `all:"virtual cell" AND all:benchmark` | 33 |
| arXiv | `all:"perturbation prediction" AND all:benchmark` | 45 |
| arXiv | `all:"perturb-seq" AND all:benchmark` | 8 |
| arXiv | `all:"single-cell perturbation" AND (all:benchmark OR all:benchmarking)` | 24 |
| arXiv | `all:"perturbation response" AND all:"foundation model"` | 17 |
| arXiv | `all:scGPT AND all:perturbation` / `all:Geneformer` / `all:GEARS AND all:perturbation` / `all:PerturBench` | 11 / 13 / 32 / 2 |
| arXiv | `all:"SE-600M"` / `all:"PIE" AND all:"perturbation" AND all:"model"` / `all:"Stack" AND all:"single-cell"` | 2 / 3 / 12 |
| PubMed | `("perturbation"[tiab]) AND ("benchmark"[tiab]) AND ("single-cell"[tiab])` | 44 |
| PubMed | `"virtual cell"[tiab] AND ("benchmark"[tiab] OR "evaluation"[tiab])` | 24 |
| PubMed | `("perturbation prediction"[tiab]) AND ("benchmark"[tiab])` | 9 |
| PubMed | `("foundation model"[tiab]) AND ("perturbation"[tiab]) AND ("benchmark"[tiab])` | 7 |
| Crossref | 对上表 DOI 逐条核 title/year/venue；另用题名查出 `10.21203/rs.3.rs-10434123/v1` 等预印本 | — |

## 2 候选表：基准、评测框架与指标审计

相关性 3 = 与我们的“单细胞基因扰动响应预测”同问题、可对齐；2 = 同问题但协议/模态需要改造；1 = 只提供背景或局部组件；0 = 不同任务。

| # | 名称 | 年份 / 形式 | ID / URL | 数据与场景 | 主指标 | 相关性 | 建议 |
|---|---|---|---|---|---|---:|---|
| 1 | Virtual Cell Challenge 2025/2026 | 2025/2026，官方竞赛 | Cell 2025 `10.1016/j.cell.2025.06.008`；[2026 指标](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics-brief.md) | 2025 H1 150 训练/50 验证/100 测试操作；2026 A–F 六背景、每背景 300 靶×400 细胞 | 2025 cell-eval：MAE、PDS、DES；2026 六项：PDS、MSE、NMAE、FIDELITY、REACH、JACCARD | 3 | **主锚点** |
| 2 | PerturBench | arXiv:2408.10609（v4 2025） | <https://arxiv.org/abs/2408.10609> | 6 套数据（Srivatsan20、Frangieh21、Jiang24、McFalineFigueroa23、Norman19、OP3）；协变量迁移、组合预测、数据规模/不均衡 | MSE 与 rank 类指标、分布指标；含多种模型/基线实现 | 3 | **首选的通用泛化套件** |
| 3 | VCBench | arXiv:2604.27646 | <https://arxiv.org/abs/2604.27646> | 7 套 scPerturb 数据；未见细胞/供体、未见单/组合扰动、跨数据集整合；11 个模型 | 12 项：PCC、PDCorr、LFCSpear、PCA-LFCSpear、LogFC、RLogFC、DEPrec/DERec/DEOverlap、RMSE、ED、Sinkhorn | 3 | 泛化套件备选；完整实现成本较高 |
| 4 | scPerturBench | Nature Methods 2025/2026，`10.1038/s41592-025-02980-0` | <https://doi.org/10.1038/s41592-025-02980-0>；<https://github.com/bm2-lab/scPerturBench> | 27 个方法、29 个数据集；未见细胞背景与未见扰动等场景 | 6 类指标；方法推荐与限制分析 | 3 | 先看它选的数据和场景，不一定要全量跑 |
| 5 | Science Advances 系统比较 | 2026，`10.1126/sciadv.aed3414` | <https://doi.org/10.1126/sciadv.aed3414>；<https://github.com/TianGzlab/scPerturbBench> | 13 个方法、25 个数据集；未见单基因、组合交互、跨细胞类型三类任务 | 24 项：表达、相对变化、DE 恢复、分布相似性；按效应量分层 | 3 | 三个任务的切分定义值得复用 |
| 6 | An Empirical Comparison of Virtual Cell Models | 2026，Research Square 预印本（**未经同行评审**） | `10.21203/rs.3.rs-10434123/v1` | 11 方法、9 数据集、6 类任务；Adamson、Norman、Replogle RPE1、sci-Plex、Tahoe-100M、Annotation/Integration | pΔ(top-20)、all-gene Pearson、DES、PDS、MAE、E-distance；representation 用 accuracy/scIB | 3 | 读它对“所有指标都依赖什么”的对照 |
| 7 | Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines | Nature Methods 2025，`10.1038/s41592-025-02772-6` | <https://doi.org/10.1038/s41592-025-02772-6> | 5 个 foundation model + 2 个 DL model；单/双扰动，Norman / Adamson / Replogle | 主要报线性基线对照与扰动指标 | 3 | 必需基线参照；我们的 Norman 五划分即由此而来 |
| 8 | Simple controls exceed best deep learning algorithms | Bioinformatics 2025，`10.1093/bioinformatics/btaf317` | <https://doi.org/10.1093/bioinformatics/btaf317>；<https://github.com/pfizer-opensource/perturb_seq> | Adamson、Norman、Replogle K562 Essential；修正版 Adamson | 简单基线、foundation model 微调、PDED 等 | 3 | 核对 baseline 和数据集清洗 |
| 9 | Benchmarking foundation cell models for post-perturbation RNA-seq prediction | BMC Genomics 2025，`10.1186/s12864-025-11600-2` | <https://doi.org/10.1186/s12864-025-11600-2> | scGPT、scFoundation 对简单基线；Norman、Adamson、Replogle | 多种预测指标；指出扰动特异方差低 | 2 | 提醒“数据集本身是否可分” |
| 10 | Toward immune virtual cells: an immune-aware benchmark | Briefings in Bioinformatics 2026，`10.1093/bib/bbag664` | <https://doi.org/10.1093/bib/bbag664>；<https://github.com/Chan-Hee/ivcbench> | 16 个模型、5 个任务、3 类扰动；原代免疫细胞与供体留出 | 免疫特异性读出、任务级分数与不确定性 | 2 | 外推到原代免疫背景时参考 |
| 11 | Systema | Nature Biotechnology 2025，`10.1038/s41587-025-02777-8` | <https://doi.org/10.1038/s41587-025-02777-8> | 10 套数据、3 种技术、5 个细胞系；区分 systematic variation 与扰动特异效应 |  perturbation-specific evaluation framework | 2 | 用来诊断“模型是不是只学到了系统变化” |
| 12 | AmbiModBench | arXiv:2609.32527 | <https://arxiv.org/abs/2609.32527> | K562、RPE1、Norman；特异性、基因分辨和覆盖感知 | 训练均值参照、基因置换筛、embedding 距离—响应关系 | 2 | 判别“共享背景 vs 特异预测” |
| 13 | Can We Trust In-Distribution Success? Locked Evaluation | arXiv:2608.00152 | <https://arxiv.org/abs/2608.00152> | VCC 上做 in-domain，再看外部屏幕的零样本迁移；Geneformer 冻结表征 | 预注册的 ΔR²、Spearman、count 调整的 max-response | 2 | 把“预注册 + 锁定”程序借过来 |
| 14 | Study Provenance and Evaluation Sensitivity in Single-Cell Foundation Model Benchmarks | Advanced Science 2026，`10.1002/advs.79375` | <https://doi.org/10.1002/advs.79375> | 3 个队列、108 供体、125,000 细胞；训练/测试来源重叠匹配 | macro recall 与 32 种 baseline 配置的敏感性 | 2 | 报任何 foundation-model 比较前先查 provenance |
| 15 | The Delta Gap | arXiv:2611.10658 | <https://arxiv.org/abs/2611.10658> | Replogle K562 509 个未见扰动、5000 基因 | global Pearson vs delta Pearson；训练均值 delta | 2 | 写指标定义时引用的反例 |
| 16 | Deep learning perturbation models can outperform baselines on calibrated metrics | Nature Biotechnology 2026，`10.1038/s41587-026-03307-w` | <https://doi.org/10.1038/s41587-026-03307-w> | 14 数据集、18 指标；positive control 与 metric calibration | 指标校准后的 baseline 比较 | 2 | 和 Ahlmann-Eltze 对照读，别把“基线强”当结论 |
| 17 | scPerturb | Nature Methods 2024，`10.1038/s41592-023-02144-y` | <https://doi.org/10.1038/s41592-023-02144-y> | 44 套公开单细胞扰动数据，统一 QC 和注释 | E-statistics / E-distance | 3 | **数据资源和 E-distance 的出处** |
| 18 | BioVirtualCellBench | arXiv:2612.30162 | <https://arxiv.org/abs/2612.30162> | 100 个单/双基因任务、15 数据集、9 研究；Docker 中自由写代码，隔离评分 | 预测矩阵、Pearson delta 等 | 1 | 是 LLM-agent benchmark，不是我们的模型接口 |
| 19 | AssayBench | arXiv:2605.10876 | <https://arxiv.org/abs/2605.10876> | 1,920 个 CRISPR 表型筛选、5 类细胞表型 | adjusted nDCG 的基因排序 | 1 | 表型层面；暂不适用 |
| 20 | OmniVCBench | arXiv:2609.37773 | <https://arxiv.org/abs/2609.37773> | 6,077 个图-文 QA；解释型 AIVC 推理 | AIVC-Judge / 开放回答评分 | 0 | LLM 理解评测，和我们的计数模型无关 |
| 21 | Chem2Gen-Bench | arXiv:2606.21109 | <https://arxiv.org/abs/2606.21109> | 260,084 化学 + 1,099,045 遗传扰动 profile；cell-target 对齐、检索 | 对齐/检索/协议协变量审计 | 1 | 化学—遗传可替代性问题；以后扩化学再看 |
| 22 | CZI Virtual Cells Workshop benchmark 报告 | arXiv:2507.10502 | <https://arxiv.org/abs/2507.10502> | 审阅生物模型 benchmark 的实践建议 | 定量评测、可复现、不确定性报告 | 1 | 作为评测规范背景 |

## 3 模型论文分别用了什么

| 模型 | 代表论文与 ID | 主要比较基准 | 主要读出 |
|---|---|---|---|
| State / Cell-Eval | Cell 2026 `10.1016/j.cell.2026.07.052`；bioRxiv `10.1101/2025.06.26.661135` | 大规模扰动数据（含 Tahoe-100M），Cell-Eval 框架；遗传、信号、化学扰动 | 扰动判别、差异表达（precision/recall 等）、扰动强度；cell-set transformer |
| Stack | bioRxiv 2026 `10.64898/2026.01.09.698608` | cell-eval 的扰动预测任务；疾病分类、细胞类型整合 | zero-shot/in-context 设置，与 scVI、PCA 等比较 |
| PIE | bioRxiv 2026 `10.64898/2026.10.02.756297` | Replogle–Nadig；未见 context / 未见 perturbation / 未见 dataset / 二者联合未见 | DE 的 AUPRC 与表达改变量；population-level perturbation effects |
| GEARS | Nature Biotechnology 2024 `10.1038/s41587-023-01905-6` | Adamson 2016、Norman 2019（单、双扰动） | DE、MSE、Pearson；gene-graph prior |
| scGPT | Nature Methods 2024 `10.1038/s41592-024-02201-0` | 扰动预测基准；在后续 foundation-model 审计中作为代表模型被重评 | 以表达预测指标为主，后续审计加入 DE/PDS |
| scFoundation | Nature Methods 2024 `10.1038/s41592-024-02305-7` | Adamson、Norman、Replogle 等；与线性基线重评 | MSE/Pearson；基线和微调方式强依赖 |
| Geneformer | Nature 2023 `10.1038/s41586-023-06139-9` | 主要是网络生物学/表征任务；在许多扰动 benchmark 中作为冻结表征基线 | 微调/线性 probe；不是原生扰动生成器 |
| UCE | Nature 2026 `10.1038/s41586-026-10689-z` | 零样本 representation；也出现在 Ahlmann-Eltze 与 Denvis 的比较 | 表征与标注/整合；原生不输出扰动后计数 |

**读法。** 同一“模型”在不同论文里常常是不同的训练/微调设置：zero-shot、fine-tune、冻结 embedding + head、增量子集。看表时先问：是否在目标扰动上有标签？是否用了 target context 的扰动数据？基线是否同预算？没有这三项，跨论文的 SOTA 标签不可比。

## 4 三类指标，以及不能做的事

| 类别 | 典型名称 | 它测什么 | 常见坑 |
|---|---|---|---|
| 表达距离 | MAE、MSE、RMSE | 预测均值与真值均值的绝对尺度 | 被大量不变基因主导；不直接说明扰动特异信号 |
| 变化/差异 | pΔ(top-20)、PDCorr、LFCSpear、DES、DE overlap/recall | 预测的扰动效应方向和差异基因 | 受 top-k 选择、伪计数、Wilcoxon 调用规则影响；K 变大也变 |
| 扰动判别 | PDS、RLogFC、DEOverlap（竞争版） | 是否能把某个扰动和同批其他扰动区分 | 只要常量预测也能在部分约定下得到非 0.5；要固定候选集和预算 |
| 分布 | E-distance、Sinkhorn、能量统计 | 是否恢复单细胞分布（不只是均值） | 需要逐细胞预测；样本量/深度要匹配 |
| 2026 官方 | PDS、MSE、NMAE、FIDELITY、REACH、JACCARD | 判别、误差、DE 保真/召回/集合 | 定义与 2025 不同；不能把两届分数直接换算排名 |

**不要单独用 all-gene Pearson。** Denvis 用 Cell-mean（对任何扰动都预测对照）得到 all-gene Pearson ≈0.958，几乎和最佳模型相同；Delta Gap 也给出类似反例（global Pearson 0.977，delta Pearson 0.076）。也不能把“不同预印本的分数”直接当一个排行榜，尤其当训练/测试重叠、细胞/扰动划分、数据版本和预处理未锁定时。

**简单基线是正事。** 零变化、训练均值、线性/加性 ridge、训练对照，是最低要求；在公开论文里它们常常与深度模型持平或更强。Ahlmann-Eltze 2025 与 Denvis 2026 都报告这一点，Nature Biotechnology 2026 的校准指标文章则从反面提醒指标本身会压低差异。我们的报告应同时给出二者，不预先选结论。

## 5 与 Cytoweave 现有评测的衔接

| 评测目标 | 可用基准 | 现在的状态 | 下一步 |
|---|---|---|---|
| 同背景、未见扰动 | VCC 2025 H1；cell-eval 0.8.2 + pdex 0.3.0 | 已有官方 H1 的 MAE/PDS/DES 复算和完整预测 | 保留为**冻结锚点**；任何新方法先过同一 cell-eval 预算，不重新解释历史分数 |
| 未见背景、未见扰动 | VCC 2026 A–F；FrontierAI4S 的 VCC 2026 零样本环境 | 验证期 A/B/C controls 已核验（`vcc26/`），无真值；D/E/F、真值未取得 | 只做输入/格式/可生成性检查；若有独立 verifier，再按 2026 六项评测 |
| 组合扰动 | Norman 2019 五划分（Ahlmann-Eltze 公开切分）；Norman/Adamson | 已复算 310 条、九方法、缩放加性；主指标为 L2 | 补 PDS/DES/DE overlap；不要把五次划分当五次独立实验 |
| 协变量/数据集泛化 | PerturBench（首选基因扰动子集：Norman19、Jiang24、McFalineFigueroa23 等）；VCBench（unseen-perturbation、unseen-cell） | 尚未接入；数据需要从原论文/scPerturb 对齐到我们的基因轴与 count 尺度 | 先选 2–3 个数据集做可复现小套件，固定 split、预处理、baseline，不一次全跑 |
| 原代免疫/供体迁移 | immune-aware benchmark、部分 `scPertubBench` 数据集 | 只有早期 IFN 供体实验，不是同一协议 | 作为外部压力测试，不能替代主结果 |
| 表示/注释/整合 | Empirical comparison 的 annotation/integration 任务；UCE/Geneformer 表征 | 当前模型只做计数生成，不直接给 embedding | 需要时另加 linear probe，不混入重点 |

**建议的三件套（按顺序）**：

1. **H1 官方 VCC 2025**：主报告里保留 MAE、PDS、DES 三项和完整预算说明；确认 400 个细胞/操作、对照来源与 cell-eval 版本。
2. **Norman 五划分 + 单一加性系数**：用公开的 62 训练 / 31 验证 / 31 测试切分，报 L2、pΔ/PDS/DES；这是目前最容易复现的组合 OOD 对照。
3. **PerturBench 或 VCBench 的一个预注册子集**：优先未见扰动/未见 cell 的单一遗传场景；一开始只报自己预先定义的 3 个指标，不从结果里挑最好看的那一列。

**每条结果至少带**：数据/版本/哈希；切分单位（操作、背景、数据集）；样本量与预注册的 seed；零/均值/加性三个参照；按操作配对的重抽样区间；对 `all_gene_pearson` 的单独解读。仅在这四项齐备后，才比较“模型更优”的说法。

**已有读数（供对齐，不在本报告重复复算）。** [VCC 2025 更新权重](vcc/README.md)的 H1 Test 分数是 DES 0.004527、MAE 0.031293、PDS 0.5258；[frontier 比较](frontier/README.md)把该候选放进 100 个公开队伍后，分项位置为 DES 96、PDS 95、MAE 2（分项位置，不是整赛名次）；[Atlas 消融](atlas/README.md)里联合外源模型的 DES 为 0.017969、MAE 0.033396、PDS 0.5215。三处使用的是不同设置和预算，不能相加成一个“总分”。

## 6 排除记录（示例）

| 条目 | 排除理由 |
|---|---|
| OmniVCBench（2609.37773） | 图文多项选择/解释评测，不测扰动后表达矩阵 |
| AssayBench（2605.10876） | 表型筛选的基因排序，不是单细胞扰动响应预测 |
| Chem2Gen-Bench（2606.21109） | 化学—遗传可替代性/检索，和单基因 CRISPRi 不同题 |
| BioVirtualCellBench（2612.30162） | LLM agent 的 Docker 环境评测，模型接口不是我们的 |
| “Virtual cell” 泛化综述/观点文（如 2505.14613、2510.07706） | 无新的可执行 split；只作背景引用 |
| 2026 挑战赛的私有真值/参赛预测 | 未公开；把 leaderboard 汇总分当逐操作数据是错的 |
| 若干 2026 数据集文章（如 Chem2Gen、PopPert） | 有新资源但没有对照我们在 H1 上的已有读数，先不进入主表 |

## 7 下一步（待排期）

- [ ] 把 H1 2025 的 `MAE/PDS/DES` 与 Norman 五划分的 `L2/pΔ/PDS/DES` 汇成一张**同格式**主表，附 cell-eval/pdex 版本。
- [ ] 读 PerturBench / VCBench / scPerturBench 三份实现，锁一个“最小外部套件”；先做 2 个基因扰动数据集，不纳入化学。
- [ ] 建 `eval registry`：dataset、版本、split、gene axis、指标实现、种子、baseline、LICENSE 和哈希。
- [ ] 在 2026 A/B/C 上只验证控制输入、基因轴、300 靶列表与生成格式；不寻找或推断不可得的标签。
- [ ] 若要用 FrontierAI4S 的 VCC 2026 环境，先核对数据布局、许可和 private verifier 的调用边界，再讨论接入。

## 附：外部链接与版本

- VCC 2026 官方数据页：<https://virtualcellchallenge.org/datasets>；2026 指标 brief：<https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics-brief.md>
- VCC 2025 数据：<https://github.com/ArcInstitute/arc-virtual-cell-atlas/tree/main/virtual-cell-challenge>
- FrontierAI4S 的 VCC 2026 零样本环境：<https://github.com/openssi-dev/FrontierAI4S/tree/main/tasks/single-cell-perturbation-prediction>
- PerturBench 代码：<https://github.com/altoslabs/perturbench>；VCBench 代码：<https://github.com/maoxinjie/VCBench>
- scPerturBench 代码：<https://github.com/bm2-lab/scPerturBench>；Science Advances 代码：<https://github.com/TianGzlab/scPerturbBench>；immune benchmark：<https://github.com/Chan-Hee/ivcbench>
- Ahlmann-Eltze 复算仓库：<https://github.com/const-ae/linear_perturbation_prediction-Paper>
- OpenProblems 基准目录：<https://www.openproblems.bio/benchmarks/>
