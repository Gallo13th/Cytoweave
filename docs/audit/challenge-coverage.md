# AIVC 理论阶段验收 · 2026-12-16

**本版清单的数学形式化阶段完成。** 本版冻结 27 项任务定义。前 13 项包括[原九类问题](../design/aivc-questions.md)，将跨来源、组合、分布和逆向目标分别列出。后 14 项逐条对应 [Open Problems 当日目录](https://www.openproblems.bio/benchmarks/)，包含开发中的细胞术和原位预处理。基础模型作为多任务评价入口。各项可交叉，条目数不代表独立竞赛数。项目逆向问题是从正向任务引出的数学延伸。未将未列出的任务、未来版本或所有真实机制纳入完成声明。

**验收标准。** 每项固定来源、目标量及单位、预测时可见的信息、抽样与操作、观测核、初边条件、可识别性推导或反例、损失、强基线与留出单位。不可识别时给出可行界、缺失的观测或拒答条件。末列链接到推导并列出[可执行见证](../../tests/test_task_geometry.py)。程序核查目录完整性和有限构造，数学论证需逐章审阅。全部数值反例为合成量，真实配对删减见[第二十一章](../math/21-pairing.md)。此结论不包含官方评分复现或预测领先。

## 共同定义

按[十九](../math/19-task.md)把目标任务和实际记录分开，按[二十](../math/20-identification.md)对相容解释求界，按[二十八](../math/28-decision.md)判定胜负。表中每一行是项目可检验的重述，来源用于定位原题。评分栏给出评价量和比较规则，正式排行榜需另锁定版本与评分器。默认只使用训练信息及该行明示允许的目标字段。留出块中的答案只进入评分。源均值、类别率及参数只在训练折估计。

- **端点**表示按背景和分配操作分组，对入样者的计数、强度或图像做该行变换。实际输入历史和初始潜态未知，不由对照代填。空间边界不适用。背景、时间和读出平台须相容。
- **静态**表示仪器或表征的横断面映射，无时间初值或物理边界。**窗口**表示静态空间掩码与切片裁切已给定，物理通量未知。只有显式输运模型才需另给初态和边界。
- **动态**按该行给定时间原点、状态、外部输入和边界，缺失项保留为未知。所有选择机制均按入样事件条件化，未经论证不向总体外推。经验误差以独立实验块为单位。不能把同孔或同克隆的细胞当作独立重复。

## 研究与挑战任务

| ID | 来源 | 目标及单位 | 可见样本与观测操作 | 初边条件与限制 | 留出 | 评分与比较 | 推导和最小反例 |
|---|---|---|---|---|---|---|---|
| arc25 | [Arc 2025](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up) | H1 操作组表达谱、差异集与名次 | 同背景其他操作与对照计数，分组聚合 | 端点，新操作无训练边 | 操作身份 | [cell-eval 0.8.2、pdex 0.3.0](../math/aivc-spec.md) 的 MAE、PDS、DES，对照及训练均值和中位数 | [22](../math/22-response.md) test_discrimination test_holdout |
| arc26 | [Arc 2026 规则 3](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics-brief.md) | 每操作预测细胞组计数与背景面板六分量 | 源响应、获准的目标对照，组和与逐细胞 CPM 分流 | 端点，逐指标去靶，评价锚点隔离 | 整背景，另分操作是否已见 | [cell-eval2 0.15.0](../math/aivc-spec.md) 的 PDS、MSE、NMAE、FIDELITY、REACH、JACCARD，对照和源平均效应 | [22](../math/22-response.md) test_mask test_holdout |
| transfer | [VCBench 预印本](https://arxiv.org/abs/2604.27646) | 跨来源组均值差，统一变换单位 | 来源、操作、供体、许可对照及源臂差 | 端点，需支持与尺度相容 | 来源、背景、操作及交集 | 配对 MSE 增益，零效应与源收缩估计 | [13](../math/13-transfer.md) [22](../math/22-response.md) test_holdout test_regret |
| benchmark | [Fu 等跨数据集评测](https://pubmed.ncbi.nlm.nih.gov/41381899/) | 每数据集风险差和等权总差 | 冻结预测与各自实测组，评价端配对 | 端点，缺失面板不得按零填充 | 整数据集及来源 | 分层平方误差、方向与排名，训练均值和加性 | [28](../math/28-decision.md) test_regret test_discrimination |
| dose | [sci-Plex](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/) | 指定名义剂量、时间的变换均值 | 已见剂量组计数与标签，实际暴露未知 | 端点，斜率界为假设 | 剂量区间或化合物 | MAE、界宽与覆盖，最近剂量及线性插值 | [22](../math/22-response.md) test_dose |
| combination | [组合响应](https://pubmed.ncbi.nlm.nih.gov/37154091/) | 四臂交互，同尺度差值 | 对照与单臂及其他已知组合 | 端点，缺臂不能定交互 | 组合身份 | 幅度与符号，加性及单臂均值 | [22](../math/22-response.md) test_combination |
| feedback | [EGF 时间序列](https://doi.org/10.1038/s44318-026-00843-8) | 相对磷酸肽时间差，log₂ 强度差 | 多收获组、共享参照，非同细胞轨迹 | 动态，实测初始量和增益未知，无空间项 | 未来时间及重复块 | 对比误差与增量方向，末值和训练时段趋势 | [4](../math/04-egfr.md) [22](../math/22-response.md) test_feedback |
| fate | [谱系追踪](https://pubmed.ncbi.nlm.nih.gov/31974159/) | 祖先存续与两种命运概率 | 早期层、条码及捕获后代，二项抽样假设 | 动态，起始名册与迁出边界须核实 | 克隆、供体及未来窗 | Brier、覆盖，总体及分层收缩率 | [23](../math/23-fate.md) test_clone test_modality |
| distribution | [群体响应](https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562/) | 收获时状态概率律 | 早期或对照经验分布、源响应快照 | 动态，出生死亡和选择未知，域须一致 | 来源与时点 | 能量距离及均值误差，不变分布和均值平移 | [23](../math/23-fate.md) test_distribution |
| spatial | [CONCERT](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642540/) | 局部与邻域表达差 | 位置、配置、邻接和分区读出 | 窗口，暴露映射已定，输运初边值未知 | 组织与缓冲空间块 | MSE、效应符号，仅局部和邻域回归 | [24](../math/24-space.md) test_neighborhood test_boundary |
| grn | [BEELINE](https://www.nature.com/articles/s41592-019-0690-6) 与 [BEAR-GRN](https://www.nature.com/articles/s41467-026-77838-w) | 有向边名次及作用符号 | 组学快照和分级参考边，未知边单列 | 静态，平衡与干预不变性须另证 | 边和独立证据库 | 平均精度、方向，度数和相关排序 | [27](../math/27-control.md) test_direction |
| inverse | [正向扰动任务的逆问题](https://pubmed.ncbi.nlm.nih.gov/37154091/) | 有限步目标输出、残差及代价 | 给定抽象线性映射、初态及目标向量 | 动态，无空间项，受限集须另给 | 目标和系统实例 | 可达性、距离、范数，零输入与最小范数解 | [27](../math/27-control.md) test_control |
| morphology | [JUMP](https://www.nature.com/articles/s41592-025-02753-9) | 孔级形态向量与跨板检索名次 | 图像、分割、参考孔、查询孔特征 | 端点，视野截断与板偏移 | 板、孔或操作 | 平均精度，标准化质心及板号负对照 | [25](../math/25-modalities.md) test_morphology test_segmentation |

## Open Problems 目录逐项对应

| ID | 来源 | 目标及单位 | 可见样本与观测操作 | 初边条件与限制 | 留出 | 评分与比较 | 推导和最小反例 |
|---|---|---|---|---|---|---|---|
| batch_integration | [批次整合](https://www.openproblems.bio/benchmarks/batch_integration/) | 去批表示、保留的表达差 | 入样表达与批号，生物标签独立评分 | 静态，批次与类型须可分 | 批次与供体 | 条件批差和分类错误，原始及线性校正 | [26](../math/26-representation.md) test_batch |
| cell_cell_communication | [细胞通信](https://www.openproblems.bio/benchmarks/cell_cell_communication/) | 配体与接收类型活动排名 | 表达及候选边，独立活动代理作标签 | 静态，代理不提供干预 | 来源或配体证据块 | 平均精度，表达与度数排名 | [24](../math/24-space.md) test_direction test_neighborhood |
| cyto_batch_integration | [细胞术整合](https://www.openproblems.bio/benchmarks/cyto_batch_integration/) | 校准后通道强度 | 批号、事件及可用参考群 | 静态，增益与零点待标定 | 批及独立参考事件 | 参考偏差与类型保留，中心化及仿射校正 | [26](../math/26-representation.md) test_cytometry |
| denoising | [降噪](https://www.openproblems.bio/benchmarks/denoising/) | 每细胞基因计数强度 | 读段随机拆分，只给输入份额 | 静态，给定强度独立 | 验证读段与供体 | 拆分平方风险，原计数放缩及收缩均值 | [26](../math/26-representation.md) test_denoise |
| dimensionality_reduction | [降维](https://www.openproblems.bio/benchmarks/dimensionality_reduction/) | 二维坐标的距离和近邻 | 冻结尺度后的细胞特征与距离 | 静态，整图评分 | 数据集 | 应力及邻居重合，PCA 和经典尺度分析 | [26](../math/26-representation.md) test_embedding |
| foundation_models | [多任务表征](https://www.openproblems.bio/benchmarks/foundation_models/) | 逐任务风险向量 | 许可特征、冻结表征及训练标签 | 静态，预训练重叠单列 | 数据来源与供体 | 标签误差和批差，原特征与 PCA 同读出 | [26](../math/26-representation.md) test_representation |
| ist_preprocessing | [原位预处理](https://www.openproblems.bio/benchmarks/ist_preprocessing/) | 实例掩码、分子归属与细胞计数 | 图像及分子坐标，模糊和分箱 | 窗口，边缘对象单列 | 切片及平台 | IoU、归属错误和计数误差，近核归属 | [25](../math/25-modalities.md) test_segmentation |
| label_projection | [标签投射](https://www.openproblems.bio/benchmarks/label_projection/) | 类型概率、类别或拒答 | 源标签与目标未标注表达 | 静态，漏标与未知类分开 | 供体和整类 | 分类成本、覆盖，先验率及最近质心 | [25](../math/25-modalities.md) [28](../math/28-decision.md) test_reject test_regret |
| match_modalities | [身份匹配](https://www.openproblems.bio/benchmarks/match_modalities/) | 同细胞排列与次优差 | 源配对、目标无键两批特征 | 静态，双射须核实 | 供体及配对键 | 错配率、排名，最近邻和全局指派 | [25](../math/25-modalities.md) test_matching |
| perturbation_prediction | [小分子响应](https://www.openproblems.bio/benchmarks/perturbation_prediction/) | 细胞类型与化合物的差异表达向量 | 训练类型操作格的差异统计与标签 | 端点，保留原统计量尺度 | 类型与化合物组合 | 向量 RMSE 与方向，训练均值及加性 | [22](../math/22-response.md) test_holdout test_combination |
| predict_modality | [跨模态预测](https://www.openproblems.bio/benchmarks/predict_modality/) | 同细胞第二模态读出 | 源配对与目标第一模态，观测配对掩码 | 静态，核查选择与支持 | 供体及批次 | MSE 和配对界，训练均值与岭回归 | [25](../math/25-modalities.md) test_modality test_reject |
| spatial_decomposition | [空间分解](https://www.openproblems.bio/benchmarks/spatial_decomposition/) | 每点类型份额 | 参考谱、窗口计数及总量 | 窗口，产量与参考漂移未知 | 切片及参考供体 | 份额绝对误差及界宽，平均组成和单纯形拟合 | [24](../math/24-space.md) test_spatial_mix |
| spatial_simulators | [空间模拟](https://www.openproblems.bio/benchmarks/spatial_simulators/) | 整图联合计数律 | 训练切片及许可坐标、深度和区域 | 窗口，固定域和距离单位 | 整组织 | 边缘和变异函数差，独立与相关场 | [24](../math/24-space.md) test_spatial_sim |
| spatially_variable_genes | [空间变异](https://www.openproblems.bio/benchmarks/spatially_variable_genes/) | 基因空间统计量与检出集 | 坐标、残差表达和预定邻接 | 窗口，需可交换块或相关零模型 | 切片及供体 | 真值检出与错误发现比例、跨片重现，相关零模型 | [24](../math/24-space.md) test_svg |

## 进入实证阶段

运行下列检查，另按来源复核语义。新增目录项、变更观测字段、掩码、留出或目标时更新版本并重开相应行。目录测试不联网，不会自动发现外部协议变化。

~~~bash
PYTHONPATH=src python -m pytest -q tests/test_task_geometry.py tests/test_identification.py
python tools/verify/check_docs_links.py
~~~

**理论阶段结束时的计划。** 先收集同物种同细胞、多操作、多时点与独立来源的可比记录。每批保留原任务和项目重述，标注许可、版本、原始表、实验单位、切分、可见及禁止字段、读出变换、通路版本、重复与缺失。冻结预测和基线后按原协议及项目协议分别评分，记录负例、优势范围、覆盖率和不可判定项。曾用于探索的数据不再作为独立盲测。当前 IFN 单刺激不产生扰动判别成绩。Arc 2025 历史评分器、2026 六项评分及其他基准实跑均列入下一阶段。

**2026-12-17 进展。** [第二阶段复核](phase2-results.md)已完成 Arc 2025 公开验证集与 2026 预设的 H1 移用，另复算 Norman 双扰动和 IFN‑β 外部验证。2026 原细胞背景与历史服务器结果仍未复现。
