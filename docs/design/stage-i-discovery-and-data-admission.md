# Stage I：机制发现、时间扰动数据准入与主动实验设计

> 状态：设计稿。Round 1 在合成 ODE 中验证缺边恢复与拒答。Round 2 的当前决定为 **G4 `NO_GO`**，真实通路暂不选定。主动设计限于合成仿真。

## 1. 现有契约与推进顺序

| 现有能力 | Stage I 的使用边界 |
|---|---|
| G0 `FitRequest`、`GaugeFixing` 和 readiness | 复用请求、贡献 ID、校准摘要、rank/profile/holdout 证据引用与 claim gate。 |
| Stage B `fit` | 无事件 ODE、Poisson/NB 条件计数似然，局部 Fisher SVD。连续强度拟合需要 Stage I 专用入口。 |
| G2 feasibility | 有界硬约束可行点搜索可作启动诊断。可行点、可行域、优化和识别分别报告。 |
| `ObservationKernel`、`data` / `intensity_data` | 保留读数单位、命名轴、掩码和样本设计。强度核已有对数正态/左删失，加载器只确认观测绑定。 |
| Stage G 真实观测 | 按蚊胚胎观测和果蝇 Rhea 是独立证据，跨物种绑定被拒绝。 |
| Stage H 可执行通路 | 人胞质 HK→GPI→PFK 提供结构、独立合成 overlay 和守恒验证的参考。其数据门继续关闭。 |

参见 [路线图 §3](../roadmap.md#3-当前状态与下一步2026-12-合并)、[Stage G](stage-g-real-data-integration.md)、[Stage H](stage-h-executable-pathways.md)、[数据语义](data-boundaries.md)和[来源政策](../data-sources.md)。
实现接缝参见 [Stage B 拟合](../../src/cytoweave/inference.py)、[G0 契约](../../src/cytoweave/inference_contracts.py)、[可行性](../../src/cytoweave/feasibility.py)、[观察核](../../src/cytoweave/observation.py)和[合成拟合测试](../../tests/test_stage_b.py)。

## 2. Round 1：合成隐藏反馈

### 2.1 动力学与候选

设 A/B/C 为抽象池，单位 µM，时间 min。C 抑制 A 的外源生成。整个系统对非负正交象限正向不变，外源与清除明确进入总池平衡。

```text
v0 = qA · f(t) / (1 + γ · C)
vAB = kAB · A
vBC = qC · qdrug · kBC · B
A' = v0 − vAB − dA·A
B' = vAB − vBC − dB·B
C' = vBC − dC·C
```

| 量 | 合成真值与单位 | 主试验估计策略 |
|---|---|---|
| `f(t)` | 基础输入 0.60 µM/min | 固定输入记录 |
| `kAB,kBC` | 0.36、0.24 min⁻¹ | 各在 [0.04, 1.2] 内拟合 |
| `dA,dB,dC` | 0.12、0.12、0.10 min⁻¹ | 声明已知，另做一次释放其中一项的敏感性检查 |
| `γ` | 1.2 µM⁻¹ | 每个含边候选的系数界为 [0, 4]，零边界明确 |
| `A0,B0,C0` | 0.40、0.50、0.30 µM | 由合成校准初始面板固定，干预覆盖另记 |
| `qA,qC,qdrug` | 默认为 1 | 固定为登记的干预计量或效率 |

以 `c_ref=1 µM` 定义求解状态 `z=x/c_ref`，通量数值按 `v/c_ref` 转为每分钟，观测算子显式还原物理尺度。记录变换、单位以及 `A'+B'+C'=v0−dA·A−dB·B−dC·C` 的数值残差。

| ID | 对基础链的修改 | 在比较中的角色 |
|---|---|---|
| M0 | 令 `γ=0` | 不完整基线，也是无反馈生成对照 |
| M1 | 用 `γ·C` 抑制 A 生成 | 主生成机制，候选边 `C⊣A` |
| M2 | 用 `γ·A` 抑制 `vBC=qC·qdrug·kBC·B/(1+γ·A)`，A 输入无反馈 | 反向候选 `A⊣C`，同自由度 |
| M3 | 用 `γ·B` 抑制 A 生成 | 上游池归因的竞争机制，同自由度 |
| M4 | A 输入由 `f_j` 驱动且无反馈，`f_j` 为每个固定输入稳态的未知有效输入 | 仅在稳态负对照启用。`f_j=f(u_j)/(1+γ C*_j)` 给出精确等价映射。 |

主发现的候选集固定 M0–M3。M4 属于观测等价测试的条件族，超出稳态场景的时变替代模型须另立版本。

### 2.2 干预和采样

| 实验臂 | 合成作用与暴露记录 | 比较用途 |
|---|---|---|
| Vehicle | `qA=qC=qdrug=1`，基础输入 | 匹配对照 |
| A-KO | 从 0 min 起 `qA=0`，沿用预先存在的 A 初值 | 切断生成，保留清除与前向转化 |
| B-KO | 从 0 min 起 `kAB` 不变，`vBC=0`，保留 B 初值及清除 | 抽象 B 功能缺失，避免将 KO 等同于浓度归零 |
| C-KO | 阻断 C 生产并置 `C0=0`，`vBC=0` 与 C 的初值覆盖均入账 | 区分残余反馈与立即消失的反馈 |
| B-drug | 抽象剂量 `d=3`（单位 1），从 0 min 起 `qdrug=1/(1+d)=0.25` | 留出整个干预臂，模拟部分阻断 |
| Input step | 从 4 到 12 min `f=1.2` µM/min，之后恢复基础 | 确定性输入事件，增强瞬态辨别 |

所有臂为抽象算子。明确记录靶位、效率、control ID、应用时间、样品采集时间和处理时间角色。主设计每臂每时点 4 个独立破坏性样本，重复属性为独立合成实验单位，单样本的多分析物属于同一组。

标准网格 `0,1,2,4,6,12,20,30` min，稀疏网格 `0,4,12,30`，密集网格 `0,0.5,1,2,3.9,4,4.1,6,8,12,20,30`。输入事件处输出采用右侧约定，浓度在切换点连续，事件左右输入单独记录。基础臂的 20/30 min 做时间留出，B-drug 整臂做干预留出。所有同批相关读数继承整个组的 split，不参与训练归一化或校准。

### 2.3 观测、反例和功效

`log Y_i | X ~ Normal(log(s_i h_i(X)), σ²)`，`Y` 为无量纲强度，默认 `s_i=1 µM⁻¹`。正常面板对 A/B/C 分别观测，合并面板取 `h=A+B`。固定检测限 `L=0.01`，低于 L 时贡献左尾概率，含严格零均值的退化极限，零值不取对数。独立技术缺失通过掩码排除。σ 为声明的独立测量误差，无生物随机状态模型。相关观测的扩展需要显式联合核。

| 对照 | 构造与期望 |
|---|---|
| N0 无断环、稳态 | 每个 `f_j` 仅测达到稳态后的 A/B/C，允许有效输入未知。M1 与 M4 的稳态观察分布相等，反馈 `NOT_TESTABLE`。重复数上涨也无法解除。 |
| N1 合并 A/B | A-KO 与 B 功能阻断组合使 `f_effective=vBC=0` 且 `dA=dB`。只测 `A+B` 时，轨迹严格为 `(A0+B0)exp(−dA·t)`，任意 `γ,kAB` 均不改变预测。 |
| N2 弱信息 | 去除断环干预并稀疏采样，增加噪声。根据 profile/holdout 判断，允许功效下降或 `NOT_TESTABLE`，不预设所有无干预瞬态都等价。 |
| N3 真无边与错向 | 独立以 M0、M2、M3 生成；以选择 `C⊣A` 的比例估计该边假阳性与方向错误。 |
| N4 响应尺度 | 另设仅相对观测且输入/初值幅度未锚定，验证 `x→λx, f→λf, γ→γ/λ, s→s/λ` 的尺度对称性。 |

| 功效轴 | 等级 |
|---|---|
| 数据量 | 4/8/12 times × 每臂每时点 2/4/8 repetitions |
| 测量噪声 | `σ=0.05,0.15,0.35` |
| 设计分层 | 完整面板为主网格。另在标准数据量分层对比 A+C、合并 A+B、0/10/30% 缺失、单臂/多臂。 |
| Trial | 每个主 regime 每个真机制 200 个独立试次，汇总二项 Wilson 95% 区间。CI 只做固定 smoke 和解析反例。 |

PCG64 与根种子 `36101` 固定，`SeedSequence` 子流键为 `(regime_id,truth_id,trial_id,stream_id)`，优化起点、测量噪声与 bootstrap 各占独立流。存固定序的最小表、schema 与 SHA-256，truth 子集独立供评分。生成器固定 DOP853、`rtol=1e-9, atol=1e-11` 和软件版本。固定夹具字节用于离线重放，跨平台浮点重算使用预注册容差。完整功效报告留本地。

## 3. 发现引擎与判定

### 3.1 拟合、比较和集成

1. 版本化先验给出节点、允许方向、可修改的 rate-law 位置、证据级别、父模型和显式拒绝原因。首版每模型至多改一条调控边。编译前检查量纲、非负性、干预算子和候选范围。
2. 每候选 × 干预构造不可变 `ProblemSpec`，共享动力学参数、校准和训练掩码。按样本归属确定唯一 `likelihood_contributions`，相同读数及其派生量不得重复计入。联合多面板按依赖分组。
3. Stage I 强度入口用 `compile/simulate`、`ObservationKernel` 和 `log_prob` 汇总条件似然。A/B/C 直接观测使用已有强度核，合并观察增加仅监听 `A+B` 的注册算子，保留读数语义和单位。
4. Input step 拆为无事件的连续段，逐段传递末状态。初版对整个分段目标做受界中心差分验证，边界用单侧差分并缩步复核。解析敏感度若实现，需传播初值链式项。求解或梯度未验证时报 `NUMERICALLY_UNRESOLVED`。
5. G0 请求通过后做 12 个固定多起点有界优化。每次评估检查硬约束。旧 `fit` 仅用于无事件 Poisson/NB 合成兼容回归。强度数据在 Stage I 专用入口拟合，缺能力报 `E-CAP-001`。
6. 相同读数和有效样本单元比较 NLL/AIC/BIC。`k` 计自由动力学和 nuisance，BIC 的 `n` 用独立样本数。在边界、秩缺失或等价场景记录信息准则的近似限制。嵌套零边界用同设计同搜索流程的参数化 bootstrap LRT（499 次，`p=(1+exceedances)/500`）。非嵌套比较用阻断 holdout 分数与区间。

### 3.2 逐边证据与基准验收

| 输出字段 | 规则 |
|---|---|
| `candidate_ledger` | 记录新增边、方向、作用点、参数账本、编译/拒绝原因、逐候选收敛诊断、NLL/AIC/BIC/有效 n。 |
| `edge_evidence` | 记录有边/无边对比、LRT 或 holdout 区间、profile、null-space 投影、反例、数据/模型/校准/split 摘要。 |
| `equivalence_groups` | 解析等价与数值近似等价分开，标模型、设计、映射/距离、容差与区间。 |
| `RECOVERED_WITHIN_CANDIDATE_SET` | M1 对 M0 的边界 LRT 通过 Holm 调整后的 `α=0.05`，边系数 profile 下界大于零且上界由数据闭合。G3 对该边通过，两个 holdout 均校准，且对 M2/M3 的汇总逐臂配对得分差 95% 下界至少 0.02 nats/独立样本。 |
| `NOT_TESTABLE` | 有边与无边/错边等价、数据不足、关键尺度未锚定、profile 无界或区分阈值落入区间，报告缺口和等价候选。 |
| `FAIL` | 证据完整且可分辨，但不支持被检验边，或预注册的预测校准失败。 |
| `NUMERICALLY_UNRESOLVED` | 优化未稳定、积分误差未收敛或 profile 计算失败，保留诊断。 |

标准格维护者预注册建议：真 M1 的恢复率至少 80%，M0/M2/M3 下该边的假阳性点估计各不超过 5%，N0/N1 全部拒绝识别。每格报告边 precision/recall/F1、方向错误、每参数与组合相对误差、95% 区间覆盖、误报和拒答比率。样本不足格仅报告功效。标准格未达标须说明失败类型，阈值或设计改动使用新版本与独立测试种子。

## 4. G3：可识别性分级

| 证据 | 计算与拒绝条件 |
|---|---|
| Gauge | 对相对强度先测 N4 等变性。分别报告未校准、名义 gauge、外部校准。`s·A0` 等组合按可观测尺度报告。名义 gauge 只选坐标，外标才锚定绝对量。捕获 nuisance 只在适用的已登记计数面板考虑。 |
| SVD / 零空间 | 堆叠独立或经联合似然白化的敏感度。正参数用对数坐标，含零边参数使用登记尺度。报告谱、右奇异向量及参数投影。默认阈值 `max(ε·max(shape),1e-6)·s_max`，报告 `1e-5/1e-7` 与多起点敏感性。对删失采用相应观测信息权重。 |
| Profile | 固定目标参数或组合、重新优化其余参数。双向扩网并检多峰、边界和 Hessian 假象。一般内部单参数比较使用 `2ΔNLL=3.84`，边界或非正规目标用 bootstrap 临界值。触及盒界且无阈值交点视为开放。 |
| 不确定度 | 按生物单位/干预结构重采样或参数化 bootstrap，相关面板按组生成。条件区间记录固定的响应、效率和初值。校准不确定度单独传播。 |
| Holdout | 训练完成后开启冻结分组。两个 split 分别报告平均对数预测密度、90% 预测区间覆盖及校准区间。覆盖偏离 90% 超过 10 个百分点触发失败复核。 |
| 等价 | 比较同一掩码和干预设计上的预测分布。解析证明单列。数值近似用对称 KL 的样本平均，低于 0.02 nats/独立样本且误差界同侧时成组，链式近等价不能合并为两两等价。 |

| 结果层 | 报告内容 |
|---|---|
| `feasible_point` | 单候选满足全部硬约束。 |
| `feasible_set` | 显式约束描述或带分辨率的区域近似。标为内/外界或采样支持，列未覆盖区。 |
| `optimum_candidate` | 指定目标、边界和起点下最佳数值结果，附收敛与目标差。 |
| `identifiable` | 在明确模型、坐标、尺度、设计和参数子空间中，rank/profile/holdout 共同支持的参数或组合。全维 gate 失败时仍可报告经 profile 验证的组合。 |

将同请求摘要的 rank、profile、holdout 引用送入 `assess_identify_readiness`。信息量不足、边方向投影入零空间、未解混杂或等价时关闭相应 claim。只有在可审计的重新参数化后才能为组合新建请求；全局唯一性保持关闭。

## 5. Round 2：真实扰动时序调查

2026-12-10（Asia/Shanghai）进行限量元数据查询。优先比较同一细胞模型的磷酸蛋白组和定量代谢组。下表的文件大小为已查到的档案元数据标称值，完整字节和 SHA 未固定。

| accession / DOI | 同一上下文与时间/扰动 | 重复、读数、校准 | 许可与大小 |
|---|---|---|---|
| PXD003660，数据 `10.6019/PXD003660`，论文 `10.1073/pnas.1521288113` | 人 taxon 9606，MCF-10A 饥饿 24 h 后 EGF，0–80 s 每 10 s，8 个 EGF 浓度。项目另登记钒酸盐和 Src 抑制对照，逐样本剂量与效能映射待核。 | API 记载多生物重复，归档有 R1–R3 命名，需核 time×dose 独立 n。TMT10 磷酸肽相对定量，共用参照为 20 nM EGF / 60 s。 | API `EBI terms of use`，MassIVE 镜像标 CC0 1.0，适用文件与条款须审定。`E20R3.dat-pride.pride.mztab.gz` 272,821 B，`20141208_MCF10A_E0point4R1_ETP_TMT10.raw` 710,702,641 B。 |
| MSV000091204 / PXD039859，BioStudies S-EPMC11082183，论文 `10.1038/s41467-024-47957-3` | 多个人 CRC cell line，需在单 cell line 内独立分析。研究含抑制剂、DMSO，7 点物理时序 5 min 至 96 h，明确包含晚期 24/48/96 h。其余精确点和药物剂量需以质谱样本表核验。 | MS 蛋白组/磷酸蛋白组。逐条件 n 和定量校准未从本次元数据证实。GEO GSE224396 为关联筛选，GSM7021672 是 HCT-15 CRISPR/NGS，禁止用来补质谱时序。 | 单文件使用与派生许可、质谱字节数未核。BioStudies 有论文补件清单。 |
| GSE50107，论文 PMID `24970389` | 人 BT-474，三种药物的五种组合与对照。包含 18/48 h，完整时间和剂量表待审。 | RPPA 蛋白/磷酸蛋白，180 样本。通常 3 生物重复，18 h 两个，48 h 一个。对照裂解液稀释系列的分析物级绝对标定及范围未证实。 | GEO 公共访问，派生许可待核。FTP `GSE50107_RAW.tar` 标 1.3M。 |
| ST003260 / PR002023，数据 DOI `10.21228/M8423Z` | 人 MDA-MB-231，DMSO，RSL3 1/10 µM ± ferrostatin-1 3 µM，2/4/6/24 h。另有铁复合物的 2 h 臂。 | LC-MS PE/PC 脂质组，72 总样本，部分因子组合 3 样本，独立生物重复类型及标定覆盖待核。 | REST 声明 CC BY-NC-ND 4.0 v1，派生夹具再分发无有效授权。原始归档大小未证实。 |
| PXD068403 / MSV000099199，数据 DOI `10.25345/C5KD1QZ7X` | 人 SCC-25，EGF 活细胞暴露单一 8 min。其余为收样处理中冰上 3 h ± phosphatase inhibitors。 | MS 磷酸组，项目描述 `n=4`，动力学物理采样轴不足，校准未证实。 | MassIVE 部分公开，标 CC0 1.0，文件大小未核。 |

- PXD003660 的项目字段及文件大小来自 [PRIDE 项目 API](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660) 和[文件 API](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660/files?pageSize=100)。许可对照见 [EBI 条款](https://www.ebi.ac.uk/about/terms-of-use) 与 [MassIVE 镜像](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=ec064c6c179b423e8a4fc472e0e68547)。
- VESPA 的论文与补件见 [论文 DOI](https://doi.org/10.1038/s41467-024-47957-3)、[BioStudies API](https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC11082183) 和关联的 [GEO 样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7021672)。未经证实的生物重复类型、质谱样本表和档案长度保留为未知。
- BT-474 见 [GEO 系列页](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50107) 和[补件目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50107/suppl/)。
- 脂质组见 [Workbench REST](https://www.metabolomicsworkbench.org/rest/study/study_id/ST003260/summary)、[处理与样本表](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST003260) 和[归档许可](https://creativecommons.org/licenses/by-nc-nd/4.0/)。SCC-25 见 [MassIVE 数据 DOI](https://doi.org/10.25345/C5KD1QZ7X)。

### 5.1 当前决定与补件

PXD003660 是优先复审候选，因为其同一细胞系、刺激起点和秒级时间轴适合预选小型信号切片。全部候选当前 `NO_GO`。相对 TMT 参照缺少目标分析物覆盖范围内的外部定量锚，足以阻断 PXD003660。Stage H 的糖酵解结构与按蚊数据均不用于补齐。

| G4 项 | 当前证据与状态（PXD003660） | 可解锁材料 |
|---|---|---|
| 固定字节、版本与许可 | accession/DOI、API 长度可定位。源字节/SHA及许可范围待核。 | 本地授权文件及摘要，逐文件使用、派生和分发裁定。 |
| 同一物种与细胞 | study 级确认 MCF-10A，样本级未锁。 | 目标样本 taxon、细胞系/系谱状态、培养与批次表。 |
| 物理时间 | study 级粒度充分。应用/裂解/采样角色需绑定具体通道。 | 逐通道事件、采样和处理时钟。 |
| 干预映射 | EGF 刺激有记录。化学抑制剂机制映射与效率待核。 | 暴露、匹配对照、exact target map、效能及脱靶不确定度。 |
| 重复 | 已见多次实验，独立生物单位计数尚未验证。 | 生物重复/技术重复/plex 样本分配与缺失清单。 |
| 校准 | pooled TMT 归一化。外部锚、范围、检测限未证实。 | 所有拟合位点的已知浓度内标、响应曲线或等价可溯源标定，以及相同 matrix 和范围核验。 |
| 预注册与 holdout | 尚无特定真实分析计划。 | 冻结参数、时间/干预留出、硬约束与检验阈值。 |
| 证据分离与无拼接 | 当前无绑定。 | 在单一细胞条件固定状态/位点 ID，结构和动力学证据分别审阅，逐行追溯到同一上下文。 |

优先等待同细胞系、对照及明确干预、至少三个物理时间点含基线、训练和独立留出可分组、目标分析物有覆盖标定的发布包。蛋白位点映射必须含 accession/isoform/residue，代谢物含精确分子身份和区室或明示观测混合。通路选择随实际可校准面板及允许的干预算子确定。

### 5.2 逐候选初筛矩阵

`已见` 表示元数据层证据，`待核` 表示尚未满足机器门禁，`缺` 表示明确不满足。所有候选的源 SHA、预注册真实请求及动力学证据账本均待核。

| 候选 | 同一上下文 | 时间/介入 | 生物重复 | 校准 | 本地/派生许可 | 决定 |
|---|---|---|---|---|---|---|
| PXD003660 | 已见 | 已见，映射待核 | 待核 | 缺外部定量锚证据 | 待核 | NO_GO |
| MSV000091204 | 待核单系 | 已见，映射待核 | 待核 | 待核 | 待核 | NO_GO |
| GSE50107 | 已见 | 已见，映射待核 | 部分缺 | 待核 | 待核 | NO_GO |
| ST003260 | 已见 | 已见，映射待核 | 待核 | 待核 | 派生授权缺 | NO_GO |
| PXD068403 | 已见 | 缺活细胞多时点 | 已见，角色待核 | 待核 | 待核 | NO_GO |

补充档案长度：GSE50107_RAW.tar 的 HTTP HEAD 返回 `Content-Length=1392640`。ST003260 的[原始下载清单](https://www.metabolomicsworkbench.org/data/DRCCStudySummary.php?Mode=SetupRawDataDownload&StudyID=ST003260) 标 `ST003260_Rawfiles.zip` 为 8.3M，尚未验证整数长度或内容。CRC 质谱项目由 [MassIVE](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000091204) 确认对应 PXD039859，部分公开。PRIDE API 对此 ID 返回 404，不能以同名的 GEO 数据替代。完整文件未下载。

## 6. G4 准入门与 readiness

`G4AdmissionReport` 保存 schema、请求/问题/数据/准入策略摘要、证据位置、reviewer、决定及可复验检查数组。每项为 `check_id,status,observed,required,evidence_digest,blocker,remedy`，状态为 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED`。依据本地已授权清单运行。

| 检查 | 机器判据 |
|---|---|
| `BYTES_LICENSE` | 原文件可读且长度和 SHA-256 一致，固定版本与使用条款有效。产物类型为 `local_only` 或允许派生分发的最小确定性夹具。 |
| `CONTEXT_NO_STITCH` | 样本、靶点与状态 exact map 每条同 taxon 与已审核细胞上下文。批次×干预×时间表无决定性混杂。 |
| `TIME` | `physical`，明确单位、origin、采集/介入/处理；组内设计时间单调，重复可共享同一时间值。禁止伪时序和横截面伪轨迹。 |
| `INTERVENTION` | `InterventionSpec` 与可执行 directive 互引，靶点/参数、剂量、暴露、效能和对照可追溯。`target_only` 阻断机制请求。 |
| `REPLICATES` | 样本 ID 唯一、技术层嵌套、生物单位和分组可检。建议已纳入的条件×时点至少 3 个独立生物单位，训练/留出另做充分性检查。 |
| `CALIBRATION` | 校准对象与分析物/批次精确绑定。曲线/内标/spike-in 的浓度范围覆盖有效读数，单位、LOD/LOQ、不确定度和删失模型一致。 |
| `PREREGISTER` | SHA 绑定定界参数、硬约束、候选集、阈值和按块 holdout，登记时间及审阅记录先于目标拟合，训练与留出无重合。 |
| `EVIDENCE` | structure、kinetics、assay 三套独立摘要。结构文献/数据库记录只进入结构层。可执行 overlay 每个参数标注已知、拟合、固定假设或外部测量。 |

所有必检 PASS 才是 `GO`。阻断项稳定排序并附补件路径。真实优化入口先验证 G4 报告绑定的原证据及请求，再评估 G0 `fit_ready` 与 `ClaimGateReport`。`identify_ready` 还要求拟合后的 G3 独立证据。这样 G4 不依赖优化结果。`NO_GO` 只开放许可范围内元数据或观测盘点。输入摘要、许可、校准或拆分变更触发重新准入；旧报告无法复用。

完整来源保存在授权本地目录。KEGG 类受限源只接受显式本地路径，不分发原文或派生 fixture。CI 无网络，只读取已授权最小夹具和自制合成数据。真实拟合接线须独立评审后启用，保留 Stage G/H 现有默认值和观测层入口。

## 7. 主动实验设计（仅合成模拟）

令 `D` 为冻结训练数据，`M` 为候选机制，`Y` 为整个新增观测向量，`u` 为干预算子、采样表、面板和重复配置，优化 `u* = argmax_{u∈U, cost(u)≤B} I(M;Y|u,D)`。

```text
p_m(y|u,D) = ∫ p(y|m,θ,u) p(θ|m,D) dθ
p(y|u,D) = Σ_m w_m p_m(y|u,D),  w_m = P(M=m|D)
I(M;Y|u,D) = Σ_m w_m E_{Y∼p_m}[log p_m(Y|u,D) − log p(Y|u,D)]
```

已登记的模型先验和低维加权参数网格通过训练似然更新。归一化权重同时用来计算模型边际似然，BIC 只作比较参考。检查不同合理先验/效率范围下排序。若只能得到点估计，报告条件 EIG 并标注遗漏参数不确定度。

| 设计轴 | 合成枚举与约束 |
|---|---|
| 干预臂 | vehicle + 一臂 A/B/C-KO、B-drug 剂量 `{1,3}` 或 input step。模板按合成映射运行。 |
| 采样 | `{0,0.5,1,2,3.9,4,4.1,6,8,12,20,30}`，每臂 2–4 个时点含基线。 |
| 面板与重复 | A/B/C、A+C、合并 A+B，每时点 `{2,4,8}` 生物重复；计算时保留成组结构。 |
| 成本 | `3×非对照臂数 + 2×臂-时点数 + Σ样本(1+0.5×读数通道数) ≤ 60`，同设计的对照也计成本。 |

外层采样 `(m,θ,Y)`。内层用独立参数子流近似 `p_m(Y|u,D)`，用 log-sum-exp 计算混合密度。整个新设计共享同一次参数抽样。同设计对照和实验臂的联合误差按核处理。首版 2,048 外层、每机制 256 内层，倍增内外层估计偏差与误差。可离散精确积分的网格替代内层采样。比较设计使用共享随机数与配对区间。

| 验证 | 预注册验收 |
|---|---|
| 精确参照 | 两模型等权、同分布时 MI=0，完全可区分时 MI=ln(2)。二元概率 `{0.2,0.8}` 用解析离散值复核，绝对误差 ≤0.02 nats。 |
| M1/M2 | 分别生成训练和未来样本。以固定参数密集积分参照检验辨别性设计与排名，再接入不确定参数。报告相同成本下所选设计的独立后验判别率，与固定均匀设计比较。 |
| 负对照 | N1 下合并 A+B 对 M1/M2 具有同一预测分布，EIG 区间覆盖 0 且上界 ≤0.02。仅测共同固定初值时也做零增益测试。 |
| 稳定性 | EIG 以 nats 报告，核对 `[0,H(M|D)]` 与 MC 误差。差值低于 0.02 或配对区间跨 0 时并列，未收敛时报 `NUMERICALLY_UNRESOLVED`。 |

返回排名、成本、预计增益和区间、并列集合、不可行设计原因、模型及参数权重、采样/观测假设、seed 与 digest。只保存仿真计划，不连接设备或实验执行服务。真实应用另立人工决策。

## 8. 实施包、停止规则与待决事项

命令为后续验收计划，Python 3.12 环境。每包写入范围互斥。Wave 1 按 I-1 → I-2 → I-3，Wave 2 的 I-4、I-5 基于 Wave 1 可并行，I-6 依赖全部。

| 包 | 规模与写入范围 | 定向验收命令 | 停止条件 |
|---|---|---|---|
| I-1 基准生成 | M。新 `src/cytoweave/stage_i_benchmark.py`、`tests/test_stage_i_benchmark.py`、`tests/fixtures/stage_i_synthetic/` | `PYTHONPATH=src python -m unittest tests.test_stage_i_benchmark` | 单位、事件/初值语义或固定夹具不可复核。 |
| I-2 发现与强度拟合 | L。新 `src/cytoweave/stage_i_discovery.py`、`tests/test_stage_i_discovery.py` | `PYTHONPATH=src python -m unittest tests.test_stage_i_discovery tests.test_stage_b` | 梯度/分段重放失败、重复计似然、旧 count 路径回归。 |
| I-3 G3 与功效 | L。新 `src/cytoweave/stage_i_identifiability.py`、`tests/test_stage_i_identifiability.py`、`tools/verify/verify_stage_i_power.py` | `PYTHONPATH=src python -m unittest tests.test_stage_i_identifiability tests.test_inference_contracts`。`PYTHONPATH=src python tools/verify/verify_stage_i_power.py --smoke` | N0/N1 被误判，或 profile/覆盖校验无法解释。完整网格用 `--full` 本地运行。 |
| I-4 真实准入审查 | M。新 `src/cytoweave/stage_i_admission.py`、`tests/test_stage_i_admission.py`、`tests/fixtures/stage_i_admission_synthetic/`、`tools/verify/verify_stage_i_admission.py` | `PYTHONPATH=src python -m unittest tests.test_stage_i_admission`。`PYTHONPATH=src python tools/verify/verify_stage_i_admission.py` | 任一证据项缺失即 NO_GO。用自制完全合格清单验 GO 分支与篡改/跨上下文负例。 |
| I-5 合成主动设计 | M。新 `src/cytoweave/stage_i_design.py`、`tests/test_stage_i_design.py` | `PYTHONPATH=src python -m unittest tests.test_stage_i_design` | 精确 MI 对照、候选误差界或零增益检验失败。 |
| I-6 演示与 CI | M。新 `notebooks/stage_i_mechanism_discovery.ipynb`、`docs/design/stage-i-implementation.md`、`tools/verify/verify_stage_i_demo.py`，更新 `.github/workflows/ci.yml` | `PYTHONPATH=src python tools/verify/verify_stage_i_demo.py` | CI 联网、报告暗示真实机制恢复、准入绕过。 |

| 人工决定 | 推荐默认 |
|---|---|
| 合成门槛 | 在观察首轮功效之前冻结 M0–M3、数据网格、区间阈值和 split。另用 M4 验证稳态等价。 |
| 真实来源复审 | 先补 PXD003660 的可追溯校准与样本材料。亦可提供具完整校准的同细胞靶向时序。保持严格 G4。 |
| 真实能力开启 | 另行批准一个具体数据摘要、问题与 claim 范围，先验 G4 GO，再经 G0/G3。合成结果不代替实测证据。 |
| 主动设计预算 | 确认抽象成本、排序分辨率、先验与 M1/M2 验收。仅用于仿真。 |

暂缓真实优化接线、全基因组边搜索、任意细胞类型拼接、伪时序速率估计、从相对读数导出通量、真实实验执行以及全局唯一机制声明。保持本阶段当前 `NO_GO`。设计审查使用文档与元数据，无实现或测试执行结果。
