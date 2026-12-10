# Stage J 实测时间序列接入与机制恢复设计

> 设计评审稿｜2026-12-10（Asia/Shanghai）｜真实数据决策 **NO_GO**。

## 0. 场景与交付

选择人乳腺上皮 MCF-10A 的 **EGF→EGFR/RAS→RAF→MEK→ERK** 短时响应。
问题限定在同一细胞上下文内，检验加入 ERK 对上游 RAF 的有效负反馈后，能否区分它与受体适应或 ERK 去磷酸化。
PXD003660 保留为优先档案复审对象，其秒级刺激数据适合检查输入和早期激活。
它的 80 s 窗口不足以预设能覆盖 ERK 反馈，对该窗口是否有判别力另做检验。
PXD044049 所关联文献提供分钟尺度与 MEK 干预线索，单独复审，不与 PXD003660 拼接。
Stage H 的人糖酵解及其声明为合成的速率不进入本场景。Stage I 的合成结果用于验证算法与拒答规则。

| 工作波次 | 对用户可见的产物 | 放行条件 |
|---|---|---|
| A | 本地证据清单、案头 NO_GO JSON、适配器接口及离线合成夹具 | 本地字节与授权可审计，缺项有稳定编号，真实拟合与识别入口保持关闭 |
| B | 候选比较与 G3 报告、模拟设计排序、复现笔记 | 合成路线可集成。真实路线逐请求取得 G4 GO、维护者批准和 G0 放行 |

## 1. 公开来源与可追溯性

### 1.1 元数据复核

2026-12-10 仅查询项目 API、文件目录、SOFT 元数据、HEAD 和文献方法。`B` 表示字节。
目录有链接记为“列出”，HEAD 200 只确认当时响应可达。未下载原始或数据表字节，未验证内容或哈希。
档案的访问条款、文章的出版许可和数据派生物的分发权分别判断。未知项不升级为证据。

| 来源、确切标识 | 细胞、物理时间、干预与重复 | 定量、文件可用性和许可 | 筛查结果 |
|---|---|---|---|
| PRIDE PXD003660，数据 DOI `10.6019/PXD003660`，论文 `10.1073/pnas.1521288113` | 人 MCF-10A，血清饥饿 24 h，从 0 到 80 s 每 10 s，项目记 8 个 EGF 浓度，并记载钒酸盐和 Src 抑制相关对照。归档可见 R1–R3，逐臂逐点独立 n 未核。 | TMT10 磷酸肽相对定量。20 nM EGF / 60 s 混合参照。档案协议记载 CAMV 定位/纯度审阅、报告离子提取、同位素校正和相对归一化。目录列 `E20R3.dat-pride.pride.mztab.gz` 272,821 B（生成结果）及 `20141208_MCF10A_E0point4R1_ETP_TMT10.raw` 710,702,641 B。API 标 EBI terms of use。 | 首查。FTP/Aspera 入口已列出，转换成 HTTPS 的两次 HEAD 未确认可达。尚未证明 mzTab 具备可用位点×时间通道定量。 |
| MassIVE MSV000080800 | PXD003660 镜像，时序、干预与生物重复归同一研究。 | 页面可达且标 CC0 1.0，镜像需独立锁定文件长度与 SHA。 | 仅做可用性和许可对照。镜像不增加样本数，也不替 PRIDE 字节授予权利。 |
| PXD044049，论文预印本 `10.1101/2023.08.03.551714`，BioStudies 文献索引 S-EPMC10418157 | 人 MCF10A。1 ng/mL EGF 时序 0–12 min，另有 4 min 剂量面板，以及 EGF 12 min 终点的 PTPN11、MEK、PI3K、RSK 抑制面板。研究称两 plex 共四个重复/条件，独立培养单位和精确时序网格待核。 | TMT 全蛋白与磷酸组，另有 RAS 活性和 pERK ELISA。预印本称原始谱 192 个文件。PRIDE 项目 404，文件接口空数组，PX PROXI 404，未核到可下载处理表、单文件尺寸、数据 DOI 或数据许可。BioStudies 项目响应不能证明可下载。 | 科学对照优于秒级窗口，但抑制剂终点不能视为干预时间序列。总蛋白标定覆盖文献所述 46 个靶蛋白，ELISA 报线性区间。目标磷酸位点逐批锚定及原始曲线仍待复核。 |
| GEO GSE50107，论文 `10.1186/1752-0509-8-75` | 人 BT-474，erlotinib、trastuzumab、pertuzumab 五个组合加对照。SOFT/系列报告 180 实验样本，通常三生物重复，18 h 两个、48 h 一个，完整网格和事件记录待核。 | RPPA 蛋白及磷酸蛋白。SOFT 有 pERK1/2 靶项，补件 `GSE50107_RAW.tar` HEAD 200 / 1,392,640 B。裂解液稀释系列无已验证分析物级浓度锚。公开 GEO，文件及派生物许可待核。 | 上下文不同。可供测试来源解析规范，除非独立立项并完成 G4，否则不走机制路线。 |
| Metabolomics Workbench ST003260 / PR002023，数据 `10.21228/M8423Z` | 人 MDA-MB-231，DMSO，RSL3 1/10 µM ± ferrostatin-1 3 µM，2/4/6/24 h，另有铁复合物 2 h 臂。72 样本，部分组合报 3，独立生物单位待核。 | LC-MS PE/PC 脂质。`ST003260_Rawfiles.zip` HEAD 200 / 8,688,880 B，REST v1/修订 1 标 CC BY-NC-ND 4.0，逐脂质定量锚及有效范围未证实。 | 是另一种动力学读数，需独立场景。禁止发布未经另行授权的派生数据。 |

- 首档项目与标称尺寸。[PRIDE 项目 API](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660) · [PRIDE 文件 API](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660/files?pageSize=100) · [EBI 条款](https://www.ebi.ac.uk/about/terms-of-use) · [MassIVE 镜像](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=ec064c6c179b423e8a4fc472e0e68547) · [Reddy 等](https://doi.org/10.1073/pnas.1521288113)
- 分钟级研究。BioStudies 还标引 PXD013455，文献把它列为外部细胞系蛋白表达参考库，常规筛查不作为本实验样本。[预印本全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10418157/) · [BioStudies](https://www.ebi.ac.uk/biostudies/europepmc/studies/S-EPMC10418157) · [PRIDE 文件接口](https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD044049/files?pageSize=100) · [PX PROXI](https://proteomecentral.proteomexchange.org/api/proxi/v0.1/datasets/PXD044049)
- 外部对照。GEO 的样本标题可按抗体分组，不能用 GSM 计数代替生物重复。[GEO SOFT](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50107&targ=all&form=text&view=brief) · [补件目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50107/suppl/) · [对应论文](https://doi.org/10.1186/1752-0509-8-75)
- 脂质组条款、处理条件和可达下载入口。[REST](https://www.metabolomicsworkbench.org/rest/study/study_id/ST003260/summary) · [条件及样本](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST003260) · [下载清单](https://www.metabolomicsworkbench.org/data/DRCCStudySummary.php?Mode=SetupRawDataDownload&StudyID=ST003260) · [数据 DOI](https://doi.org/10.21228/M8423Z)

### 1.2 初审缺项、责任及转线

下面是 PXD003660 的案头待补件表，状态由 J-1 的目录初审产生。未构造或运行真实 G4 清单。

| G4 固定 ID | 案头阻断项 | 补件责任与复验 |
|---|---|---|
| `BYTES_LICENSE` | 仅有档案标识、文件名、标称长度，文件可达性和授权未逐件核实 | 数据管理员先找可达 PRIDE/MassIVE 入口，锁定版本、可用条款与实际字节。原始、处理和再分析各记来源及 SHA-256。 |
| `CONTEXT_NO_STITCH` | 仅项目级 MCF-10A，培养批次和臂×时间×plex 联立不可审 | 数据提供方交付样本/通道与培养表。审阅人逐行固定 taxon 9606、CVCL_0598、培养和饥饿状态，核共线性及确切分子映射。 |
| `TIME` | 秒级设计已声明，起点、实际裂解时刻与处理延迟没绑定样本 | 补 EGF 事件、采样、淬灭/裂解和后处理日志。保留原时钟、误差和事件顺序，标注 t=0 同时发生的先后。 |
| `INTERVENTION` | 剂量和抑制剂记录未绑定每臂和匹配对照，靶向效能未证实 | 补逐臂剂量、单位、载体、暴露、效能与脱靶范围，锁定样本到执行算子的映射。无闭环区分臂时反馈问题单独关闭。 |
| `REPLICATES` | R1–R3、分馏、plex 重复与独立培养之间的关系待证 | 提交培养/培养批次、收样、裂解液、plex/channel、分馏和注入映射。按独立生物块统计并检查保留臂的有效重复。每臂×时点至少三套独立培养是 Stage I 充分性指引，不能用技术层样本凑数。 |
| `CALIBRATION` | 混合参照是相对归一化，未见面板定量外部锚、范围、检测限或不确定度 | 提供与每个目标分析物和批次绑定的已知量标准和响应曲线、浓度/响应单位、线性范围、LOD/LOQ、误差、基质及通道校正。固定原始标定记录和复算脚本。 |
| `PREREGISTER` | 未有本次真实请求的带摘要预注册或封存留出 | 审阅人冻结 §4 登记与样本块。数据管理员在任何目标拟合及留出解封前记录登记、审阅和运行时戳。 |
| `EVIDENCE` | 无绑定的结构、动力学及 assay 三层文件和逐参数来源 | 分开审阅 Reactome 结构、自由/外测/固定的参数映射、测量/标定材料。所有假设及固定值有来源和敏感性计划。 |

先向档案和提供方索取每通道强度、通道设计、标定原表和处理说明，按 `BYTES_LICENSE`→样本/干预→`CALIBRATION` 顺序复盘。
如果现有 PXD003660 的留存材料无法把标定曲线连回历史批次，或否定 RAF/MEK/ERK 面板覆盖，保留证据记录并结束本轮复审。
备选优先采用用户已获授权、可在同一细胞上下文完整对齐的靶向磷酸/总蛋白时间序列。应有物理基线及多个时点、平衡对照和独立培养块、可分组留出以及同一分析物的可追溯定量标定。
对机制恢复还需能够改变 ERK 活性并读取上游状态的臂。分钟级论文可帮助选择观测窗口，不可回填任何样本、校准或重复。
自制合成包独立提供固定真值、合成校准、时间/样本表、预注册和故意失败变体，用于本地和 CI 的全链路演练。

## 2. 接入设计

### 2.1 文件与适配接口

| 层 | 产物及合同 |
|---|---|
| 目录快照 | 记录 provider、accession、版本/复核时间、URL、状态码、标称字节、目录条款及审阅来源。GET 目录和 HEAD 有超时与大小上限。 |
| 受控接收 | `probe` 只取元数据。`fetch` 显式提供本地根、许可决策和文件 allowlist，断点仅在可核验版本一致时使用。写临时文件，校验版本、长度和 SHA-256 后原子落盘。支持离线 `import-local`。 |
| 原始/处理记录 | `source.lock.json` 记录路径、版本、长度、SHA-256、许可 URI 与许可范围、来源/父摘要、转换脚本版本及配置摘要。保留原始和处理文件的独立条目。 |
| 数据落点 | 真实资产默认在仓外目录 `CYTOWEAVE_STAGE_J_DATA`，仓库只存自制合成夹具和经许可可再发的最小目录事实/模板。Notebook 与报告不嵌入真实数据或本地绝对路径。 |
| 派生物 | 取得逐输入许可、衍生和分发裁定后，才可另审最小确定性夹具。附许可、归属、父文件和转换摘要。受限、未知或不可分发项保持 `local_only`。CI 无网络且不读个人缓存。 |
| 规范模型 | UTF-8 JSON 清单 + 长表 TSV，显式 schema 版本、单位、类型、稳定主键、有限数、空值原因及原始记录定位。转换稳定排序，无隐式补值、筛点或丢样。 |

| 规范表 | 主键与必要字段 |
|---|---|
| `context.json` | `context_id`，taxon、Cellosaurus、细胞来源、培养/饥饿条件、纳入规则、证据摘要与审核人 |
| `events.tsv` | `arm_id,event_id`，相对起点、原单位、角色、顺序、剂量与载体、靶点/效能、证据与对照 ID |
| `samples.tsv` | `sample_id`，`context_id,arm_id,biological_unit_id,split_block_id`，原时间、采样与处理时钟、培养批次、plex/channel、裂解液和技术重复 ID |
| `analytes.tsv` | `analyte_id`，物种、UniProt isoform、残基/组合与肽段，或 ChEBI/结构异构体及区室，状态/混合观测映射、标定适用范围 |
| `readings.tsv` | `sample_id,analyte_id,technical_id`，响应/单位、左删失/缺失/饱和与原因、定位置信、校准/批次、参照组和源行摘要 |
| `calibration.json` | `analyte_id,batch_id` 对应标准品、矩阵、浓度及响应范围、重复质控、曲线/参数协方差、LOD/LOQ、原文件定位 |

`StageJAdapter.inspect(root, lock) -> Inventory` 仅做只读证据盘点、表头/主键验证及覆盖/缺失统计。
`normalize(inventory, mapping) -> NormalizedBundle` 核对列、单位、主外键、样本时钟和原行追溯，供 G4 编制及 QC。
`build_admission(bundle, reviewed_request) -> AdmissionManifestPath` 生成 Stage I 严格 v1 清单并调用官方 loader 校验，扩展预注册字段以独立摘要 sidecar 绑定。
`bind(bundle, request, fresh_g4, review) -> BoundProblem` 重新验证原字节与摘要后才建立 `DataBinding`、`ObservationSpec` 和 `InterventionSpec`。失败不返回半绑定对象。
源解析器产出相同规范表。首个公开源插件先做 PXD003660 的目录盘点，处理表插件仅面向已确认的文件格式和明确通道映射。
解析器拒绝越界路径、断裂或重复的主键及单位冲突。每个拆分计划先根据生物单位和同一参照的依赖关系建立块。

### 2.2 观测和执行语义

| 读数或事件 | 映射与异常处理 |
|---|---|
| 定位明确的磷酸肽 | 单/双位点分别以精确 proteoform 映射。共享肽或同量异构体只可用经验证的混合算子，不能拆为独立读数。活化状态须有对应的正交证据。 |
| 总蛋白 | 同批校准的总蛋白约束蛋白池 `T`，p/total 比值传播分子分母的测量误差与协方差。总蛋白和活性不互换。 |
| 代谢物插件 | 只支持有身份、区室或观测混合声明、基质匹配校准的靶向分析物。不可把其他细胞脂质或糖酵解读数塞进本模型。 |
| 定量似然 | 正连续读数采用 `log Y ~ Normal(log h(x) + offset_batch, σ²)`，估计测量和生物方差。低于可验证 LOD 用 CDF，区间读数用 CDF 差，饱和仅在已知上限时做右删失。 |
| 缺失与归一化 | 无可解释检测界的未检出为 missing，保存缺失原因并作非随机缺失敏感性分析。校准范围外的未删失读数阻断。TMT 共享分母和 plex 协方差进联合似然或按块估计。 |
| 实验设计 | 培养独立单位→裂解液→plex/fraction/injection 分层。桥接通道仅作技术参照。阻断设计矩阵的决定性共线，按生物块聚合评分和 bootstrap。 |
| EGF 与对照 | EGF 输入为带单位的 `event`，使用实测/记录的起点、暴露与终止序。匹配载体/零剂量对照保留同时间原点和操作。 |
| MEK/ERK 抑制 | 用 `override` 或有起止的 `event` 作用于经验证的催化率或可用活性，范围 `0≤efficacy≤1` 并传播不确定度。输入剂量与效能分别登记。抑制活性不等于消除磷酸读数。 |
| 遗传干预与不可执行臂 | 只有分子特异性、效率、对照和上下文均证实时才编译 `structure` 或受限参数覆盖。`target_only` 不参加机制请求。对照缺失、时序不符、不可分解的联用均阻断相应请求。 |

## 3. 机制假设与证据

主链从 EGF 输入和受体读数出发，经 RAS 驱动有效 RAF、MEK、ERK。将 RAF 亚型与 RAF1 确切证据区别处理。
骨架用 Reactome EGFR 信号 R-HSA-177929、RAF/MAP 激酶级联 R-HSA-5673001 与反馈反应 R-HSA-5675194 约束候选方向及成员。
Dougherty 等发现 RAF1 的多个 MAPK 依赖性反馈位点及其下调作用。Stage J 检验此反应在进入审查的 MCF-10A 条件下能否在观测层面和替代机制区分。文献只进入结构层。[EGFR](https://reactome.org/content/detail/R-HSA-177929) · [RAF/MAP 级联](https://reactome.org/content/detail/R-HSA-5673001) · [RAF1 反馈](https://reactome.org/content/detail/R-HSA-5675194) · [Dougherty 等](https://doi.org/10.1016/j.molcel.2004.11.055)

| 状态 | 观测算子及约束 |
|---|---|
| `r` | 有效受体输入，使用精确 EGFR 活化位点读数或已审阅的受体活性代理。RAS-GTP 仅在同样本块且有标定时增设观测，未直接观测时将 RAS 驱动折入 `kA*r`。 |
| `A` | 有效活性 RAF 池。RAF1 pS338 只能是受约束代理，需总量和独立活性或可追溯的代理响应关系。抑制位点不是该状态的直接读数。 |
| `B` | 活性 MEK，MAP2K1/2 的激活磷酸肽与锚定总量，只有经过验证的混合算子才允许合并。 |
| `C` | 活性 ERK，优先精确双磷酸化 MAPK1 T185/Y187 或 MAPK3 T202/Y204，注明 isoform。直接 ERK 抑制若改活性不改磷酸丰度，使用显式 `C_eff=q_ERK*C`。 |

以秒作为模型时间。`r,A,B,C` 采用已锚的无量纲活性份额，保留原始定量单位和总量转换。
磷酸丰度读数可取 `h_j(x)=f_j(T_j*x)`，其中 `T_j` 是锚定总量，`f_j` 为实测响应曲线。相对 TMT 需用同分析物参照构造比值算子。
每个目标分析物监测可用范围、锚定误差和时点覆盖。低于检测界的基线采用保留潜变量或删失的似然。
基础速率为 `dx/dt = activation*(1-x) - d*x`，在 `r` 上用 `ku*g(u)`，然后以 `kA*r`、`kB*A`、`kC*q_MEK*B` 逐级驱动。
`k,d` 的量纲为 `s⁻¹`，`g(u)` 为有界剂量响应。`0≤x≤1`，基线与输入幅值按登记约束，不为每条时间曲线自由拟合输入。
维持共同的观测、噪声、批次、干预效能及先验约束，使结构候选间可以比较。

| 候选 | 新增项 | 区分依据与 Stage I 对应 |
|---|---|---|
| J-M0 | 仅前馈及常数失活 | Stage I M0 基线。 |
| J-M1 | RAF 激活项除以 `1+γ*C_eff`，`γ≥0` | A→B→C 中的 C⊣A 模板。匹配的 MEK/ERK 臂减少 ERK 活性，若反馈成立，预测 RAF/上游迹线出现反馈解除。 |
| J-M2 | EGF 开启的受体适应项，受体失活率 `dr+λ*g(u)` | 上游先降、传递到 RAF。抑制 ERK 本身不解除该项。沿用 Stage I 的有约束竞争机制方式。 |
| J-M3 | ERK 有效自限，令 ERK 失活率 `dC+δ*C` | 能压低 ERK 峰值，基础模型下不改变匹配的 RAF/MEK 响应。作为替代动力学模型，不指定 DUSP 的分子身份或转录诱导。 |

`γ=0`、`λ=0`、`δ=0` 各回到 J-M0。结构缺边指冻结候选中未纳入的边。
外部曲线和总量锚限制观测增益，批次截距以参照或和为零固定。只靠相对强度时反馈项只直接约束乘积 `γ*C_eff`，还需检验全系统的实际尺度混淆。分数饱和项可能打破精确尺度对称，但不足以凭模型约束替代校准。
如果 RAF1 与其他 RAF 不能解混，最多测试有效 RAF 池层面的边。具体 RAF1 位点归因须独立证据和新的请求。
分开保留校准数据、同上下文效能测量与候选动力学。若 80 s 内生物变异、检测范围或相对峰形不足，报告 `NOT_TESTABLE`。

## 4. G4、预注册与 G3 执行

| 状态或步骤 | 执行与验收 |
|---|---|
| 无真实本地清单 | J-1 产生自身 schema `cytoweave.stage_j.catalog_review/v1`，含目录日期、版本、来源引用、八项有序 blocker/remedy、`decision=NO_GO`、`g4_evaluated=false`。不伪造 G4 报告或证据摘要。 |
| 有清单 | 调用 `stage_i_admission.load_admission_manifest` / `evaluate_admission` 或 `assess_admission`。记录原生 `G4AdmissionReport`、目标请求、源和拆分摘要。固定八项、要求预注册和定量外部锚，不能由调用者调弱。 |
| G4 拒绝或不可运行 | 始终 `fit_ready=false`、`identify_ready=false`。禁构造真实似然、候选排名、残差/profile 和以该数据为基础的设计排序。规范化 QC 只检查证据与测量质量。 |
| G4 GO | 比较重新校验过的 manifest/request/许可/校准/拆分摘要及审批绑定。核 G0 `assess_fit_readiness` 及 `ClaimGateReport`，仅打开这一个请求的拟合。 |
| 已取得可复核拟合 | 从相同请求摘要形成 G3 报告，经 `assess_identify_readiness` 逐主张放行。未通过则输出等价类、拒答原因或数值问题，不能用收敛作替代。 |

Stage I 的 manifest 内 `policy` 由生产入口核对受审固定摘要。`CALIBRATION` 目前包含全局外锚存在性检查。
Stage J 额外要求参与定量状态/参数主张的分析物×批次锚定，或有审阅并锁字节的标定转移证据。保留完整 Stage I 结果和 Stage J 增补拒绝项。
入口状态使用内容摘要回执，默认关闭真实计算。测试中用调用计数验证任何拒绝路径的编译、求解和似然调用均为零。

### 4.1 预注册及防泄漏

登记在首个目标拟合和留出开启前冻结。G4 v1 预注册只使用原生字段，J 扩展 JSON 作为清单内单独 SHA 绑定的证据，验签/时戳由审阅记录核对。
在首次启动前 `target_fit_started_at` 保持 `null`，以不可变登记摘要绑定受控启动回执，回执记录实际时区时间且晚于登记和审阅。复验校对回执与 v1 文件，不用拟造时间填写通过。
公开数据登记披露已读结果及文献，冻结范围是本项目重分析及留出。前瞻性独立复验需另一个同上下文发行包。

| 登记字段 | 预设策略，实际值和文件摘要待评审冻结 |
|---|---|
| 问题与范围 | 仅同一 context、时间窗、面板、可执行且有控制的臂、待测试的候选和实际声称的反馈边。 |
| 候选与目标 | 固定模型方程/版本、初态、单位、参数边界、硬约束、标定和效能的不确定度。登记 `γ` 主目标、替代机制及允许报告的参数组合。 |
| 拆分与泄漏核验 | 保留独立培养块，另设整臂留出或时间块外推验证。完整样本 ID 与组摘要锁定。共享生物单位、同一参照带来的数据依赖不可跨独立拆分。阻断没有可用留出的请求。 |
| 阈值 | 提议族内 Holm `α=0.05`，默认单边界条件以登记的零模型仿真校准（建议 ≥499 重采样，最终规模取决于检验族）。95% profile 双侧由数据闭合且不含零。相对替代机制按生物块的留出 log score 差下置信界达到登记阈值，起点 0.02 nats/独立样本。 |
| 诊断与复验 | 固定秩容差、profile 网格/扩展停止、组 bootstrap 稳定门槛、各臂覆盖/预测校准区间、失败率上限和种子子流。分别锁多起点、零模型仿真、组重采样和 EIG 种子。 |
| 审阅与记录 | 文件字节摘要、数据裁定/过滤、版本、执行环境、登记与审阅时间、受控首跑回执及审批人。拟合前任何变更重登记，之后仅可作为标注的探索。 |

### 4.2 候选比较和拒答

Stage I 的 `stage_i_discovery` 与 `stage_i_identifiability` 面向其合成 ODE 和数据类型。J-4 复用通用似然/数值工具及报告约定，通过经过测试的 J 适配层接入。不能把实测表伪装为 `BenchmarkDataset`。
先在训练块用受约束多起点极大似然拟合，比较 J-M1 与 J-M0 的边界似然比和各替代的同面板留出预测分数。
零模型检验模拟完整误差、删失、批次与块结构，任何候选变更或额外探索独立登记并进多重比较账本。

1. 在统一无量纲参数坐标计算白化的灵敏度、奇异值、有效秩与零空间。核实 `γ` 的方向是否与校准/效能/时间延迟重合。
2. 对 `γ` 双向 profile，重优化所有其余参数，报告零边界、可行域、区间上限和数值容差敏感性。硬边界截断不作数据识别。
3. 重采样独立培养或更大的依赖块，重估边与 profile 稳定度。单独记录留出臂与外推时间块的预测区间、校准和 log score。
4. 对稳态/池化 N0/N1、未知尺度 N4，以及“只有 EGF 且无上游观测”和“仅批次区分各臂”的 J 阴性控制要求拒答。覆盖无反馈、正确反馈与错误结构仿真，固定重复试验的功效/误发现报告。
5. 在必要的留出、效应、G3 和零模型控制均通过后，才写“登记候选内支持 ERK→有效 RAF 负反馈”。候选等价或刺激可辨识性不足写 `NOT_TESTABLE`，优化失败写 `NUMERICALLY_UNRESOLVED`。证据不足不等于无边。

## 5. 主动设计仅执行模拟

目标 `u* = argmax_{u∈U, c(u)≤B} I(M;Y_u|u,D)`。按预算过滤，输出 EIG 与成本的 Pareto 结果。
真实后验预测只由已放行且可复核的拟合产生，并保留候选等价类的权重不确定度。否则切换为清楚标注 `synthetic_surrogate` 的离线演练。
可复用 Stage I `estimate_expected_information_gain` 与 `search_designs` 的估计思路，先验证其接口能承载 J 的条件联合分布。按模型、参数、测量误差和效能进行嵌套 Monte Carlo。

| 设计字段 | 候选、过滤及输出 |
|---|---|
| 可干预空间 | 已知可记录的 EGF 输入、匹配载体和有已审效能的 MEK/ERK 抑制类别。预先限定许可、面板、时钟精度和有效暴露窗口。未验实剂量只保留抽象级。 |
| 采样与成本 | 比较档案中的秒级窗口和覆盖分钟级变化的网格，以及 RAF+MEK+ERK 面板，含基线、桥接/标准品和独立培养。成本由单位数×收费、plex/标定、设备时长、失败风险和培养预算给出。 |
| Monte Carlo | 固定种子和内外抽样规模，输出 nats、MC SE/区间、预算、敏感性与模型权重/效能账本。用内层加倍、独立重复种子和低维可算例核查偏差。 |
| 排序与拒答 | 相同预测分布应得近零 EIG。区间无法排除登记的实际最小收益，或对效能/权重扰动不稳时给并列或 `NOT_TESTABLE`。未授权、无可执行映射、无校准支持的设计不进排序。 |

最高 EIG 同时受可行性和实际可区分性约束。排序前验证无反馈模拟的误叫率、等价机制近零 EIG 及无效干预拒答。
排名为条件仿真结果，可复核但不发送实验指令、不调用采购或实验设备。

## 6. 两波交付与验收

S 对应一个小型会话，M 为一个聚焦实现会话，L 为一个聚焦数值或接线会话，允许拆验收步骤但不交叉写文件。
下表路径和命令属于拟议实现。各包只写列出的路径，跨包协议变化先由维护者协调。

| 顺序 / 大小 | 独占写范围 | 预定验收命令（Python 3.12） | 停止条件 |
|---|---|---|---|
| A · J-1 证据盘点和接收 / M | `tools/data/stage_j_acquire.py`，`src/cytoweave/stage_j_catalog.py`，`tests/test_stage_j_catalog.py`，`tests/fixtures/stage_j_catalog/` | `PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_catalog.py'`。`PYTHONPATH=src python3.12 tools/data/stage_j_acquire.py report --offline tests/fixtures/stage_j_catalog` | 下载、许可或摘要未核就签入字节，或初审误出 G4 GO，即停。 |
| A · J-2 规范化和门禁 / M（依赖 J-1） | `src/cytoweave/stage_j_adapter.py`，`src/cytoweave/stage_j_gate.py`，`tests/test_stage_j_adapter.py`，`tests/test_stage_j_gate.py` | `PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_gate.py'`。`PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_adapter.py'` | 任一缺项或 stale report 仍可触及数值入口，或样本与批次发生泄漏，即停。 |
| A · J-3 合成面板与结构 / M（依赖 J-2） | `src/cytoweave/stage_j_model.py`，`tools/data/make_stage_j_synthetic.py`，`tests/fixtures/stage_j_synthetic/`，`tests/test_stage_j_model.py` | `PYTHONPATH=src python3.12 tools/data/make_stage_j_synthetic.py --check`。`PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_model.py'` | fixture 字节不确定、单位或事件错误、或自制校准污染真实证据，即停。 |
| B · J-4 候选比较与 G3 / L（依赖 J-2/J-3） | `src/cytoweave/stage_j_recovery.py`，`tests/test_stage_j_recovery.py`，`tools/verify/verify_stage_j_recovery.py` | `PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_recovery.py'`。`PYTHONPATH=src python3.12 tools/verify/verify_stage_j_recovery.py --synthetic-smoke` | 阴性控制被识别、报告绕过 G0/G3，或误判率超过冻结门槛，即停。无 GO 则保持真实入口关闭。 |
| B · J-5 仿真排序 / M（依赖 J-4） | `src/cytoweave/stage_j_design.py`，`tests/test_stage_j_design.py`，`tools/verify/verify_stage_j_design.py` | `PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_design.py'`。`PYTHONPATH=src python3.12 tools/verify/verify_stage_j_design.py --synthetic-smoke` | 非判别设计持续估出正收益、排序依赖未审效能或触碰执行接口，即停。 |
| B · J-6 集成与说明 / S（依赖 J-1..J-5） | `notebooks/stage_j_real_data_recovery.ipynb`，`docs/design/stage-j-implementation.md`，`.github/workflows/stage-j.yml`，`tools/verify/verify_stage_j_demo.py` | `PYTHONPATH=src python3.12 tools/verify/verify_stage_j_demo.py --offline --check-no-go --synthetic-smoke`。`PYTHONPATH=src python3.12 -m unittest discover -s tests -p 'test_stage_j_*.py'` | 默认 demo 请求网络、Notebook 暴露本地数据、真实 flags 偏离 G4 结论，即停。 |

A 波验收必须包含授权本地路径读入、篡改文件、错配曲线、缺预注册、混上下文和拆分跨块的拒绝。
B 波真实 smoke 仅在维护者批准后，以指定本地请求运行，验收先出 G4，任何阻断都结束该真实运行。离线 CI 走合成支路和元数据拒绝支路。

## 7. 维护者决策与暂缓项

| 需要决策 | 提议与触发条件 |
|---|---|
| 来源优先级、补件责任与截止 | 定一位数据管理员先复审 PXD003660。一级缺项确认无法追溯时切用户已授权的完整本地包。另行决定是否联系 PXD044049 作者索取独立发行版。 |
| 请求范围与校准 | 冻结有效 RAF 反馈或明确更窄的分子主张、面板、时窗、外部锚与标定转移可接受证据。无合格证据时保持 G4 严格。 |
| 预注册、留出和阈值 | 指定登记审批人、可审阅时间记录、留出保管人、bootstrap 和功效预算，以及预测差/可区分收益阈值。 |
| 开启、分发与运行 | 每次仅授权指定摘要和问题的真实请求，默认 `local_only`。另行裁定派生分发。批准仿真预算、候选干预约束和成本口径。 |

**暂缓**全磷酸组因果网络、跨细胞系/跨项目拼接、绝对速率无锚估计、临床解释、真实实验执行和采购接口。
暂缓调整 Stage I G4 标准、改写 Stage H 合成速率、重建质谱全库、录入来源不明的“参考曲线”或推定样本臂。
