# Cytoweave 真实蛋白组与代谢组观测核规范（Stage F1）

> 版本：v0.1
> 状态：**F1 `IMPLEMENTED`**。已注册连续强度观测算子 `lognormal_intensity_response`、强度数据加载器、真实强度表来源适配器、版本化分析物实体映射、真实蛋白组与代谢组绑定实例及适配器级声明门禁。真实强度只进入观测层；`simulate / fit / identify` 保持关闭，绝对浓度、仪器响应、蛋白活性、反应通量与唯一动力学仍不可识别。
> 上游规范：[AIVC 数据语义边界与可机器检查约束](data-boundaries.md)（§1.1、§1.5、§1.6、§4.4）；[Cytoweave Stage F0：真实转录组接入规范](stage-f0-transcriptome-integration.md)。
> 数学优先级：仪器响应模型、删失似然、可识别性与时间门禁优先；数据集便利性与软件接口其次。

---

<a id="stage-f1-scope"></a>

## 0. 适用范围与非声明

F1 只处理**连续强度**的真实蛋白组与代谢组观测：

- 允许：固定来源字节校验、版本化分析物实体映射、原始强度面板、仪器响应算子与似然声明、检测限左删失、描述统计、门禁与拒绝报告。
- 不允许：把强度解释为绝对浓度；把蛋白丰度解释为蛋白活性；由静态代谢物浓度推断通量；用 mRNA 唯一推出蛋白丰度；对缺失或删失值做插补；把归一化、批次校正或嵌入值当作原始强度。
- 不在本阶段：时间分辨强度序列、伪时序、通量观测核、肽段层到蛋白层的自动聚合、跨研究合并。

真实数据不改变模型结构：数据绑定只附加观测与约束，不改写反应通道、状态轴或约束硬度。

---

<a id="stage-f1-source"></a>

## 1. 固定来源

| 模态 | 来源 | 许可 | 量化方式 |
|---|---|---|---|
| 蛋白组 | PRIDE **PXD006847**（Zhu et al. 2018，HeLa 10/40/140 细胞纳升级蛋白质组），MaxQuant `Vail_Prep_Vail_proteinGroups.txt` | EBI Terms of Use | LFQ intensity；`0` 表示该样本未定量 |
| 代谢组 | PLOS Biology 2024 补充材料 `10.1371/journal.pbio.3002960.s009`（LC-MS 峰面积；**Anopheles gambiae 按蚊胚胎 dsGFP 对照，NCBI taxon 7165**） | CC BY 4.0 | 峰面积，仅相对强度 |

完整来源文件存放在远端数据环境；本地只保留确定性真实子集夹具：

- `tests/fixtures/pxd006847_proteome_subset/`：8 个蛋白 × 9 个样本（5 个全阳性 + 3 个含未定量零值），`intensities.tsv` + `snapshot.json`。
- `tests/fixtures/plos_biology_metabolome_subset/`：8 个 `Level 1 ID` 代谢物 × 6 个 6h 样本，`intensities.tsv` + `snapshot.json`。

子集规则、源文件摘要、检测限声明与缺失机制都写入 `snapshot.json`；适配器在读取时强制核对。检测限在清单中必须声明 `identified_from_model=false`。

---

<a id="stage-f1-semantics"></a>

## 2. 数据语义契约

| 项目 | 声明 | 拒绝条件 |
|---|---|---|
| 观测变量 | 连续强度，`float` / `positive_real` / `1`（任意强度单位）/ `protein_intensity` 或 `metabolite_relative_intensity` | 整数计数、布尔；归一化或校正值是否冒充原始强度**不能仅凭浮点数值机器判定**，须由来源摘要与量化声明保证 |
| 潜状态 | 每分析物的**连续浓度**（`mM`），`semantics=continuous_concentration_latent_state` | 把强度直接当作浓度；把浓度当作分子数 |
| 观测算子 | 对数正态仪器响应（§3.1），`response_scale`、`sigma`、检测限均为声明 | 把响应因子声称为由同一强度数据识别 |
| 时间角色 | `untimed` 单切片（`values_ref=None`） | 声明物理时间或伪时序而未提供元数据 |
| 坐标 | `state_ref`（实体 ID）、`sample`、`analyte`（面板标签） | 坐标重复、缺失或与轴长度不一致 |
| 设计 | `context_key`、`batch_key`、`sample_manifest_ref` 显式给出且批/上下文键不同 | 批次与上下文合并为不可解释协变量 |
| 缺失与删失 | 未报告值 → `not_reported`；低于检测限 → `below_detection_limit`（仅当核声明检测限） | 掩码下保留插补值；无检测限却声明删失 |
| 观测下界 | 观测到的强度必须 $\ge$ 声明的检测限 | 把低于检测限的测量记为"观测到" |
| 分析物映射 | 版本化精确映射；蛋白组必须声明蛋白组成员与基因映射版本 | 缺少映射版本、重复映射、按名称合并、蛋白组静默坍缩 |

---

<a id="stage-f1-math"></a>

## 3. 仪器响应、删失似然与可识别性

记分析物 $a$、样本 $s$。潜状态 $C_{as}$ 为连续浓度；观测 $I_{as}>0$ 为强度。

**核的定义域**：潜状态允许非负，但本核**只在参与采样或打分的 $C_{as}>0$ 上定义**——$C_{as}=0$ 时响应恒为零，既不是正强度也没有 $\ln(rC)$。声明检测限**不**扩展该定义域；若需要结构零，必须另定义显式的 $\delta_0$ 分支。

**当前实现共享参数**：公式给出一般模型（分析物特定 $r_a,\sigma_a$），但当前单个多分析物核施加 $r_a\equiv r$、$\sigma_a\equiv\sigma$。共享响应是**预设假设**，不是"不同分析物响应相等"的校准证据，因此不得据此把跨分析物浓度比列为真实面板已识别的事实。

### 3.1 对数正态仪器响应

$$
I_{as}=r_a\,C_{as}\,e^{\varepsilon_{as}},
\qquad \varepsilon_{as}\sim\mathcal{N}(0,\sigma_a^{2}),
$$

其中 $r_a>0$ 为分析物响应因子（离子化效率、回收率等的综合），$\sigma_a>0$ 为对数尺度测量噪声。则

$$
\ln I_{as}\sim\mathcal{N}\!\left(\ln(r_a C_{as}),\ \sigma_a^{2}\right),
$$

$$
p(I\mid C)=\frac{1}{I\,\sigma\sqrt{2\pi}}
\exp\!\left(-\frac{\big(\ln I-\ln(rC)\big)^{2}}{2\sigma^{2}}\right),
\qquad I>0,
$$

且

$$
\mathbb{E}[I]=rC\,e^{\sigma^{2}/2},\qquad
\mathrm{Var}(I)=(rC)^{2}e^{\sigma^{2}}\big(e^{\sigma^{2}}-1\big).
$$

注意 $m=rC$ 是 $I$ 的**中位数**，不是均值。

**命题 1（响应与浓度的尺度不可识别）** 给定同一 $\sigma>0$，两组正参数 $(r,C)$ 与 $(r',C')$ 诱导相同的条件强度分布**当且仅当** $rC=r'C'$。若比较完整参数组，还需 $\sigma=\sigma'$。

*证明*：$(\Leftarrow)$ 若 $rC=r'C'$，则 $\ln(rC)=\ln(r'C')$，两者的 $\ln I$ 同为 $\mathcal{N}(\ln(rC),\sigma^{2})$，即 $I$ 同为该正态的**指数变换**，分布相同。$(\Rightarrow)$ 若分布相同，则 $\ln I$ 的均值相同，即 $\ln(rC)=\ln(r'C')$，故 $rC=r'C'$。取 $r'=2r$、$C'=C/2$（两者都在正域内且不同于原参数）即得不同参数给出同一分布。$\square$

**推论** 没有独立校准曲线或内标时，**不得**由强度反演绝对浓度 $C$，也不得反演依赖绝对浓度的速率常数。`response_scale` 只能作为声明的假设参数出现。若多个样本共享同一响应，比较时必须把该分析物**所有**样本的浓度同步缩放。

### 3.2 检测限左删失

设声明的检测限为 $L>0$（强度单位）。观测机制为

$$
I^{\mathrm{obs}}_{as}=
\begin{cases}
I_{as}, & I_{as}\ge L,\\
\text{未报告（删失）}, & I_{as}<L .
\end{cases}
$$

对未删失观测，**似然**贡献为 §3.1 的密度（对数似然贡献为其对数）；对删失观测，贡献为

$$
P(I<L\mid C)=\Phi\!\left(\frac{\ln L-\ln(rC)}{\sigma}\right),
$$

其中 $\Phi$ 为标准正态分布函数。混合样本的似然为

$$
\mathcal{L}=\prod_{(a,s)\in\mathcal{O}}p(I_{as}\mid C_{as})
\prod_{(a,s)\in\mathcal{C}}\Phi\!\left(\frac{\ln L-\ln(r_a C_{as})}{\sigma_a}\right).
$$

连续分布在 $L$ 处无原子，因此不需要额外的截断归一项；只有在**条件于"已检出"**的截断设计中才除以 $1-F(L)$。跨元素相乘需要条件独立：给定潜状态、响应参数与设计，各元素测量误差条件独立。

**规则**：

- 删失必须由核声明的检测限与**逐元素**掩码原因 `below_detection_limit` 共同确定；缺少原因、或声明删失却没有检测限时必须报错，不得静默跳过。
- 掩码占位约定唯一：普通缺失（`not_reported` 等）只能是 NaN；删失元素只能是 NaN 或**恰好等于** $L$（$L$ 是不参与密度计算的哨兵）。$L/2$ 之类的插补必须拒绝。
- 观测到的强度必须 $\ge L$；等于 $L$ 的观测按"已观测"处理。
- `not_reported` **不**充当左删失；若忽略该缺失机制，必须声明可忽略条件，否则只报告所选元素的条件评分。
- 数值本身无法区分合法原值与恰等于哨兵的插补，来源真实性必须由独立来源摘要保证。

### 3.3 相对强度与样本因子

若强度经过内标或总离子流归一化，

$$
\tilde I_{as}=\frac{r_a C_{as}e^{\varepsilon_{as}}}{N_s},
\qquad m_{as}=\exp\big(\mathbb{E}\ln \tilde I_{as}\big)=\frac{r_a C_{as}}{N_s}.
$$

则：

- **同一样本内**跨分析物：$\dfrac{C_{as}}{C_{bs}}=\dfrac{m_{as}}{m_{bs}}\cdot\dfrac{r_b}{r_a}$，只需响应因子**之比**；
- **同一分析物**跨样本：$\dfrac{C_{as}}{C_{at}}=\dfrac{m_{as}}{m_{at}}\cdot\dfrac{N_s}{N_t}$，只需归一化因子**之比**；
- 未知且自由的样本尺度给出等价类 $C_{as}\to k_s C_{as},\ N_s\to k_s N_s$；**已记录的**归一化因子不是不可识别参数；
- 两类因子都未知时，在稳定响应下跨样本跨分析物的**双比**仍可识别。

以上是分布**位置量**关系，不是"单次有噪强度比精确等于浓度比"。若 $N_s$ 取自同批峰面积之和，则归一化元素之间相依，**不能**直接套用 §3.2 的乘积似然。因此**相对强度不得声称绝对浓度**。

### 3.4 蛋白组特有的不可识别项

- 肽段层到蛋白层的聚合、蛋白组（多个 accession 共享一组肽段）、异构体与修饰状态都必须显式声明；蛋白组不得静默坍缩为单一 accession。映射通过**不等于**能解卷积各成员的丰度。
- 基因—转录本—蛋白映射必须带版本；一个基因可能对应多个蛋白形态，一个蛋白组也可能对应多个基因符号。
- 由 mRNA 丰度**不能**唯一推出蛋白丰度；蛋白丰度**不等于**蛋白活性（活性还取决于修饰、定位、复合物与底物可用性）。

### 3.5 代谢组特有的不可识别项

- 静态代谢物浓度**不能**唯一确定通量。对声明的区室，物料平衡为

$$
\frac{\mathrm{d}(VC)}{\mathrm{d}t}=S_{\mathrm{int}}J+J_{\mathrm{ext}},
\qquad
\frac{\mathrm{d}C}{\mathrm{d}t}=\frac{S_{\mathrm{int}}J+J_{\mathrm{ext}}}{V}-C\frac{1}{V}\frac{\mathrm{d}V}{\mathrm{d}t},
$$

其中 $J$ 为量／时间通量，$J_{\mathrm{ext}}$ 只列出实际存在且未计入 $S_{\mathrm{int}}$ 的净源汇（避免与交换、摄取／分泌重复计数）。只有在相应稳态且所有项按同一通量基准纳入后，才可简写为 $S\cdot v=0$。
- 相对强度不得声称绝对浓度；未校准的峰面积不得用于通量上下界或守恒残差。

### 3.6 噪声归属

$\sigma$ 描述给定所声明潜状态的**有效对数残差**，不识别其物理成因：技术测量噪声与生物异质性在未独立测量时不可分离。相同材料、固定 $C$、独立等方差技术重复下有 $\mathrm{Var}(\ln I_1-\ln I_2)=2\sigma^{2}$，因此 $\sigma$ 在原则上可估；但**可估不等于 F1 已拟合**，更不能据此归因为生物变异。F1 不做拟合，$\sigma$ 与 $r$ 都以声明值进入。

### 3.7 可支持与不可支持

| 层级 | 可支持 | 不可支持 |
|---|---|---|
| 强度层 | 描述统计（均值、方差、极值）可直接计算，但**只针对未掩码实测元素**，不是删失前完整总体的矩；有预测且定义比较规则后才形成残差 | 由强度推断绝对浓度、绝对速率、通量 |
| 潜状态层 | 连续非负浓度支撑域声明；$I>0$ 与删失机制声明 | 无校准时的浓度点识别 |
| 映射层 | 版本化分析物—实体映射、蛋白组成员与基因映射版本 | 按名称合并；由 mRNA 唯一推出蛋白 |
| 时间层 | 无（untimed） | 任何物理时间导数、速率或轨迹 |
| 识别层 | 显式列出不可识别断言；只有给定候选模型、误差与删失机制及检验准则后，才可拒绝某个组合 | 把符合分布特征当作唯一动力学反演 |

---

<a id="stage-f1-objects"></a>

## 4. 声明对象与校验

### 4.1 `IntensityTableSnapshot`

来源与量化约定：`provider`、`dataset_name`、`dataset_url`、`license`、`assay`、`instrument`、`quantification`、`calibration_refs`、`detection_limit`、`missing_mechanism`、`file_digests`、`dimensions`、`subset_rule`、`source_files`、`panel`。`load_intensity_table_snapshot` 强制核对表文件 SHA-256 与清单记录，并要求检测限声明 `identified_from_model=false`。

### 4.2 `AnalyteEntityMapSpec`

版本化精确映射：每个条目保存 `analyte_id`、`analyte_name`、`entity_id`、`entity_type`（`protein` / `metabolite`）、`compartment`、`group_members`、`gene_refs`、`modification_state`。蛋白条目必须声明蛋白组成员与 `gene_mapping_version`；重复分析物或实体 ID 即拒绝。

### 4.3 `IntensityTable` 与 `RealIntensityPanel`

`read_intensity_table` 保留观测数值，并把特定原始标记转为掩码、原因与约定哨兵：未报告标记为 `not_reported`（占位 NaN），低于检测限的标记为 `below_detection_limit`（占位为声明检测限，仅当快照声明检测限）。`adapt_intensity_table` 不做归一化、插补或转置，并强制分析物名称、蛋白组成员与语义—实体类型一致。

### 4.4 强度观测核与数据加载

- 核：`lognormal_intensity_kernel(id, state_refs, response_scale, sigma, *, observed_axes=(), observed_unit="1", response_unit="1", detection_limit=None, state_domains=None, design_requirements=None)`，注册算子 `lognormal_intensity_response`、似然族 `lognormal`、支撑 `positive_real`。
- 采样：`observe_intensity` 在独立 PCG64 流上生成正值强度，低于检测限时按声明掩码。
- 条件似然：`log_prob` 对该核分派到对数正态密度与左删失贡献。
- 加载：`load_intensity_data` 校验浮点类型、正值、掩码原因、检测限一致性与观测下界。

### 4.5 适配器强制的声明门禁

`validate_intensity_declarations` 在真实面板入口强制，并在构造出最终 `ObservationSpec` 之后**再校验一次**（从待绑定声明本身取值，而不是从预设常量取值）。省略必禁断言时自动生成；显式给出非法或空列表时拒绝；由构造固定的部分（时间角色、设计键）仍在最终声明上复核：

1. `intended_claims` 只能取 `distribution_fit`；
2. 必禁断言必须全部声明（共同六项 + 模态特定项）；
3. `identifiable_parameter_refs` 不得包含 `response_scale`、`sigma`、`detection_limit`；
4. 时间角色必须是 `untimed` 且 `values_ref=None`；
5. `batch_key` 与 `context_key` 必须不同。

必禁断言共同项：`unique_dynamics`、`absolute_rate`、`individual_trajectory`、`absolute_concentration`、`instrument_response`、`reaction_flux`；蛋白组另加 `protein_abundance_from_mrna`、`protein_activity`；代谢组另加 `flux_from_static_concentration`。

---

<a id="stage-f1-rejections"></a>

## 5. 拒绝条件清单

1. 表文件摘要与清单记录不匹配，或来源、许可、量化方式、校准引用、子集规则缺失；**完整源文件摘要等字段只检查非空，其外部真实性需独立对照**。
2. 检测限声明 `identified_from_model` 不为 `false`。
3. 强度不是浮点类型，或观测值非正、非有限。
4. 观测到的强度低于声明的检测限。
5. 掩码元素携带插补强度（普通缺失必须 NaN，删失必须 NaN 或恰好等于检测限），掩码元素缺少原因，或无检测限却声明 `below_detection_limit`。
6. 分析物 ID 重复、样本 ID 重复，或坐标与轴长度不一致。
7. 分析物缺少版本化实体映射、映射重复、蛋白组未声明成员、蛋白条目缺少基因映射版本。
8. 语义与实体类型不一致（蛋白强度 ↔ 代谢物实体）。
9. `intended_claims` 超出 `distribution_fit`，或省略必禁断言。
10. 把 `response_scale`、`sigma` 或检测限列入可识别参数。
11. `untimed` 面板声明 `values_ref`，或 `batch_key` 与 `context_key` 相同。

第 1—8 条由来源校验、强度加载器与实体映射校验强制；第 9—11 条由适配器门禁在入口与最终声明上强制。公开打分入口 `log_prob` 与加载器共用同一强度观测校验（`validate_intensity_observation`），因此掩码原因、占位约定与观测下界在两条路径上一致。

---

<a id="stage-f1-implementation"></a>

## 6. 实现与验收

- 观测核与似然：`src/cytoweave/observation.py`（`lognormal_intensity_kernel`、`observe_intensity`、`log_prob` 分派、`attach_observation_data` 分派）。
- 强度数据加载：`src/cytoweave/intensity_data.py`。
- 来源适配器：`src/cytoweave/intensity_source.py`。
- 真实绑定实例与门禁：`src/cytoweave/intensity_examples.py`。
- 固定夹具：`tests/fixtures/pxd006847_proteome_subset/`、`tests/fixtures/plos_biology_metabolome_subset/`；生成脚本 `tools/data/make_intensity_subsets.py`。
- 契约测试：`tests/test_intensity_omics.py`。
- 可执行实例：`notebooks/stage_f1_real_intensity.ipynb`。

验收覆盖：核参数校验、响应单位一致性、正值响应要求、采样确定性与删失、对数正态密度与删失似然的闭式对照、**混合缺失原因下每个删失贡献都计入**、删失占位必须为 NaN 或恰好等于检测限、无检测限声明删失被拒绝、等于检测限的观测被接受、显式空必禁列表被拒绝、摘要与清单强制核对、检测限不得声称模型识别、无检测限不得删失、源值逐项交叉校验、蛋白组成员与基因映射版本强制、语义—实体类型一致、五条适配器门禁、加载器对整数计数／低检测限观测／插补掩码／语义不符的拒绝、确定性重放，以及 数据层 `simulation_ready / fit_ready / identify_ready` 与 E1 `AssemblyReport.simulate_ready` 保持 `False`。

## 7. 与既有文档的关系

- §3.1—§3.3 形式化并细化 [AIVC 数据边界约束](data-boundaries.md) §4.4 的"强度数据必须有仪器响应／校准算子"与"相对强度不能声称绝对浓度"。
- §3.4 对应 §1.5 的基因—蛋白映射与"不得由 mRNA 唯一推出蛋白"；§3.5 对应 §1.6 的 `S·v=0` 适用条件与开放系统平衡式。
- §2 的语义契约与 §5 的拒绝条件是 §5.2 硬错误码在真实强度数据上的具体化。
- 本阶段不改变 Stage E 与 Stage F0 的不变量；真实强度只能经由显式观测绑定进入评价。

## 8. 阶段 3 的物理时间观测扩展

前述 `untimed` 规则仍是 Stage F1 原始单时间点面板及 `real_metabolome_case` 的契约。阶段 3 新增一个独立的、范围受限的物理时间入口 `real_metabolome_time_case`，不改变原始案例，也不放宽动态识别门禁：

> **物种来源必须显式分离：** 该代谢组来自 **Anopheles gambiae（按蚊，NCBI taxon 7165）** 胚胎的 dsGFP 对照样本，不是果蝇；本子集只有 dsGFP 对照，不包含可比较的处理重复，因此不做处理效应分析。第 6／7 条中的 Rhea 2026_04 反应结构与 UniProt 酶记录属于 ***Drosophila melanogaster*（果蝇，taxon 7227）**，是**独立**的结构/证据来源，不是按蚊实验证据，也不构成同物种验证或机制映射；跨物种绑定按 `E-CONTEXT-001` 拒绝，仅保留观测层分析与独立结构展示。

1. 固定夹具为 `tests/fixtures/plos_biology_metabolome_time_subset/`，由 `tools/data/make_metabolome_time_subset.py` 从同一 PLOS 固定工作簿生成。只选 8 个 Level 1 ID 代谢物和 `dsGFP Rep 1` 的 6h、24h、38h 三个独立横截面样本，源峰面积逐项复制。
2. 清单的 `subset_rule.time` 必须显式声明 `kind=physical`、`values_ref=time`、单位 `h`、来源原点、数值时间、对应的源样本 ID 和横截面设计。NPZ 的 `time` 坐标必须有限且严格递增；重复时间点被拒绝，不能把重复样本静默折叠成时间轴。
3. `ObservationSpec.design.source_sample_ids` 保留真实列名；三个时间点不被解释为同一胚胎或同一个体轨迹。物理时间仅使 `time_kind=physical`、`n_time_slices=3` 可机器读取。
4. `intended_claims` 仍只允许 `distribution_fit`，全部模态必禁断言继续强制；`simulation_ready / fit_ready / identify_ready` 仍为 `False`。绝对速率、反应通量、绝对浓度、个体轨迹和唯一动力学均不因物理时间轴而获得授权。
5. 可执行演示为 `notebooks/real_metabolome_time_series.ipynb`；契约测试为 `PhysicalTimeRealDataTests`；`tools/verify/verify_real_data_snapshots.py` 统一复核本地真实夹具和来源摘要声明。Notebook 直接从 16 条实际反应通道绘制 8 个独立生成／降解拓扑，不虚构代谢物间转化；从状态、通道、观测核和时间／留出设计自动渲染漂移、观测及评价方程。观测层现象学趋势为 `log I(t)=a+b*t`：每个分析物只用 6h／24h 两个真实峰面积求解参数，38h 完全留出验证。全景图联合展示 8 条轨迹、`(8,300)` 预测矩阵、`(8,3)` 实验矩阵及逐物 38h 倍数误差；约束节点的必然吻合不得作为预测性能证据。这是观测层趋势校准，不是潜变量或机制模型拟合，`b` 不得解释为绝对反应速率；实验点不连线，核心案例门禁不变。Notebook 叙述必须把 **Anopheles gambiae 按蚊观测数据**与**独立果蝇（Drosophila melanogaster, taxon 7227）Rhea/UniProt 结构证据**分栏标注，不得写成同物种验证或机制映射；已保存的执行输出若来自修正前的旧运行，须就地标记为 superseded 并保留 provenance。远端全量源文件的重新下载验证不属于本地离线核验的结论。
6. 真实通路结构由 `tests/fixtures/rhea_dme_metabolite_pathways/` 固定，构造脚本为 `tools/data/make_rhea_snapshot.py`，适配器为 `src/cytoweave/rhea_source.py`。Rhea 2026_04 与 UniProt 2026_04 均为 CC BY 4.0；快照保存 6 份来源文档、URL、检索日期和字节 SHA-256；许可页仅剔除每次请求变化的 Cloudflare 挑战脚本，并在来源记录中声明该规范化，CC BY 4.0 正文缺失时阻断。快照不包含 KEGG KGML 或 KEGG 派生反应图。当前只选择 RHEA:24401（UMP + ATP → UDP + ADP）、RHEA:25099（UDP + ATP → UTP + ADP）和 RHEA:19890（alpha-D-glucose 1-phosphate + UTP + H(+) → UDP-alpha-D-glucose + diphosphate），分别绑定果蝇 Cmpk/Q9VBI2、nmdyn-D6/Q9VY27 和 Ugp/Q9VSW2 的催化注释。三个 UniProt 条目均为 unreviewed (TrEMBL)，证据代码和 entry version 必须展示，不能表述为实测动力学。
7. `adapt_rhea_snapshot` 只接受精确且一对一的 ChEBI→实测分析物映射，校验反应 ID 唯一、UniProt 主反应引用和果蝇 taxon 7227；缺失酶证据、非精确映射、上下文错配和来源摘要不一致均为阻断错误。输出只含结构、映射和证据，`structure_ready=True` 不代表可计算速率，`simulation_ready / fit_ready / identify_ready` 全部为 `False`。Notebook 从同一快照绘制真实通路、列出反应与酶证据，并自动计算实测节点的 `S_obs` 和 `dot(x_obs)=S_obs*v`；这些方程没有数值 `v(t)`，不得积分或宣称为已识别机制。UMP、UDP、UTP、UDP-glucose 有本次快照覆盖；GABA、β-Alanine、Xanthine、Valine 保持不连接，不据此断言生物体内不存在其他反应。
