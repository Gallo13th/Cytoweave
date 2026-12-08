# Cytoweave 真实转录组接入规范（Stage F0）

> 版本：v0.1
> 状态：**F0 `IMPLEMENTED`**。已实现固定 10x 快照的来源校验、版本化基因实体映射、原始 UMI 计数面板适配、真实观测绑定与门禁报告。真实计数只进入观测层；`simulate / fit / identify` 门禁保持关闭，绝对分子数、绝对速率、唯一动力学与个体轨迹仍不可识别。
> 上游规范：[AIVC 数据语义边界与可机器检查约束](data-boundaries.md)（§1.1、§1.2、§1.4、§4.1）；[Cytoweave Stage E：单位化、可插拔通路整合规范](stage-e-pathway-integration.md)。
> 数学优先级：观测算子、复合分布、可识别性与时间门禁优先；数据集便利性与软件接口其次。

---

<a id="stage-f-scope"></a>

## 0. 适用范围与非声明

F0 只处理**单时刻、原始 UMI 计数**的 scRNA-seq 快照接入：

- 允许：固定来源字节校验、版本化基因—实体映射、原始整数计数面板、观测算子与似然声明、描述统计、门禁与拒绝报告。
- 不允许：归一化值、批次校正值、嵌入表示进入计数似然；由计数反演绝对分子数；由单快照断言速率、时滞、周期或个体轨迹；把零值解释为缺失或 dropout。
- 不在本阶段：时间序列 scRNA-seq、伪时序、Perturb-seq、蛋白组与代谢组真实观测核、真实通路模块（E2 适配器仍只接受 `PathwayModuleSpec`）。

真实数据不改变模型结构：数据绑定只附加观测与约束，不改写反应通道、状态轴或约束硬度（Stage E 不变量 7）。

---

<a id="stage-f-source"></a>

## 1. 固定来源与快照

唯一来源为 10x Genomics 公开数据集 **1k PBMCs from a healthy donor (v3 chemistry)**，Cell Ranger 3.0.0，GRCh38，许可 **CC BY 4.0**。

完整快照存放于远端数据环境的 `$HOME/aivc_data/pbmc_1k_v3/`（原始 tarball 与 `filtered_feature_bc_matrix/` 三文件）。本地只保留一个**确定性真实子集夹具**：`tests/fixtures/pbmc_1k_v3_subset/`。

| 项目 | 值 |
|---|---|
| tarball SHA-256 | `9beae9e7852b2514b4449ecdc5d5a762445289dcfbe5ddb70a44866380b673ce` |
| `matrix.mtx.gz`（源） | `b80e55b5577ca56faa404f08faffbccd024119066ef194aa883708a9fe9170f6` |
| `features.tsv.gz`（源） | `17b6d8a40256da939179f0c0c8e560b2ca40ca4d32f75993666bc7eb95e20749` |
| `barcodes.tsv.gz`（源） | `6a18898b32c36fafe82e891477ba6fbcb07601600dffa244f105686d77ad792e` |
| 源维度 | 33538 features × 1222 barcodes，2 498 225 非零项 |

子集规则（写入 `snapshot.json`，可复现）：取源文件顺序的**前 200 个 barcode**，取**声明的 8 个基因面板**（`CD3D, MS4A1, LYZ, NKG7, GNLY, S100A4, CD74, ACTB`），计数逐项复制，**不做归一化、过滤或转置**。子集三文件各自记录 SHA-256，适配器在读取时强制核对。

`TranscriptomeSnapshot` 至少保存：来源标识、数据集名与 URL、许可、化学版本、Cell Ranger 版本、组装与特征参考版本、源文件摘要、源维度、子集规则与子集文件摘要。缺少任何一项即拒绝。

---

<a id="stage-f-semantics"></a>

## 2. 数据语义契约

| 项目 | 声明 | 拒绝条件 |
|---|---|---|
| 观测变量 | 原始 UMI 计数，`integer` / `nonnegative_integer` / `molecule` / `UMI_count` | 非整数、布尔、负值、归一化或校正后的连续值 |
| 潜状态 | 每基因每细胞的**分子数** `X_cg ∈ ℕ_0`，`state_semantics=molecule_count` | 用浓度或归一化表达冒充分子数 |
| 捕获算子 | 二项 thinning（§3.1），`q_cg` 为声明的假设参数 | 缺少 `q` 声明，或把 `q` 声称为数据事实 |
| 时间角色 | `untimed` 单快照（`values_ref=None`） | 声明物理时间、伪时序或采样顺序而未提供相应元数据 |
| 坐标 | `cell`（barcode）、`state_ref`（基因状态 ID）、`gene`（面板标签） | 坐标重复、缺失或与轴长度不一致 |
| 设计 | `context_key`、`batch_key`、`sample_manifest_ref` 全部显式给出 | 批次与上下文合并为不可解释协变量 |
| 缺失 | 源文件**无缺测标记**；交换数组使用**全假掩码**，零是观测到的零 | 把零标记为缺失或 dropout |
| 实体映射 | 版本化精确映射（Ensembl 基因 ID → 实体 ID、符号、实体类型、区室） | 缺少映射版本、重复映射、一对多未声明、面板基因未映射 |

面板基因以 Ensembl 基因 ID 作为状态 ID 与实体 ID，符号只作为可读标签保存在实体映射中；不得用符号推断身份，也不得把未映射基因静默合并。

---

<a id="stage-f-math"></a>

## 3. 观测算子、复合分布与可识别性

记细胞 $c$、基因 $g$。潜状态 $X_{cg}\in\mathbb{N}_0$ 是细胞内该基因的分子数；观测 $Y_{cg}\in\mathbb{N}_0$ 是 UMI 计数。

### 3.1 逐分子捕获算子

$$
Y_{cg}\mid X_{cg}\;\sim\;\mathrm{Binomial}\!\left(X_{cg},\,q_{cg}\right),
\qquad 0<q_{cg}\le 1 .
$$

$q_{cg}$ 为捕获效率。把 $q$ 设为常数是**假设**，不是数据事实：它可以在校准实验或额外结构约束下检验，但**不可**在允许潜表达任意变化时由本面板的计数边际单独检验（见 §3.3）。F0 的核接口只接受标量 $q$ 或显式参数引用；按细胞、基因、批次分解 $q$ 的结构尚未实现，也未经验证，不得表述为现成能力。

### 3.2 与潜分布的复合

给定潜分布 $P_X$，观测分布为 $q$-稀疏化（thinning）：

$$
P(Y=y)=\sum_{x\ge y}\binom{x}{y}q^{y}(1-q)^{x-y}P(X=x).
$$

**命题 1（Poisson 复合）** 若 $X\sim\mathrm{Poisson}(\lambda)$ 且 $Y\mid X\sim\mathrm{Binomial}(X,q)$，则

$$
Y\sim\mathrm{Poisson}(q\lambda).
$$

*证明*：对 $y\ge 0$，

$$
\begin{aligned}
P(Y=y)
&=\sum_{x\ge y}\binom{x}{y}q^{y}(1-q)^{x-y}e^{-\lambda}\frac{\lambda^{x}}{x!}\\
&=e^{-\lambda}\frac{(q\lambda)^{y}}{y!}\sum_{k\ge0}\frac{\big((1-q)\lambda\big)^{k}}{k!}
=e^{-\lambda}\frac{(q\lambda)^{y}}{y!}e^{(1-q)\lambda}
=\frac{(q\lambda)^{y}}{y!}e^{-q\lambda}.
\end{aligned}
$$

**命题 2（Gamma–Poisson 复合）** 设 $\theta>0,\ \mu>0$，$\Lambda\sim\mathrm{Gamma}(\text{shape}=\theta,\ \text{rate}=\theta/\mu)$（均值 $\mu$），$X\mid\Lambda\sim\mathrm{Poisson}(\Lambda)$，$Y\mid X\sim\mathrm{Binomial}(X,q)$，且 $Y\perp\Lambda\mid X$。则

$$
Y\mid\Lambda\sim\mathrm{Poisson}(q\Lambda),\qquad
Y\sim\mathrm{NB}\!\left(\text{size}=\theta,\ \text{mean } m=q\mu\right),
$$

其中 $\mathrm{Var}(Y)=m+m^{2}/\theta$。

*证明*：对 $X\mid\Lambda$ 与二项复合，由命题 1 得 $Y\mid\Lambda\sim\mathrm{Poisson}(q\Lambda)$。$q\Lambda$ 仍为 Gamma 分布，形状 $\theta$ 不变、均值变为 $q\mu$（率变为 $\theta/(q\mu)$）。Gamma–Poisson 混合给出

$$
P(Y=y)=\frac{\Gamma(y+\theta)}{\Gamma(\theta)\,y!}\left(\frac{\theta}{\theta+m}\right)^{\theta}\left(\frac{m}{\theta+m}\right)^{y},
\qquad m=q\mu,
$$

其均值 $m$、方差 $m+m^{2}/\theta$。$\square$

**推论（色散归属）** 固定 $q$ 的独立 thinning **不改变形状参数 $\theta$**，也不新增相对二次过度离散：$\theta$ 描述**有效强度异质性**，并不识别其物理成因。若生物异质性与技术异质性都没有被独立测量，就**不得**仅凭边际拟合把 $\theta$ 归因于其中之一。注意 Fano 因子 $1+q\mu/\theta$ 本身随 $q$ 变化；若 $q$ 随机或跨样本变化，混合后的边际一般不再是同一个负二项分布。

### 3.3 尺度不可识别性

**定理 1（Poisson 情形的尺度不可识别）** 在命题 1 的假设下，$(\lambda,q)$ 只有乘积 $q\lambda$ 及其函数可由观测分布识别。

*证明*：（$\Leftarrow$）设 $q\lambda=q'\lambda'$，$q,q'\in(0,1]$，$\lambda,\lambda'>0$。由命题 1，两者给出的观测分布都是 $\mathrm{Poisson}(q\lambda)=\mathrm{Poisson}(q'\lambda')$。（$\Rightarrow$）若两个参数给出同一观测分布，则其均值相同，而均值分别为 $q\lambda$ 与 $q'\lambda'$，故 $q\lambda=q'\lambda'$。取 $q'=q/2$、$\lambda'=2\lambda$（两者都落在允许域内且与 $(\lambda,q)$ 不同）即得不同参数给出同一观测分布，因此 $q$ 与 $\lambda$ 不可分别识别。$\square$

**推论** 在本模型中，**没有额外识别信息**就无法分别识别 $q$ 与 $\lambda$。能够数值拟合、指定先验或施加约束，并不代表数据已经识别了这两个参数。未做外部校准（spike-in、内标或独立分子数测量）时，不得由 UMI 计数反演绝对分子数 $X$，也不得反演依赖绝对分子数的速率常数；用同一数据同时估计 $q$ 与 $\lambda$ 属于定理 1 禁止的情形。即使校准了 $q$，一般也不能恢复单个细胞实现值 $X$。

**命题 3（一般情形）** 记 $T_a$ 为 $a$-稀疏化算子。对任意潜分布 $P_X$ 与 $0<q<r<1$，

$$
T_r\big(T_{q/r}P_X\big)=T_qP_X .
$$

*证明*：两次稀疏化的复合等价于乘积稀疏化 $rq/r=q$；稀疏化算子在乘积下复合，故两侧相同。$\square$

因此不同 $(P_X,q)$ 对可给出同一观测分布，$q$ 的可识别性必须由外部校准或额外结构假设提供。**该结论不可推广到全部受限模型**：例如已知 $X\equiv 1$ 时 $q=P(Y=1)$，此时 $q$ 可由边际识别。

### 3.4 零值语义

$$
P(Y=0)=\mathbb{E}\big[(1-q)^{X}\big]
      =P(X=0)+\sum_{x\ge 1}(1-q)^{x}P(X=x).
$$

当 $0<q<1$ 且两种来源都有正概率时，单个观测零**不能**确定其来源；$X=0$ 只表示该时刻分子数为零。校准或技术重复可以改善来源概率的估计，但不必然给出逐零标签。零不得自动解释为 dropout，也不得标记为缺失值。

此外，二项模型的两项**不是**真实测量的穷尽解释：环境 RNA、额外零膨胀、双联体等未建模偏差必须显式列为潜在观测偏差，不得静默吸收到生物噪声中（上游 §1.4）。端点 $q=1$ 时 $Y=X$，零可确定为当时 $X=0$，但该情形不属于本面板的假设域。

### 3.5 时间门禁

**本面板**没有可用的物理时间戳，因此标注 `time.kind=untimed`、`values_ref=None`、`n_time_slices=1`。（已知时间的单切片仍不足以估计物理导数。）由此：

- 不得断言 $\partial_t p$、$\partial_t \mathbb{E}[X]$、绝对速率、时滞、振荡周期或半衰期；
- 不得把细胞索引当作物理时间轴，不得由横截面快照连接个体轨迹；
- 单快照下 `unique_dynamics`、`individual_trajectory`、`absolute_rate` 等断言保持不可识别。

### 3.6 多基因、多细胞与设计混杂

条件独立性假设必须显式声明：给定**整个潜状态、捕获参数与设计**后，计数按（细胞，基因）元素条件独立。注意若存在共享的随机捕获因子，被积分掉之后即使给定 $X$ 也未必独立。若要把细胞或基因层面的相关性解释为生物学结构，必须另有结构或证据声明。

若批次与上下文、时间或干预**完全混杂**，则**相应对比**无法由该设计分别估计；编译器必须阻止相应的独立因果效应断言。F0 不声明任何因果效应。

### 3.7 可支持与不可支持的约束

| 层级 | 可支持 | 不可支持 |
|---|---|---|
| 计数层 | 描述统计（均值、方差、零比例）**可直接计算**；只有在存在预测且定义了比较规则之后，才可形成 SOFT 残差 | 由计数推断绝对分子数、绝对速率、通量 |
| 潜状态层 | 分子数支撑域（非负整数）声明；纯 thinning 模型内的支撑约束 $X\ge Y$ | 无校准时的分子数点识别 |
| 时间层 | 无（untimed） | 任何物理时间导数或速率断言 |
| 识别层 | 显式列出不可识别断言；用分布特征排除候选模型 | 把符合分布特征当作唯一动力学反演 |

在没有绑定参数与预测的情况下，计数层约束保持 `NOT_TESTABLE`；描述统计只标注 `evidence_scope=descriptive_only_not_dynamics_validation`。上游 §4.1 允许用分布特征排除候选模型，但不允许把"符合特征"当作唯一动力学反演。

---

<a id="stage-f-objects"></a>

## 4. 声明对象与校验

### 4.1 `TranscriptomeSnapshot`

来源与字节层声明。`load_10x_snapshot(directory, expected)` 强制核对三个子集文件与 `snapshot.json` 中记录的 SHA-256、MatrixMarket 头（`coordinate integer general`）、维度一致性、特征类型与 barcode 唯一性。整数以外的矩阵类型、维度不符、重复 barcode、缺失摘要一律拒绝。

### 4.2 `GeneEntityMapSpec`

版本化精确映射：每个条目保存 `ensembl_id`、`symbol`、`entity_id`、`entity_type`、`compartment`。要求：

- `map_version` 非空且显式；
- `ensembl_id` 唯一；同一 `ensembl_id` 重复映射即拒绝；
- 面板中每个基因都必须有映射，缺失即拒绝；
- 实体 ID 与状态 ID 一致（默认 `entity_id = ensembl_id`），不得用符号推断身份。

### 4.3 `RealTranscriptomePanel`

适配结果：按（`state_ref`, `cell`, `gene`）排列的 `int64` 原始计数、坐标、源摘要与面板摘要。适配器保证：不做归一化、不做过滤、不做转置、不生成缺失掩码（零是观测零）。

### 4.4 真实观测绑定

在既有 `ObservationSpec` / `DataBinding` 契约上声明：

- `modality="scrna_seq"`，`semantics="UMI_count"`，`unit="molecule"`；
- 观测算子 `binomial_thinning`，参数 `capture_efficiency` 指向**声明的假设参数** `q`；
- `state.dynamic_layers=("CME",)`，变量 `semantics="molecule_count"`，`support="nonnegative_integer"`；
- `intended_claims` 只允许计数层断言（`distribution_fit`）；
- `identifiability.nonidentifiable_claims` 至少包含 `unique_dynamics`、`absolute_rate`、`absolute_molecule_number`、`individual_trajectory`、`capture_efficiency`、`reaction_flux`。

### 4.5 适配器强制的声明门禁

通用计数门禁只检查"声明集与固定禁表的交集"，**不会**强制白名单、必禁集、参数可识别性或设计键区分；`untimed` 叠加多元素 `values_ref` 也不会自动触发单快照轨迹门禁。因此 F0 由 `validate_real_transcriptome_declarations` 在真实面板入口**强制**：

1. `intended_claims` 只能取 `distribution_fit`（白名单，而非仅交集检查）；
2. 六项必禁断言必须全部出现在 `nonidentifiable_claims`；
3. `identifiable_parameter_refs` 不得包含捕获效率参数 `q`；
4. 时间角色必须是 `untimed` 且 `values_ref=None`（单切片）；
5. `batch_key` 与 `context_key` 必须是不同的键。

`write_panel_npz` 另行强制 `missing_mask` 全假；真实面板的"原始 UMI + 全假掩码"是**专用输入路径与来源摘要**的保证，不是通用二项核的性质。

---

<a id="stage-f-rejections"></a>

## 5. 拒绝条件清单

1. 源文件摘要、release、许可或子集规则缺失或不匹配。
2. 矩阵不是整数计数（浮点、归一化、校正后连续值、布尔）。
3. 维度与声明不符，barcode 或基因 ID 重复。
4. 面板基因缺少版本化实体映射，或映射重复／一对多未声明。
5. 零值被标记为缺失，或缺失掩码非全假。
6. 时间角色声明为物理时间／伪时序但缺少相应元数据。
7. `intended_claims` 与 `nonidentifiable_claims` 冲突，或在 untimed 单快照下断言速率、时滞、周期、个体轨迹。
8. 把捕获效率 `q` 列入 `identifiable_parameter_refs`，或声称为由同一计数数据识别得到（§4.5 第 3 条）。
9. 用归一化、批次校正或嵌入值替代原始计数参与计数似然。
10. `intended_claims` 超出 `distribution_fit`，或省略六项必禁断言（§4.5 第 1、2 条）。
11. `untimed` 面板声明 `values_ref`，或 `batch_key` 与 `context_key` 相同（§4.5 第 4、5 条）。
12. 面板写出时 `missing_mask` 非全假。

第 8、10、11、12 条由 F0 适配器强制；第 1—7、9 条由来源校验、计数语义校验与既有门禁共同强制。

---

<a id="stage-f-implementation"></a>

## 6. 实现与验收

- 适配器：`src/cytoweave/transcriptome_source.py`（快照、实体映射、面板、NPZ 写出与摘要）。
- 真实绑定实例：`src/cytoweave/transcriptome_examples.py`（声明分子数模型、绑定真实面板、门禁报告）。
- 固定夹具：`tests/fixtures/pbmc_1k_v3_subset/`（真实字节子集 + `snapshot.json`）。
- 声明门禁：`src/cytoweave/transcriptome_examples.py` 的 `validate_real_transcriptome_declarations`。
- 契约测试：`tests/test_transcriptome_source.py`。
- 可执行实例：`notebooks/stage_f0_real_transcriptome.ipynb`。

验收覆盖：摘要强制核对、整数计数与维度校验、非基因表达特征拒绝、重复 barcode 拒绝、映射缺失／重复／符号冲突拒绝、独立解析的计数交叉校验、零值语义与全假掩码、五条适配器声明门禁、时间门禁、确定性重放，以及 数据层 `simulation_ready / fit_ready / identify_ready` 与 E1 `AssemblyReport.simulate_ready` 保持 `False`。

## 7. 与既有文档的关系

- §3.1—§3.4 形式化并细化 [AIVC 数据边界约束](data-boundaries.md) §1.4 的捕获 thinning 与 §1.1 的分子数边界。
- §3.5 落实 §1.2 与 §4.1 的时间门禁。
- §2 的语义契约与 §5 的拒绝条件是 §5.2 硬错误码在真实转录组上的具体化。
- 本阶段不改变 Stage E 的组装与联合观测不变量；真实计数只能经由显式观测绑定进入评价。
