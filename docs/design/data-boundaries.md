# AIVC 数据语义边界与可机器检查约束

> 开发约束以[机制优先规范](mechanism-first.md)为准。历史文献与探索设想中涉及的神经动力学、损失替代硬约束和预训练表征均不构成实现授权。

## 0. 适用范围、证据等级与非观测声明

本文唯一的数据相关事实来源是 `aivc-overview.md`。当前工作目录没有真实表达矩阵或数据集元信息；本文不声称已经观察任何数据、估计任何参数或运行任何统计检验。下文给出的是**数据接入、模型编译和运行验证的规范**，不是数据审计结果。

为避免把工程建议误写成总述原意，使用两种标记：

- **【总述】**：总述明确提出，或对其明示公式的直接改写；附总述章节。
- **【工程】**：为实现可组装、可编译、可检查的约束系统而补充的字段、条件、错误码、校验和检验方案；不代表总述已作相同规定。

通用状态与记号均为工程化约定：真实分子状态记为 `X`，观测计数记为 `Y`，浓度记为 `C`，物理时间为 `t`，空间坐标为 `r`，基础模型表示为 `z`。观测值与真实状态不得共用同一变量名。

<a id="data-notation-map"></a>

### 0.0 记号映射（进入编译前必须完成）

本文保留数据领域的习惯记号，但它们不是库的权威符号。按 [约束系统 §0.4](constraint-system.md#04-实现权威记号与测度契约) 的规则，本文记号进入任何公式、规格或报告前必须映射如下；同一符号在同一段内不得承担两种语义。

| 本文记号 | 映射到的注册符号 | 说明 |
|---|---|---|
| `X` | `X` | 离散分子数/计数状态；不得表示空间坐标 |
| `Y` | `Y` | 观测计数/读数 |
| `C` | `x` | 连续浓度（仅当该量单位是浓度时）；观测层浓度写 `C_obs` 并声明观测算子 |
| `t` | `t_phys` | 物理时间；伪时序/排序坐标必须显式标 `pseudotime`/`ordered_sample` |
| `r` | 空间坐标分量 | 空间场坐标，单位必须为长度；区域用 `\mathcal D` |
| `z` | `Z`（潜表示） | 基础模型潜坐标，无量纲且必须配物理解码器 |
| `v` | `b` | 漂移/速度场，统一记 `b` |
| `g` | `s` | 增殖/生长源项，统一记 `s`；`g` 不再表示增殖源 |
| `σ²` | `D_qv = G G^T` 的标量各向同性特例 | `(σ²/2)Δp` 只有在 `D_qv = σ² I` 且 `σ` 常数时成立，必须声明该假设 |
| `D` | `K_sp`（空间扩散）或 `D_qv`（随机二次变差） | 按上下文二选一，不得混名；空间 PDE 一律写 `K_sp` |
| `B_k`、`D_k`、`I_k`、`O_k` | 出生、死亡、迁入、迁出率 | 必须带类型索引 `k`；`B_k` 不得与全局符号 `B`（噪声/二次变差禁用符）混用，`D_k` 不得与 `D_qv` 混用 |
| `N_k` | 类型 `k` 的群体数量 | 无下标的 `N` 仅用于状态分量数或 `N(t)=∫n dx`，必须在同节声明 |

**【工程】公共交换约定**：所有规格均不可变（含嵌套字段）；ID 为非空、区分大小写的 UTF-8 NFC 字符串，引用带 `(kind,id)`。数组必须携带命名轴、固定顺序、形状、坐标和独立缺测掩码，禁止隐式转置、广播或按名称猜测合并。数值单位必须可解析，无量纲写 `1`。外部 `*_ref` 若指向内容，必须能解析为 `{uri,sha256,media_type}` 或注册算子的版本化引用；读取时校验摘要。字段表中的 `|null` 只是内部可选类型示意，持久化必填项的不适用/未知必须分别使用 `{status:"not_applicable",reason}` 和 `{status:"unknown",reason}`，不能以 `null` 通过校验。

### 0.1 动力学层标签

| 层标签 | 状态/解的语义 | 总述依据 |
|---|---|---|
| `CME` | 离散分子数及反应通道倾向函数 | §2.1–2.2 |
| `CLE` | 连续近似随机状态，显式区分 drift 与 diffusion | §2.1–2.2 |
| `ODE` | 确定性平均场/速率方程，显式作用律 | §2.1–2.2、§4 R2 |
| `FPE` | 单细胞状态概率密度的演化；可含增殖源项 | §3.1、§4 R3–R4 |
| `RD_PDE` | 空间反应–扩散场及其初边值问题 | §2.1、§3.3、§4 R4 |
| `POP_DDE` | 群体数量、增殖/死亡/分化通量及时滞 | §2.1、§3.3、§4 R4 |
| `LATENT_COUPLED` | 基础模型流形坐标；必须经解码/切空间映射连接物理层 | §4 R1、R6 |

**【工程】硬边界**：`LATENT_COUPLED` 不是独立的物理动力学层。没有可微物理解码映射及坐标变换规则时，只允许做表示学习，不允许编译物理速率、守恒、FPE 或干预外推断言。

---

## 1. 跨数据类型的语义硬边界

### 1.1 分子数、观测计数与浓度

- **【总述】** CME 的状态是离散分子数；ODE/CLE 可使用连续状态；scRNA-seq 计数是分子数经捕获效率、UMI 计数等 thinning 后的观测，而不是真实分子数本身（§2.2、§3.1、§4 R1）。
- **【工程】** `X` 必须声明 `state_semantics=molecule_count`，支持域为非负整数；`Y` 必须声明 `observation_semantics`，例如 `UMI_count`、`read_count` 或 `normalized_expression`。`read_count`、归一化表达和潜表示不得反向冒充真实分子数。
- **【工程】** 浓度的换算必须显式携带体积和化学单位。例如以 mol/L 表示时，`C = X / (N_A · V)`，`V` 以 L 计；若采用 molecules/volume，则不得再乘除阿伏伽德罗常数。每个速率常数、扩散系数和源项都必须通过量纲分析。
- **【工程】** 体积随时间变化、细胞区室不同或稀释项未知时，不得使用固定体积把计数直接解释为浓度。缺少体积时可以拟合计数层观测，但不得声称识别了绝对浓度或浓度层速率参数。
- **【总述】** CME→CLE→ODE 的极限关系要求均值和涨落跨层一致，不能只比较均值（§2.2、§4 R3）。

### 1.2 真实时间戳、采样顺序与伪时序

- **【总述】** 时间序列快照用于含时间 FPE/SDE 反演；单次快照对非平衡动力学反演存在根本极限（§3.1、§7）。FLeCS 的数据类型被列为“伪时序 + Perturb-seq”，并未把伪时序等同物理时间（§5）。
- **【工程】** `time.kind` 只能取 `physical`、`pseudotime`、`ordered_sample`、`untimed`。物理时间必须有 `unit` 和 `origin`；伪时序必须有算法、输入模态、参考根/方向及版本。
- **【工程】** 伪时序是无绝对时间单位的排序坐标。没有经外部校准且可识别的 `t = h(τ)`，不得用它估计每秒/每小时的速率、`∂_t p`、扩散系数、振荡周期、时滞或真实半衰期。
- **【工程】** 横截面时间序列通常是不同细胞在不同时间的样本，不得默认把相同索引的细胞连成轨迹；只有谱系或可靠追踪信息才能声明个体路径。
- **【工程】** 采样时间、扰动施加时间、测量时间和样本处理时间须分开记录；仅有一个模糊时间戳时不得自动补齐其余字段。

### 1.3 batch、context 与生物状态

- **【总述】** 基础模型可提供跨细胞类型对齐的流形；扰动被定义为动力学系统的受控干预，而不是无上下文的状态映射（§3.2、§4 R6）。
- **【工程】** `batch_id` 表示技术获取批次，`context_id` 表示细胞类型、培养条件、疾病状态等条件；二者不得合并为一个不可解释的“协变量”。二者都不是动力学状态坐标。
- **【工程】** 合并样本必须提供样本—批次—上下文—时间—干预的对应表。若批次与时间或干预完全混杂，相应的时间效应/干预效应与批次效应不可分别识别；编译器必须阻止独立因果效应断言。
- **【工程】** 归一化、批次校正或嵌入对齐后的值不能替代原始计数参与计数似然，除非另建该校正过程的观测算子。不得把批次校正后的零值、负值或连续值送入泊松/负二项计数分布。

### 1.4 捕获 thinning 与表达噪声

- **【总述】** scRNA-seq 是演化分布样本经捕获效率和 UMI 计数 thinning 后的观测；使用负二项/泊松似然而非裸 MSE，drift 与 diffusion 必须分离（§3.1、§4 R1、R3）。
- **【工程】** 基础逐分子捕获算子写为 `Y_cg | X_cg ~ Binomial(X_cg, q_cg)`，其中 `0 < q_cg ≤ 1`。在独立捕获假设下，潜状态分布与 thinning 复合后才形成泊松、负二项或其他边际计数似然；不得把 NB 的色散全部解释为内蕴表达噪声。
- **【工程】** `q_cg` 可分解为细胞、基因、批次等因子，但每个因子必须有参数或先验来源。把 `q` 设为常数是可检验假设，不是数据事实；未校准时不得反演绝对分子数。
- **【工程】** 测序深度归一化不能“撤销”随机 thinning；零值不能自动区分为生物不表达、捕获失败或 dropout。额外零膨胀、环境 RNA、双联体等若未建模，必须列为潜在观测偏差，不得静默吸收到生物噪声。

### 1.5 基因—蛋白映射、调控边与反应通道

- **【总述】** 蛋白/代谢数据是同一 CME 中不同分子物种的观测量；L1 区分 GRN、信号、代谢网络，L2 才定义反应/调控动力学（§3.3、§6.1）。
- **【工程】** 基因转录本、蛋白、蛋白修饰形态和代谢物是不同 `entity_type`。必须提供带版本的基因—转录本—蛋白映射，允许一对多、多对一、异构体、复合体和区室；不允许默认“一个基因 = 一个蛋白 = 当前蛋白丰度”。
- **【工程】** 若模型连接 mRNA 与蛋白，观测算子或动力学中必须显式包含翻译、降解、加工/修饰、区室转运和可能时滞中与被研究问题相关的项；未识别的映射只作为不确定性传播。
- **【工程】** `RegulationEdge` 表示“谁影响哪个倾向函数/参数”，`ReactionChannel` 表示反应物、产物、计量变化和倾向函数。GRN 邻接边不是计量反应，不得自动填入 `S`，也不得自动等同于直接结合或质量作用反应。
- **【总述】** 图先验限定候选作用关系，不替代整条动力学；数据库边需要证据等级，先验只约束结构而不直接给数值（§4 R2、§7）。

### 1.6 空间边界、增殖源项与守恒律的适用条件

- **【总述】** 空间转录组对应反应–扩散 PDE 切片，建模必须有扩散项和边界条件（§2.1、§3.3、§4 R4）。
- **【工程】** 空间坐标必须带长度单位、几何域、组织/切片掩码、采样单元面积或体积及边界类型。正演 PDE 至少需声明 Dirichlet、Neumann、Robin、周期边界之一或显式混合边界；“图上有边”不等于已知物理边界条件。
- **【总述】** 群体方程含增殖、死亡、分化源项；含源 FPE 的源项记 `s·n`（数密度形式，映射见 §0.0），群体守恒写为 `dN/dt = 增殖 − 死亡 − 分化通量`（§3.1、§4 R4）。
- **【工程】** 多类型群体的源项必须拆成出生/增殖 `B`、死亡 `D`、迁入或分化进入 `I`、迁出或分化离开 `O`，即 `dN_k/dt = B_k − D_k + I_k − O_k`。比例或归一化组成数据只约束相对结构；没有总计数、采样分数或绝对标定，不能单独识别净增长率。
- **【总述】** 代谢稳态通量满足 `S·v = 0`，并有通量上下界（§3.3、§4 R4）。
- **【工程】** `S·v = 0` 只在所声明的稳态、物种/区室边界和通量定义下成立。瞬态应使用含 `dC/dt` 的平衡式；交换、分泌、摄取、降解、生长稀释或体积变化存在时必须进入平衡。闭合且无非负泄漏的保守基团才可使用相应总量守恒。不得把 `S·v = 0` 强加给基因表达和，也不得在开放/生长系统中宣称所有分子总量守恒。

---

## 2. 统一 ObservationSpec

### 2.1 必需字段

**【工程】** 以下字段为所有观测规范的公共骨架。`required` 表示必须存在；不适用时使用显式 `not_applicable` 和 `reason`，不得用缺失、空字符串或任意 `null` 混过校验。实际矩阵、坐标和参数可由 `*_ref` 指向，本文不创建这些数据。

观测分为两个身份：`ObservationKernel` 是无数据也可用于模拟抽样的内核，包含 `id,state_refs,observed_axes,observed_unit,support,operator_ref,likelihood_ref,design_requirements`；本节的 `ObservationSpec` 是数据接入记录，必须引用或解析出同一内核。`bind_observation` 接受两者的判别联合。旧设计字段 `id/state_variables` 只能适配为 `observation_id/state.variables`，`state.dynamic_layers` 不可省略；若新旧字段同时出现，只有规范化值完全一致才接受。没有 `dataset_ref` 时只能构造内核，不能通过数据拟合、识别或后验预测的就绪检查。

```yaml
ObservationSpec:
  spec_version: string                 # required；语义化版本
  observation_id: string               # required；全局唯一
  modality: enum                       # required；八类之一
  assay_modality: enum                 # modality=perturbation 时必填，其他情况可自指
  dataset_ref: object                  # required；{uri,sha256,media_type}，不暗示已读取
  entity_map:
    map_version: string                # required
    entities:                          # required；观测变量对应的实体
      - entity_id: string
        entity_type: enum              # gene/transcript/protein/metabolite/cell_type/latent_dim/...
        compartment: string|null
        external_ids: object
  observed_variables:                  # required
    - name: string
      values_ref: string
      data_type: enum                  # integer/real/proportion/category
      support: string                  # 如 nonnegative_integer
      unit: string                     # count 也须注明 UMI/read/cell；latent 标 dimensionless
      semantics: enum                  # UMI_count/read_count/intensity/concentration/proportion/latent/...
      axes: [string]                   # required；有固定顺序，配套形状、坐标和缺测掩码
  state:
    dynamic_layers: [enum]             # required；CME/CLE/ODE/FPE/RD_PDE/POP_DDE/LATENT_COUPLED
    variables:                         # 动力学任务 required
      - state_id: string
        entity_id: string
        semantics: enum                # molecule_count/concentration/density/population_count/latent
        unit: string
        support: string
        volume_ref: string|null         # 浓度换算或区室模型 required
    physical_decoder_ref: string|null   # 含 LATENT_COUPLED 且做动力学时 required
  coordinates:
    cell_key: string|null              # 单细胞数据 required
    sample_key: string                 # required
    entity_axis: string                # required
    time:
      kind: enum                       # physical/pseudotime/ordered_sample/untimed
      values_ref: string|null
      unit: string|null                # physical required
      origin: string|null              # physical required
      pseudotime_model_ref: string|null # pseudotime required
    space: object|null                 # 空间数据 required；见空间章节
  design:
    context_key: string                # required
    batch_key: string                  # required；单批次也须显式声明
    sample_manifest_ref: string        # required；样本×批次×上下文×时间×干预
    intervention_refs: [string]        # 无干预时为空数组
    control_refs: [string]             # 有干预时 required
    selection_model_ref: string|null    # 抽样、存活、可观测性选择；未知须标 unknown
  observation_operator:
    kernel_ref: string                 # required；解析到匹配的 ObservationKernel
    operator_type: string              # thinning/affine/integral/mixture/encoder/...
    expression_ref: string             # required；纯数据 DAG 或注册算子 ID+版本+实现摘要
    parameters: object                 # required；含 capture_efficiency 等参数/先验引用
    map_from_state_to_observation: string # required
  likelihood:
    family: enum                       # poisson/negative_binomial/binomial/gaussian/custom/...
    support: string                    # required，须与 observed_variables 一致
    dispersion_semantics: string        # required；生物/技术/混合/未知
    parameter_refs: object
    independence_assumptions: [string]
  intended_claims: [enum]              # required；如 distribution_fit/drift/diffusion/growth/flux/mechanism/extrapolation
  identifiability:
    assumptions: [string]              # required
    identifiable_parameter_refs: [string]
    nonidentifiable_claims: [string]   # required；不得为空泛声明
  validation:
    compile_policy_ref: string         # required
    runtime_tests: [object]            # required；每项含 statistic/tolerance 或 alpha/side/multiple_testing
    random_seed_policy: object         # required；算法/版本/种子/成员与观测子流，重放不依赖并行调度
```

### 2.2 条件必填与字段关系

| 条件 | 额外必填 | 校验要点 |
|---|---|---|
| 任意计数似然 | 原始整数计数、计数单位、捕获/观测算子、独立观测组或相关组 | 禁止把连续校正值声明为 Poisson/NB 原始计数；相关数据不得擅自拆成独立项 |
| 任意数据数组 | 命名轴、固定顺序、形状、坐标、布尔缺测掩码与缺测原因 | 不得以零或 NaN 代替缺测，不得按名字猜测对齐 |
| `time.kind=physical` | 时间值、单位、原点、采样/处理时间角色 | 时间单位与速率单位相容 |
| `time.kind=pseudotime` | 算法、方向、版本、输入模态 | 仅允许排序/流形断言，绝对动力学断言触发硬错误 |
| 含 thinning | `q` 的结构、范围、参数或先验来源 | `0<q≤1`（`q=0` 视为未测量捕获、不得用于绝对分子数反演）；不得与状态色散重复计数 |
| 跨 batch/context 合并 | 完整样本清单、各层归属 | 完全混杂时禁止独立效应识别 |
| 浓度/扩散/反应速率 | 量纲、体积或面积/长度尺度 | 单位不相容直接拒绝编译 |
| 干预数据 | 有效 `InterventionSpec`、对照、采样相对时间 | 机制断言必须有靶点到通道/参数的映射 |
| 空间 PDE | 几何域、坐标单位、采样支持域、边界条件 | 正演无边界条件不得编译 |
| 群体增长断言 | 总计数或绝对标定、采样分数、出生/死亡/分化定义 | 仅比例时拒绝增长识别断言 |
| 基础模型动力学 | 模型版本、预处理、可微解码器、Jacobian/切空间接口 | 缺任一项只允许表示任务 |

---

## 3. 统一 InterventionSpec

**【总述】** 干预必须翻译成方程结构或参数的修改；敲低可表现为反应通道倾向函数置零/衰减，药物可表现为酶速率参数改变，组合扰动对应多个参数同时修改（§3.2）。以下结构是**【工程】**实现，不把任何具体药物或基因的机制当作已知事实。

```yaml
InterventionSpec:
  spec_version: string                 # required
  intervention_id: string              # required
  kind: enum                           # knockdown/knockout/overexpression/drug/combination/other
  targets:                             # required
    - entity_id: string
      entity_type: enum                # gene/transcript/protein/metabolite/complex/reaction_channel
      entity_map_version: string
  mechanism:
    semantic_level: enum               # target_only/channel_mapped/parameter_mapped/structure_mapped
    target_map_ref: string|null         # 除 target_only 外 required
    affected_channels: [string]
    affected_parameters: [string]
    regulatory_edges: [string]          # 不得与 affected_channels 混用
    operator: enum                     # set_zero/scale/set/add/source_shift/custom
    value_or_function_ref: string|null
    directness: enum                   # direct/indirect/unknown
    evidence_ref: string
  exposure:
    dose: number|null                  # 药物 required；剂量不等于参数缩放系数
    dose_unit: string|null
    start_time: string|number
    end_time: string|number|null
    duration: number|null
    time_unit: string                  # required
    pre_post_reference: string         # required；明确对照和采样点
  efficacy:
    efficiency: number|null            # 若已测，范围及测定方法 required
    efficiency_unit: string|null
    assay_ref: string|null
    uncertainty_ref: string|null
  context:
    context_id: string                 # required
    control_intervention_id: string    # required
    batch_manifest_ref: string         # required
  combination:
    component_ids: [string]            # combination required，至少两个
    simultaneity: enum                 # simultaneous/sequential/unknown
    order: [string]
    interaction_semantics: enum        # joint_parameter_change/unknown_interaction
  intended_claims: [enum]              # required
  nonidentifiable_claims: [string]     # required
```

**【工程】执行指令分离**：上述 `InterventionSpec` 是观测与机制证据记录，`kind` 不决定执行阶段。真正作用于模型或问题的另用 `InterventionDirective`，含 `stage=structure/override/event`、`spec_ref`、已解析目标 ID、允许的算子、值及单位；事件另含物理时间和同刻顺序。结构指令生成新 `ModelSpec`，覆盖指令生成新 `ProblemSpec`，事件在 `bind_problem` 时进入计划；观测值绝不是可写靶点。初值位于 `t0` 事件之前，同刻输出取事件之后，日志保留左右极限；同时写入冲突、顺序缺失或循环零时间事件必须拒绝。

干预语义门槛：

1. `target_only` 只允许作为条件标签拟合响应，不得编译“通道置零”“某酶速率改变”或机制外推。
2. 基因敲低/敲除必须声明作用对象究竟是转录产生、转录本降解、蛋白功能还是其他通道；没有映射时不得自动令对应表达状态恒为零。
3. 药物剂量、暴露时长和测得的靶点抑制效率是不同字段；没有暴露—效应算子时，不得把剂量数值直接当作速率缩放因子。
4. 组合扰动默认只是各分量干预算子的联合施加；只有明确模型与数据支持时才能声称无相互作用、可加性、协同或拮抗。顺序未知时不得按顺序干预编译。
5. 未见扰动外推必须先给出新扰动到结构/参数的映射，再重新积分方程；仅有相似扰动标签或嵌入不满足该条件。

---

## 4. 分数据类型的观测边界卡

### 4.1 scRNA-seq 单时刻快照

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** `Y_cg` 为细胞 `c`、基因 `g` 的 thinning 后计数，是演化密度在某个切片的样本（§3.1）。**【工程】** 必须保留细胞、基因、样本、batch/context 坐标；真实时间未知时标 `untimed`，不得伪造 `t=0`。 |
| 对应动力学层 | **【总述】** FPE 解的单切片；其微观样本语义来自 CME，必要时连接 CLE/ODE（§2.2、§3.1）。 |
| 观测算子/似然 | **【总述】** 捕获 thinning + Poisson/NB 似然，禁止只用裸 MSE（§4 R1）。**【工程】** 优先从 `Binomial(X,q)` 与潜状态分布复合；色散参数区分生物与技术来源。 |
| 可支持的约束 | **【总述】** 分布形状、涨落、协方差、Fano、双峰等候选模型指纹；在稳态或额外假设下检验相应 FPE 结构（§1.2、§4 R3–R5）。**【工程】** 可排除与观测分布不相容的候选模型，但“拟合较好”不等于唯一反演。 |
| 不可识别/不可声称 | **【总述】** 不得声称由单快照唯一恢复非平衡动力学（§3.1、§7）。**【工程】** 不得从单快照计算真实时间导数、唯一 drift/diffusion/growth、个体轨迹、绝对速率或因果调控方向；双峰也不能单独证明双稳态。 |
| 必须提供的元数据 | **【工程】** 细胞/基因 ID 与版本、原始计数支持域、样本与 context/batch、采样时点或 `untimed`、捕获效率模型、测序/处理流程引用、选择偏差说明、归一化是否仅用于派生视图。 |
| 编译期校验 | **【工程】** 计数必须非负整数；基因轴与实体映射一致；`q∈(0,1]`；NB/Poisson 不得接收校正值；若声明稳态必须显式假设；若声明唯一动力学反演则报硬错误。 |
| 运行期残差/统计检验 | **【工程】** Poisson/NB 的 Pearson 或 deviance residual、离散 randomized PIT/校准、零比例、均值—方差/Fano、协方差与分布形状的后验预测检验。完整 FPE 残差只有在时间导数或稳态假设可计算时执行；否则标 `NOT_TESTABLE`，不得填零假装通过。 |

### 4.2 时间序列 scRNA-seq 快照

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 多个时刻的横截面分布样本（§3.1）。**【工程】** `Y_cgk` 必须带物理采样时刻 `t_k`；每个时刻独立记录样本、批次、选择过程和细胞数。 |
| 对应动力学层 | **【总述】** 含源 FPE/SDE：`∂_t n = −∇·(bn) + (1/2)∂_i∂_j(D_qv,ij·n) + s·n`，其中 `n(x,t)` 是未归一化数密度、`N=∫n dx`、`D_qv=GG^T`、`b` 为漂移、`s` 为局部净增殖/死亡源；仅当 `D_qv=σ²I` 且 `σ` 为常数时可简写扩散项为 `(σ²/2)Δn` 并记录该假设。可学习 drift、内蕴扩散与增殖；谱系分裂可对应分枝–扩散过程（§3.1）。若改用概率密度 `p`，必须使用归一化形式并扣除生长反馈项，见 [约束系统 §1.4E](constraint-system.md#design-fpe)。 |
| 观测算子/似然 | **【工程】** 每个切片使用独立 thinning 计数似然，并显式描述跨时刻抽样、细胞存活/选择和批次效应；不能把横截面最近邻配对当成已知真实转移。 |
| 可支持的约束 | **【总述】** FPE 残差、概率流、drift/diffusion 分离、增殖项及跨层一致性（§3.1、§4 R3–R4）。**【工程】** 可检验不同时间切片的分布变化和候选源项，但仍需结构可识别性分析。 |
| 不可识别/不可声称 | **【工程】** 横截面不自动提供单细胞轨迹；时间—批次完全混杂时不能分开估计时间与批次；仅凭表达密度不能普遍唯一分解 drift、diffusion 和增殖源 `s`。伪时序替代真实时间时禁止绝对速率断言。 |
| 必须提供的元数据 | **【工程】** 每个采样点的真实时间及原点、采样是否破坏性、样本量/总细胞量或采样分数、batch/context、扰动历史、捕获模型、存活/筛选过程、是否有真实谱系配对。 |
| 编译期校验 | **【工程】** 时间严格可读且单位一致；同一样本不得重复定义为独立切片；时间—干预—批次混杂检查；无源项模型却使用变化总计数时须警告，若据此识别增长则报错；含源 FPE 必须明确 `s` 的符号和生物学组成。 |
| 运行期残差/统计检验 | **【工程】** `R_FP = ∂_t n_θ + ∇·(b_θn_θ) − (1/2)∂_i∂_j(D_qv,ij n_θ) − s_θn_θ`（数密度残差）；若报告概率密度残差，必须使用带 `−ρ∫(sρ+𝒬ρ)dx` 的归一化形式。按状态、时间、batch 分层报告；检验归一化密度残差与总细胞数源项是否混用。另做 drift/diffusion 后验预测、时间留出、Fano/协方差、CME→CLE→ODE 均值与涨落一致性；多切片相关时不得误用独立样本显著性。 |

### 4.3 Perturb-seq、药物与组合扰动

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 是受控干预下的表达/状态观测，而非简单“前后表达谱配对”（§3.2）。**【工程】** 坐标至少含扰动 ID、靶点、剂量/暴露、采样相对时间、对照、context/batch；Perturb-seq 还含细胞×基因计数。 |
| 对应动力学层 | **【总述】** 干预改变 CME/CLE/ODE 的通道、结构或参数，再重新积分；组合扰动是多个修改的联合（§3.2、§6.1）。 |
| 观测算子/似然 | **【工程】** 使用底层 assay 的原始观测似然，并将干预算子作用于模拟器而非观测矩阵；药物观测需暴露—效应映射，组合需同时/顺序语义。 |
| 可支持的约束 | **【总述】** 学习“干预→参数修改”，支持有明确映射的未见扰动外推；评估留出扰动、表达谱及动力学指纹（§3.2、§6.2–6.3）。 |
| 不可识别/不可声称 | **【工程】** 响应相关不等于直接靶向；基因敲除不自动等于所有相关调控边删除，药物不自动等于基因敲除；单终点响应不能普遍识别完整机制、可逆性、时序或组合相互作用；靶点未知不得声称机制性外推。 |
| 必须提供的元数据 | **【工程】** 完整 `InterventionSpec`、对照类型、扰动效率及其测定、剂量单位、施加/洗脱/采样时间、context/batch、靶点映射证据、组合分量与顺序、技术重复和生物重复角色。 |
| 编译期校验 | **【工程】** 干预引用必须唯一；靶点类型与算子相容；`knockdown/knockout` 不得未映射就置表达为零；药物缺剂量单位或时间报错；组合分量少于两个、顺序未知却声明 sequential 报错；机制/外推断言与 `semantic_level` 不匹配报错。 |
| 运行期残差/统计检验 | **【工程】** 在相同 context/batch 结构下比较处理与对照的计数 residual、效应分布和校准；对留出单扰动/组合分别报告误差与预测区间覆盖；检查参数非负、干预后守恒/正性/FPE 残差。时序可得时检验响应轨迹和恢复时间；不可得时标 `NOT_TESTABLE`，不得由静态终点推断。 |

### 4.4 蛋白质组与代谢组

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 是同一 CME 的不同分子物种观测（§3.3）。**【工程】** 坐标含蛋白/代谢物 ID、修饰/异构体、复合体、区室、样本、时间、batch/context；观测可为计数、强度或浓度，三者不得混称。 |
| 对应动力学层 | **【总述】** CME/CLE/ODE 的分子物种，以及代谢网络的计量与稳态通量层（§3.3）。 |
| 观测算子/似然 | **【工程】** 强度数据必须有仪器响应/校准算子；浓度必须有体积与单位；计数可用离散似然，连续强度可选经声明的连续测量噪声。mRNA→蛋白需显式映射与动力学，不得直接复制表达值。 |
| 可支持的约束 | **【总述】** 正性、稳态 `S·v=0`、通量上下界及跨物种联合观测（§3.3、§4 R4）。**【工程】** 有绝对定量与时间设计时可检验动态物料平衡；有保守基团和闭合条件时检验总量守恒。 |
| 不可识别/不可声称 | **【工程】** 不能由 mRNA 唯一推出蛋白丰度或活性；不能由静态代谢物浓度唯一推出通量；相对强度不能声称绝对浓度；非稳态、开放或生长系统不得直接套 `S·v=0`。 |
| 必须提供的元数据 | **【工程】** 分析物及区室映射、基因—转录本—蛋白映射版本、修饰状态、定量方式与校准曲线/内标引用、单位、体积、检测限/缺失机制、时间、batch/context、`S` 的版本和行列语义、稳态及系统开放边界假设。 |
| 编译期校验 | **【工程】** 禁止 gene ID 与 protein ID 无映射合并；`S` 行=物种/区室、列=反应通道，维度和单位必须匹配；浓度不能为负；计量守恒若声明于瞬态且平衡式无 `dC/dt` 则报错；把 GRN 边写入 `S` 报错。 |
| 运行期残差/统计检验 | **【工程】** 稳态时报告归一化 `R_S=Sv` 和通量界违例；瞬态报告 `R_mass=dC/dt−balance(C,v,exchange,dilution)`；检查浓度/通量支持域、检测限下校准、保守基团残差、mRNA—蛋白时滞模型的后验预测。测试失败只否定相应模型/稳态假设组合，不直接判原始数据错误。 |

### 4.5 空间转录组

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 是反应–扩散 PDE 的时空切片，细胞间分泌—扩散—接收形成场耦合（§3.3）。**【工程】** `Y_sgt` 的采样单元 `s` 必须区分单细胞、spot 或其他区域，并记录质心、支持域、面积/体积和切片坐标。 |
| 对应动力学层 | **【总述】** RD_PDE，必要时与细胞状态 FPE/ODE 耦合（§3.3、§6.1 L3）。 |
| 观测算子/似然 | **【工程】** 观测是场在细胞/spot 支持域上的积分或混合，再经捕获 thinning；spot 混合需显式细胞类型/细胞数混合算子。空间平滑或图注意力本身不是物理观测算子。 |
| 可支持的约束 | **【总述】** 反应–扩散 PDE 残差、初边值条件、空间耦合（§2.1、§4 R4）。**【工程】** 有单位和时间信息时可约束扩散/反应参数的可识别组合。 |
| 不可识别/不可声称 | **【工程】** 空间相关不证明物理扩散或直接细胞通讯；spot 不是天然单细胞；无几何、边界或时间信息时不得唯一识别扩散系数、源位置和方向性因果流；单切片不得自动推断空间稳态。 |
| 必须提供的元数据 | **【工程】** 坐标系和长度单位、几何域/组织掩码、切片厚度或支持域、spot/cell 映射、采样时间、batch/context、捕获模型、扩散物种与区室、边界位置及类型、初始条件和外部源汇说明。 |
| 编译期校验 | **【工程】** 坐标无量纲、几何与支持域缺失、空间轴重复/不一致均报错；PDE 正演缺边界或初始条件报错；扩散系数量纲必须与长度²/时间相容；spot 数据若声明单细胞分辨率且无混合模型则报错。 |
| 运行期残差/统计检验 | **【工程】** 报告 `R_RD=∂_t u−∇·(K_sp∇u)−f(u)−source`、各边界残差和内部区域残差，检查非负性及数值网格收敛；空间留出预测须按区域阻断而非随机泄漏邻居。仅单时刻时 `∂_t u` 不可由数据直接获得，完整瞬态残差标 `NOT_TESTABLE` 或显式检验稳态假设。 |

### 4.6 群体计数与谱系追踪

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 细胞计数、谱系追踪是带源群体方程的矩或积分观测量（§3.3）。**【工程】** `N_k(t)` 为类型/区室 `k` 的数量；谱系记录细胞 ID、母女关系、分裂/死亡/分化事件及删失。 |
| 对应动力学层 | **【总述】** POP_DDE 与含源 FPE；群体读数须与单细胞分布一致（§2.1、§3.1、§6.1 L3）。 |
| 观测算子/似然 | **【工程】** 总计数可写为对密度/类型质量的积分并乘采样分数；抽样计数采用与抽样设计相符的二项、泊松、NB 或其他似然。谱系事件须处理观察窗和右/左删失。 |
| 可支持的约束 | **【总述】** `dN/dt=增殖−死亡−分化通量`、时滞结构、群体与单细胞联合一致性（§4 R4、§6.1）。**【工程】** 有绝对计数和事件信息时可分别约束出生、死亡和分化通量。 |
| 不可识别/不可声称 | **【工程】** 只有比例/归一化组成时不能识别绝对净增长；净增长不能唯一拆成出生与死亡；谱系树不自动给出物理状态转移速率；未观察死亡/离开与删失不可混为一谈。 |
| 必须提供的元数据 | **【工程】** 绝对计数或标定、采样分数、类型定义、计数时间、观察窗、区室/体积、出生/死亡/分化事件定义、谱系母女链接、删失与丢失原因、batch/context、处理与干预历史。 |
| 编译期校验 | **【工程】** 计数非负；母女关系不得成环，事件时间必须有序；采样分数在 `(0,1]`；只有比例却声明绝对增长或独立出生/死亡识别时报错；FPE 的 `g` 与群体 `B,D,I,O` 未定义对应关系时禁止联合约束。 |
| 运行期残差/统计检验 | **【工程】** 报告 `R_N=dN_k/dt−(B_k−D_k+I_k−O_k)`、谱系事件时间残差、类型总量与 FPE 积分的一致性、母女状态/分裂噪声的后验预测；用计数校准和区间覆盖检验替代仅对比例做 MSE。 |

### 4.7 代谢标记 RNA

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 代谢标记数据可用于重建基因组尺度非线性调控向量场，并被列为快照反演极限的优先补充数据（§3.1、§7）。**【工程】** 区分标记/新合成、未标记/既有及总 RNA 观测，坐标含细胞、基因、真实标记时间、batch/context；不得只保留一个“label ratio”而丢失计数语义。 |
| 对应动力学层 | **【工程】** 基因表达 CME/CLE/ODE 与标记、转化、降解过程的联合观测层；用于约束向量场时仍须连接 FPE/CME 的分布语义。 |
| 观测算子/似然 | **【工程】** 显式建模标记进入、标记/未标记分子衰变、各自捕获效率和计数 thinning。若 labeled 是 total 的嵌套子计数，可用条件二项/复合计数似然；若来自不同 aliquot 或独立测量，不得直接强制原始 `labeled≤total`，须使用联合观测算子。 |
| 可支持的约束 | **【工程】** 在已知标记时刻和标记动力学假设下，可额外约束合成/降解的可识别组合、RNA 年龄结构及候选向量场；与多时刻快照联合时增强时间信息。 |
| 不可识别/不可声称 | **【工程】** 标记持续时间不是细胞伪时序；标记读数不未经校准就等于真实新分子数；单一标记终点不能普遍唯一分解合成、降解、捕获和标记效率；不能仅凭标记比例声称唯一调控机制。 |
| 必须提供的元数据 | **【工程】** 标记开始/结束与脉冲/持续设计、标记物和效率模型、洗脱/ chase 时间、labeled/unlabeled/total 的定义及是否同一样本嵌套、各通道捕获效率、原始计数、时间和单位、batch/context、细胞选择过程。 |
| 编译期校验 | **【工程】** 标记时间必须是物理时间；各 RNA 通道语义和嵌套关系必须明确；同一嵌套计数中 labeled 不得为负或大于 total，非嵌套数据不得误用该硬校验；未提供标记效率/时间却声称绝对合成或降解速率时报错。 |
| 运行期残差/统计检验 | **【工程】** 检验标记—总量联合计数 residual、比例校准、标记时间留出、合成/降解参数的可识别组合和后验区间；对同一物理状态比较标记模型与普通 scRNA 观测的预测。向量场还需检查 FPE/分布指纹，而非只拟合标记比例。 |

### 4.8 基础模型表示

| 项目 | 约束定义 |
|---|---|
| 观测变量与坐标 | **【总述】** 基础模型提供跨细胞类型对齐的低维流形和先验，不负责无约束状态转移（§4 R6）。**【工程】** `z_c=φ(Y_c,context)` 的每一维默认是 `latent/dimensionless`，必须记录细胞/样本坐标、表示模型版本和预处理。 |
| 对应动力学层 | **【总述】** LATENT_COUPLED；动力学定义在流形切空间，并要求表示变换下协变；所有物理约束回到物理状态空间（§4 R1、R6）。 |
| 观测算子/似然 | **【总述】** 必须存在可微解码映射回到分子数/浓度（§4 R1）。**【工程】** 表示编码器是观测/坐标变换，不是捕获似然；原始模态仍在 `Y` 上计算 Poisson/NB 等似然，除非另建并验证 `z` 的观测分布。 |
| 可支持的约束 | **【总述】** 切空间投影、跨 context 对齐、网络边权后验初始化（§4 R6）。**【工程】** 可检验解码后正性、向量/协方差的坐标变换、物理解码后的原始计数后验预测。 |
| 不可识别/不可声称 | **【总述】** 注意力/嵌入只能作先验，不能直接参与无约束状态转移或充当机制（§4 R6）。**【工程】** 潜维不是分子实体，潜距离不是物理时间或速率，潜空间欧氏残差不是 FPE/守恒残差；任意可逆重参数化后不得声称某潜维具有固定生物意义。 |
| 必须提供的元数据 | **【工程】** 基础模型及权重版本、训练/预处理引用、输入基因顺序、context/batch 对齐方式、潜在数据泄漏说明、可微 decoder、编码/解码 Jacobian 或切空间投影接口、表示维度与坐标约定。 |
| 编译期校验 | **【工程】** 无 decoder/Jacobian 却编译物理动力学、守恒或绝对速率时报错；潜维直接映射基因/蛋白 ID 而无注册映射时报错；用注意力边直接生成 `S` 或反应通道时报错；原始计数似然被施加到连续潜向量时报错。 |
| 运行期残差/统计检验 | **【工程】** 计算 `R_T=(I−P_T)v_z` 切空间残差；表示变换 `z'=h(z)` 时检查 `v_z'=J_hv_z`、`Σ_z'=J_hΣ_zJ_h^T`；检查解码状态非负、单位/体积一致及原始观测后验预测。物理残差必须在解码后重算，不得以潜空间误差代替。 |

---

## 5. 编译期硬错误与警告策略

### 5.1 总体策略

**【工程】** 编译结果分为 `COMPILED`、`COMPILED_WITH_WARNINGS`、`REJECTED`。规则如下：

- `ERROR`：语义矛盾、支持域/单位错误、必要元数据缺失、或断言超出观测可识别范围；阻止相应模型或断言编译，不允许通过调低容差绕过。
- `WARNING`：模型可以作为一个带额外假设的候选运行，但必须降低断言等级并在结果中显示；警告不能转为“已通过”。
- 同一数据可编译描述性观测模型，却因缺少时间/靶点/边界等被拒绝编译动力学或机制模型；拒绝范围必须精确到 `intended_claims`，不必禁止所有描述性分析。
- 所有容差、显著性水平、单双侧、多重检验校正和数值网格精度须在运行前声明。运行期残差失败表示对应模型/假设未通过，不自动表示原始数据损坏。
- 验证函数返回 `ValidationReport`；构造、编译和模拟失败统一给出 `ContractError(report)` 或等价错误分支。`Diagnostic` 至少含 `code,severity,stage,path,object_ref,expected,actual,blocking_scope,claim_ids,remedy`，其中 `path` 为 JSON Pointer，`blocking_scope∈{schema,model,problem,compile,run,fit,claim}`。错误按阶段、路径、代码稳定排序；有阻断错误不得交付可用产物，运行中断只能返回带终止时间的诊断前缀。

### 5.2 硬错误码（最小集合）

| 错误码 | 触发条件 | 被拒绝的内容 |
|---|---|---|
| `E-SCHEMA-001` | 必需字段缺失、ID 重复、枚举非法、引用悬空、未说明的不适用值 | 对应 ObservationSpec/InterventionSpec |
| `E-STATE-001` | 分子计数为负/非整数，或把归一化值/潜向量冒充真实分子数 | 对应物理状态与计数模型 |
| `E-BRANCH-001` | 代数/DAE 约束在同一时刻收敛到不同分支（分支不可判别），或分支延拓无法表示 | 对应代数分支断言与依赖轨迹 |
| `E-UNIT-001` | 物理量缺单位、单位不相容、计数换浓度缺体积、扩散系数量纲错误 | 对应动力学参数与方程 |
| `E-TIME-001` | 用伪时序/排序直接估计绝对速率、时滞、周期或真实 `∂_t` | 绝对时间动力学断言 |
| `E-TIME-002` | 横截面细胞被无依据配对为真实轨迹 | 个体路径/转移断言 |
| `E-CONTEXT-001` | 合并数据无 batch/context 清单，或完全混杂仍声称独立时间/干预效应 | 合并模型或独立效应断言 |
| `E-OBS-001` | 计数似然支持域不匹配、校正后连续值直接进 Poisson/NB | 观测似然 |
| `E-OBS-002` | thinning 概率越界、无捕获模型却反演绝对分子数、色散被全部宣称为内蕴噪声 | 绝对定量/噪声来源断言 |
| `E-MAP-001` | 基因与蛋白无版本映射直接等同，或调控边被当作反应通道/计量行 | 跨模态状态与网络编译 |
| `E-INT-001` | 靶点未映射到通道/参数却声明敲低置零、药物调参或机制外推 | 干预算子与机制断言 |
| `E-INT-002` | 药物缺剂量/时间单位，组合缺分量或顺序语义矛盾 | 干预实验设计 |
| `E-SPACE-001` | 空间 PDE 正演缺几何、坐标单位、初始或边界条件 | PDE 正演与边界约束 |
| `E-SPACE-002` | spot 无混合算子却声明单细胞分辨率观测 | 单细胞级空间断言 |
| `E-GROWTH-001` | 仅比例/归一化组成却识别绝对增长，或净增长被唯一拆成出生/死亡 | 群体源项识别 |
| `E-CONSERV-001` | 非稳态直接强加 `Sv=0`，开放/生长系统无交换/稀释平衡，或基因表达和被宣告代谢守恒 | 守恒约束与相关推断 |
| `E-LATENT-001` | 基础模型表示无 decoder/Jacobian 却施加物理动力学，或注意力直接生成反应/计量事实 | 物理层耦合与机制断言 |
| `E-CLAIM-001` | `intended_claims` 超出本边界卡允许范围，或把 `NOT_TESTABLE` 写成通过 | 对应科学断言 |
| `E-CAP-001` | 后端/求解器缺少所需导数、历史、密度、事件或同时事件能力 | 对应编译或运行，不自动换算法 |
| `E-EVENT-001` | 同刻事件写同一变量且顺序未指定，或存在循环零时间事件 | 问题绑定与事件执行 |
| `E-REF-001` | 外部内容 SHA-256 不符、未识别字段被删除或算子版本未注册 | 对应记录读取、重放与缓存 |
| `E-NUM-001` | 出现非有限值、求解失败或终止轨迹被当成完整结果 | 对应运行与依赖断言 |

### 5.2.1 扩展错误目录

模块可以注册自己的版本化扩展目录，但必须显式导出目录对象，并在本节登记；未登记的字面错误码不得进入公开 `Diagnostic`。当前登记的扩展目录：

| 目录对象 | 版本 | 错误码 | 所有者 |
|---|---|---|---|
| `errors.INFERENCE_ERROR_CATALOG` | 1.2.0 | 基础目录全部码 + `E-GAUGE-001`（校准/尺度未固定）、`E-GAUGE-002`（多个 gauge 冲突） | `errors.py`；`inference_contracts.py` 重导出 |
| `errors.SOURCE_ERROR_CATALOG` | 1.4.0 | `E-SOURCE-001`（快照摘要/来源不符）、`E-SOURCE-002`（release 不符）、`E-SOURCE-003`（源记录/参数冲突）、`E-SOURCE-004`（实体映射/证据不满足）、`E-KINETICS-001`（动力学覆盖缺失或不等价）、`E-DIRECTION-001`（方向不明/不支持）、`E-COMPARTMENT-001`（区室不一致/多区室）、`E-STOICH-001`（化学计量畸形/不平衡）、`E-REGULATION-001`（调控不能自动映射为速率律）、`E-EVIDENCE-001`（证据 provenance 不完整）、`E-OVERLAY-001`（kinetic overlay 覆盖/schema 不满足）、`E-SPLIT-001`（训练/留出拆分泄漏或非样本不相交） | `errors.py`；`pathway_source.py`、`rhea_source.py`、`kegg_source.py` 重导出/发射 |

历史遗留别名 `E-SOURCE-CONFLICT` 等价于 `E-SOURCE-003`、`E-ENTITY-MAP-001` 等价于 `E-SOURCE-004`。自 2026-12 解冻轮起，本仓源码只发射规范码；别名仅用于**读取历史报告/输入**，登记在 `errors.LEGACY_ERROR_ALIASES`，`errors.canonical_error_code(code)` 用于路由/聚合且不改写诊断中的原码；当前状态见[里程碑记录](../history.md)。

**运行期闭包**：`errors.REGISTERED_ERROR_CODES` 是基础目录与全部扩展目录的并集；`Diagnostic.__post_init__` 先经别名解析再校验成员，未登记码在构造时抛 `ValueError`（发射方契约错误），不会进入公开报告。版本策略：新增成员升 minor（基础 `1.0.0→1.1.0`、推断 `1.1.0→1.2.0`、源 `1.0.0→1.1.0`），删除或改变语义升 major。

### 5.3 警告码（最小集合）

| 警告码 | 触发条件 | 必须附带的限制 |
|---|---|---|
| `W-TIME-001` | 使用伪时序进行探索性排序/流形学习 | 不报告绝对速率、周期、时滞 |
| `W-CONTEXT-001` | batch/context 部分混杂或批次数很少 | 分层不确定性，禁止完全外推 |
| `W-OBS-001` | 捕获效率设为常数、共享或无绝对校准 | 只报告相对/条件推断，不报告绝对分子数 |
| `W-OBS-002` | 未建模额外零膨胀、环境 RNA、双联体或选择偏差 | 零值和色散解释保持不确定 |
| `W-MAP-001` | 基因—蛋白或调控—通道映射证据弱/一对多 | 后验传播映射不确定性，不作唯一机制断言 |
| `W-INT-001` | 干预效率未知、脱靶未知或组合相互作用未知 | 仅条件响应预测，不声称完全靶点特异性/可加性 |
| `W-SPACE-001` | 仅做内部局部残差、边界未知或单切片稳态假设 | 不做全域唯一解/瞬态扩散断言 |
| `W-GROWTH-001` | 有总密度变化但死亡、离开或选择未充分观测 | 只报告净源项，不拆独立出生/死亡 |
| `W-NUM-001` | 高维 FPE 近似、矩封闭、网格/步长或 SDE 离散误差尚未收敛 | 不把残差降低全归因于生物拟合改善 |
| `W-STAT-001` | 多基因、多时间点、多空间区域检验未校正或重复结构被忽略 | 不报告未调整的显著性结论 |

---

## 6. 运行期统一输出与通过门槛

**【工程】** 每次运行除预测值外，必须输出结构化验证记录。只有前提齐备且达到预注册容差才是 `PASS`；数值可信但不满足判据为 `FAIL`；缺证据为 `NOT_TESTABLE`；网格或求解未收敛为 `NUMERICALLY_UNRESOLVED`。警告与 `NOT_TESTABLE` 都不是成功证据。持久化采用主设计规定的版本化规范 JSON 信封、RFC 8785 规范化和内容摘要；编译缓存与随机结果重放必须覆盖问题、算子、数值设置和 RNG 子流。

```yaml
ValidationRecord:
  observation_id: string
  observation_spec_digest: string   # 规范化内容摘要
  dataset_digest: string            # 数据内容摘要，不是 URI
  model_digest: string
  problem_digest: string
  compilation_digest: string
  intervention_ids: [string]
  tests:
    - test_id: string
      layer: enum
      statistic: string
      scope: string                 # gene/cell/time/space/batch/context/intervention
      axes: [string]                # 结果命名轴与顺序
      unit: string
      status: enum                  # PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED
      value: tagged_number          # 有限数或具标签特殊值；缺测仍用独立状态
      preregistered_threshold: object
      residual_scale: object        # 正尺度、单位、掩码与归约
      numerical_discretization: object
      sampling_error: object
      multiple_testing: object
      claim_ids: [string]
      claim_effect: string          # 失败/不可检验时撤回哪些断言
  diagnostics: [Diagnostic]
  warnings: [string]
  identifiable_parameters: [string]
  nonidentifiable_claims: [string]
```

共同运行期检查：

1. **观测层**：先检查原始支持域、似然校准、残差随拟合值/时间/批次/干预的模式，再检查动力学残差；观测模型错误不得被解释为新的生物调控。
2. **动力学层**：按适用条件计算 FPE、RD-PDE、群体平衡和稳态计量残差，并进行时间步、空间网格、随机样本量的数值收敛检查。总述要求数值精度、稳定性及跨层一致性进入验证协议（§2.1、§4 R3、§6.2）。
3. **噪声与定性行为**：后验预测至少比较适用的 Fano、分布形状、协方差；只有在有时序或专门机制基准支持时才检验分岔点、振荡频率/振幅、双稳态阈值和恢复时间。不得从静态表达误差推导这些性质已通过。
4. **干预与外推**：留出扰动、组合、时间、context 分别报告，不能混成一个平均误差。未见扰动只有在 `InterventionSpec` 能生成新算子时才属于总述所述的机制性外推。
5. **跨层一致性**：在同一系统、同一干预和同一初始/边界条件下比较 CME（SSA）→CLE→ODE 的均值与涨落；低分子数区若 CLE/ODE 近似失败，应标近似适用域不足，而不是修改数据迎合极限关系。
6. **可识别性门控**：拟合前记录结构可识别性，拟合后报告后验与后验预测。只报告可识别参数组合；不可识别项保留为 `nonidentifiable_claims`，不得用窄后验或高置信网络分数替代可识别性证明。

---

## 7. 总述要求与工程补充的责任分界

### 7.1 总述明确要求保留的核心约束

1. 数据必须进入可数值模拟、可检验、可证伪的动力学框架，而非仅做黑盒状态映射（总述 §1）。
2. scRNA 快照是演化分布的切片，时间序列可进入含源 FPE/SDE；快照反演存在不可识别边界（§3.1、§7）。
3. 扰动是通道/参数的结构化修改，组合扰动是联合修改，未见扰动外推须先定义干预算子（§3.2）。
4. 蛋白/代谢、空间、群体读数分别连接分子物种与计量约束、反应–扩散 PDE、含源群体方程（§3.3）。
5. 观测模型显式化，计数采用 thinning 后的 Poisson/NB 似然；动力学约束回到物理状态空间（§4 R1）。
6. 已知结构不由 NN 取代；调控骨架、图掩码、drift/diffusion、守恒、正性和定性指纹均需进入约束或验证（§4 R2–R5）。
7. 基础模型只提供流形、对齐和先验；物理状态转移由受约束动力学承担（§4 R6）。

### 7.2 本文为工程实现新增的内容

1. `ObservationSpec`、`InterventionSpec` 的字段、条件必填关系、引用和版本管理。
2. 对原始计数、浓度、体积、单位、时间角色、batch/context、spot 支持域、谱系删失等作出的机器可校验定义。
3. 基因—蛋白多对多映射、调控边/反应通道分型、干预语义等级及组合顺序校验。
4. 各错误码/警告码、断言级拒绝策略、`ValidationRecord` 和 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED` 状态。
5. 各模态的具体 residual、PIT/校准、后验预测、空间阻断留出、数值收敛和混杂检查方案。
6. 对稳态 `Sv=0`、开放/生长系统、绝对增长和标记嵌套计数等适用条件作出的显式编译限制。
7. 观测内核/数据记录双身份、干预记录/执行指令分离、统一诊断载体、内容摘要、版本化持久化与随机重放契约。

这些工程补充的作用，是把总述的动力学立场转换为可执行的边界；它们不增加任何关于当前真实数据的观察事实，也不把候选模型假设升级为已验证的生物机制。
