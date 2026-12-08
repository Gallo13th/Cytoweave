# AIVC 软件契约：从声明到可核验结果

**状态：首轮软件契约审计记录，不是已实现的 API 或实测结论。** 2026-12 起的现行权威规范为[函数设计规则](../design/function-design-rules.md)与[数据结构规范](../design/data-structure-spec.md)；本文关于“按 RFC 8785 规范 JSON”的表述以数据结构规范 §5.3 的边界说明为准（实现不声称完整 RFC 8785 支持）。 本文将[核心设计 §§3–6](../design/constraint-system.md#L368-L665)的 Python 风格接口与[数据边界 §§2–6](../design/data-boundaries.md#L81-L426)的交换字段对齐。仅定义通用软件、数值与数据语义；测试对象是匿名标量、计数器和网格。本规范不提供现实干预设计。以下“必须”是对未来实现的验收要求；序列化、错误载体、轴顺序与新增构造函数是本文的工程决定。

## 1. 声明层：哪些对象属于谁

所有规格均不可变（含嵌套字段）；操作成功返回新对象，失败不留下半成品。`Id` 是非空、区分大小写的 UTF-8 NFC 字符串，引用用 `(kind,id)`；组合后的同一类型内唯一。数组总是携带命名轴及顺序，不接受隐式转置、按名字猜测合并或广播。数值量须有可解析的单位；无量纲写 `1`，未知不等于无量纲。显式单位转换只变单位，不改变离散/连续语义。

| 记录（设计名） | 必需内容与不变量 |
|---|---|
| `EntitySpec / VariableSpec / ParameterSpec` | 实体记录 `id,kind`；变量记录 `id,entity_id,role,owner,axes,shape,unit,domain`，每轴长度与坐标一致；标量形状 `[]`。动态变量有且仅有一个所有者。参数记录 `id,unit,domain,trainable`，可声明先验与上下文依赖，不含已绑定值。初值不是变量默认值。|
| `ReactionSpec / RegulationSpec` | 通道含 `id,reactants,products,rate_dag`；物项为变量 ID 到非负整数的稀疏映射。DAG 含有类型/单位的节点、依赖 ID 和唯一输出，无环。倾向标量单位为 `1/time`，有限非负，任何会跳出合法计数域的事件强度必须为零。调控只可接入明确的 `target_channel,target_node` 一次；未接入的信息仅作证据，不能改计量或重复修改速率。|
| `UnknownTermSpec / ModelBlock` | 未知项声明输入、输出、算子版本、掩码及满足硬约束的构造；无构造保证不能声称硬约束。块声明 `id,ports,variables,contributions,constraints,provenance`；端口含方向、语义、轴、单位、所有者。贡献带源 ID、类型和适用状态空间；同一来源的原生项与派生项不可重复计入；共享噪声显式登记噪声轴。|
| `ModelSpec` | 含块、连线、实体/变量/参数/通道、观测及约束声明、来源、固定 `state_order,channel_order`。按 ID 引用；派生矩阵不是可独立编辑的输入。不存在 `initial` 或可执行参数绑定。|
| `ConstraintSpec` | `id,kind,scope,stage,requires,semantics,tolerance,provenance,hardness` 全部必填；`hardness=HARD/SOFT/TEST`。HARD 提供结构证书或受支持的精确构造；SOFT 提供正的尺度、单位、权重、采样索引与归约；TEST 提供预注册阈值/统计判据，不进训练。检查硬保证的数值误差与保证本身分开。|
| `ApproximationRecord` | `id,source_model,source_level,target_level,assumptions,dropped_terms,validity_domain,tolerance`；跨尺度另需缩放、参数映射、单位及有效体积；截断另需边界行为与误差预算。派生项引用记录 ID。记录近似不等于授权静默降级 HARD；要改原问题语义须生成新规格。|

**观测的两个身份。** 模型可绑定模拟用 `ObservationKernel`：`id,state_refs,observed_axes,observed_unit,support,operator_ref,likelihood_ref,design_requirements`，无数据也可抽样。数据接入必须另有完整 `ObservationSpec`：使用[边界字段表](../design/data-boundaries.md#L85-L172)，含版本、`observation_id,dataset_ref`、实体映射、观测变量、状态、坐标、设计、算子、似然、断言及验证计划，并引用或解析出相同内核。`bind_observation` 接受两者的判别联合，不能将内核冒充可拟合数据。设计稿的 `id → observation_id`、`state_variables → state.variables` 是输入适配而非第二份数据；`state.dynamic_layers` 仍需提供。两种拼写同时给出时仅在规范化值相等时接受。`dataset_ref=None` 只能构造内核，不能通过数据就绪检查。

**干预记录与指令不同。** `InterventionSpec` 按[边界字段表](../design/data-boundaries.md#L175-L231)使用 `intervention_id`（内存 `id` 的唯一映射）、`kind,targets,mechanism,exposure,efficacy,context,combination,intended_claims,nonidentifiable_claims,spec_version`。`kind` 是观测设计类别，不决定执行阶段。执行指令是有判别字段 `stage=structure/override/event` 的补充对象，含记录引用、已解析的目标 ID、允许的算子、值及单位；事件额外含时间及顺序。`target_only` 只能作条件标签；未知组合顺序不能按有序指令执行；观测值绝不是可写靶点。

## 2. 生命周期：绑定一次，编译一次，按目的放行

| 操作（沿用 API 名，另标新增项） | 成功的后置条件；失败的边界 |
|---|---|
| `compose(blocks,port_bindings,renames,on_conflict="error") → ModelSpec` | 先显式改名、解析端口，再验证单位/轴/域/所有权及贡献来源；失败不返回模型。不同块对同一状态可有独立贡献，但不获得第二个所有者。`add_constraint`、`bind_observation` 只扩展各自声明表，重复 ID 拒绝。|
| `apply_structural_intervention(model,spec) → ModelSpec` | 只改已映射的声明节点，返回含父摘要及变更集的新版本；已有问题仍指向旧版本。|
| `bind_problem(model,parameter_bindings,initial,time_span,boundary,inputs,context,scheduled_events,approximations,output_grid) → ProblemSpec` **新增显式入口，对应设计图的 bind** | 问题只持有单个模型的不可变引用。逐项绑定全部必需参数；检查单位、域、初/边值、物理时间及输入覆盖区间。`apply_problem_override(problem,override_spec)` 仅替换指定问题字段后重验；无优先级的同靶点冲突拒绝。|
| `validate_model / validate_problem / validate_compilation(problem,backend,solver)` | 返回 `ValidationReport`，分别负责结构、具体实例、后端能力；后级包含或验证前级报告所针对的摘要。`strict=False` 只影响可选提示，绝不绕过硬错误。`validate_claims(model,observations,interventions,intended_claims)` 返回独立 `ClaimGateReport`，逐条标出是否允许进入检验、限制、证据缺口；允许检验不表示断言已通过。|
| `compile(problem,backend,solver,precision="float64") → CompiledProblem` | 必须通过模拟就绪检查；产物固定问题引用、能力及版本、精度、容差、事件计划、网格和近似清单。不能自动换成不同语义的求解器。求解器仅允许读取绑定值；运行时参数事件依计划更新的是运行副本。|
| `simulate(compiled,rng=None,ensemble_size=None,sensitivities=False) → SimulationResult` | 不接收临时初值/参数/干预。随机任务必需显式 RNG 算法、版本、种子/子流；集合大小为正整数，按成员 ID 分流，不随并行调度改变。灵敏度需能力声明和参数轴。结果标记 `trajectory/ensemble/density/field`，含产物摘要、时间与状态轴、单位、有效域、事件日志及诊断；密度同时含支撑/网格、积分权重及语义。|
| `observe(kernel,simulation,observation_context,rng) → ObservationSample`；`log_prob(kernel,observed_data,simulation) → LogProb` | 前者按抽样设计及独立观测随机流生成读数；后者校验数据规范与模拟摘要、轴/单位/掩码，以已声明的观测核计算条件或边际似然并标明哪一种，不推进动力学。`LogProb` 含贡献 ID、独立观测组索引、有效样本数、逐组值和总和；有相关性则使用联合组，不擅自拆独立项。|
| `evaluate_constraints(compiled,result,data=None) → ConstraintReport`；`objective(report,likelihood=None,regularizers=None) → ObjectiveReport` | 前者输出分块 `constraint_id,axes,unit,values,mask,scale,status,scope`，后者只聚合有效 SOFT：本配置用预声明权重乘无量纲平方和，加一次负对数似然和具名正则项，逐项可追溯。重复贡献 ID 拒绝；所需项缺失或全被遮蔽不得当零。HARD 失败使候选无效，TEST 不贡献梯度。|
| `fit(problem,data,parameters,inference_spec) → FitResult` | 先通过适用的模拟、观测及拟合就绪检查；`parameters` 是已声明可训练 ID 子集；固定项不更新。拟合返回候选绑定/样本、目标分解、收敛诊断、可识别组合及禁用断言，不改输入。能拟合不等于能唯一识别。|

`initial` 有且仅有一个匹配后端的标签，混合系统用 `JointInitial` 按互不冲突的块 ID 组合：`StateInitial(x0)`；`DAEInitial(x0,z0)` 满足代数及必要隐藏约束；`HistoryInitial(phi,event_memory0)` 覆盖 `[t0−max_delay,t0]`；`DensityInitial(values,support,measure)` 区分离散概率、连续概率密度、数密度；`FieldInitial(values,grid)` 与几何/边界一致。所有实际值有限。时间区间 `t0<t1`，输出网格严格递增且位于闭区间内。计划事件时间也在闭区间内，同一时刻不交换的事件必须显式唯一顺序；初值定义在 `t0` 事件之前，输出同刻取事件之后，事件日志记录左右极限；不得跨不连续点插值。缺覆盖、循环零时间事件或不支持同时事件时拒绝或终止并定位，不能跳过事件继续。

## 3. 数学 API：张量、支持域与后端能力

记 `N` 为所选有序状态分量数、`M` 为通道数、`K` 为噪声轴长，均取自规格而非数据形状猜测。下列 `theta,t,context,u` 在模型级调用是显式的局部求值环境；在 `compiled` 方法中是只读的已绑定值（含该时刻计划事件的效果）。旧接口若另传不同值，必须报错；参数扫描或拟合应派生新问题。不得在连续轨迹中调用计数倾向定义域上的整数求值来代替连续率律。

| 设计中的 API | 输入、结果与拒绝条件 |
|---|---|
| `state_change_matrix`、`propensities`、`rate_jacobian`、`scale_rate_law` | 前两者返回 `int[N,M]`（产物减反应物）和同列序的 `real[M]`。`rate_jacobian` 返回 `real[M,N]`，仅对已声明可微连续输入/延拓求偏导，不能把离散差分冒称导数。`scale_rate_law(rate_dag,omega,parameter_map)` 返回新 DAG，`omega>0` 且量纲、参数映射明确；调用方将映射登记至近似记录后才可跨层编译。|
| `jump_generator_apply / flow_generator_apply / diffusion_generator_apply` | 本地标量测试函数输出标量/时间；分别要求合法离散后继、梯度、Hessian。零强度跳项先跳过，不对非法后继调用函数。验证常数测试函数的保守部分为零。不同分量只有提升至同一状态且不重复来源才能相加。|
| `history_generator_apply`、`nonlocal_generator_apply`、`nonlocal_adjoint_apply` | 第一项要求历史及事件内存；第二项作用于测试函数返回当前状态的变化率；第三项作用于测度/密度返回同支撑的带符号变化率。核明确积分测度与质量约定，以离散加权配对的伴随等式验收；不默认含源核保质量。|
| `drift / noise_matrix / diffusion`、`stratonovich_to_ito`、`brownian_increment` | 输出 `b[N],G[N,K],D[N,N]`，`D=G Gᵀ` 表示单位时间协方差，不含 FPE 的 `1/2`；共用噪声要对齐同一噪声轴保留交叉项。转换函数仅接受已声明 Stratonovich 的漂移与可微噪声系数，输出标为 Itô；不得重复转换。`brownian_increment(dt,rng)` 为单噪声增量，`dt≥0`，方差 `dt`，向量版本须声明 K 与子流。|
| `algebraic_residual`、`field_evolution`、`boundary_residual` | 分别返回代数方程轴的残差、同场轴/每时间的演化、边界面/配对及分量轴的残差。弱/强形式、面积、法向与正负号随网格声明，区分物质通量、概率流及周期配对。缺边界时不冒充零通量。|
| `equilibria / jacobian_at / stability / bifurcation_scan` | 限支持的自治确定性问题或显式静止参数切片；输出根与残差、状态 Jacobian、谱与分类、分支与参数轴/收敛记录。不把初猜漏解说成唯一根；非双曲点或时延谱不支持时返回未决而非“稳定”。|
| `cross_scale_check / identifiability_report / posterior_predictive_check` | 分别返回跨尺度统计误差及预注册容差、指定设计/参数化下的可识别组合与限制、按留出设计分组的后验预测记录。均绑定数据/规格摘要；局部秩不能证明全局唯一；未收敛或无数据不能写通过。|

标准库的名字是**构造器/评估器，不是硬度推断器**：`mass_action_channels` 构造合法计数通道；`linear_conservation` 同时检查跳变、其他连续贡献、边界和事件是否保持声明量；`positivity` 分别验证计数域与连续演化；`probability_normalization` 仅适用于概率律。`ode_residual/cme_residual/fpe_number_density_residual/fpe_probability_residual` 只接受匹配的演化与测度；`algebraic_balance/steady_flux_balance/boundary_flux/history_consistency` 需分别提供代数块/稳态假设/空间边界/历史。`count_likelihood` 路由至 `log_prob` 而非 SOFT；`moment_statistics/qualitative_fingerprint/cross_scale_limit` 返回带误差与前提的统计或测试记录。约束构造后 `hardness` 固定，不从权重反推。

**拒绝矩阵。** 齐次直接 SSA 拒绝持续含时倾向与未实现的延迟队列；零总强度只有在不存在未来激活时才是吸收态。连续原生漂移不提供精确 CME。截断 CME 若存在流出，必须有显式外流/吸收记账和误差预算，不能重归一冒充原概率守恒。无域保持保证的 CLE 不能承诺逐路径非负；越界时按声明策略终止或执行**另有记录**的近似。数密度积分是总量，不强制为一；仅在总量正时才可构造归一化密度，其源项按商法则并计入边界流；抽样快照还必须施加选择和观测核。

## 4. 持久化与重放（交换配置 v1）

- 顶层信封 `{schema_version:"1.0.0",kind,payload}`。持久化 `ModelSpec/ProblemSpec`、边界记录及结果清单；`CompiledProblem` 只存编译配方与能力指纹，不反序列化本机代码。外部文件/数据用 `{uri,sha256,media_type}` 引用；摘要为内容字节的 SHA-256 小写十六进制，读取时校验，不以 URI 当版本。算子/历史/输入用注册 ID、版本、实现摘要与有类型参数或纯数据 DAG 表示；不接受源代码、闭包、pickle 或要求加载时执行的表达式。
- 信封按 RFC 8785 规范 JSON 编码为 UTF-8 后计算 SHA-256（摘要存于外部清单，不自我哈希）；预先拒绝重复键、非 NFC 字符串、非有限数。整数字面量限安全整数范围，超限用带 dtype 的摘要数组；大张量用外部引用并固定 dtype、字节序、形状、命名轴、坐标及内存次序。键排序不排序数组：状态/通道/事件/分支顺序均有语义；集合字段在规范化前按 ID 排序。数学上的零概率可返回具标签 `neg_infinity` 的对数值，不能序列化 JSON `-Infinity`，也不能代替非法观测的报错。
- 边界表中的可空占位并非数据：必填且不适用用 `{status:"not_applicable",reason}`，适用但未知用 `{status:"unknown",reason}` 并执行相应门禁；不能以 `null` 通过必填校验。缺测数组用独立布尔掩码与缺测原因；不把零、NaN 当缺测。未知主版本/算子拒绝；本配置只接受有注册模式的版本，迁移须生成新信封并保留原摘要与迁移器版本。未识别字段不得静默删除后再算摘要。
- 编译缓存键覆盖问题摘要、后端/求解器/算子指纹、精度、容差与数值设置。随机结果重放还需记录 RNG 算法/版本/种子/子流、集合大小、平台及依赖版本。重放保证相同语义与预注册数值容差；不承诺跨硬件逐位相等。验收：`decode(encode(spec))` 保持轴、单位、引用、事件顺序及规范摘要；更换绑定值应使问题/编译键变化而不改模型摘要。

## 5. 错误及断言边界

验证函数始终返回报告；构造、编译、模拟等值返回函数失败时统一抛 `ContractError(report)`（不支持异常的绑定使用等价错误分支）。`Diagnostic={code,severity,stage,path,object_ref,expected,actual,blocking_scope,claim_ids,remedy}`，`path` 用 JSON Pointer，`actual` 只给最小必要摘要。`blocking_scope` 是 `schema/model/problem/compile/run/fit/claim` 之一；针对个别断言时不得阻断无关正演。多错误按阶段、路径、代码稳定排序；有阻断错误不得发“可用”产物。运行失败仅可附带标有终止时间的诊断前缀，不得被下游当成功的完整轨迹。

使用[原错误目录](../design/data-boundaries.md#L343-L390)，例如 `E-UNIT-001`：无体积的计数→浓度；`E-OBS-001`：连续校正值进计数似然；`E-TIME-001/002`：以排序充时间/无依据跨截面配对；`E-GROWTH-001`：仅比例识别绝对总量变化；`E-LATENT-001`：无物理解码器却声称物理约束；`E-INT-001`：标签代替机制映射。另建议 `E-CAP-001`（后端能力不足）、`E-EVENT-001`（同时写入冲突）、`E-REF-001`（内容摘要不符）、`E-NUM-001`（非有限值或求解失败）；它们不是原目录已有代码。

| 例：同一匿名计数器的请求 | 必须观察到的行为（验收预期，非运行结果） |
|---|---|
| 无数据，给定合法初值、参数和模拟网格 | `simulate_ready=true`；数据拟合/数据支持的识别未就绪；不能产出后验检验 PASS。|
| 仅有单时刻读数，同时请求分布拟合和唯一速率 | 若观测模型合格可放行分布拟合；只拒绝唯一速率断言，记录 `E-CLAIM-001` 与断言 ID。|
| 同一时刻两事件均写同一变量，未指定顺序 | `validate_problem` 定位两事件并报 `E-EVENT-001`；不得按哈希表迭代顺序运行。|
| 数据及断言合法，但网格加密后误差仍未收敛 | 该检验记 `NUMERICALLY_UNRESOLVED` 并撤回依赖断言，不判原始数据坏。|

`ValidationReport` 的编译决策是 `COMPILED/COMPILED_WITH_WARNINGS/REJECTED`（仅在编译阶段使用）；`ValidationRecord.tests[].status` 才使用 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED`。有前提且达到容差才是 PASS；有前提且数值可信但不满足判据是 FAIL；缺必要证据是 NOT_TESTABLE。每项记录预定阈值、单位/尺度、离散精度、适用范围及受影响断言。警告可保留候选模型并限制结论，不能转化成成功证据。
