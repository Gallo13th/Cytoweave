from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace(text, label, old, new):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'{label}: expected 1 match, got {count}')
    return text.replace(old, new)


def replace_section(text, start_marker, end_marker, new_section):
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[:start] + new_section + text[end:]


main_path = ROOT / 'AIVC可组装约束系统_数学与函数设计.md'
main = main_path.read_text()
main = replace(main, 'version', '> 版本：设计稿 v0.1  ', '> 版本：设计稿 v0.2（已按数学基础与软件契约审计修正）  ')
main = replace(main, 'main mass action constant', r'''其中 \(c_j\) 是反应常数，\(h_j\) 是反应物组合数。该形式比连续近似 \(c_j\prod_iX_i^{m_{ji}}\) 更基本；后者只在相应大分子数条件下使用。''', r'''其中 \(c_j\) 是精确组合率的反应常数，\(h_j\) 是反应物组合数。大分子数下 \(\binom{X_i}{m}=X_i^m/m!+O(X_i^{m-1})\)，故幂律近似应写为
\[
a_j(X)\approx\widetilde c_j\prod_iX_i^{m_{ji}},\qquad
\widetilde c_j=\frac{c_j}{\prod_i m_{ji}!}.
\]
若教材或外部模块在两层沿用同一常数名，接口必须记录其重新定义；不得把精确组合率的常数值原样搬到幂律。''')
main = replace(main, 'module contributions', '''每个 `ModelBlock` 包含：内部变量、公开端口、反应/漂移/扩散/代数/边界贡献、约束和来源。组合写为''', '''每个 `ModelBlock` 包含：块 ID、内部变量、公开端口、反应/漂移/扩散/代数/边界贡献、约束和来源。端口声明方向、语义、命名轴、单位与所有者；每项贡献声明源 ID、类型和适用状态空间。派生贡献必须引用 `ApproximationRecord`，同一来源的原生项与派生项不得重复进入；共享噪声必须登记共同噪声轴及交叉协方差。组合写为''')
main = replace(main, 'compose ownership', '''2. 同一物理量没有多个未声明的所有者；
3. 共享反应不会被重复添加；
4. 组合后的状态改变矩阵、倾向函数和边界条件定义域相容；
5. 所需的时间、空间、历史、体积和上下文均已提供。''', '''2. 同一动态变量有且仅有一个所有者；多个块可以贡献其变化率，但不能获得第二个所有权；
3. 共享反应不会被重复添加，派生项与原生项不会重复计数；
4. 组合后的状态改变矩阵、倾向函数和边界条件定义域相容，状态轴与通道轴顺序固定；
5. 所需的时间、空间、历史、体积和上下文均已提供；
6. 共享噪声按相同噪声轴对齐，独立噪声才拼接通道，禁止直接把两个噪声矩阵相加。''')
main = replace(main, 'constraint hardness details', '''`HARD` 不能被优化器静默降级为 `SOFT`。无法执行硬约束时，编译器必须报错或要求用户选择显式近似。结构保持的参数化不改变动力学；数值截断、裁剪、重归一化或一般投影可能改变过程，只能作为带 `ApproximationRecord` 的近似，并报告越界率或质量平衡误差，不能冒充原模型的硬保证。数据似然由独立的数据目标进入，不在 `SOFT` 平方残差中重复计算。''', '''`HARD` 不能被优化器静默降级为 `SOFT`，且必须提供结构证书或受支持的精确构造；没有构造保证时不能仅凭标签宣称硬约束。无法执行硬约束时，编译器必须报错或要求用户选择显式近似。结构保持的参数化不改变动力学；数值截断、裁剪、重归一化或一般投影可能改变过程，只能作为带 `ApproximationRecord` 的新问题语义，并报告越界率或质量平衡误差，不能冒充原模型的硬保证。`SOFT` 必须给出正尺度、单位、预声明权重、采样索引和归约；`TEST` 必须预注册阈值或统计判据且不进入训练。检查硬保证的数值误差与保证本身分开。数据似然由独立的数据目标进入，不在 `SOFT` 平方残差中重复计算。''')
main = replace(main, 'objective formula', r'''其中 \(r_k\) 是向量/场残差，\(\mathcal I_k\) 是位置、时间、变量和单位等索引，\(\mathcal M_k\) 是诊断元数据。软目标才进一步写为

\[
\mathcal L=\sum_k w_k\left\|N_k r_k\right\|^2_{2,\mathrm{mask}}
+\lambda_{\mathrm{data}}\mathcal L_{\mathrm{data}}
+\lambda_{\mathrm{reg}}\mathcal L_{\mathrm{reg}},
\]

其中 \(N_k\) 是显式的尺度归一，不允许用无量纲大数掩盖单位错误。''', r'''其中 \(r_k\) 是向量/场残差，\(\mathcal I_k\) 是命名轴、位置、时间、变量和单位等索引，\(\mathcal M_k\) 包含掩码、尺度和诊断元数据。只有有效 `SOFT` 块进入平方残差，目标函数写为

\[
\mathcal L=\sum_{k\in\mathrm{SOFT}} w_k\left\|N_k r_k\right\|^2_{2,\mathrm{mask}}
-\log p(Y\mid\mathcal P)+\sum_r\lambda_r\mathcal L_r ,
\]

其中 \(w_k>0\)，\(N_k\) 是显式的尺度归一；对数似然而非任意 \(\mathcal L_{\mathrm{data}}\) 只进入一次，正则项逐项具名。`HARD` 失败使候选无效，`TEST` 不贡献梯度；所需项缺失或全被遮蔽不得当成零。''')
main = replace(main, 'constraint required hardness', '''- `provenance`：来自教材公式、先验知识、数据假设还是工程近似。''', '''- `provenance`：来自教材公式、先验知识、数据假设还是工程近似；
- `hardness`：`HARD / SOFT / TEST`，无默认值，构造后固定，不从权重反推。

上述字段全部必填。`SOFT` 还须给出正权重、尺度、单位、采样索引与归约；`TEST` 还须给出预注册阈值、统计判据和受影响断言。''')
main = replace(main, 'joint initial', r'''分别对应模型、已赋值参数、联合初值、时间区间、边界、外源输入、上下文、计划事件、显式近似和输出网格。联合初值 \(\iota_0\) 是以下类型之一或可兼容组合：`StateInitial(x0)`、`DAEInitial(x0,z0)`、`HistoryInitial(phi,event_memory0)`、`DensityInitial(P0/n0,support)`、`FieldInitial(u0,grid)`；不允许用单个 `x0` 代替这些不同语义。''', r'''分别对应模型、已赋值参数、联合初值、时间区间、边界、外源输入、上下文、计划事件、显式近似和输出网格。初值必须有且仅有一个匹配后端的判别标签：`StateInitial(x0)`、`DAEInitial(x0,z0)`、`HistoryInitial(phi,event_memory0)`、`DensityInitial(values,support,measure)`、`FieldInitial(values,grid)`；混合系统用 `JointInitial` 按互不冲突的块 ID 组合，不允许用单个 `x0` 代替这些不同语义。历史覆盖 \([t_0-\tau_{\max},t_0]\)，密度测度区分离散概率、连续概率密度和数密度，所有实际值有限。''')
main = replace(main, 'problem event timing', '''初值、参数绑定和输入只存在于 `ProblemSpec`，`ModelSpec` 中不再保存可执行的 `value/initial` 字段。结构/速率通道干预属于 `ModelSpec`；运行期只允许问题中预先声明的 `ScheduledEvent`，不得在 `simulate` 时再次施加任意结构干预。''', '''初值、参数绑定和输入只存在于 `ProblemSpec`，`ModelSpec` 中不再保存可执行的 `value/initial` 字段。结构/速率通道干预属于 `ModelSpec`；运行期只允许问题中预先声明的 `ScheduledEvent`，不得在 `simulate` 时再次施加任意结构干预。时间区间满足 \(t_0<t_1\)，输出网格严格递增且位于闭区间；事件时间也在闭区间内，同一时刻不交换的事件必须显式唯一排序。初值定义在 \(t_0\) 事件之前，同刻输出取事件之后，日志保留左右极限；不得跨不连续点插值。缺覆盖、循环零时间事件或不支持同时事件时必须拒绝或终止并定位，不能跳过事件继续。''')

new_section5 = r'''## 5. 通用函数与数据结构

以下使用 Python 风格签名描述语义，不限定最终实现语言。本节是**建议契约**，不是已实现 API 的声明。

### 5.1 公共序列化前提与声明对象

所有规格深不可变；操作成功返回新对象，失败不留下半成品。`Id` 是非空、区分大小写的 UTF-8 NFC 字符串，引用采用 `(kind,id)`，组合后的同一类型内唯一。数组总是携带命名轴及顺序，不接受隐式转置、按名字猜测合并或广播。数值量须有可解析单位，无量纲写 `1`，未知不等于无量纲；显式单位转换不改变离散/连续语义。

```python
EntitySpec(
    id, kind, name=None, compartment=None, metadata={}, provenance=[]
)

VariableSpec(
    id, entity_id, role, owner, axes, shape, unit, domain,
    coordinates=None
)

ParameterSpec(
    id, unit, domain, trainable=False, bounds=None, prior=None,
    context_dependence=None
)

ReactionSpec(
    id, reactants, products, rate_dag,
    compartment=None, reversible_group=None,
    delay=None, evidence=None, provenance=[]
)

RegulationSpec(
    id, source_variable, target_channel, target_node,
    function, sign=None, delay=None, evidence=None
)

UnknownTermSpec(
    id, function, inputs, outputs, operator_version,
    topology_mask=None, projection=None, value_transform=None,
    regularization=None, hard_constraint_certificate=None
)

ModelBlock(
    id, ports, variables, contributions, constraints, provenance
)

ModelSpec(
    blocks, port_bindings, entities, variables, parameters, channels,
    observations, interventions, constraints, provenance,
    state_order, channel_order
)

ApproximationRecord(
    id, source_model, source_level, target_level,
    assumptions, dropped_terms, validity_domain, tolerance,
    scaling=None, rate_parameter_map=None, units=None, volume=None,
    truncation_boundary=None, error_budget=None
)

ObservationKernel(
    id, state_refs, observed_axes, observed_unit, support,
    operator_ref, likelihood_ref, design_requirements
)

ObservationSpec(
    spec_version, observation_id, modality, dataset_ref, entity_map,
    observed_variables, state, coordinates, design, observation_operator,
    likelihood, intended_claims, identifiability, validation
)

InterventionSpec(
    spec_version, intervention_id, kind, targets, mechanism, exposure,
    efficacy, context, combination, intended_claims, nonidentifiable_claims
)

InterventionDirective(
    stage, spec_ref, resolved_targets, operator, value=None, unit=None,
    time=None, order=None
)

ConstraintSpec(
    id, kind, scope, stage, requires, semantics,
    tolerance, provenance, hardness
)

ProblemSpec(
    model, parameter_bindings, initial, time_span, boundary,
    inputs, context, scheduled_events, approximations, output_grid
)
```

`reactants/products` 是变量 ID 到非负整数的稀疏映射，决定 \(\nu_j\)；唯一速率表达式 DAG 含有类型和单位节点、依赖 ID 及唯一输出且必须无环。倾向标量单位为 `1/time`，有限非负，任何会跳出合法计数域的事件强度必须为零。`RegulationSpec.target_node` 将调控函数接入 DAG 的确定位置一次；未接入的信息只能作为证据。派生矩阵不是可独立编辑的输入。

**观测具有两个身份。** `ObservationKernel` 是无数据也可抽样的模拟内核；可拟合数据必须另有完整 `ObservationSpec`，并引用或解析出同一内核。`bind_observation` 接受两者的判别联合，不能把内核冒充数据。旧字段 `id → observation_id`、`state_variables → state.variables` 只是输入适配，不生成第二份数据；`state.dynamic_layers` 仍必填，两种拼写同时出现时只在规范化值相等时接受。`dataset_ref=None` 只能构造内核，不能通过数据就绪检查。

**干预记录与执行指令不同。** `InterventionSpec.kind` 是观测设计类别，不决定执行阶段。`InterventionDirective.stage=structure/override/event` 才决定作用阶段，并含记录引用、已解析目标 ID、允许的算子、值及单位；事件还含时间和顺序。`target_only` 只能作为条件标签，未知组合顺序不能按有序指令执行，观测值绝不是可写靶点。

### 5.2 组装、绑定与编译生命周期

```python
compose(blocks, port_bindings=[], renames={}, on_conflict="error") -> ModelSpec
add_constraint(model, constraint) -> ModelSpec
bind_observation(model, kernel_or_observation_spec) -> ModelSpec
apply_structural_intervention(model, directive) -> ModelSpec

bind_problem(
    model, parameter_bindings, initial, time_span, boundary, inputs,
    context, scheduled_events, approximations, output_grid
) -> ProblemSpec
apply_problem_override(problem, override_directive) -> ProblemSpec

validate_model(model, strict=True) -> ValidationReport
validate_problem(problem, strict=True) -> ValidationReport
validate_compilation(problem, backend, solver) -> ValidationReport
validate_claims(model, observations, interventions, intended_claims) -> ClaimGateReport

compile(problem, backend, solver, precision="float64") -> CompiledProblem
```

`compose` 先显式改名、解析端口，再验证单位、轴、域、所有权及贡献来源；重复 ID 和冲突默认拒绝。`apply_structural_intervention` 只改已映射声明节点，返回含父摘要及变更集的新版本，已有问题仍指向旧版本。`bind_problem` 逐项绑定全部必需参数并检查单位、域、初/边值、物理时间及输入覆盖；`apply_problem_override` 只替换指定字段后重验，无优先级的同靶点冲突拒绝。

`strict=False` 只影响可选提示，绝不绕过硬错误。后级验证包含或重验前级报告所针对的摘要。`validate_claims` 逐条给出是否允许进入检验、限制和证据缺口；允许检验不等于断言已经通过。`compile` 必须通过模拟就绪检查，产物固定问题引用、后端/求解器/算子能力与版本、精度、容差、事件计划、网格和近似清单；不能自动换成不同语义的求解器。求解器只读绑定值，参数事件只更新运行副本。

### 5.3 核心数学函数与张量契约

记 \(N,M,K\) 分别为固定顺序的状态分量数、通道数和噪声轴长，均取自规格而非数据形状。模型级函数中的 `theta,t,context,u` 是显式局部求值环境；`compiled` 方法只读已绑定值及当前计划事件效果，若另传不同值必须报错。参数扫描或拟合应派生新问题；连续轨迹不得通过计数倾向的整数求值代替已声明的连续速率律。

```python
state_change_matrix(model) -> int[N, M]
propensities(model, x, theta, t, context, u=None) -> real[M]
rate_jacobian(model, x, theta, t, ...) -> real[M, N]
scale_rate_law(rate_dag, omega, parameter_map) -> RateDAG

jump_generator_apply(model, phi, x, theta, t, ...) -> scalar
flow_generator_apply(model, phi, x, theta, t, ...) -> scalar
diffusion_generator_apply(model, phi, x, theta, t, ...) -> scalar
history_generator_apply(model, phi, history, event_memory, ...) -> scalar
nonlocal_generator_apply(model, phi, state, kernel, ...) -> state_rate
nonlocal_adjoint_apply(model, distribution, kernel, ...) -> signed_measure_rate

drift(compiled, x, theta, t, history=None, context=None) -> real[N]
noise_matrix(compiled, x, theta, t, ...) -> real[N, K]
diffusion(compiled, x, theta, t, ...) -> real[N, N]
stratonovich_to_ito(drift, G, jacobian_G) -> drift_ito
brownian_increment(dt, rng) -> scalar_dW
algebraic_residual(compiled, x, z, theta, t, ...) -> algebraic_axes
field_evolution(compiled, field, grid, boundary, theta, t, ...) -> field_rate
boundary_residual(compiled, field, t, ...) -> boundary_axes
```

`rate_jacobian` 只对已声明可微的连续输入或延拓求偏导，不能把离散差分冒称导数；`scale_rate_law` 要求 \(\Omega>0\)、量纲与参数映射明确，并先登记近似记录才允许跨层编译。局部跳变、连续流和扩散生成元分别要求合法离散后继、梯度和 Hessian；零强度跳项先跳过，不对非法后继调用测试函数，常数测试函数的保守部分应为零。

非局部核必须声明积分测度与质量约定，以离散加权配对的伴随等式验收，不默认含源核保质量。\(D=GG^\top\) 是单位时间协方差，不含 FPE 的 \(1/2\)；共用噪声必须保留交叉项。Stratonovich 转换只接受已声明解释及可微噪声系数，输出标为 Itô，禁止重复转换。`brownian_increment` 要求 `dt>=0`、均值为 0、方差为 `dt`；向量版还须声明 \(K\) 和子流。边界函数须随网格声明弱/强形式、面积、法向和符号，区分物质通量、概率流及周期配对，缺边界不能冒充零通量。

### 5.4 模拟、观测、约束与推断

```python
simulate(compiled, rng=None, ensemble_size=None, sensitivities=False) -> SimulationResult
observe(kernel, simulation, observation_context, rng) -> ObservationSample
log_prob(kernel, observed_data, simulation) -> LogProb

evaluate_constraints(compiled, result, data=None) -> ConstraintReport
objective(constraint_report, likelihood=None, regularizers=None) -> ObjectiveReport
fit(problem, data, parameters, inference_spec) -> FitResult
```

`CompiledProblem` 唯一持有初值、时间区间、求解器、计划事件和输出网格；`simulate` 不接收临时初值、参数或干预。随机任务必须显式记录 RNG 算法、版本、种子/子流；集合大小为正整数，按成员 ID 分流且不随并行调度改变。灵敏度需要能力声明和参数轴。结果标记 `trajectory/ensemble/density/field`，含产物摘要、时间与状态轴、单位、有效域、事件日志和诊断；密度另含支撑/网格、积分权重和语义。

`observe` 使用独立观测随机流；`log_prob` 校验数据规范、模拟摘要、轴、单位和掩码，并标明条件或边际似然，不推进动力学。`LogProb` 含贡献 ID、独立观测组索引、有效样本数、逐组值和总和；有相关性时使用联合组，不擅自拆成独立项。`ConstraintReport` 分块输出 `constraint_id,axes,unit,values,mask,scale,status,scope`；重复贡献 ID 拒绝。`fit` 先通过模拟、观测和拟合就绪检查，`parameters` 只能是已声明可训练 ID 子集，固定项不更新；返回候选绑定/样本、目标分解、收敛诊断、可识别组合及禁用断言，不改输入。能拟合不等于能唯一识别。

### 5.5 定性分析与验证

```python
equilibria(compiled, parameter_slice, initial_guesses) -> EquilibriumSet
jacobian_at(compiled, equilibrium, parameters) -> Matrix
stability(compiled, equilibrium, parameters) -> StabilityReport
bifurcation_scan(compiled, parameter_axis, continuation_spec) -> BifurcationResult
cross_scale_check(reaction_model, omega_grid, test_spec) -> ConsistencyReport
identifiability_report(problem, data_spec, method="rank") -> IdentifiabilityReport
posterior_predictive_check(fit_result, checks) -> ValidationReport
```

这些函数限用于支持的自治确定性问题或显式静止参数切片，输出根与残差、状态 Jacobian、谱与分类、分支与参数轴及收敛记录。初猜未找到的解不能反证唯一性；非双曲点或不支持的时延谱返回未决而非“稳定”。跨尺度报告包含统计误差与预注册容差；局部秩不能证明全局唯一；未收敛或无数据不能写通过。所有报告绑定数据和规格摘要。

### 5.6 持久化、缓存与随机重放

交换配置 v1 采用顶层信封 `{schema_version:"1.0.0",kind,payload}`。持久化 `ModelSpec/ProblemSpec`、边界记录及结果清单；`CompiledProblem` 只存编译配方与能力指纹，不反序列化本机代码。外部文件/数据使用 `{uri,sha256,media_type}`，读取时校验内容字节 SHA-256；算子、历史和输入使用注册 ID、版本、实现摘要及有类型参数或纯数据 DAG，不接受源代码、闭包、pickle 或加载时执行表达式。

信封按 RFC 8785 规范 JSON 编码为 UTF-8 后计算 SHA-256，摘要存于外部清单而不自我哈希。预先拒绝重复键、非 NFC 字符串和非有限数；整数字面量限安全整数范围，大张量用外部引用并固定 dtype、字节序、形状、命名轴、坐标和内存次序。键排序不排序数组，集合字段在规范化前按 ID 排序。数学零概率的对数值用具标签 `neg_infinity` 表达，不能序列化为 JSON `-Infinity`，也不能代替非法观测报错。

必填且不适用用 `{status:"not_applicable",reason}`，适用但未知用 `{status:"unknown",reason}` 并执行门禁；`null` 不能通过必填校验。缺测数组使用独立布尔掩码和缺测原因，不把零或 NaN 当缺测。未知主版本/算子拒绝，迁移生成新信封并保留原摘要和迁移器版本；未识别字段不得静默删除后再算摘要。

编译缓存键覆盖问题摘要、后端/求解器/算子指纹、精度、容差和数值设置。随机重放还记录 RNG 算法/版本/种子/子流、集合大小、平台及依赖版本。重放保证相同语义与预注册数值容差，不承诺跨硬件逐位相等。最低验收为 `decode(encode(spec))` 保持轴、单位、引用、事件顺序及规范摘要；更换绑定值改变问题/编译键而不改变模型摘要。

### 5.7 错误载体与决策状态

验证函数始终返回报告；构造、编译、模拟等值返回函数失败时统一抛出 `ContractError(report)`，不支持异常的绑定使用等价错误分支。诊断为

```python
Diagnostic(
    code, severity, stage, path, object_ref, expected, actual,
    blocking_scope, claim_ids, remedy
)
```

其中 `path` 使用 JSON Pointer，`actual` 只含最小必要摘要，`blocking_scope` 为 `schema/model/problem/compile/run/fit/claim` 之一。针对个别断言时不得阻断无关正演。多错误按阶段、路径、代码稳定排序；有阻断错误不得发“可用”产物。运行失败只能附带标有终止时间的诊断前缀，不得被下游当成成功完整轨迹。

编译决策仅使用 `COMPILED/COMPILED_WITH_WARNINGS/REJECTED`；检验项状态使用 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED`。有前提且达到容差才是 `PASS`；数值可信但不满足判据是 `FAIL`；缺必要证据是 `NOT_TESTABLE`。每项记录预定阈值、单位/尺度、离散精度、适用范围和受影响断言。警告可保留候选并限制结论，不能转化成成功证据。

'''
main = replace_section(main, '## 5. 通用函数与数据结构', '\n---\n\n## 6.', new_section5)
main = replace(main, 'standard constructor semantics', '''| `mass_action_channels` | \(a_j=c_jh_j\) | 硬结构 |
| `linear_conservation(C)` | \(CS=0,\ Cx=Cx_0\) | 编译检查＋硬约束 |
| `positivity` | \(x\ge0,\ a_j\ge0\) | 计数/速率硬结构；连续近似需另行保证或检查 |''', '''| `mass_action_channels` | \(a_j=c_jh_j\) | 构造合法计数通道，不从名称推断其他约束硬度 |
| `linear_conservation(C)` | \(CS=0,\ Cx=Cx_0\) | 同时检查跳变、连续贡献、边界和事件；通过后才有硬保证 |
| `positivity` | \(x\ge0,\ a_j\ge0\) | 分别验证计数域和连续演化，不混淆二者 |''')
main = replace(main, 'count likelihood routing', '''| `count_likelihood` | 泊松/负二项/thinning | 数据似然而非 MSE |''', '''| `count_likelihood` | 泊松/负二项/thinning | 路由至 `log_prob`，不进入 `SOFT` 或裸 MSE |''')
main = replace(main, 'rejection additions', '''以下情况默认硬失败：把伪时序冒充真实时间；无体积却要求计数↔浓度跨层；对无空间区域的模型施加边界残差；要求从单次快照唯一恢复 drift、diffusion 与增殖；把 \(Sv=0\) 强加到非稳态；组合干预修改同一参数但未声明冲突规则。''', '''以下情况默认硬失败：把伪时序冒充真实时间；无体积却要求计数↔浓度跨层；对无空间区域的模型施加边界残差；要求从单次快照唯一恢复 drift、diffusion 与增殖；把 \(Sv=0\) 强加到非稳态；组合干预修改同一参数但未声明冲突规则。连续原生漂移不得提供“精确 CME”；截断 CME 若有外流，必须有显式外流/吸收记账与误差预算，不能重归一冒充原概率守恒；无域保持保证的 CLE 越界时只能终止或执行另有记录的近似。''')
main = replace(main, 'audit regression tests', '''| 非恒等观测核 | 先演化物理律，再施加观测核与抽样设计 | 把 FPE 当作观测噪声模型 |''', '''| 非恒等观测核 | 先演化物理律，再施加观测核与抽样设计 | 把 FPE 当作观测噪声模型 |
| 零增量 CME 事件与两态链 | 自事件流入流出相消；两态链回归精确解 | 对角损失重复扣除或截断后误归一 |
| Lomb 扫描 \(z=\ln10,M=2\) | 全扫描假警概率 0.19 反解回 \(\ln10\) | 把单频显著性误作全局输入 |
| PER／TIM 抽象 Jacobian | 上右项为 \(+f'\)，迹与行列式符号正确 | 翻错反馈符号并误判鞍点 |
| 标量时滞首个非零频边界 | \(a=\omega\cot\omega,b=-\omega/\sin\omega\)，零根另列 | 在可去奇点除零或漏掉分支 |
| 多噪声 \(dX=dW_1,dY=X\,dW_2\) | 不用对角格式宣称一般强一阶，报告遗漏方差 | 把零均值交叉项当成路径可略 |
| Box–Muller，\(\Delta t=1/4\) | 正确标准正态变换给出增量方差 1/4 | 少因子 2 但仅凭零均值误判通过 |''')
main_path.write_text(main)
print('主设计文档契约修正完成')

# 数据边界文档与主契约同步。
data_path = ROOT / 'AIVC数据边界约束.md'
data = data_path.read_text()
data = replace(data, 'data common conventions', '''通用状态与记号均为工程化约定：真实分子状态记为 `X`，观测计数记为 `Y`，浓度记为 `C`，物理时间为 `t`，空间坐标为 `r`，基础模型表示为 `z`。观测值与真实状态不得共用同一变量名。''', '''通用状态与记号均为工程化约定：真实分子状态记为 `X`，观测计数记为 `Y`，浓度记为 `C`，物理时间为 `t`，空间坐标为 `r`，基础模型表示为 `z`。观测值与真实状态不得共用同一变量名。

**【工程】公共交换约定**：所有规格深不可变；ID 为非空、区分大小写的 UTF-8 NFC 字符串，引用带 `(kind,id)`。数组必须携带命名轴、固定顺序、形状、坐标和独立缺测掩码，禁止隐式转置、广播或按名称猜测合并。数值单位必须可解析，无量纲写 `1`。外部 `*_ref` 若指向内容，必须能解析为 `{uri,sha256,media_type}` 或注册算子的版本化引用；读取时校验摘要。字段表中的 `|null` 只是内部可选类型示意，持久化必填项的不适用/未知必须分别使用 `{status:"not_applicable",reason}` 和 `{status:"unknown",reason}`，不能以 `null` 通过校验。''')
data = replace(data, 'observation dual identity', '''**【工程】** 以下字段为所有观测规范的公共骨架。`required` 表示必须存在；不适用时使用显式 `not_applicable` 和 `reason`，不得用缺失、空字符串或任意 `null` 混过校验。实际矩阵、坐标和参数可由 `*_ref` 指向，本文不创建这些数据。''', '''**【工程】** 以下字段为所有观测规范的公共骨架。`required` 表示必须存在；不适用时使用显式 `not_applicable` 和 `reason`，不得用缺失、空字符串或任意 `null` 混过校验。实际矩阵、坐标和参数可由 `*_ref` 指向，本文不创建这些数据。

观测分为两个身份：`ObservationKernel` 是无数据也可用于模拟抽样的内核，包含 `id,state_refs,observed_axes,observed_unit,support,operator_ref,likelihood_ref,design_requirements`；本节的 `ObservationSpec` 是数据接入记录，必须引用或解析出同一内核。`bind_observation` 接受两者的判别联合。旧设计字段 `id/state_variables` 只能适配为 `observation_id/state.variables`，`state.dynamic_layers` 不可省略；若新旧字段同时出现，只有规范化值完全一致才接受。没有 `dataset_ref` 时只能构造内核，不能通过数据拟合、识别或后验预测的就绪检查。''')
data = replace(data, 'dataset typed ref', '''  dataset_ref: string                  # required；外部数据引用，不暗示已读取''', '''  dataset_ref: object                  # required；{uri,sha256,media_type}，不暗示已读取''')
data = replace(data, 'kernel ref field', '''  observation_operator:
    operator_type: string              # thinning/affine/integral/mixture/encoder/...
    expression_ref: string             # required；机器可读表达式或注册算子 ID''', '''  observation_operator:
    kernel_ref: string                 # required；解析到匹配的 ObservationKernel
    operator_type: string              # thinning/affine/integral/mixture/encoder/...
    expression_ref: string             # required；纯数据 DAG 或注册算子 ID+版本+实现摘要''')
data = replace(data, 'axis order', '''      axes: [string]''', '''      axes: [string]                   # required；有固定顺序，配套形状、坐标和缺测掩码''')
data = replace(data, 'rng policy', '''    random_seed_policy: string         # required''', '''    random_seed_policy: object         # required；算法/版本/种子/成员与观测子流，重放不依赖并行调度''')
data = replace(data, 'observation masked logprob', '''| 任意计数似然 | 原始整数计数、计数单位、捕获/观测算子 | 禁止把连续校正值声明为 Poisson/NB 原始计数 |''', '''| 任意计数似然 | 原始整数计数、计数单位、捕获/观测算子、独立观测组或相关组 | 禁止把连续校正值声明为 Poisson/NB 原始计数；相关数据不得擅自拆成独立项 |
| 任意数据数组 | 命名轴、固定顺序、形状、坐标、布尔缺测掩码与缺测原因 | 不得以零或 NaN 代替缺测，不得按名字猜测对齐 |''')
data = replace(data, 'directive separate', '''干预语义门槛：

1. `target_only` 只允许作为条件标签拟合响应，不得编译“通道置零”“某酶速率改变”或机制外推。''', '''**【工程】执行指令分离**：上述 `InterventionSpec` 是观测与机制证据记录，`kind` 不决定执行阶段。真正作用于模型或问题的另用 `InterventionDirective`，含 `stage=structure/override/event`、`spec_ref`、已解析目标 ID、允许的算子、值及单位；事件另含物理时间和同刻顺序。结构指令生成新 `ModelSpec`，覆盖指令生成新 `ProblemSpec`，事件在 `bind_problem` 时进入计划；观测值绝不是可写靶点。初值位于 `t0` 事件之前，同刻输出取事件之后，日志保留左右极限；同时写入冲突、顺序缺失或循环零时间事件必须拒绝。

干预语义门槛：

1. `target_only` 只允许作为条件标签拟合响应，不得编译“通道置零”“某酶速率改变”或机制外推。''')
data = replace(data, 'diagnostic policy', '''- 所有容差、显著性水平、单双侧、多重检验校正和数值网格精度须在运行前声明。运行期残差失败表示对应模型/假设未通过，不自动表示原始数据损坏。''', '''- 所有容差、显著性水平、单双侧、多重检验校正和数值网格精度须在运行前声明。运行期残差失败表示对应模型/假设未通过，不自动表示原始数据损坏。
- 验证函数返回 `ValidationReport`；构造、编译和模拟失败统一给出 `ContractError(report)` 或等价错误分支。`Diagnostic` 至少含 `code,severity,stage,path,object_ref,expected,actual,blocking_scope,claim_ids,remedy`，其中 `path` 为 JSON Pointer，`blocking_scope∈{schema,model,problem,compile,run,fit,claim}`。错误按阶段、路径、代码稳定排序；有阻断错误不得交付可用产物，运行中断只能返回带终止时间的诊断前缀。''')
data = replace(data, 'new error codes', '''| `E-CLAIM-001` | `intended_claims` 超出本边界卡允许范围，或把 `NOT_TESTABLE` 写成通过 | 对应科学断言 |''', '''| `E-CLAIM-001` | `intended_claims` 超出本边界卡允许范围，或把 `NOT_TESTABLE` 写成通过 | 对应科学断言 |
| `E-CAP-001` | 后端/求解器缺少所需导数、历史、密度、事件或同时事件能力 | 对应编译或运行，不自动换算法 |
| `E-EVENT-001` | 同刻事件写同一变量且顺序未指定，或存在循环零时间事件 | 问题绑定与事件执行 |
| `E-REF-001` | 外部内容 SHA-256 不符、未识别字段被删除或算子版本未注册 | 对应记录读取、重放与缓存 |
| `E-NUM-001` | 出现非有限值、求解失败或终止轨迹被当成完整结果 | 对应运行与依赖断言 |''')
data = replace(data, 'validation record enriched', '''ValidationRecord:
  observation_id: string
  model_version: string
  intervention_ids: [string]
  tests:
    - test_id: string
      layer: enum
      statistic: string
      scope: string                 # gene/cell/time/space/batch/context/intervention
      status: enum                  # PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED
      value: number|null
      tolerance_or_alpha: string
      residual_scale: string|null   # 绝对/相对/单位化；禁止只报裸大数
      numerical_discretization: object
      multiple_testing: string|null
      claim_effect: string          # 失败/不可检验时撤回哪些断言
  warnings: [string]
  identifiable_parameters: [string]
  nonidentifiable_claims: [string]''', '''ValidationRecord:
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
  nonidentifiable_claims: [string]''')
data = replace(data, 'record pass rules', '''**【工程】** 每次运行除预测值外，必须输出结构化验证记录：''', '''**【工程】** 每次运行除预测值外，必须输出结构化验证记录。只有前提齐备且达到预注册容差才是 `PASS`；数值可信但不满足判据为 `FAIL`；缺证据为 `NOT_TESTABLE`；网格或求解未收敛为 `NUMERICALLY_UNRESOLVED`。警告与 `NOT_TESTABLE` 都不是成功证据。持久化采用主设计规定的版本化规范 JSON 信封、RFC 8785 规范化和内容摘要；编译缓存与随机结果重放必须覆盖问题、算子、数值设置和 RNG 子流。''')
data = replace(data, 'engineering additions contract', '''6. 对稳态 `Sv=0`、开放/生长系统、绝对增长和标记嵌套计数等适用条件作出的显式编译限制。''', '''6. 对稳态 `Sv=0`、开放/生长系统、绝对增长和标记嵌套计数等适用条件作出的显式编译限制。
7. 观测内核/数据记录双身份、干预记录/执行指令分离、统一诊断载体、内容摘要、版本化持久化与随机重放契约。''')
data_path.write_text(data)
print('数据边界文档契约修正完成')
