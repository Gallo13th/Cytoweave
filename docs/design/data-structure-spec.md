# AIVC 数据结构规范：类型、不变量与交换格式

> 版本：数据结构规范 v1.0（library-authoritative）  
> 状态：以 `src/cytoweave/specs.py`、`src/cytoweave/errors.py` 及配套模块为**实现事实来源**；设计文档只提供语义要求。凡代码未实现者显式标 `PLANNED` 或 `NOT_IMPLEMENTED`，不得把设计签名当作已实现结构。  
> 标记约定：`[IMPLEMENTED]` 代码已实现并有测试；`[PARTIAL]` 部分字段/规则已实现；`[PLANNED]` 仅有设计、无代码；`[TEST-GAP]` 有实现但无直接回归测试。  
> 本文与[契约审计](../audit/contracts.md)、[约束系统设计](constraint-system.md)、[数据边界](data-boundaries.md)共同构成实现契约；不变量编号 `INV-xx` 与差异编号 `DIFF-xx` 为稳定引用 ID。2026-12 形式化审计增补的 `INV-49`–`INV-51`、`DIFF-16`–`DIFF-19` 见 §9，其证据与修订记录见[形式化审计报告](../audit/formalization-audit-2026-12.md)。

---

## 1. 类型系统总览

### 1.1 层级与依赖

`ModelSpec` 是声明层根对象；`ProblemSpec` 绑定全部问题态并唯一持有模型；`CompiledProblem` 是后端特定的不可变编译配方；结果对象只读并携带摘要链。

```text
EntitySpec / VariableSpec / ParameterSpec / ReactionSpec /
RegulationSpec / UnknownTermSpec / ModelBlock / ConstraintSpec /
ApproximationRecord / ObservationKernel / ObservationSpec /
InterventionSpec / InterventionDirective
        │  （均为 frozen dataclass，继承 FrozenSpec）
        ▼
ModelSpec ──model_digest──→ 声明层（结构、观测、约束、固定轴序）
        │ bind_problem
        ▼
ProblemSpec ──problem_digest / parent_digest──→ 具体问题
   │  initial: StateInitial|DAEInitial|HistoryInitial|
   │           DensityInitial|FieldInitial|JointInitial
   │  parameter_bindings / time_span / boundary / inputs / context /
   │  scheduled_events(ScheduledEvent) / approximations / output_grid
        │ compile + BackendCapability
        ▼
CompiledProblem（problem/backend/version/solver/precision/capability/
                 capability_fingerprint/model_digest/problem_digest/
                 parent_digest/output_grid/event_plan/approximations）
        │ simulate
        ▼
SimulationResult | SensitivityResult | EnsembleResult | IncompleteResult
        │ observe / log_prob / evaluate_constraints / objective / fit
        ▼
ObservationSample | LogProb | ConstraintReport(constraint blocks) |
ObjectiveReport | FitResult
```

值对象与错误载体独立于规格层级：`Unit`（`units.py`）、`FrozenMap` / `Diagnostic` / `ValidationReport` / `ErrorCatalog` / `ContractError`（`errors.py`）、摘要函数 `canonical_json` / `stable_digest`（`specs.py`）。`specs.py` 明确声明其编解码器**不宣称完整 RFC 8785 支持**。

### 1.2 枚举

| 枚举 | 取值 | 状态 | 定义位置 |
|---|---|---|---|
| `Hardness` | `HARD` / `SOFT` / `TEST` | `[IMPLEMENTED]` | `specs.py` |
| `ConstraintStage` | `COMPILE` / `TRAJECTORY` / `DISTRIBUTION` / `POSTERIOR` / `QUALITATIVE` | `[IMPLEMENTED]` | `specs.py` |
| `DirectiveStage` | `structure` / `override` / `event` | `[IMPLEMENTED]` | `specs.py` |
| `Capability` | `native` / `derived` / `unsupported` | `[IMPLEMENTED]` | `specs.py` |
| `ApproximationPolicy` | `forbid` / `allow_with_record` / `allow_and_block_claims` | `[IMPLEMENTED]` | `specs.py` |
| `CompileStatus`（别名 `CompilationStatus`） | `COMPILED` / `COMPILED_WITH_WARNINGS` / `REJECTED` | `[IMPLEMENTED]` | `errors.py` |
| `TestStatus`（别名 `CheckStatus`） | `PASS` / `FAIL` / `NOT_TESTABLE` / `NUMERICALLY_UNRESOLVED` | `[IMPLEMENTED]` | `errors.py` |
| `Severity` | `ERROR` / `WARNING` / `INFO` | `[IMPLEMENTED]` | `errors.py` |
| `DiagnosticStage` / `BlockingScope` | `schema` / `model` / `problem` / `compile` / `run` / `fit` / `claim` | `[IMPLEMENTED]` | `errors.py` |

构造时枚举字段由 `__post_init__` 强制转换为枚举：`ConstraintSpec.hardness/stage`、`InterventionDirective.stage`、`BackendCapability` 的十项 `supports_*` 与 `approximation_policy`、`Diagnostic` 的 `severity/stage/blocking_scope`、`ConstraintResidual.status/hardness`。`ConstraintSpec`/`InterventionDirective`/`BackendCapability` 的非法值在构造期抛 `ContractError`（`E-SCHEMA-001` 或 `E-CAP-001`）；`Diagnostic`/`ConstraintResidual` 的枚举字段非法时由枚举构造直接抛 `ValueError`。

### 1.3 值对象

| 对象 | 关键字段与语义 | 状态 |
|---|---|---|
| `Unit` | `dimensions: tuple[(str,Fraction),...]`、`scale: float>0`（有限）、`expression: str`（`compare=False`，缺省为规范形）；`canonical` 以 SI-like 维度生成，如 `s^-1`；`conversion_factor_to` 只在量纲兼容时给出显式换算 | `[IMPLEMENTED]` |
| `FrozenMap` | 复制式递归不可变映射；迭代按 `str(key)` 排序；`updated` 返回新实例；`__hash__` 缓存 | `[IMPLEMENTED]` |
| `Diagnostic` | `code, severity, stage, path, object_ref, expected, actual, blocking_scope, claim_ids, remedy`；`path` 必须是 JSON Pointer（空串或 `/` 开头） | `[IMPLEMENTED]` |
| `ValidationReport` | `diagnostics` 元组，按 `(stage 序, path, code, object_ref, claim_ids, actual)` 稳定排序；`ok/errors/warnings/compile_status`；`merge/combine/raise_on_error` | `[IMPLEMENTED]` |
| `ErrorCatalog` | `version="1.0.0"`、`codes` 元组唯一；`DEFAULT_ERROR_CATALOG` 含 `BASE_ERROR_CODES` + `BASE_WARNING_CODES` | `[IMPLEMENTED]` |
| `ContractError` | 携带完整 `ValidationReport`，仅用于值返回函数的失败路径 | `[IMPLEMENTED]` |
| 摘要 | `canonical_json(value) -> str`（UTF-8、排序键、紧凑分隔符）；`stable_digest(value) -> sha256 hex` | `[IMPLEMENTED]` |

### 1.4 结果对象

| 对象 | 关键字段 | 状态 |
|---|---|---|
| `_ResultBase`（`backends.py`） | `kind, time, states, axes, time_axis, state_axis, units, validity_domain, event_log, diagnostics, rng_metadata, backend, solver, precision, model_digest, problem_digest, compiled_digest`；数组只读 | `[IMPLEMENTED]` |
| `SimulationResult` | `[time, state]` 轨迹 | `[IMPLEMENTED]` |
| `SensitivityResult` | 追加 `sensitivities[time,state,parameter]`、`parameter_axis`、`sensitivity_axes`、`sensitivity_units` | `[IMPLEMENTED]` |
| `EnsembleResult` | `members: tuple[SimulationResult,...]`、`member_ids: tuple[int,...]` | `[IMPLEMENTED]` |
| `IncompleteResult` | 合法前缀 + `reason`，不得当作完整轨迹 | `[IMPLEMENTED]` |
| `ObservationSample` | `observation_id, values, axes, unit, missing_mask, coordinates, state_refs, simulation_summary, kernel_summary, rng_record, observation_context` | `[IMPLEMENTED]` |
| `LogProb` | `contribution_id, observation_id, group_indices, values, n_valid, total, axes, unit, missing_mask, simulation_summary, kernel_summary, evidence`；`to_dict()` 将 `-inf` 标记为 `{"tag":"neg_infinity"}` | `[IMPLEMENTED]` |
| `ConstraintResidual` / `ConstraintReport` | 残差块 `constraint_id, axes, unit, values, mask, scale, status, scope, hardness, weight, tolerance, metadata, contribution_id`；报告禁止重复贡献 ID | `[IMPLEMENTED]` |
| `ObjectiveReport` | `total, soft_terms, likelihood_term, regularizer_terms, excluded`；所有项有限 | `[IMPLEMENTED]` |
| `FitResult` | `problem, compiled, simulation, data, kernel, parameter_order, objective, likelihood, convergence, identifiability, disabled_claims, inference_spec, input_problem_digest` | `[IMPLEMENTED]` |

---

## 2. 结构规格

每个结构按「字段与类型 / 单位·轴·形状 / 约束与不变量 / 恒等与可变性 / 摘要贡献 / 生命周期与序列化」描述。所有结构在 `specs.py` 中为 `@dataclass(frozen=True)` 并继承 `FrozenSpec`，嵌套容器在 `__post_init__` 中经 `freeze_value` 递归复制；`updated(**changes)`（别名 `with_updates`）返回新对象。序列化默认形为 `canonical_json` 对象，dataclass 附加 `"__type__": <类名>`。

### 2.1 声明层：实体、变量、参数

**EntitySpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id: str, kind: str, name: str|None=None, compartment: str|None=None, metadata: Mapping[str,Any]=FrozenMap(), provenance: tuple[Any,...]=()`。
- 单位/轴/形状：无物理单位；实体不是状态（设计 §1.1），不携带轴或形状；`metadata` 中数组不得替代变量轴。
- 约束与不变量：`INV-01` 非空 NFC ID；`INV-02` 同类型唯一；`kind` 非空；实体只作为变量的 `entity_id` 目标，不进入 `state_order`。
- 恒等/可变性：`id` 为唯一键；frozen，函数式更新。
- 摘要贡献：无自有摘要，作为 `ModelSpec.entities` 元素贡献 `__type__` 与全部字段。
- 阶段/序列化：声明阶段；canonical JSON 对象；`metadata` 键须为 NFC 字符串。

**VariableSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, entity_id, role, owner, axes: tuple[str,...], shape: tuple[int,...], unit: str, domain: str, coordinates: Mapping[str,Any]|None=None`。
- 单位/轴/形状：`len(axes)==len(shape)`；`shape=()` 表示标量；每轴坐标长度必须等于该轴长度；`unit` 必须可解析，无量纲写 `"1"`。
- 约束与不变量：`INV-03` 动态状态（`role∈{state,dynamic}`）有且仅有一个 `owner` 块且必须出现在 `state_order` 中恰一次；`INV-04` `entity_id` 与 `owner` 必须解析到已声明对象；`INV-05` `axes` 有序唯一；`INV-15` 单位可解析；`INV-17` 轴/形状/坐标一致。
- 恒等/可变性：`id` 全局唯一；frozen；`updated` 产生新对象并改变 `model_digest`。
- 摘要贡献：`unit`、`domain` 字符串原样参与摘要，不做单位规范化；`role` 决定 `state_order` 语义。
- 阶段/序列化：声明阶段；canonical JSON；坐标作为映射持久化。

**ParameterSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, unit, domain, trainable: bool=False, bounds: tuple[Any,Any]|None=None, prior: Any=None, context_dependence: Any=None`。
- 单位/轴/形状：单参数标量声明；不支持声明期数组参数值（数组只能作为绑定的序列值）。
- 约束与不变量：`INV-04` 被反应/未知项引用时须已声明；`INV-15` 单位可解析；`domain` 非空；`INV-16` 绑定值若带单位须换算到声明单位后再做域/边界判定；`INV-24` `bounds` 仅对标量绑定值检查。
- 恒等/可变性：`id` 唯一；不保存已绑定值（值只属于 `ProblemSpec.parameter_bindings`）；frozen。
- 摘要贡献：作为 `ModelSpec.parameters` 元素；`prior/context_dependence` 必须是纯数据（否则摘要拒绝，`E-SERIAL-001`）。
- 阶段/序列化：声明阶段；canonical JSON；绑定值不进入模型摘要。

### 2.2 通道层：反应、调控、未知项

**ReactionSpec** `[IMPLEMENTED]`（`specs.py`；`rates.py` 校验 DAG）

- 字段与类型：`id, reactants: Mapping[str,int], products: Mapping[str,int], rate_dag: Any, compartment=None, reversible_group=None, delay=None, evidence=None, provenance=()`。
- 单位/轴/形状：`reactants/products` 是变量 ID 到非负整数的稀疏映射，冻结为 `FrozenMap`；状态改变向量 `ν = products − reactants`；倾向标量语义单位为 `1/time`（设计要求；当前 `RateDAG` 只把 `unit` 登记为标识符，不做量纲校验）。
- 约束与不变量：`INV-06` 化学计量为非负整数且引用已声明变量；`INV-07` `rate_dag` 必须存在，若为 `RateDAG` 则其节点 ID 唯一、依赖存在、输出唯一、图无环且类型/定义域匹配；`rate_dag is None` 报 `E-SCHEMA-001`。
- 恒等/可变性：`id` 在通道命名空间唯一；frozen；结构干预返回替换 `rate_dag` 的新对象。
- 摘要贡献：`RateDAG` 经公开 `to_dict()` 参与摘要（`kind/output/nodes/metadata`）；映射按排序键。
- 阶段/序列化：声明阶段；`RateDAG` 序列化为纯数据 DAG，禁止闭包/源码。

**RegulationSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, source_variable, target_channel, target_node, function, sign=None, delay=None, evidence=None`。
- 单位/轴/形状：调控函数自身声明输入/输出单位；`target_node` 指定 DAG 中唯一接入位置。
- 约束与不变量：`INV-04` `source_variable` 与 `target_channel` 必须解析；`INV-08` `(target_channel,target_node)` 只能接入一次且 `target_node` 必须存在；未接入信息只能作证据，不能改计量或重复修改速率。
- 恒等/可变性：`id` 唯一；frozen；frozen 后 `function` 不允许原地改写。
- 摘要贡献：`function` 必须是可摘要的纯数据/注册算子，否则摘要拒绝。
- 阶段/序列化：声明阶段；`target_node` 未校验是已知差异（`DIFF-04`）。

**UnknownTermSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, function, inputs, outputs, operator_version, topology_mask=None, projection=None, value_transform=None, regularization=None, hard_constraint_certificate=None`。
- 单位/轴/形状：`inputs/outputs` 为已声明变量或参数 ID 元组；掩码/投影必须是纯数据。
- 约束与不变量：`INV-04` 引用已声明；`operator_version` 非空（`E-REF-001`）；声称硬约束必须有 `hard_constraint_certificate`（字段存在但未强制；建议随 `DIFF-05` 一并补校验）。
- 恒等/可变性：`id` 唯一；frozen。
- 摘要贡献：算子版本与参数进入摘要；实现摘要必须由注册 ID + 版本表达。
- 阶段/序列化：声明阶段；算子以注册引用或纯数据 DAG 序列化。

### 2.3 组装层：块与模型

**ModelBlock** `[IMPLEMENTED]`（`specs.py`；部分校验在 `lifecycle.py`）

- 字段与类型：`id, ports: tuple[Any,...]=(), variables: tuple[str,...]=(), contributions: tuple[Any,...]=(), constraints: tuple[str,...]=(), provenance=()`。
- 单位/轴/形状：端口是带方向/语义/轴/单位/所有者的映射或字符串；形状由所引用变量决定。
- 约束与不变量：`INV-03` 一个动态变量只能属于一个块；`INV-09` 端口绑定后单位/轴/形状/定义域/所有者一致；`contributions` ID 唯一，原生项与派生项不重复计入。
- 恒等/可变性：`id` 唯一；frozen；端口绑定结果记录在 `ModelSpec.port_bindings`。
- 摘要贡献：块内变量/端口/贡献/约束按声明顺序参与模型摘要。
- 阶段/序列化：组装阶段；canonical JSON。

**ModelSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`blocks, port_bindings, entities, variables, parameters, channels, observations, interventions, constraints, provenance`（有序元组）、`state_order: tuple[str,...]`、`channel_order: tuple[str,...]`。
- 单位/轴/形状：`state_order` 是状态轴语义顺序，不是集合；必须覆盖每个 `role∈{state,dynamic}` 变量恰一次；`channel_order` 必须覆盖每个已声明通道恰一次。
- 约束与不变量：`INV-02` 同类型 ID 唯一；`INV-04` 全部引用可解析；`INV-05` 固定轴序；`INV-10` 约束硬度显式；`INV-11` 模型不含可执行绑定值或初值。
- 恒等/可变性：`model_digest = stable_digest(self)`；`updated` 只返回新模型；结构干预通过 `provenance` 记录父摘要与变更集。
- 摘要贡献：`state_order/channel_order` 顺序、全部声明与来源；摘要不包含问题绑定值。
- 阶段/序列化：声明与模型校验阶段；交换配置 v1 的持久化对象之一（`PLANNED` 编码器，见 §5）。

### 2.4 约束与近似

**ConstraintSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, kind, scope, stage, requires, semantics, tolerance, provenance, hardness`；`hardness` **无默认值**。
- 单位/轴/形状：`tolerance` 必须带尺度/单位语义；`scope/requires/semantics` 显式。
- 约束与不变量：`INV-10` `hardness∈{HARD,SOFT,TEST}` 显式且构造后固定；`HARD` 需非空 `provenance`（结构证书）；`scope/semantics/tolerance/provenance` 不得为 `None`；HARD 不因权重被降级为 SOFT。
- 恒等/可变性：`id` 唯一；frozen；`lifecycle.add_constraint` 拒绝重复 ID。
- 摘要贡献：`hardness/stage` 以枚举 `value` 参与摘要；同 ID 同内容仍视为冲突来源。
- 阶段/序列化：声明阶段；canonical JSON。

**ApproximationRecord** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`id, source_model, source_level, target_level, assumptions, dropped_terms, validity_domain, tolerance, scaling=None, rate_parameter_map=None, units=None, volume=None, truncation_boundary=None, error_budget=None`。
- 单位/轴/形状：`units` 为名称到单位表达式的映射，逐项可解析；`volume` 带量纲。
- 约束与不变量：派生项必须引用本记录；截断必须有边界行为与误差预算；近似不代表授权静默降级 HARD。
- 恒等/可变性：`id` 唯一；frozen；进入 `ProblemSpec.approximations` 后不可修改。
- 摘要贡献：在问题摘要与编译配方中出现；改变近似记录使问题/编译摘要变化。
- 阶段/序列化：绑定/编译前声明；canonical JSON。

### 2.5 观测与干预

**ObservationKernel** `[IMPLEMENTED]`（`specs.py`；绑定在 `observation.py`）

- 字段与类型：`id, state_refs, observed_axes, observed_unit, support, operator_ref, likelihood_ref, design_requirements`。
- 单位/轴/形状：`observed_axes` 有序；`observed_unit` 可解析；`support` 显式（如 `nonnegative_integer`）。
- 约束与不变量：`INV-04` `state_refs` 已声明；`INV-20` thinning 的 `q∈[0,1]` 由观测构造函数校验；无数据也可抽样。
- 恒等/可变性：`id` 在 `ObservationKernel` 命名空间唯一；与同 ID 的 `ObservationSpec` 是**链接关系**而非重复；frozen。
- 摘要贡献：内核摘要以 `stable_digest(kernel)` 记录在观测样本与 `LogProb.kernel_summary`。
- 阶段/序列化：声明/观测阶段；canonical JSON。

**ObservationSpec** `[IMPLEMENTED]`（`specs.py`；数据绑定 `data.py`）

- 字段与类型：`spec_version, observation_id, modality, dataset_ref, entity_map, observed_variables, state, coordinates, design, observation_operator, likelihood, intended_claims, identifiability, validation`（字段全集与数据边界 §2.1 对齐）。
- 单位/轴/形状：数组轴/形状/坐标/掩码在绑定数据时校验（`data.py`）；`state.dynamic_layers` 必填。
- 约束与不变量：`INV-04` `observation_operator.kernel_ref` 必须解析到已声明内核（否则 `E-OBS-001`/`E-REF-001`）；`dataset_ref` 不得为 `None`（否则 `E-OBS-001`），只能改用内核；`INV-46` 数据集摘要读取时校验。
- 恒等/可变性：`observation_id` 在数据记录命名空间唯一；frozen；绑定不修改模型结构。
- 摘要贡献：观测记录摘要，参与似然证据。
- 阶段/序列化：数据接入阶段；字段表见[数据边界](data-boundaries.md) §2；完整字段校验为 `PARTIAL`（`DIFF-05`）。

**InterventionSpec** `[IMPLEMENTED]`（`specs.py`）

- 字段与类型：`spec_version, intervention_id, kind, targets, mechanism, exposure, efficacy, context, combination, intended_claims, nonidentifiable_claims`。
- 单位/轴/形状：`exposure.dose_unit/time_unit`、`efficacy.efficiency_unit` 必须显式；剂量不等于参数缩放系数。
- 约束与不变量：`intervention_id` 唯一；`kind="combination"` 时 `combination.component_ids` 至少两个（`E-INT-002`）；`kind` 是观测设计类别，不决定执行阶段；`target_only` 只能作条件标签。
- 恒等/可变性：`intervention_id` 唯一；frozen。
- 摘要贡献：记录摘要参与断言门禁；不直接进入动力学摘要。
- 阶段/序列化：声明阶段；完整机制/暴露/效能校验 `PARTIAL`（`DIFF-06`）。

**InterventionDirective** `[IMPLEMENTED]`（`specs.py`；执行在 `interventions.py`）

- 字段与类型：`stage: DirectiveStage|str, spec_ref: str, resolved_targets: tuple[Any,...], operator: str, value=None, unit=None, time=None, order=None`。
- 单位/轴/形状：`unit` 为 `value` 的显式单位；事件 `time` 为物理时间，`order` 为同刻整数顺序。
- 约束与不变量：`INV-29` `stage=structure` 只允许出现在 `ModelSpec` 且作用于反应通道；`stage=override` 只允许作用于已绑定问题（参数/初值/输入）；`stage=event` 只允许进入 `scheduled_events`；任何指令都不得传给 `simulate`。
- 恒等/可变性：无独立 ID（以 `spec_ref` 关联记录）；frozen；`__post_init__` 强制枚举。
- 摘要贡献：指令进入模型/问题摘要；事件指令进入编译事件计划与 `CompiledProblem.digest`。
- 阶段/序列化：结构/覆盖/事件阶段；canonical JSON。

### 2.6 绑定层：初值、事件、问题

初值是判别联合 `InitialCondition`，**有且仅有一个匹配后端的标签**：

| 类型 | 字段 | 语义与约束 | 状态 |
|---|---|---|---|
| `StateInitial` | `x0` | 点状态；键/序列须匹配 `state_order` 或映射到全部状态标签 | `[IMPLEMENTED]` |
| `DAEInitial` | `x0, z0` | 微分状态 + 代数状态；代数标签为 `role∈{algebraic,auxiliary}` | `[IMPLEMENTED]` |
| `HistoryInitial` | `phi, event_memory0` | 覆盖 `[t0−max_delay,t0]`；`event_memory0` 可为空映射但不得为 `None`（必须显式声明） | `[IMPLEMENTED]` |
| `DensityInitial` | `values, support, measure` | 区分离散概率/连续概率密度/数密度；`support` 与 `measure` 必填 | `[IMPLEMENTED]` |
| `FieldInitial` | `values, grid` | 空间场与几何/边界一致；仅用于声明为 `field/spatial_field` 的变量 | `[IMPLEMENTED]` |
| `JointInitial` | `components: Mapping[str,InitialCondition]` | 以不重叠块 ID 组合；`blocks` 为只读别名；禁止用单个 `x0` 代替 | `[IMPLEMENTED]` |

**ScheduledEvent** `[IMPLEMENTED]`（`specs.py`；`interventions.scheduled_event` 构造）

- 字段与类型：`directive: InterventionDirective, time: float|None=None, order: int|None=None`；构造时缺省取自 `directive`。
- 单位/轴/形状：`time` 为物理时间且落在闭区间 `[t0,t1]`；`order` 为非布尔整数。
- 约束与不变量：`INV-23` 事件按 `(time,order)` 非降序；同刻必须显式唯一顺序；`directive.time/order` 与事件字段一致；目标须为已声明可写状态/参数且单位量纲兼容。
- 恒等/可变性：frozen；进入 `ProblemSpec.scheduled_events` 后不可追加/修改。
- 摘要贡献：进入问题摘要；`CompiledProblem.event_plan` 保留同一元组。
- 阶段/序列化：绑定阶段；canonical JSON。

**ProblemSpec** `[IMPLEMENTED]`（`specs.py`；`lifecycle.bind_problem` 构造）

- 字段与类型：`model: ModelSpec, parameter_bindings: Mapping[str,Any], initial: InitialCondition, time_span: tuple[float,float], boundary, inputs, context, scheduled_events, approximations, output_grid`。
- 单位/轴/形状：`time_span` 满足 `t0<t1` 且有限；`output_grid` 严格递增且位于闭区间；绑定可写作 `{value, unit}`。
- 约束与不变量：`INV-12` 只持有一个不可变模型引用；`INV-22` 时间/网格规则；`INV-23` 事件规则；`INV-26` 初值标签与后端/动力学语义匹配；`INV-30` 覆盖必须改变 `problem_digest` 而不改变 `model_digest`。
- 恒等/可变性：`problem_digest = stable_digest(self)`；`parent_digest = model.model_digest`；frozen。
- 摘要贡献：`problem_digest` 覆盖模型摘要 + 全部绑定；`model_digest` 委托给模型。
- 阶段/序列化：绑定/问题校验阶段；交换配置 v1 持久化对象之一。

### 2.7 编译与结果

**BackendCapability** `[IMPLEMENTED]`（`specs.py`；工厂在 `backends.py`）

- 字段与类型：`backend_id, version, state_kinds, supports_history, supports_events, supports_time_dependent_rates, supports_density, supports_spatial_field, supports_algebraic_init, supports_exact_jump, supports_ito, supports_stratonovich, boundary_types, supports_sensitivity, max_dim, approximation_policy`；十项 `supports_*` 全为 `Capability`。
- 约束与不变量：能力必须机器可读；`unsupported` 不得在编译后被当作可用；`approximation_policy` 决定近似是否阻断断言。
- 恒等/可变性：frozen；`capability_fingerprint = stable_digest(capability)` 进入编译摘要。
- 摘要贡献：能力指纹参与 `CompiledProblem.digest`。
- 阶段/序列化：编译阶段；canonical JSON。

**CompiledProblem** `[IMPLEMENTED]`（`backends.py`）

- 字段与类型：`problem, backend, version, solver, precision, capability, capability_fingerprint, model_digest, problem_digest, parent_digest, output_grid, event_plan, approximations, output_semantics`；`output_semantics` 是每个状态轴一个 `StateOutputSemantics`（representation/unit/unit_determined/validity_domain/continuation/approximation_ids/mapping/volume/exact/jump_semantics）。
- 约束与不变量：`INV-31` 只在全部就绪检查通过后产生，不返回部分产物；`INV-32` 固定问题引用、后端/求解器/能力/版本、精度、容差、事件计划、网格与近似清单；`INV-52` 结果单位/有效域必须由 `output_semantics` 投影且一致；`simulate` 不接收临时初值/参数/干预。
- 恒等/可变性：frozen；`digest` 是对编译配方（不含内存数组缓冲）的 `stable_digest`；不序列化本机代码。
- 摘要贡献：`digest` 覆盖 `problem_digest/model_digest/parent_digest/backend/version/solver/precision/capability_fingerprint/output_grid/event_plan/approximations`；`output_semantics` 由问题+后端投影得到，作为派生字段不进入 `digest`。
- 阶段/序列化：编译阶段；持久化仅保存编译配方与能力指纹（`PLANNED` 编码器）。

结果对象字段见 §1.4；约束报告与似然报告遵循「结构化残差 + 稳定排序 + 摘要链」原则，不得把缺失项当作零。

---

## 3. 不变量目录

所有 `REQUIRED` 不变量一旦违反都必须阻止相关产物发布；`[PARTIAL]`/`[PLANNED]` 表示执行强度尚未完整，不能据此发布“已验证”声明。执行位置与回归测试映射见 §6。

### 3.1 结构不变量

| ID | 不变量 | 执行位置 | 状态 |
|---|---|---|---|
| `INV-01` | 所有 ID 是非空、区分大小写的 UTF-8 NFC 字符串 | `specs._valid_id/_check_id`；`rates._identifier` | `[IMPLEMENTED]` |
| `INV-02` | 合并后同一类型内 ID 唯一；同名不合并 | `validate_model` 重复检查；`lifecycle._check_unique_ids` | `[IMPLEMENTED]` |
| `INV-03` | 每个动态变量恰有一个所有者块，且在 `state_order` 中恰出现一次 | `validate_model` 块归属与 `state_order` 覆盖 | `[IMPLEMENTED]`（无块时跳过，`DIFF-07`） |
| `INV-04` | 所有 `(kind,id)` 引用解析到已声明对象 | `validate_model` 各引用检查 | `[IMPLEMENTED]` |
| `INV-05` | `state_order/channel_order` 固定、唯一、完整；顺序有语义 | `validate_model` | `[IMPLEMENTED]` |
| `INV-06` | 反应物/产物为稀疏非负整数映射，`X≥0` | `validate_model`（`E-STATE-001`） | `[IMPLEMENTED]` |
| `INV-07` | 速率 DAG 无环、节点 ID 唯一、依赖存在、输出唯一、算子/定义域匹配（单位仅登记、不校验量纲） | `rates.RateDAG.__post_init__/_check_acyclic` | `[PARTIAL]`：`validate_model` 只检查非空（`DIFF-03`） |
| `INV-08` | 调控只接到 `(target_channel,target_node)` 一次，`target_node` 存在 | 设计 §5.1；无实现 | `[PLANNED]`（`DIFF-04`） |
| `INV-09` | 端口方向/语义/轴/单位/所有者一致；贡献源 ID 唯一 | `lifecycle._validate_port_bindings/_validate_contributions` | `[PARTIAL]`：仅 `compose` 时校验已绑定端口 |
| `INV-10` | `ConstraintSpec.hardness` 显式、枚举化、构造后固定；HARD 有结构证书 | `ConstraintSpec.__post_init__`；`validate_model` | `[IMPLEMENTED]` |
| `INV-11` | `ModelSpec` 不保存可执行绑定值/初值；初值只在 `ProblemSpec` | 类型定义（字段不存在） | `[IMPLEMENTED]` |
| `INV-12` | `ProblemSpec` 只持有一个不可变模型引用 | 字段类型 + frozen；`validate_problem` 类型检查 | `[IMPLEMENTED]` |

### 3.2 数值不变量

| ID | 不变量 | 执行位置 | 状态 |
|---|---|---|---|
| `INV-13` | 声明与运行数值必须有限（初值、绑定、网格、事件时间、目标函数、似然） | `_check_finite`；`ObjectiveReport`；`LogProb`；摘要拒绝非有限数 | `[IMPLEMENTED]` |
| `INV-14` | 单位尺度有限且严格 `>0`；量纲用有理数幂 | `Unit.__post_init__` | `[IMPLEMENTED]` |
| `INV-15` | 单位表达式必须可解析；无量纲写 `"1"`，未知单位拒绝 | `_unit`/`parse_unit`；`E-UNIT-001` | `[IMPLEMENTED]` |
| `INV-16` | 带单位绑定必须与声明参数量纲兼容，换算到声明单位后再做域/边界/执行/报告 | `binding_value_in_declared_unit` | `[IMPLEMENTED]` |
| `INV-17` | 轴/形状/坐标/掩码一致：每轴一维、坐标长度等于轴长、标量形状 `[]`、掩码形状等于值形状 | `validate_model`；`_nested_shape`；`ObservationSample`/`LogProb` | `[PARTIAL]`：仅声明与结果层，数组层未全覆盖 |
| `INV-18` | 初值/参数满足显式定义域（非负整数、整数、非负实数、单位区间） | `_check_domain` | `[PARTIAL]`：仅白名单拼写（`DIFF-09`） |
| `INV-19` | 化学计量为非负整数；计数状态的初值为非负整数 | `validate_model`；`_check_domain` | `[IMPLEMENTED]` |
| `INV-20` | thinning 概率 `q∈[0,1]`；计数似然拒绝连续校正值 | 观测构造函数（`observation.py`）；`E-OBS-001` | `[IMPLEMENTED]` |
| `INV-21` | SOFT 权重/尺度、单位体积、增量方差等为有限正值 | `constraints._positive_finite`；`brownian_increment` 的 `dt≥0` | `[IMPLEMENTED]` |
| `INV-22` | `t0<t1` 且有限；输出网格非空、严格递增、位于闭区间 | `validate_problem` | `[IMPLEMENTED]` |
| `INV-23` | 事件时间在闭区间内，`(time,order)` 排序，同刻唯一顺序，目标单位量纲兼容 | `_validate_events` | `[IMPLEMENTED]` |
| `INV-24` | 参数绑定在声明域与 `bounds` 内（换算后） | `_validate_bindings` | `[PARTIAL]`：仅标量（`DIFF-08`） |
| `INV-25` | 结果数组形状/轴长一致（集合成员按 member ID，灵敏度按 `[time,state,parameter]`） | `_ResultBase`/`SensitivityResult` 构造 | `[IMPLEMENTED]` |

### 3.3 生命周期不变量

| ID | 不变量 | 执行位置 | 状态 |
|---|---|---|---|
| `INV-26` | 初值判别标签与后端/动力学匹配：DDE→`HistoryInitial`、DAE→`DAEInitial`、RD_PDE→`FieldInitial`、含时延→`HistoryInitial`、含代数变量→`DAEInitial` | `validate_problem`；`backends.validate_compilation`；`dae`/`spatial` | `[IMPLEMENTED]` |
| `INV-27` | `JointInitial` 组件块非空、已声明、互不嵌套；不得用单个 `x0` 顶替不同语义 | `_validate_initial` | `[IMPLEMENTED]` |
| `INV-28` | 初值定义在 `t0` 事件之前；同刻输出取事件后；事件日志保留左右极限；禁止跨不连续点插值 | `simulate` 运行路径 | `[IMPLEMENTED]` |
| `INV-29` | 结构指令只在绑定前；覆盖只作用于问题；事件只进计划；`simulate` 不接受任何临时指令 | `interventions.apply_*`；`validate_model/problem`；`simulate` 签名 | `[IMPLEMENTED]` |
| `INV-30` | 问题覆盖必须改变 `problem_digest`、保持 `model_digest`；无实质变化的覆盖拒绝 | `apply_problem_override` | `[IMPLEMENTED]` |
| `INV-31` | 编译只在绑定与全部就绪检查后发生；失败不产生产物 | `backends.compile` | `[IMPLEMENTED]` |
| `INV-32` | 编译产物固定问题/能力/版本/精度/容差/事件计划/网格/近似清单，且 `simulate` 只读编译产物 | `CompiledProblem` + `simulate` | `[IMPLEMENTED]` |
| `INV-33` | 摘要父链：`ProblemSpec.parent_digest == model.model_digest`；编译产物携带 `model/problem/parent` 三摘要 | 属性与 `compile` | `[PARTIAL]`：`ModelSpec` 无 `parent_digest` 字段（`DIFF-02`） |
| `INV-34` | 缓存失效：结构干预使旧问题/编译缓存失效；问题覆盖使旧问题/编译缓存失效；换绑定只改问题/编译摘要 | 摘要语义（缓存实现为 `PLANNED`） | `[PARTIAL]`（`DIFF-10`） |
| `INV-35` | 状态机禁止转移：已绑定后施加结构指令；编译后修改模型/问题/能力/事件计划；向 `simulate` 传指令 | 分散在 `apply_*`、`compile`、`simulate` 中 | `[PARTIAL]`：无单一状态机对象 |

### 3.4 序列化不变量

| ID | 不变量 | 执行位置 | 状态 |
|---|---|---|---|
| `INV-36` | 交换信封为 `{schema_version:"1.0.0", kind, payload}` | 设计 §5.6；无编解码器 | `[PLANNED]`（`DIFF-01`） |
| `INV-37` | 摘要是 canonical JSON UTF-8 字节的 SHA-256 小写十六进制；摘要不自哈希 | `stable_digest` | `[IMPLEMENTED]` |
| `INV-38` | canonical JSON 为**子集**：排序键、紧凑分隔符、`ensure_ascii=False`、`allow_nan=False`；不宣称完整 RFC 8785 | `canonical_json`；模块 docstring | `[IMPLEMENTED]` |
| `INV-39` | 字符串与映射键必须为 NFC；映射键必须为字符串 | `_canonical_value` | `[IMPLEMENTED]`（仅摘要期） |
| `INV-40` | 整数限 JSON 安全整数（绝对值不超过 `2^53−1`），超限用带 dtype 的外部摘要数组；浮点必须有限 | `_canonical_value` | `[IMPLEMENTED]` |
| `INV-41` | 数组保持声明顺序；集合字段在规范化前按 ID 排序；映射按排序键 | `canonical_json` 与有序元组约定 | `[PARTIAL]`：集合仅在冻结时按 `repr` 排序 |
| `INV-42` | 声明类型以 `"__type__": <类名>` 保留；`RateDAG` 经公开 `to_dict()` | `_canonical_value` | `[IMPLEMENTED]` |
| `INV-43` | 必填且不适用用 `{status:"not_applicable",reason}`，适用但未知用 `{status:"unknown",reason}`；`null` 不能通过必填 | 设计 §5.6；无通用编码器 | `[PLANNED]` |
| `INV-44` | 缺测用独立布尔掩码与原因；零/NaN 不是缺测 | `LogProb`/`ObservationSample`/`data.py` 数据集 | `[PARTIAL]`：未覆盖所有数组 |
| `INV-45` | 数学零概率的对数值记为 `{"tag":"neg_infinity"}`，不序列化 JSON `-Infinity`，也不替代非法观测报错 | `LogProb.to_dict`；`RateDAG.to_json` 的 `allow_nan=False` | `[IMPLEMENTED]` |
| `INV-46` | 外部引用为 `{uri,sha256,media_type}`，读取时按内容字节校验，不以 URI 当版本 | `data.py` 数据集摘要校验 | `[PARTIAL]`：通用引用未实现 |
| `INV-47` | 解码拒绝未识别字段与重复键 | 无 JSON 解码器 | `[PLANNED]`（`DIFF-01`） |
| `INV-48` | 未知主版本/算子拒绝；迁移生成新信封并保留原摘要与迁移器版本 | 无迁移器 | `[PLANNED]` |

---

## 4. 生命周期状态机

```text
[declared] --compose/renames--> [model-validated]
[model-validated] --apply_structural_intervention(stage=structure)--> [structure-intervened]
[structure-intervened] --validate_model--> [model-validated]
[model-validated] --bind_problem--> [bound/problem-validated]
[bound/problem-validated] --apply_problem_override(stage=override)--> [override-applied]
[override-applied] --validate_problem--> [bound/problem-validated]
[bound/problem-validated] --[validate_claims(PLANNED)]--> [claim-gated]
[claim-gated|bound] --validate_compilation + compile--> [compiled]
[compiled] --simulate--> [simulated] --observe/log_prob/evaluate/fit--> [reported]
任何阶段校验失败 --> [rejected]（抛 ContractError，不产生新对象）
```

| 转移 | 操作 | `model_digest` | `problem_digest` | `parent_digest` / 父链 | 缓存失效 | 状态 |
|---|---|---|---|---|---|---|
| T1 | `compose` / `renames` | 改变 | 不适用（尚无问题） | `provenance` 记 `source_model_digest` | 旧模型摘要失效 | `[IMPLEMENTED]` |
| T2 | `add_constraint` | 改变 | 不适用 | 无 | 旧模型摘要失效 | `[IMPLEMENTED]` |
| T3 | `bind_observation` | 改变 | 不适用 | 无 | 旧模型摘要失效 | `[IMPLEMENTED]` |
| T4 | `apply_structural_intervention` | 改变 | 不适用 | `provenance.parent_model_digest` | 旧问题/编译缓存失效 | `[IMPLEMENTED]` |
| T5 | `bind_problem` | 不变 | 由模型+绑定计算 | `parent_digest = model_digest` | 旧问题/编译缓存失效 | `[IMPLEMENTED]` |
| T6 | `apply_problem_override` | 不变 | 改变 | 不变 | 旧问题/编译缓存失效 | `[IMPLEMENTED]` |
| T7 | `compile` | 复制进产物 | 复制进产物 | 复制进产物 | 产物摘要固定 | `[IMPLEMENTED]` |
| T8 | `simulate` | 复制进结果 | 复制进结果 | `compiled_digest` | 无 | `[IMPLEMENTED]` |

被禁止的转移：已绑定 `ProblemSpec` 后再施加 `stage=structure`；把 `stage=override/event` 指令放入 `ModelSpec`；把任意指令传给 `simulate`；编译后修改模型/问题/能力/事件计划；用数据绑定修改模型结构。上述禁止项分别由 `apply_structural_intervention`、`validate_model`（`interventions` 检查）、`simulate` 签名、frozen 对象与摘要固定共同阻止；但没有一个统一的“状态机对象”集中执行全部规则（`DIFF-12`）。

---

## 5. 序列化与交换配置 v1

### 5.1 已实现部分

- `canonical_json(value)` 先递归规范化：`Enum→value`、`Unit→canonical`、`dataclass→{"__type__":类名, 字段...}`、`Mapping→dict`、`tuple/list→list`；再以 `json.dumps(sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False)` 编码为 UTF-8 字符串。
- `stable_digest(value)` 对该字符串的 UTF-8 字节取 SHA-256 小写十六进制；这是 `model_digest`、`problem_digest`、`capability_fingerprint`、`CompiledProblem.digest`、`LogProb.kernel_summary` 的统一来源。
- `RateDAG.to_dict()/from_dict()/to_json()/from_json()` 提供纯数据 DAG 编解码；`LogProb.to_dict()` 提供 JSON 安全的似然记录。
- `data.py` 对 `dataset_ref.sha256` 在加载前做内容字节校验（`E-REF-001`）。
- `errors.py` 的 `Diagnostic`/`ValidationReport` 是错误交换载体，不是持久化信封。

### 5.2 规范规则

1. **信封**：`{schema_version:"1.0.0", kind, payload}`；摘要存于外部清单，不自我哈希。`[PLANNED]`
2. **摘要对象**：`ModelSpec`、`ProblemSpec`、边界记录、结果清单可直接持久化；`CompiledProblem` 只存编译配方（问题摘要、后端/求解器/算子指纹、精度、容差、事件计划、网格、近似清单）与能力指纹，不反序列化本机代码。`[PLANNED]`
3. **外部文件**：`{uri,sha256,media_type}`；读取时校验内容字节 SHA-256；URI 不是版本。大张量固定 dtype、字节序、形状、命名轴、坐标与内存次序。`[PARTIAL]`
4. **数组编码**：保持声明顺序；集合字段规范化前按 ID 排序；键排序不排序数组（状态/通道/事件/分支顺序有语义）。
5. **缺测表示**：独立布尔掩码 + 缺测原因；不把零、NaN 当缺测。
6. **缺失占位**：必填且不适用用 `{status:"not_applicable",reason}`；适用但未知用 `{status:"unknown",reason}` 并执行相应门禁；`null` 不能通过必填校验。
7. **数学零概率**：对数值用 `{"tag":"neg_infinity"}`；禁止 JSON `-Infinity`，也不得用其替代非法观测报错。
8. **版本迁移**：未知主版本/算子拒绝；迁移生成新信封并保留原摘要与迁移器版本；未识别字段不得静默删除后再算摘要。
9. **随机重放**：记录 RNG 算法/版本/种子/子流、集合大小、平台与依赖版本；只保证相同语义与预注册数值容差，不承诺跨硬件逐位相等。

### 5.3 规范 JSON 的边界（不得夸大）

`specs.py` 的模块 docstring 明确写道：其摘要编解码器是「确定性 UTF-8 JSON + 排序键 + SHA-256」，**有意不宣称完整 RFC 8785 支持**。因此：

- 已覆盖：键排序、紧凑分隔符、非 ASCII 原样保留、拒绝 NaN/Infinity、拒绝非 NFC 字符串与非法映射键、拒绝超出安全整数的整数。
- 未覆盖：JSON 数字的 RFC 8785 最短表示与负零处理、重复键检测（Python `dict` 无法表达重复键，且没有自定义解码器）、完整 UTF-16 排序键语义、`-0.0`/指数形式的规范化、未识别字段拒绝。
- 后果：两个语义相同但拼写不同的单位字符串（如 `"1/s"` 与 `"s^-1"`）会产生不同摘要；跨语言实现方不得把本摘要当作 RFC 8785 规范摘要。

### 5.3.1 已实现的严格切片（WP-4）

`serialization.encode_envelope(dag) -> str` 与 `serialization.decode_envelope(text) -> RateDAG` 实现 v1 信封的第一个 kind：顶层恰为 `{schema_version:"1.0.0",kind:"RateDAG",payload}`；原始文本层拒绝重复键（`object_pairs_hook`）、`NaN/Infinity`、非 NFC/非法 Unicode、超出安全整数与未知字段/算子；解码后复用 `RateDAG` 图校验；错误统一为 `ContractError(ValidationReport)` 且路径为 JSON Pointer。`RateDAG.from_json` 保留旧裸格式但走同一严格读入（未知字段不再静默丢弃）。该切片**不**声称完整 RFC 8785、跨语言规范摘要或全模型交换。

### 5.4 已知陷阱

- 单位不做规范化后再摘要（`DIFF-13`）；摘要稳定性依赖调用方使用同一拼写。
- `Diagnostic.actual` 在验证器中被截断到 160 字符（`_brief`），报告不是完整证据（`DIFF-14`）。
- `RateDAG.from_json` 使用标准 `json.loads`，不拒绝重复键、不拒绝未知字段，与 `specs` 摘要路径不是同一编解码器（`DIFF-15`）。
- 编译缓存键目前只是 `CompiledProblem.digest` 表达式，没有持久化缓存与键记录（`DIFF-10`）。

---

## 6. 一致性与回归

| 不变量 | 执行函数/校验器 | 现有测试 |
|---|---|---|
| `INV-01` | `specs._valid_id/_check_id` | `tests/test_specs.py::ModelValidationTests::test_duplicate_ids_and_dangling_references` |
| `INV-02` | `validate_model`、`lifecycle._check_unique_ids` | `test_specs.py::test_duplicate_ids_and_dangling_references`；`tests/test_lifecycle.py::test_same_ids_are_rejected_even_when_declarations_are_equal` |
| `INV-03` | `validate_model` 块归属/`state_order` | `test_specs.py::test_block_ownership_is_unique_and_consistent` |
| `INV-04` | `validate_model` | `test_specs.py::test_regulation_and_observation_references`；`test_lifecycle.py::test_unknown_rename_and_unsupported_conflict_policy_fail` |
| `INV-05` | `validate_model` | `test_specs.py::test_channel_order_must_cover_channels_without_duplicates` |
| `INV-06` | `validate_model` | `test_specs.py::test_reaction_stoichiometry_must_be_nonnegative_integer` |
| `INV-07` | `rates.RateDAG` | `[TEST-GAP]`：`validate_model` 不调用 `RateDAG`；应补「`ReactionSpec(rate_dag=non-acyclic mapping)` 被模型校验拒绝」的测试 |
| `INV-08` | 无 | `[TEST-GAP]`：应补「同一 `(target_channel,target_node)` 两次挂载拒绝」与「`target_node` 不存在拒绝」 |
| `INV-09` | `lifecycle._validate_port_bindings/_validate_contributions` | `test_lifecycle.py::test_port_units_axes_and_domain_are_checked` |
| `INV-10` | `ConstraintSpec.__post_init__`、`validate_model` | `test_specs.py::ImmutableSpecTests::test_missing_or_invalid_hardness_fails_at_construction` |
| `INV-11` | 类型定义 | `test_specs.py::test_model_and_problem_digests_are_separate` |
| `INV-12` | `validate_problem` 委托 `validate_model` 做类型检查 | `[TEST-GAP]`：应补「`ProblemSpec(model=非 ModelSpec)` 返回报告而非静默接受」 |
| `INV-13` | `_check_finite`、`ObjectiveReport`、`LogProb`、摘要 | `test_specs.py::test_valid_problem_and_complete_parameter_binding`；`tests/test_errors.py::test_diagnostic_payload_is_deeply_immutable` |
| `INV-14` | `Unit.__post_init__` | `[TEST-GAP]`：应补「构造 `scale<=0` 或非有限 scale 的 `Unit` 被拒绝」测试 |
| `INV-15` | `_unit`/`parse_unit` | `test_specs.py::UnitTests`；`test_specs.py::test_shape_axes_coordinates_and_units_are_checked` |
| `INV-16` | `binding_value_in_declared_unit` | `tests/test_backends.py::test_unit_bearing_binding_matches_the_declared_unit`；`test_incompatible_binding_unit_is_rejected` |
| `INV-17` | `validate_model`、`_nested_shape` | `test_specs.py::test_shape_axes_coordinates_and_units_are_checked`；`test_ssa_point_initial_matches_labels_order_domain_and_shape` |
| `INV-18` | `_check_domain` | `test_specs.py::test_ssa_point_initial_matches_labels_order_domain_and_shape` |
| `INV-19` | `validate_model`、`_check_domain` | `test_specs.py::test_reaction_stoichiometry_must_be_nonnegative_integer` |
| `INV-20` | `observation.py` 构造/似然 | `tests/test_observation.py::test_constructor_rejects_invalid_q_and_continuous_state`；`test_illegal_observations_are_errors_not_zero_probability` |
| `INV-21` | `constraints._positive_finite`、`brownian_increment` | `tests/test_constraints.py::test_hard_soft_test_are_strictly_separated`；`tests/test_constraints.py::test_positivity_probability_and_steady_flux`；`tests/test_backends.py::test_invalid_ensemble_and_sensitivities_are_rejected` |
| `INV-22` | `validate_problem` | `test_specs.py::test_time_span_and_strict_output_grid` |
| `INV-23` | `_validate_events` | `test_specs.py::test_same_time_event_conflicts_and_explicit_total_order`；`test_event_target_time_and_unit_are_checked`；`tests/test_backends.py::test_same_time_events_apply_in_order_exactly_once_on_every_backend` |
| `INV-24` | `_validate_bindings` | `test_specs.py::test_valid_problem_and_complete_parameter_binding`；`tests/test_backends.py::test_bounds_and_domain_use_the_converted_value` |
| `INV-25` | `_ResultBase`/`SensitivityResult` | `tests/test_backends.py::test_compiled_recipe_and_result_arrays_are_immutable` |
| `INV-26` | `_validate_initial`、`validate_compilation` | `test_specs.py::test_dde_requires_history_not_point_state`；`test_dae_initial_discriminator_and_labels` |
| `INV-27` | `_validate_initial` | `test_specs.py::test_density_and_joint_initial_labels_are_not_conflated` |
| `INV-28` | `simulate` 运行路径 | `tests/test_backends.py::test_event_executes_once_and_keeps_left_and_right_limits`；`test_initial_and_final_outputs_are_event_right_limits` |
| `INV-29` | `interventions.apply_*`、`validate_*` | `tests/test_interventions.py::test_structure_cannot_enter_override_and_targets_stay_typed`；`test_missing_order_or_non_event_stage_is_rejected` |
| `INV-30` | `apply_problem_override` | `tests/test_interventions.py::test_parameter_override_preserves_model_and_changes_problem_digest` |
| `INV-31` | `backends.compile` | `tests/test_backends.py::test_compilation_revalidates_problem_and_bindings` |
| `INV-32` | `CompiledProblem`、`simulate` | `test_backends.py::test_simulate_accepts_no_temporary_initial_or_intervention`；`test_compiled_recipe_and_result_arrays_are_immutable` |
| `INV-33` | 摘要属性、`compile` | `test_specs.py::test_model_and_problem_digests_are_separate`；`test_lifecycle.py::test_add_constraint_and_bind_problem_return_new_immutable_objects` |
| `INV-34` | 摘要语义 | `test_specs.py::test_model_and_problem_digests_are_separate`；`test_interventions.py::test_parameter_override_preserves_model_and_changes_problem_digest` |
| `INV-35` | 分散校验 | `test_interventions.py::test_zero_channel_changes_exactly_one_reaction`；`test_structure_cannot_enter_override_and_targets_stay_typed` |
| `INV-36` | 无 | `[TEST-GAP]`：应补 `encode/decode` 往返与信封版本测试（先实现编码器） |
| `INV-37` | `stable_digest` | `test_specs.py::ImmutableSpecTests::test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values` |
| `INV-38` | `canonical_json` | 同上；`test_errors.py::test_report_sorts_by_stage_path_and_code`（排序邻接） |
| `INV-39` | `_canonical_value` | `[TEST-GAP]`：应补非 NFC 字符串/非字符串映射键拒绝测试 |
| `INV-40` | `_canonical_value` | `test_specs.py::test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values`（非有限） |
| `INV-41` | 摘要/冻结 | `test_specs.py::test_nested_containers_are_copied_and_frozen` |
| `INV-42` | `_canonical_value` | `test_specs.py::test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values`（`__type__`） |
| `INV-43` | 无 | `[TEST-GAP]`：应补 `not_applicable`/`unknown` 与 `null` 拒绝的编码器测试 |
| `INV-44` | `LogProb`/`ObservationSample`/`data.py` | `tests/test_observation.py::test_mask_reduces_valid_groups_without_using_nan`；`tests/test_data.py::test_missing_mask_and_reasons_are_explicit` |
| `INV-45` | `LogProb.to_dict` | `tests/test_observation.py::test_mathematical_zero_has_runtime_inf_and_serialization_tag` |
| `INV-46` | `data.py` 摘要校验 | `tests/test_data.py::test_digest_mismatch_is_rejected_before_loading` |
| `INV-47` | 无 | `[TEST-GAP]`：应补重复键/未知字段解码拒绝测试（依赖编码器） |
| `INV-48` | 无 | `[TEST-GAP]`：应补未知版本拒绝与迁移保留原摘要测试 |

---

## 7. 实现差异与待办

| ID | 严重度 | 设计/文档要求 | 当前实现 | 建议 |
|---|---|---|---|---|
| `DIFF-01` | 高 | 交换配置 v1 的 `encode/decode` 信封、重复键/未知字段拒绝、版本迁移 | 只有 `canonical_json`/`stable_digest` 与局部 `to_dict`；无编解码器 | 新增 `serialization.py`，先实现信封与严格解码，再补 `INV-36/43/47/48` 测试 |
| `DIFF-02` | 高 | 所有规格与编译产物携带 `model_digest/problem_digest/parent_digest` 父链 | `ModelSpec` 只有 `model_digest`；父链仅经 `provenance` 记录；`ProblemSpec` 有 `parent_digest` | 为 `ModelSpec` 增加不可变 `parent_digest` 或统一“版本记录”对象，并纳入摘要 |
| `DIFF-03` | 高 | `validate_model` 应验证速率 DAG 无环、类型/单位/唯一输出 | `validate_model` 只检查 `rate_dag is not None`；`RateDAG.__post_init__` 单独校验且 `unit` 仅登记不校验量纲 | 在 `validate_model` 中对 `RateDAG` 实例做类型检查，或要求 `ReactionSpec` 只接受已验证 DAG；为 `RateNode.unit` 增加量纲校验 |
| `DIFF-04` | 高 | 调控只接入 `(target_channel,target_node)` 一次、`target_node` 必须存在 | 仅检查 `target_channel` 是反应；`target_node` 与单次挂载未校验 | 在 `validate_model` 建 DAG 节点索引并拒绝重复/悬空挂载 |
| `DIFF-05` | 中 | `ObservationSpec` 全部字段与时序/掩码/似然/可识别性校验 | 仅校验 ID、`dataset_ref` 非空、`kernel_ref` 解析 | 按[数据边界](data-boundaries.md) §2.1–2.2 补字段级校验 |
| `DIFF-06` | 中 | `InterventionSpec` 机制/暴露/效能/组合顺序校验 | 仅 ID 唯一与组合分量数 ≥2 | 补 `mechanism.semantic_level`、`combination.simultaneity` 等门禁 |
| `DIFF-07` | 中 | 块端口方向/语义/所有者与贡献源唯一性 | 仅在 `compose` 校验“已绑定端口”；未绑定端口与无块模型的 `owner` 不校验 | 在 `validate_model` 增加端口结构校验，或把 `compose` 校验提升为模型校验 |
| `DIFF-08` | 中 | 参数 `bounds` 对数组/序列绑定同样生效 | 仅当绑定值是标量实数时检查 | 对序列逐元素检查并复用声明形状 |
| `DIFF-09` | 中 | `domain` 字符串覆盖常用数学域 | 仅识别少量拼写；`"real"`、`"positive"` 等落入 `other` 而不检查 | 建立域注册表，未知域报 `E-STATE-001` 或显式 `unknown` 门禁 |
| `DIFF-10` | 中 | 编译缓存键覆盖问题/后端/算子/精度/容差，并持久化缓存 | 只有 `CompiledProblem.digest` 表达式；推理缓存是内存字典 | 定义显式 `compile_key` 记录并接入缓存层 |
| `DIFF-11` | 中 | `validate_claims` 返回独立 `ClaimGateReport` | 未实现；仅 `data.py`/`intensity_data.py` 有局部 `_validate_claims` | 新增 `claims.py`，统一 allow/limit/evidence-gap 输出 |
| `DIFF-12` | 低 | 统一生命周期状态机集中执行禁止转移 | 规则分散在各函数与 frozen 对象中 | 增加状态机/转移表测试，逐条覆盖禁止转移 |
| `DIFF-13` | 低 | 单位语义相同则摘要稳定（显式换算只变单位） | 单位字符串未规范化后参与摘要 | 在摘要前把单位字符串规范化为 `Unit.canonical`，或明确接受拼写敏感摘要 |
| `DIFF-14` | 低 | `Diagnostic.actual` 作为完整实际值证据 | 验证器截断到 160 字符 | 记录“截断”标记或提供完整值的外部引用 |
| `DIFF-15` | 低 | 单一规范编解码路径 | `RateDAG.from_json` 用标准 `json.loads`，与 `specs` 摘要路径分离 | 统一到共享编解码器并补重复键/未知字段测试 |

---

## 8. 验收口径

1. §3 中标为 `[IMPLEMENTED]` 的不变量必须能由 §6 的测试或校验器直接证明；改动 `specs.py`/`errors.py` 后须重跑对应测试文件。
2. 新增或修改任何规格字段，必须同时更新：§2 的结构条目、§3 的相关不变量、§5 的序列化形式与 §6 的测试映射；仅更新字段清单视为文档不完整。
3. 文档与代码冲突时，以本文 `DIFF-xx` 记录冲突，不得静默按文档改写代码或按代码改写设计；`DIFF` 关闭前相关 `INV` 保持 `PARTIAL`/`PLANNED`。
4. 交换配置 v1 的编码器落地前，任何声称“规范摘要/可重放持久化”的实现都必须在文档中标注 `PLANNED`，不得以 `stable_digest` 冒充完整 RFC 8785 规范摘要。

## 9. 形式化审计增补（2026-12）

本轮审计（[报告](../audit/formalization-audit-2026-12.md)）在不改变 §1–§8 编号的前提下新增以下不变量与实现差异。它们与 §3、§7 的条目具有同等效力；冲突时以本节更新后的状态为准。

### 9.1 新增不变量

| 不变量 | 内容 | 状态 | 执行位置/测试 |
|---|---|---|---|
| `INV-49` | **验证全域性**：`ValidationReport` 返回函数对任意可构造输入都不抛 Python 原生异常；内部禁止跨集合索引（全局事件索引不得用于同刻子列表）。 | `[IMPLEMENTED]`（2026-12 修复） | `specs.validate_problem`；`tests/test_specs.py::ProblemValidationTests.test_several_ordered_events_at_multiple_times_do_not_crash_the_validator` |
| `INV-50` | **错误码登记闭包**：公开 `Diagnostic.code` 必须属于 `DEFAULT_ERROR_CATALOG` 或[数据边界 §5.2.1](../design/data-boundaries.md#521-扩展错误目录)登记的扩展目录；扩展目录必须是 `ErrorCatalog(version, codes)` 并随模块导出。 | `[PARTIAL]`（目录已建，运行期校验与 CI 扫描为 `TEST-GAP`） | `errors.BASE_ERROR_CODES`、`inference_contracts.INFERENCE_ERROR_CATALOG`、`pathway_source.SOURCE_ERROR_CATALOG` |
| `INV-51` | **集合字段顺序无关摘要**：语义为集合的规格字段（实体、参数、通道、观测、干预、约束、近似记录）按 `id` 规范化后再计算摘要；`state_order`、`channel_order`、事件顺序与输出网格保持声明顺序。 | `[PLANNED]`（当前按声明顺序入摘要） | `specs._canonical_value`；`DIFF-13` |
| `INV-52` | **结果语义自描述**：每个结果的 `units`/`validity_domain` 必须等于其 `output_semantics` 的逐状态投影；体积缩放且未声明目标单位时，不得报告声明计数单位，只能报告显式 `undetermined` 并附 `W-MAP-001`；成功与 `IncompleteResult` 使用同一投影。 | `[IMPLEMENTED]`（2026-12） | `backends._ResultBase.__post_init__`、`_result_fields`；`tests/test_backends.py` 相关用例 |
| `INV-53` | **双身份**：原始摘要（拼写敏感）与 `semantic-v1` 语义摘要（投影等价）并存；语义摘要不得替代原始证据摘要或充当运行/缓存键；未知 profile 必须拒绝。 | `[IMPLEMENTED]`（2026-12） | `identity.semantic_digest/semantic_form`；`tests/test_identity.py` |
| `INV-54` | **数值可表示性**：所有进入验证/编译的数值字段必须可表示为有限 float；溢出（如 `10**400`）与非有限值返回带 JSON-Pointer 的诊断，不得泄漏 `OverflowError/ValueError`。 | `[IMPLEMENTED]`（2026-12 修复） | `specs._representable_float`、`backends._finite_float`、`cross_scale._finite_real`；`tests/test_specs.py`、`tests/test_backends.py`、`tests/test_cross_scale.py` |
| `INV-55` | **诊断幂等**：由结果语义派生的警告（如 `W-MAP-001`）按 `(code,stage,path)` 去重；对结果做 `dataclasses.replace` 或构造截断/集合结果不得重复追加同一警告，且不得删除原始失败诊断。 | `[IMPLEMENTED]`（2026-12 修复） | `backends._ResultBase.__post_init__`；`tests/test_backends.py` |
| `INV-56` | **错误码运行期闭包**：`Diagnostic.code` 经 `LEGACY_ERROR_ALIASES` 解析后必须属于 `REGISTERED_ERROR_CODES`；未登记码在构造时以 `ValueError` 拒绝且不改写原码；目录版本随成员快照升 minor。 | `[IMPLEMENTED]`（2026-12） | `errors.Diagnostic.__post_init__`、`REGISTERED_ERROR_CODES`、`ErrorCatalog` 版本；`tests/test_errors.py` |
| `INV-57` | **用户标量可表示性**：列入覆盖清单的标量入口在类型允许但数值不可表示（如 `10**400`）时，必须走原有拒绝路径（原错误码/原返回方式），不得泄漏 `OverflowError`；数组与求解器内部转换不在本项范围。 | `[IMPLEMENTED]`（2026-12，覆盖清单见 `function-design-rules.md` FN-101） | `_numeric.representable_float` 及各模块入口；`tests/test_scalar_boundaries.py` |
| `INV-58` | **派生标签确定性**：结果语义中的派生 `approximation_ids` 按 ID 排序后展示；原始声明顺序、状态/通道轴、摘要与数值不变。 | `[IMPLEMENTED]`（2026-12） | `backends._output_semantics`；`tests/test_backends.py`、`tests/test_identity.py` |
| `INV-59` | **错误码迁移单向**：源码只发射规范码；遗留别名只用于读取历史报告/输入，`Diagnostic.code` 不被改写；旧码与规范码不可同时发射同一事件。 | `[IMPLEMENTED]`（2026-12 解冻） | `errors.LEGACY_ERROR_ALIASES`、各 source 模块；`tests/test_pathway_e2.py` 等 5 个精确断言、`tests/test_errors.py` |
| `INV-60` | **声明门诚实性**：`ClaimGateReport` 三态（ALLOW/LIMIT/NOT_TESTABLE）；缺失证据永不 ALLOW；未知证据名拒绝 `E-CLAIM-001`；报告按 claim_id 排序且 JSON 安全。 | `[IMPLEMENTED]`（2026-12 解冻） | `claims.validate_claims`；`tests/test_claims.py` |
| `INV-61` | **编译缓存完整性**：显式目录、内容寻址、原子写、严格读；键/摘要/能力指纹/版本不符即拒绝，缺失返回 `None`；不执行载荷；缓存项可重建为等价的 `CompiledProblem`。 | `[IMPLEMENTED]`（2026-12 解冻） | `cache.CompileCache`；`tests/test_cache.py` |
| `INV-62` | **生命周期转移唯一表**：合法/非法转移由 `TRANSITIONS` 集中定义；非法转移抛 `E-STATE-001`；守卫不改变签名、摘要或既有诊断。 | `[IMPLEMENTED]`（2026-12 解冻） | `lifecycle_state.ensure_transition/transition_table`；`tests/test_lifecycle_state.py` |
| `INV-63` | **声明信封往返**：`ModelSpec`/`ProblemSpec` v1 信封可严格往返；静态类白名单、字段白名单、重复键/未知字段/非 NFC/超安全整数/非有限数/未知 `__type__`/未知版本拒绝；解码后必须通过 `validate_model/validate_problem`。 | `[IMPLEMENTED]`（2026-12 解冻） | `serialization.encode_declaration/decode_declaration`；`tests/test_serialization.py` |

### 9.2 新增实现差异

| ID | 严重度 | 要求 | 当前实现 | 建议 |
|---|---|---|---|---|
| `DIFF-16` | 中 | 物理等价的参数绑定（如 `60 1/min` 与 `1 1/s`）应产生同一证据身份，或文档必须声明摘要不是物理等价类 | 执行、边界与报告值已换算到声明单位，但 `problem_digest` 对原始绑定拼写敏感（`{"value":120,"unit":"1/min"}` 与 `2.0` 摘要不同） | 在摘要前把绑定规范化到声明单位（并将原始拼写移入 `provenance`）；若保留拼写敏感，必须在 `ProblemSpec` 文档与 §5.3 明确“摘要不承诺物理等价” |
| `DIFF-17` | 低 | 错误码统一为 `E-<FAMILY>-<3位数字>` 或 `W-<FAMILY>-<3位数字>` | `E-SOURCE-CONFLICT` 仍在 `pathway_source/rhea_source/stage_g_*` 中发射，且被测试与已保存 Notebook 输出引用 | 新增 `E-SOURCE-003` 并在新代码中使用；旧码作为已发布别名保留，迁移测试与 Notebook 后删除别名 |
| `DIFF-18` | 中 | 带体积/缩放近似的跨层结果，其 `units`/`validity_domain` 必须反映实际状态语义 | `backends._result_fields` 直接复制 `VariableSpec` 的 `molecule`/`nonnegative_integer`，即使 `_core_drift` 已按 `x=X/Ω` 计算浓度 | 由 `ApproximationRecord.units/scaling/volume` 派生结果标签；或在 `CompiledProblem` 上要求显式 `output_semantics` |
| `DIFF-19` | 中 | 代数分支不可判别必须与状态域错误区分，且可被上游按码路由 | 分支歧义复用 `E-STATE-001`；现已在[数据边界 §5.2](../design/data-boundaries.md#52-硬错误码最小集合)把该码的定义扩为“状态域或代数分支”，但未新增 `E-BRANCH-001` | 新增 `E-BRANCH-001` 并从 `dae.py` 发射；保留 `E-STATE-001` 仅表示状态域/计数语义 |

### 9.3 与函数规则的关系

函数行为规则（验证器全域性、错误码登记、摘要顺序、单位等价、结果自描述）同时定义在[函数设计规则](function-design-rules.md#11-形式化审计增补规则2026-12) `FN-85`–`FN-92`。数据结构规范负责“字段/不变量/序列化”，函数规则负责“调用/失败/副作用”；两者对同一缺陷的编号（`DIFF-xx` 与 `FN-xx`）在审计报告中互相映射。

### 9.4 2026-12 开发实施结果（WP-1…WP-4）

2026-12 开发方向规划的前三个工作包已实现，第四个（严格交换）见 §9.4.2。下表的“状态”指自本文件 §7/§9.2 原始差异记录以来的实施结果；未列出的 `DIFF` 保持原状态。

| 条目 | 实施结果 | 证据（测试/函数） | 说明 |
|---|---|---|---|
| `INV-24` 验证全域性 | 已补强 | `specs._model_collections_are_traversable`、`_validate_bindings` 早退；`tests/test_specs.py` 新增模型/集合/事件/近似记录反例 | 无效嵌套声明不再解引用，仍返回 `ValidationReport` |
| `DIFF-08` 数组绑定 bounds | `[IMPLEMENTED]` | `specs._check_binding_numeric_leaves`、`_leaf_items`、`_validated_bounds`；测试 `test_array_bounds_after_unit_conversion_reports_leaf_path`、`test_array_bounds_allow_endpoints` | 先换算到声明单位，再逐叶子检查；错误路径为 JSON Pointer |
| `DIFF-12` 集中状态机 | 保持低优先 | 状态机仍分散；FN-91 的跨层声明门已由 `_validate_approximations` 实现 | 不再把跨层门禁与状态机混为一个编号 |
| `DIFF-18` 跨层结果标签 | `[IMPLEMENTED]` | `backends.StateOutputSemantics`、`_output_semantics`、`_result_fields`；测试 `test_scaled_results_report_mapped_units_and_domain`、`test_incomplete_result_preserves_output_semantics`、`test_exact_ssa_rejects_scaling` | 无法判定目标单位时输出 `unit="undetermined"` + `W-MAP-001`，不再复用 `molecule`；数值不变 |
| `DIFF-13/16` 单位拼写与绑定等价 | 新增旁路身份 | `identity.semantic_digest` / `semantic_form`（`semantic-v1`）；测试 `tests/test_identity.py` | 原始 `model_digest/problem_digest` 保持拼写敏感（`INV-37/38`）；语义投影是**第二身份**，不替换原始摘要、不作缓存键 |
| `INV-51` 集合排序 | 语义投影内已实现 | `identity._SORTED_COLLECTIONS` 只排序唯一 ID 集合；轴/事件/网格保持次序 | 原始摘要仍按声明顺序；排序只在 `semantic-v1` 投影内发生 |
| `INV-50` 错误码闭包 | 保持 `[PARTIAL]` | 静态扫描已在 CI；`W-MAP-001` 为已登记码 | 运行期“码必须登记”校验仍未接入 |
| `DIFF-01`/`DIFF-15` 交换与规范读写 | `[PARTIAL]`（首个 kind） | `serialization.encode_envelope/decode_envelope`；`tests/test_serialization.py` 21 项 | 只支持 `RateDAG` + `1.0.0`；重复键/未知字段/非有限数/非 NFC/超安全整数/未知算子拒绝；`RateDAG.from_json` 共用严格读入；`ModelSpec/ProblemSpec` 信封、迁移、数组 IO、持久缓存仍 `PLANNED` |

### 9.5 2026-12 修复实施结果（RP-1…RP-3）

2026-12 修复计划的三个工作包已实现；下表记录与 §7/§9.2/§9.4 的差异状态变化。本轮修复不改变任何数值轨迹、随机种子结果或科学门禁。

| 条目 | 实施结果 | 证据 | 说明 |
|---|---|---|---|
| `INV-54` 数值可表示性 | `[IMPLEMENTED]` | `specs._representable_float` 统一 float 转换边界；`backends._finite_float` 覆盖 solver/dt/delay/history；`cross_scale._finite_real` | 溢出输入返回 `E-APPROX-001`/`E-NUM-001`/`E-SCHEMA-001` 诊断（带路径），不再抛 `OverflowError`；未覆盖其他模块中同型 `math.isfinite(float(x))` 模式 |
| `INV-55` 诊断幂等 | `[IMPLEMENTED]` | `_ResultBase.__post_init__` 按 `(code,stage,path)` 去重后追加 | `dataclasses.replace(result)`、`IncompleteResult`、`EnsembleResult` 均只保留一条 `W-MAP-001` |
| `DIFF-15` 规范读写路径 | `[IMPLEMENTED]`（RateDAG） | `serialization.decode_rate_dag_payload`；`RateDAG.from_dict`（唯一严格入口） | dict/text 对未知字段、非 NFC、超安全整数、非有限数、`__type__` 使用同一校验与同一 JSON-Pointer；`RateDAG.from_dict(..., strict=False)` 与 `_from_legacy_dict` 已退役；`RateNode.from_dict` 保留节点级 `strict` 逃逸 |
| `DIFF-19` 分支错误码 | `[IMPLEMENTED]` | `errors.BASE_ERROR_CODES` 新增 `E-BRANCH-001`；`dae._branch_continuation` 改用该码 | `E-STATE-001` 仅保留状态域/计数语义；`tests/test_stage_c_completion.py` 已配对更新 |
| `DIFF-17`/`INV-50` 遗留码与登记 | `[PARTIAL]` | `errors.LEGACY_ERROR_ALIASES`、`canonical_error_code` | 仅提供路由/聚合映射；实际发射码与已发布 Notebook 输出未改名；运行期“码必须登记”校验仍未全闭包 |
| 同一层近似 vs 体积主张 | `[IMPLEMENTED]`（声明门细化） | `specs._validate_approximations` 区分 same-scale relabel 与 count/density/concentration 物理主张 | same-scale（如 ODE→CLE）不要求 Omega，但仍要求 assumptions/validity_domain；跨量纲降层才要求 volume+mapping；不猜测升 |
| `cross_scale` 单位解释 | `[PARTIAL]` | `ConsistencyReport.volume_unit`（默认 `None`）+ 文档字符串 | 数值尺度比较保持；未声明物理体积单位时不得称“每升” |

### 9.6 2026-12 残余修复结果（NX-1…NX-4）

2026-12 残余修复计划的四个工作包已实现。本轮不改变科学门禁，也不改写已发布 Notebook 输出。

| 条目 | 实施结果 | 证据 | 说明 |
|---|---|---|---|
| `INV-50`/`INV-56` 错误码闭包 | `[IMPLEMENTED]` | `errors.REGISTERED_ERROR_CODES`、`Diagnostic.__post_init__`；`tests/test_errors.py` | 三个目录统一在 `errors.py` 定义并由所有者模块重导出；`E-SOURCE-004` 为实体映射规范码，`E-ENTITY-MAP-001` 作为遗留别名保留；未登记码构造即拒绝 |
| 目录版本策略 | `[IMPLEMENTED]` | 基础 `1.1.0`、推断 `1.2.0`、源 `1.1.0`；固定断言已更新 | 新增成员升 minor；删除/改义升 major；测试与验证器同步 |
| `DIFF-15` `RateNode.from_dict` | `[IMPLEMENTED]`（节点切片） | `RateNode.from_dict(strict=True)`、`serialization._decode_node` 共用可信构造 | 默认严格；`RateNode.from_dict(strict=False)` 是唯一保留的节点级弃用逃逸；DAG 嵌套错误路径为 `/nodes/0/<field>` |
| `INV-57` 标量边界 | `[IMPLEMENTED]`（覆盖清单） | `_numeric.representable_float`；10 个模块入口；`tests/test_scalar_boundaries.py` 31 项 | 未覆盖数组/求解器内部转换；残余同型点列入执行日志 |
| `INV-58` 派生标签 | `[IMPLEMENTED]` | `backends._output_semantics` 排序 `approximation_ids` | 仅派生展示字段排序；声明顺序与摘要不变 |
| `DIFF-17` 遗留发射改名 | 保持 `[PARTIAL]`（冻结） | 15 处 `E-SOURCE-CONFLICT` + 16 处 `E-ENTITY-MAP-001` 原样发射 | 等维护者批准 N+1 兼容窗口后一次性切换；不在此轮重写 Notebook 输出 |
| 延期大项 | 保持 `PLANNED` | ModelSpec/ProblemSpec 信封、持久缓存、ClaimGateReport、集中状态机 | 需要版本/迁移/消费者决策，不以本轮修复替代 |

### 9.7 2026-12 解冻结果（A…F）

2026-12 解冻计划的六个冻结/延期项已实现。科学门禁不变。

| 条目 | 实施结果 | 证据 | 说明 |
|---|---|---|---|
| A `DIFF-17` 规范码迁移 | `[IMPLEMENTED]` | 31 处发射改规范码；`tools/build_notebooks.py` 与已保存 Notebook 同步；别名保留读取 | 源码不再发射旧拼写；历史报告仍可读；`INV-59` |
| B `ClaimGateReport` | `[IMPLEMENTED]` | `claims.py`；35 项测试 | 缺失证据 `NOT_TESTABLE`；不做机制/拟合证明；`INV-60` |
| C 持久编译缓存 | `[IMPLEMENTED]` | `cache.py`；41 项测试 | opt-in 显式目录、内容寻址、严格读、无执行；`INV-61` |
| D 生命周期状态机 | `[IMPLEMENTED]`（前置守卫） | `lifecycle_state.py`；29 项测试；4 个入口守卫 | 不改签名/摘要；`backends/simulate` 未接线；`INV-62` |
| E 数组/求解器标量审计 | `[IMPLEMENTED]`（覆盖清单） | `_numeric.representable_array/representable_scalar_or_array`；`retrospective/pathway_assembly/analysis/feasibility/inference/observation/omics/intensity_omics/spatial/backends/specs` 入口；`tests/test_scalar_boundaries.py` 77 项 | 保留原码/路径；积分内部大数组、`reaction.py`、`data.py` 构造器与少数模块仍列为后续项 |
| F 声明信封 | `[IMPLEMENTED]`（v1 切片） | `serialization.encode_declaration/decode_declaration`；14 项测试 | 仅 ModelSpec/ProblemSpec、无迁移、数组仍按引用；`INV-63` |
| `DIFF-10/11/12/17` | 已由 B/C/D/A 关闭或降级 | 见上 | `DIFF-01` 扩展为声明信封 + 既有 RateDAG 切片；旧格式迁移仍 `PLANNED` |
