# 函数设计规则（Function Design Rules）

> 版本：1.0（library-authoritative；函数层软件契约）  
> 状态：本文区分 `IMPLEMENTED`（由代码强制）与 `PLANNED`（设计验收要求，当前无代码强制）；每条规则有稳定 ID `FN-xx`，§10 给出“规则 → 强制点 → 测试”映射，供后续验证脚本机器核对。  
> 上级规范：[可组装约束系统](constraint-system.md#design-constraints)（§3–§6）、[数据边界](data-boundaries.md#L351-L449)（§5–§6）、[软件契约](../audit/contracts.md#L1-L76)。本文只规定函数如何被命名、调用、返回与拒绝；科学断言的可识别性边界仍由上级规范定义。  
> 记号：\(N,M,K\) 分别为固定顺序的状态分量数、通道数与噪声轴长，均取自规格而非数据形状。`theta,t,context,u` 是显式求值环境。

## 1. 适用范围与状态标记

本文适用于 `cytoweave` 包导出的全部公开函数（以实现 `cytoweave/__init__.py` 的 `__all__` 为准），包括已实现的 Stage A–G 接口。`examples` 数据脚本、`private/`、`tools/` 不属于库契约，但同样不得引入与本文冲突的名字或失败语义。

| 状态标记 | 含义 | 本文用法 |
|---|---|---|
| `IMPLEMENTED` | 已由代码强制，可指出强制函数/模块，并通常有测试 | 默认状态；§10 给出强制点与测试 |
| `PLANNED` | 设计验收要求，当前无代码强制，不得当作已实现 API | 用于解码器、缓存、分支枚举等缺口 |
| `TEST-GAP` | 规则已实现（或为文档规则），但缺少自动测试 | §10 状态列标注，并说明应补什么测试 |
| 实现差异 | 文档要求与代码现状不一致 | 用 `> 实现差异：` 引用块显式写出，不静默按文档描述代码 |

### 1.1 实现状态总览

下表把本文涉及的主要契约族对应到模块与当前状态。`IMPLEMENTED` 只表示该族的函数级契约已被代码强制；“科学结论可识别性”等上层问题不在此表。

| 契约族 | 主要模块 | 状态 | 说明 |
|---|---|---|---|
| 错误/诊断载体 | `errors.py`、`inference_contracts.py` | `IMPLEMENTED` | 版本化目录、`Diagnostic`、`ValidationReport`、`ContractError` |
| 不可变声明与摘要 | `specs.py` | `IMPLEMENTED` | `FrozenSpec`、`ModelSpec`/`ProblemSpec`、规范 JSON、SHA-256 |
| 组装/绑定生命周期 | `lifecycle.py`、`interventions.py` | `IMPLEMENTED` | `compose`、`add_constraint`、`bind_problem`、结构干预/问题覆盖 |
| 反应数学与生成元 | `reaction.py`、`rates.py` | `IMPLEMENTED` | \(S\)、倾向、Jacobian、CLE/CME 生成元、Brownian 增量 |
| 编译与模拟 | `backends.py`、`dae.py`、`spatial.py` | `IMPLEMENTED`（后端子集） | ODE/DDE/DAE/RD_PDE/SSA/CLE；CME/FPE/SDE 拒绝 |
| 约束与目标 | `constraints.py` | `IMPLEMENTED` | 分块残差、HARD/SOFT/TEST 路由、`objective` |
| 观测与似然 | `observation.py` | `IMPLEMENTED`（计数模态） | 核/数据双身份、`LogProb`、掩码与证据绑定 |
| 拟合与门禁 | `inference.py`、`inference_contracts.py` | `IMPLEMENTED`（Stage B/G 切片） | 前向敏感性、L-BFGS-B 拟合、就绪/识别门禁 |
| 适配器（IO） | `data.py`、`intensity_source.py`、`transcriptome_source.py`、`rhea_source.py` | `IMPLEMENTED` | 加载、摘要校验、拒绝可执行负载 |
| 持久化信封/解码器 | 无 | `PLANNED` | `{schema_version,kind,payload}`、未知字段迁移 |
| 缓存机制 | 无 | `PLANNED` | 仅 `CompiledProblem.digest` 可作为键组成 |
| DAE 多值分支枚举 | `dae.py`（单分支） | `PLANNED` | 分支/多根歧义报告 |

**规则。**

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-01 | 每条规则必须携带状态标记；声称 `IMPLEMENTED` 时必须给出强制模块/函数与测试位置，无法给出则只能标 `PLANNED` 或 `TEST-GAP`。 | `IMPLEMENTED`（本文评审；机器核对建议见 `TEST-GAP`） |
| FN-02 | 代码是已导出行为的事实来源。文档与代码冲突时，保留文档意图，但必须在“实现差异”callout 中写明代码现状；不得把未实现签名写成已实现 API。 | `IMPLEMENTED`（评审流程；contracts.md 与 constraint-system.md 头部同规） |
| FN-03 | 规则只约束公开导出面；新增公开函数必须属于 §3 的某一函数类别，并满足该类别的输入/输出/失败模式，否则不得导出。 | `IMPLEMENTED`（`cytoweave/__init__.py::__all__`）；分类本身为评审约束（`TEST-GAP`） |

## 2. 命名规则

命名把契约编码进标识符。以下规则多数是评审约定而非代码断言；凡无自动测试者，§10 标 `TEST-GAP` 并建议用 AST 扫描脚本补测。

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-04 | 模块名全小写 `snake_case`，一个模块一个契约族：`errors`（错误载体）、`specs`（不可变声明与摘要）、`lifecycle`（组装/绑定）、`backends`（编译/模拟）、`reaction`（反应数学）、`constraints`（约束评估）、`inference`（拟合）。模块名不得含 Stage/实验代号。 | `IMPLEMENTED`（约定） |
| FN-05 | 函数名：动作型以动词开头（`compose`、`bind_problem`、`add_constraint`、`apply_*`、`validate_*`、`compile`、`simulate`、`fit`、`evaluate_constraints`、`objective`）；纯取数型用名词短语（`state_change_matrix`、`propensities`、`propensity_jacobian`、`noise_matrix`、`diffusion`）；布尔谓词用 `is_/has_/supports_` 前缀或只读形容词属性（`ok`、`valid`、`testable`、`converged`）；内部辅助一律 `_` 前缀。 | `IMPLEMENTED`（约定；`TEST-GAP`：AST 检查公开名词形） |
| FN-06 | 类名 `PascalCase`，后缀表达类别：声明类以 `Spec` 结尾、结果以 `Result` 结尾、报告以 `Report` 结尾、异常以 `Error` 结尾、能力声明以 `Capability` 结尾、记录以 `Record` 结尾；不可变基类为 `FrozenSpec`。 | `IMPLEMENTED`（约定；`TEST-GAP`） |
| FN-07 | 枚举类用单数名词（`Hardness`、`Severity`、`CompileStatus`、`TestStatus`、`Capability`、`DirectiveStage`）。闭合决策词用 `UPPER_SNAKE`（`HARD/SOFT/TEST`、`COMPILED/REJECTED`、`PASS/FAIL`、`ERROR/WARNING/INFO`、`COMPILE/TRAJECTORY/...`）；能力/线协议标签用 lowercase（`native/derived/unsupported`、`structure/override/event`、`forbid/allow_with_record/allow_and_block_claims`）。同一枚举内不得混用大小写；枚举字符串值一经发布即持久化契约，不得改动。 | `IMPLEMENTED`（`specs.py`、`errors.py` 枚举定义） |
| FN-08 | ID 是非空、区分大小写的 UTF-8 NFC 字符串；引用使用 `(kind,id)`，`kind` 取实体类别（entity/variable/parameter/channel/block/constraint/observation/intervention 等）；组合后同一类别内唯一；同名即冲突，不得因两份声明相等而自动合并。 | `IMPLEMENTED`（`specs._valid_id/_check_id`；`lifecycle._check_unique_ids`） |
| FN-09 | 记录字段名区分身份：声明对象用 `id`；数据记录/指令用 `observation_id`/`intervention_id`/`spec_ref`；报告块用 `constraint_id` 与 `contribution_id`；断言引用用 `claim_ids`；摘要字段一律 `*_digest`。不得让 `id` 同时表示对象 ID 与报告贡献键。 | `IMPLEMENTED`（`specs.ObservationSpec`、`specs.InterventionSpec`、`constraints.ConstraintResidual`） |
| FN-10 | 错误码 `E-<FAMILY>-<3位数字>`，警告码 `W-<FAMILY>-<3位数字>`；FAMILY 为大写领域缩写；同一 code 不得改变语义，新增语义必须新增 code；新 code 必须登记到版本化目录（`DEFAULT_ERROR_CATALOG` 为 `1.0.0`，`INFERENCE_ERROR_CATALOG` 为 `1.1.0` 并追加 `E-GAUGE-*`）。 | `IMPLEMENTED`（`errors.BASE_ERROR_CODES/BASE_WARNING_CODES`）；代码目录成员资格未在运行期校验（`TEST-GAP`） |
| FN-11 | 摘要函数名 `canonical_json`/`stable_digest`；摘要属性/字段名 `model_digest`、`problem_digest`、`parent_digest`、`compiled.digest`、`dataset_sha256`；摘要值为小写十六进制 SHA-256；外部内容用 `{uri,sha256,media_type}` 引用，URI 不能当版本。 | `IMPLEMENTED`（`specs.canonical_json/stable_digest`、`backends.CompiledProblem.digest`） |
| FN-12 | 文档锚点用显式 `<a id="design-...">`（规范章节）与 `<a id="pt-...">`（性质测试）；全小写 kebab-case；被外部引用的锚点发布后不得改名；正文标题编号 `## N.` 与 `### N.M`。 | `IMPLEMENTED`（`tools/verify/check_docs_links.py` 在 CI 校验文件与锚点） |
| FN-13 | 禁名：硬度推断名（`infer_hardness`、`auto_hard`、`make_hard`、`ensure_hard`）；模糊能力词作为枚举/序列化值（`optional`、`extension`、`hard`、`easy`、`best_effort`）；把数学假设写进名字（无证书的 `exact`、把伪时序叫物理时间的 `pseudotime`、把潜变量当分子数的 `latent`）；未登记的同义缩写。 | `IMPLEMENTED`（约定 + 拒绝矩阵；`TEST-GAP`：AST/字符串扫描） |
| FN-14 | 标准约束库的名字是**构造器/评估器，不是硬度推断器**：`mass_action_channels`、`linear_conservation`、`positivity`、`probability_normalization`、`ode_residual`、`count_likelihood` 等只构造规格或评估证据；`hardness` 必须由调用方显式给出且无默认，不得从名字、权重、`kind` 反推。 | `IMPLEMENTED`（`constraints._constructor`；`specs.ConstraintSpec.__post_init__`） |
| FN-15 | `_` 前缀为模块私有；公有名字必须同时出现在模块 `__all__` 与 `cytoweave.__init__` 导出；删除/改名公有名字须升版本并保留委托别名（现状：`compile_problem = compile`、`with_updates = updated`、`CheckStatus = TestStatus`、`DROSOPHILA_*` 为 deprecated 兼容别名）。别名必须委托同一实现，不得分叉行为；序列化枚举字符串不可改。 | `IMPLEMENTED`（`__init__.py`、`specs.FrozenSpec`）；别名弃用扫描为 `TEST-GAP` |

## 3. 函数分类与统一契约

任何公开函数先归入下表一类，再按该类规则实现。类别决定返回类型与失败方式，不允许“同一函数既报告又抛异常”或“失败返回 `None`”。

| 类别 | 代表函数 | 允许输入 | 返回 | 失败模式 | 副作用 |
|---|---|---|---|---|---|
| 纯评估器 | `state_change_matrix`、`propensities`、`propensity_jacobian`、`drift`、`noise_matrix`、`diffusion`、`drift_jacobian`、`*_generator_apply` | 规格 + 显式环境（`x,theta,t,context,u`） | 新数组/标量 | 抛 `ContractError` | 无（不读写外部、不用 RNG、不缓存） |
| 验证器 | `validate_model`、`validate_problem`、`validate_compilation`、`validate_count_data`、`validate_claims` | 规格/数据 | `ValidationReport` 或同类报告 | 不因用户契约错误抛异常；返回报告 | 无 |
| 构造/值返回 | `compose`、`add_constraint`、`bind_problem`、`apply_structural_intervention`、`apply_problem_override`、约束构造器 | 声明/指令 | 新不可变对象（含摘要） | 抛 `ContractError(report)` | 无；不改输入 |
| 编译器 | `validate_compilation`、`compile` | `ProblemSpec` + backend/solver/precision | `CompiledProblem` | 抛 `ContractError`；`REJECTED` 无产物 | 无 |
| 模拟器 | `simulate` | `CompiledProblem` + `rng`/`ensemble_size`/`sensitivities` | `SimulationResult`/`SensitivityResult`/`EnsembleResult`/`IncompleteResult` | 配置错误抛 `ContractError`；数值/域失败返回 `IncompleteResult` | 不修改 `CompiledProblem`；RNG 仅经参数 |
| 拟合器 | `fit` | `ProblemSpec`、数据、可训练参数子集、`InferenceSpec` | `FitResult` | 前置门禁失败抛 `ContractError`；未收敛写入 `convergence`/`disabled_claims` | 不改输入 `ProblemSpec` |
| 适配器（IO） | `load_count_data`、`read_intensity_table`、`read_10x_matrix`、`load_rhea_snapshot`、`write_panel_npz` | 外部字节/路径 + 注册声明 | 不可变数据对象或文件 | `E-REF-001`/`E-CAP-001`/`E-SCHEMA-001` | 唯一允许 IO 的层；读后校验摘要 |

分类判定按固定顺序进行，避免把“顺手做点别的”写进 API：

1. 该函数是否只根据显式参数计算数值？是 → 纯评估器。
2. 是否只回答“这个输入是否满足契约”？是 → 验证器（返回报告）。
3. 是否产生新的声明对象或产物？是 → 构造/值返回或编译器。
4. 是否推进动力学、抽样或优化？是 → 模拟器或拟合器。
5. 是否触碰外部字节？是 → 适配器，且不得被其他类别调用。

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-16 | 每个公开函数必须恰属一类；跨类行为（如评估器顺手写缓存、验证器顺手抛异常）禁止。新类别须先修订本文。 | `IMPLEMENTED`（评审约束） |
| FN-17 | 纯评估器对相同显式环境返回相同结果；只读输入；非法状态/轴/引用/非有限值抛 `ContractError`（`E-SCHEMA-001`/`E-STATE-001`/`E-REF-001`/`E-NUM-001`），绝不返回 `NaN` 或静默零。 | `IMPLEMENTED`（`reaction.py`；§10） |
| FN-18 | 验证器对用户契约错误只返回报告，不抛异常；报告可合并，且后续级别重验前级摘要。`strict` 只允许影响可选提示，绝不绕过硬错误。 | `IMPLEMENTED`（`specs.validate_*`、`backends.validate_compilation`） |
| FN-19 | 构造/值返回函数失败时抛 `ContractError(report)`，成功后返回新的不可变对象；输入对象与嵌套容器保持不变；失败不留下半成品。 | `IMPLEMENTED`（`lifecycle.*`、`interventions.*`） |
| FN-20 | 编译器必须先通过 `validate_compilation` 才产生产物；`CompiledProblem` 固定问题引用、后端/求解器/算子指纹、精度、容差、事件计划、网格与近似清单；不得自动替换语义不同的后端或求解器。当前支持后端：`ODE`、`DDE`、`DAE`、`RD_PDE`、`SSA`、`CLE`；`CME/FPE/SDE` 明确拒绝。 | `IMPLEMENTED`（`backends.compile/validate_compilation`） |
| FN-21 | 模拟器只接受 `CompiledProblem`；不得接收临时初值、参数或干预。若传入 `theta/context/u`，必须与编译绑定值逐项相等，否则报 `E-REF-001`/`E-CONTEXT-001`；参数扫描或拟合必须派生新问题再编译。 | `IMPLEMENTED`（`backends._runtime_environment/simulate`） |
| FN-22 | 拟合器只更新已声明立即可训练的参数子集；不得改写输入 `ProblemSpec`（内部用 `updated` 派生候选）；返回候选绑定、目标分解、收敛诊断、可识别组合与禁用断言；拟合成功不等于唯一识别。 | `IMPLEMENTED`（`inference.fit`） |
| FN-23 | IO 只允许出现在适配器层；核心数学/生命周期模块不得读文件、网络、环境变量或墙钟。适配器返回带内容摘要的不可变声明，并拒绝未注册格式。 | `IMPLEMENTED`（`data.py`、`intensity_source.py`、`transcriptome_source.py`、`rhea_source.py`）；“核心模块不 import IO”仅评审约束（`TEST-GAP`） |
| FN-24 | 统一副作用规则：任何公开函数不得修改输入对象、其容器或其数组；功能更新只能返回新对象（`FrozenSpec.updated`）；结果数组只读。`freeze_value` 递归复制内建容器，但按引用保留用户算子对象（例如 `RateDAG`），调用方必须视为不可变，这是唯一显式例外。 | `IMPLEMENTED`（`errors.freeze_value`、`specs.FrozenSpec`、`_ResultBase._readonly`） |
| FN-25 | 统一失败模式：值返回函数失败抛 `ContractError`；验证器失败返回报告；运行期数值/域中止返回 `IncompleteResult` 并带诊断。不得用 `None`/空数组/零残差表示失败。 | `IMPLEMENTED`（各类实现；汇总测试 `TEST-GAP`） |
| FN-26 | 随机性只能作为显式参数进入：不得使用模块级全局 RNG、隐式种子或按调度顺序消费共享生成器。`None` 表示系统熵且必须记录 `origin="entropy"`。 | `IMPLEMENTED`（`backends._seed_sequence/simulate`、`reaction.brownian_increment`） |
| FN-27 | `simulate_ready`、`fit_ready`、`identify_ready` 是三个独立就绪级别，`simulate_ready` 由 `validate_compilation` 通过表示，`fit_ready`/`identify_ready` 由 `FitReadinessReport`/`IdentifyReadinessReport` 判定；缺数据/软约束可阻止识别与结论，但不阻止合法正演。 | `IMPLEMENTED`（`backends.validate_compilation`、`inference_contracts`） |
| FN-28 | 缺轴、缺密度、缺掩码、缺参考统计等证据时，评估器必须返回 `NOT_TESTABLE`，不得变成零残差或 `PASS`。 | `IMPLEMENTED`（`constraints.evaluate_constraints/_not_testable`） |

## 4. 输入规则

输入侧的共同思想是：**求值环境必须显式，绑定值必须只读，物理量必须换算，形状与顺序必须命名。** 一个输入若不能在报告中定位（单位、轴、来源摘要），就不足以进入执行。

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-29 | 模型级函数必须显式接收 `(theta,t,context,u)`；编译级方法只读已绑定值（含该时刻计划事件效果）。另传不同值必须报错；参数扫描/拟合派生新 `ProblemSpec`。 | `IMPLEMENTED`（`reaction._environment`、`backends._runtime_environment`） |
| FN-30 | 不做隐式默认、广播或按名猜测：`x` 要么是严格秩一长度 \(N\) 的序列，要么是键恰为 `state_order` 的映射；`theta` 必须覆盖全部声明参数且不含未声明键；数组不转置、不广播；标量形状写 `[]`。 | `IMPLEMENTED`（`reaction._state_vector`、`specs._validate_bindings`） |
| FN-31 | 带单位绑定 `{value,unit}` 必须先换算到**声明参数单位**，再用于边界判定、执行与报告；量纲兼容不等于数值尺度相同（声明 `1/s` 时 `60 1/min` 等于 `1`）。不可解析/不相容单位报 `E-UNIT-001`；无单位绑定按声明单位解释。 | `IMPLEMENTED`（`specs.binding_value_in_declared_unit`、`normalized_parameter_bindings`） |
| FN-32 | 命名轴与顺序是语义：`state_order` 必须恰含全部动态状态一次，`channel_order` 必须恰含全部通道一次；矩阵行/列、结果轴、敏感性轴均按此固定顺序；每轴长度与坐标一致。 | `IMPLEMENTED`（`specs.validate_model`、`reaction._state_axis`） |
| FN-33 | dtype 与有限性：离散计数状态必须为非负整数；连续状态必须有限并落在声明域；布尔不得当数值；任何非有限输入报 `E-NUM-001`/`E-STATE-001`。 | `IMPLEMENTED`（`specs._check_finite/_check_domain`、`reaction._state_vector`、`backends._state_vector`） |
| FN-34 | RNG 入参只接受 `None`、整数种子、`numpy.random.SeedSequence` 或 `numpy.random.Generator`（`bool` 拒绝）；`ensemble_size` 为正整数；集合成员 \(i\) 固定使用 `seed.spawn(size)` 的第 \(i\) 个子流，不随并行调度改变；结果必须记录算法/版本/熵/`spawn_key`。 | `IMPLEMENTED`（`backends._seed_sequence`）；算法当前固定 `PCG64`，可配置算法为 `PLANNED` |
| FN-35 | 事件计划：事件时刻落在闭区间 \([t_0,t_1]\)，按 `(time,order)` 严格递增排列，同一时刻每个事件必须有唯一整数 `order`，同刻写同一变量而未给出全序时报 `E-EVENT-001`；`directive.time/order` 必须与 `ScheduledEvent` 一致；执行时按绝对时刻精确比较，每个事件恰消费一次。 | `IMPLEMENTED`（`specs._validate_events`、`backends._apply_events`） |
| FN-36 | 严格/非严格验证：`validate_model(..., strict=True)` 与 `validate_problem(..., strict=True)` 默认严格；`strict=False` 只可抑制可选提示，不得放过任何硬错误。当前无“可选提示”实现，故 `strict` 尚无行为差异。 | `IMPLEMENTED`（签名与语义；行为差异测试 `TEST-GAP`） |
| FN-37 | 完整绑定与必填元数据：`ProblemSpec` 必须覆盖全部声明参数且只含声明参数；`ConstraintSpec` 的 `id,kind,scope,stage,requires,semantics,tolerance,provenance,hardness` 全部必填，`hardness` 无默认；初值必须是匹配后端的判别标签，不得用单个 `x0` 代替不同语义。 | `IMPLEMENTED`（`specs._validate_bindings/_validate_initial`、`ConstraintSpec.__post_init__`） |
| FN-38 | 外部数据输入：原始计数必须是整数（不得是校正后连续值）；缺测由独立布尔掩码与原因表达，`NaN`/零不是缺测；轴、单位、形状与观测核一致；数据摘要不符必须拒绝。 | `IMPLEMENTED`（`observation.log_prob`、`data.validate_count_data`） |
| FN-39 | 不得接受源代码、闭包、`pickle`、对象数组或加载时执行的表达式作为声明输入；算子只能用注册 ID + 版本 + 类型参数/纯数据 DAG 表示。 | `IMPLEMENTED`（`specs._canonical_value`、适配器拒绝）；通用解码器为 `PLANNED` |

## 5. 输出规则

约束评估的输出不是压缩后的标量损失，而是保留结构的残差块：

\[
\operatorname{Eval}(c_k;\mathcal P)=(r_k,\mathcal I_k,\mathcal M_k),
\]

其中 \(r_k\) 是向量/场残差，\(\mathcal I_k\) 是命名轴、位置、时间、变量与单位，\(\mathcal M_k\) 含掩码、尺度与诊断元数据。只有有效 `SOFT` 块进入

\[
\mathcal L=\sum_{k\in\mathrm{SOFT}} w_k\left\|N_k r_k\right\|^2_{2,\mathrm{mask}}
-\log p(Y\mid\mathcal P)+\sum_r\lambda_r\mathcal L_r ,
\]

且对数似然只进入一次。输出规则保证这三个组成部分在下游仍可被逐项追溯，而不是退化成一个无法解释的总和。

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-40 | 形状/轴固定：`state_change_matrix → int[N,M]`（行=物种、列=通道，按固定顺序）；`propensities → real[M]`；`propensity_jacobian → real[M,N]`；`drift_jacobian → real[N,N]`；`noise_matrix → G[N,K]`；`diffusion → D[N,N]=GG^T`（单位时间协方差，不含 FPE 的 \(1/2\)）；轨迹 `[time,state]`，集合 `[member,time,state]`，敏感性 `[time,state,parameter]`。 | `IMPLEMENTED`（`reaction.py`、`backends.py`、`spatial.RDResult`） |
| FN-41 | 每个数值输出必须带单位标签：结果逐状态 `units`、报告块 `unit`、似然 `unit`；无量纲写 `1`；不得只用字符串 `"unknown"` 冒充满足单位的速率。 | `IMPLEMENTED`（`backends._result_fields`、`ConstraintResidual.unit`、`LogProb.unit`） |
| FN-42 | 两套状态词表严格分离：编译决策只用 `COMPILED/COMPILED_WITH_WARNINGS/REJECTED`（仅编译阶段），检验项只用 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED`；`CheckStatus`/`CompilationStatus` 只是别名，不得交叉使用。 | `IMPLEMENTED`（`errors.CompileStatus/TestStatus`、`ValidationReport.compile_status`、`ConstraintReport.status`） |
| FN-43 | `ConstraintReport` 分块输出：每块含 `constraint_id,axes,unit,values,mask,scale,status,scope`，并保留 `hardness,kind,weight,tolerance,contribution_id`；`contribution_id` 必须唯一，重复即 `E-REF-001`。 | `IMPLEMENTED`（`constraints.ConstraintResidual/ConstraintReport`） |
| FN-44 | `ObjectiveReport` 完全分解：`total`、`soft_terms`、`likelihood_term`、`regularizer_terms`、`excluded`；只聚合有效 `SOFT`，对数似然只进入一次并以负号加入，具名正则项逐项可追溯；任何 HARD 未通过即拒绝求目标。 | `IMPLEMENTED`（`constraints.objective`） |
| FN-45 | 产物必须携带溯源摘要：模拟/敏感性/集合结果含 `model_digest,problem_digest,compiled_digest`；`FitResult` 含 `input_problem_digest` 与自身 `digest`；`ValidationRecord` 类记录绑定观测/数据/模型/问题/编译摘要。 | `IMPLEMENTED`（`_ResultBase`、`inference.FitResult.digest`）；`ValidationRecord` 的字段级持久化为 `PLANNED` |
| FN-46 | `LogProb` 必须绑定证据：`contribution_id,observation_id,group_indices,values,n_valid,total,axes,unit,missing_mask,simulation_summary,kernel_summary,evidence`（数据 SHA、观测规格摘要、问题摘要、模拟摘要、校准摘要）；数学零概率在运行期为 `-inf`，序列化时用 `{"tag":"neg_infinity"}`，不得写 JSON `-Infinity`。 | `IMPLEMENTED`（`observation.LogProb/_likelihood_evidence`） |
| FN-47 | 结果类型必须可判别：`kind ∈ {trajectory, ensemble, incomplete, dae_trajectory, field}`，`axes` 与成员字段区分类型；`IncompleteResult` 不得被下游当作完整 `SimulationResult`；`density` 结果标签为 `PLANNED`。 | `IMPLEMENTED`（`backends._ResultBase`、`dae.DAEResult`、`spatial.RDResult`） |
| FN-48 | 确定性排序：诊断按 `(stage,path,code,object_ref,claim_ids,actual)` 稳定排序；约束块按声明顺序；集合字段在规范化前按 ID 排序；数组顺序是语义，不得排序。 | `IMPLEMENTED`（`errors._diagnostic_key`、`ValidationReport.__post_init__`） |
| FN-49 | 禁止静默强制：部分结果不得冒充完整结果；HARD 不得降为 SOFT；`NaN` 不得变缺测；全遮蔽/缺证据不得当零；`NOT_TESTABLE` 不得写成 `PASS`；单位等价但尺度不同不得跳过换算。 | `IMPLEMENTED`（分散强制；汇总回归测试 `TEST-GAP`） |
| FN-50 | 报告聚合语义：空 `ValidationReport` 为 `ok` 且 `compile_status=COMPILED`；空 `ConstraintReport` 的 `status=NOT_TESTABLE`；警告保留候选但限制结论，不能转成成功证据。 | `IMPLEMENTED`（`errors.ValidationReport`、`constraints.ConstraintReport`） |

## 6. 边界条件规则

以下检查表把“条件 → 必须行为”固定下来；每行是一个独立规则，便于逐条机器核验。新增边界条件时必须同时给出：可触发的最小输入、期望错误码或状态、强制函数、回归测试；缺一不可。未列条件若出现在公开接口，按同类原则处理并先补本文。

| 规则 ID | 条件 | 必须行为（错误码/状态） | 强制点 |
|---|---|---|---|
| FN-51 | 空数组（空输出网格、空约束/通道集合、空状态轴） | 非法必需集合报 `E-TIME-001`/`E-SCHEMA-001`；空证据报 `NOT_TESTABLE`，不得空集即 `PASS` | `specs.validate_problem`、`constraints.evaluate_constraints` |
| FN-52 | \(t_0 \ge t_1\) | `E-TIME-001`，拒绝绑定 | `specs._valid_span/validate_problem` |
| FN-53 | 输出网格非严格递增、重复时刻或越出闭区间 | `E-TIME-001`，拒绝编译 | `specs.validate_problem` |
| FN-54 | `dt < 0`、`dt = 0` 或 CLE 网格不落在 `t0 + k·dt` | `brownian_increment` 拒绝负 `dt`（`E-STATE-001`）；CLE 网格不匹配报 `E-TIME-002`；不得静默插值或半步事件 | `reaction.brownian_increment`、`backends.validate_compilation` |
| FN-55 | 零倾向、零总强度、非法后继 | 非法后继的事件强度置零且不调用测试函数；零强度通道合法；总强度为零且无未来激活才是吸收态，计划参数事件可重新激活 | `reaction.propensities`、`backends._simulate_ssa/_apply_events` |
| FN-56 | 不支持的后端/组合（CME/FPE/SDE、时变 SSA、DDE 计划事件/集合/灵敏度、DAE 未声明方法） | `E-CAP-001`，不自动换用语义不同的算法 | `backends._SUPPORTED_BACKENDS/validate_compilation` |
| FN-57 | 奇异/近奇异 Jacobian、零特征值 | 返回“未决/不可判定”而非 `stable`；不得把分类当结论 | `analysis.stability/jacobian_at` |
| FN-58 | 多值 DAE 根/分支歧义 | `PLANNED`：必须报告分支、初值与残差，不得只返回一个未标注的根；当前 `dae._branch_continuation` 为单分支延拓（`TEST-GAP`） | `dae.py` |
| FN-59 | 非有限值 | 构造/摘要/序列化即拒绝（`E-NUM-001`/`E-SERIAL-001`）；运行期出现返回 `IncompleteResult` 且带终止诊断，不得把 `NaN` 写入完整轨迹 | `specs._check_finite`、`backends._incomplete` |
| FN-60 | 缺失数据/掩码 | 掩码为同形状布尔数组并带缺测原因；`NaN`/零不是缺测；全遮蔽项不得当零；缺必要证据为 `NOT_TESTABLE` | `observation.log_prob`、`constraints._mask_for` |
| FN-61 | 重复 ID（同表内、组合后、报告贡献） | 同表内 `E-SCHEMA-001`，组合后 `E-REF-001`，报告贡献 `E-REF-001`；给出 `object_ref`，不自动合并 | `specs.validate_model`、`lifecycle._check_unique_ids`、`ConstraintReport` |
| FN-62 | 同一时刻冲突事件（写同一变量、循环零时间事件、顺序缺失） | `E-EVENT-001`；同刻事件必须有唯一整数 `order` 全序；不得按哈希迭代顺序执行 | `specs._validate_events` |
| FN-63 | 单位等价但尺度不同的参数（`60 1/min` vs 声明 `1/s`） | 换算到声明单位后再比较/执行/报告；端口单位不同且无显式 converter 报 `E-UNIT-002`；不得因量纲相同就跳过换算 | `specs.binding_value_in_declared_unit`、`lifecycle._validate_port_bindings` |
| FN-64 | 未知字段、未知主版本、未注册算子 | `E-REF-001`/`E-SCHEMA-001`；未识别字段不得删除后重算摘要；未知能力值不得当 `unsupported` 的变体接受；解码器本身为 `PLANNED` | `specs._canonical_value`、`validate_model` |
| FN-65 | 缓存复用但证据改变 | `PLANNED`：任何似然/约束缓存必须同时核对数据 SHA、观测规格、问题、模拟与校准摘要，任一不符拒绝复用；当前 `LogProb.evidence` 已记录绑定，但无缓存 API | `observation.LogProb.evidence` |
| FN-66 | 缺省/不适用/未知字段（`null` vs not_applicable vs unknown） | 必填缺失报 `E-SCHEMA-001`；不适用写 `{status:"not_applicable",reason}`，未知写 `{status:"unknown",reason}` 并执行门禁；`null` 不得通过必填；未知单位不等于无量纲 | `specs` 校验与边界字段约定；解码器 `PLANNED` |
| FN-67 | 运行期域越界（CLE 越出非负域、离散状态非整数） | 返回 `IncompleteResult`（`E-STATE-001`/`E-NUM-001` 诊断），不得静默裁剪/反射；若执行越界近似必须另有 `ApproximationRecord` 并报越界率 | `backends._simulate_cle/_simulate_ssa` |
| FN-68 | 单点输出网格、时间原点平移、事件边界 | 单点网格合法（须落在闭区间）；原点平移不改变事件执行次数；`t0` 初值为事件前状态，同刻输出取事件后状态，日志保留左右极限；区间外事件拒绝（`E-TIME-001`） | `specs.validate_problem`、`backends._apply_events` |

## 7. 错误处理与诊断

错误码不是日志文本，而是可聚合、可定位、可门禁的结构化证据。其族与最小触发条件沿用[数据边界 §5](data-boundaries.md#L351-L403)的硬错误/警告表；下面只固定函数侧语义。

| 家族 | 代表码 | 函数侧含义 |
|---|---|---|
| schema | `E-SCHEMA-001` | 字段缺失、类型/枚举非法、路径不可解析 |
| state | `E-STATE-001` | 状态/化学计量/域非法，或运行越出域 |
| unit | `E-UNIT-001`、`E-UNIT-002` | 缺单位/不相容；单位同维不同尺度且无显式转换 |
| time/event | `E-TIME-001`、`E-TIME-002`、`E-EVENT-001` | 时间区间/网格/事件全序非法 |
| reference | `E-REF-001` | 悬空引用、摘要不符、算子版本未注册 |
| capability | `E-CAP-001` | 后端/求解器/精度能力不足 |
| numeric | `E-NUM-001` | 非有限值、求解失败、部分结果 |
| serial | `E-SERIAL-001` | NFC/安全整数/非有限/不可序列化值 |
| claim | `E-CLAIM-001` | 断言超出允许范围 |

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-69 | 错误目录必须版本化：`ErrorCatalog(version,codes)`；基础目录 `1.0.0` 含 `E-*`/`W-*`，扩展目录只追加新 code 而不改写历史目录；错误码家族按模块归属（schema/state/unit/time/obs/map/int/space/growth/conserv/serv/latent/claim/cap/event/ref/num/serial/approx/notation）。 | `IMPLEMENTED`（`errors.ErrorCatalog`、`DEFAULT_ERROR_CATALOG`、`inference_contracts.INFERENCE_ERROR_CATALOG`）；运行期 code 成员校验为 `TEST-GAP` |
| FN-70 | `Diagnostic` 字段语义固定：`code` 已登记族码；`severity ∈ {ERROR,WARNING,INFO}`；`stage ∈ {schema,model,problem,compile,run,fit,claim}`；`path` 是 JSON Pointer（必须以 `/` 开头或为空串）；`object_ref` 为 `(kind,id)` 或最小摘要；`expected`/`actual` 给最小必要对照，`actual` 不得倾倒大数组；`blocking_scope` 取七级之一或 `None`（警告）；`claim_ids` 为受影响断言；`remedy` 为可执行修复建议。 | `IMPLEMENTED`（`errors.Diagnostic.__post_init__`） |
| FN-71 | 阻断作用域隔离：`blocking_scope` 必须精确到受影响的最小级别；针对单条断言的失败不得阻断无关正演或无关断言；有阻断错误不得发布“可用”产物。 | `IMPLEMENTED`（字段与门禁；隔离行为测试 `TEST-GAP`） |
| FN-72 | 诊断集合确定性排序：按 `(stage,path,code,object_ref,claim_ids,actual)` 稳定排序；合并报告保持该排序且不修改输入报告。 | `IMPLEMENTED`（`errors._diagnostic_key`、`ValidationReport.merge`） |
| FN-73 | 编译决策与检验状态分离，且由报告派生：`ok=无 ERROR`；有无 WARNING 决定 `COMPILED` vs `COMPILED_WITH_WARNINGS`；有 ERROR 即 `REJECTED`。检验状态由证据与容差判定，不由编译状态代替。 | `IMPLEMENTED`（`ValidationReport.compile_status`、`TestStatus`） |
| FN-74 | 值返回函数失败统一抛 `ContractError(report)`，异常携带完整 `ValidationReport`；验证器不抛；`ValidationReport.raise_on_error()` 是唯一显式升级入口；不支持异常的调用点使用等价错误分支。 | `IMPLEMENTED`（`errors.ContractError/contract_error`） |
| FN-75 | 无静默回退、无自动降级：HARD 不降 SOFT；不支持能力不换求解器；`REJECTED` 不生成 `CompiledProblem`；运行失败不返回完整轨迹；WARNING/`NOT_TESTABLE` 永不升级为成功证据。 | `IMPLEMENTED`（`compile`、`objective`、`ConstraintReport.valid`） |
| FN-76 | 运行期失败只可附带标有终止时间的诊断前缀；`IncompleteResult` 的 `time` 末值与诊断共同界定有效前缀，下游不得按完整轨迹使用。 | `IMPLEMENTED`（`backends._incomplete`）；终止时间尚无独立字段，以 `time` 末值表达（`TEST-GAP`） |

## 8. 副作用、确定性与可重放

可重放的验收顺序是：先固定声明摘要，再固定编译配方，最后固定随机流；三者任一变化都必须体现在缓存键或结果证据中。任何一个环节依赖未记录的隐式状态，重放就从“可核对”退化为“看起来像”。

1. 声明：`ModelSpec`/`ProblemSpec` 不可变，摘要覆盖声明内容。
2. 编译：`CompiledProblem` 固定后端、求解器、精度、容差、网格、事件与近似。
3. 运行：显式 RNG + 记录的算法/版本/种子/子流；结果携带三层摘要。
4. 检验：报告绑定数据、规格、问题、模拟与校准摘要。

| 规则 ID | 规则 | 状态与强制点 |
|---|---|---|
| FN-77 | 规格对象与编译产物不可变（含嵌套字段）；对外返回的 `numpy` 数组只读；功能更新返回新对象并产生新摘要；任何函数不得原地写输入。 | `IMPLEMENTED`（`FrozenSpec`、`_ResultBase._readonly`） |
| FN-78 | 缓存键必须覆盖：问题摘要、后端/求解器/算子指纹、精度、容差与数值设置；随机结果另需 RNG 算法/版本/种子/子流、集合大小、平台与依赖版本。`CompiledProblem.digest` 已覆盖前一组字段，可作缓存键组成的基础；完整缓存实现为 `PLANNED`。 | `IMPLEMENTED`（`CompiledProblem.digest`）；缓存机制 `PLANNED` |
| FN-79 | 随机重放保证：同一种子 + 同一编译配方 ⇒ 同一成员分配与同一结果语义；集合成员 \(i\) 恒取第 \(i\) 个子流，并行执行不得改变 seed→member 映射或返回顺序；结果记录 `algorithm/seed_sequence/numpy_version/origin/entropy/spawn_key`。 | `IMPLEMENTED`（`backends._seed_sequence/_member/simulate`） |
| FN-80 | 显式不承诺：跨硬件/跨 BLAS/跨版本的逐位相等；并行调度下的浮点求和次序；全局结构可识别性；贝叶斯后验（`PosteriorPredictiveReport` 是参数自举，不是贝叶斯后验）；未收敛拟合的点估计。 | `IMPLEMENTED`（文档约束；评审） |
| FN-81 | 摘要失效：结构干预生成新模型摘要并使旧问题/编译缓存失效；问题覆盖只使旧问题与编译摘要失效而不改模型摘要；更换绑定值使问题/编译摘要变化而模型摘要不变。 | `IMPLEMENTED`（`interventions.apply_*`、`ProblemSpec.{model,problem,parent}_digest`） |
| FN-82 | 持久化可复现：规范 JSON 编码（键排序、NFC、安全整数、非有限拒绝、特殊值具标签）；不得依赖闭包/pickle/源代码；RFC 8785 完整支持与 `{schema_version,kind,payload}` 信封尚未实现，分别标为“实现差异”和 `PLANNED`。 | `IMPLEMENTED`（`canonical_json`、`LogProb.to_dict`）；信封/解码器 `PLANNED` |
| FN-83 | 摘要与不可变一致：摘要必须覆盖声明内容且对象在摘要前后不可变；`RateDAG` 等算子对象必须有稳定公共编码（`to_dict`），不得让派生索引泄漏进摘要。 | `IMPLEMENTED`（`_canonical_value`、`stable_digest`）；对全部算子类型的覆盖为 `TEST-GAP` |
| FN-84 | 核心函数不得读取墙钟、环境变量、locale、网络或进程状态；输出只依赖参数与已记录的平台/RNG 元数据。 | `IMPLEMENTED`（实现事实；自动化依赖扫描 `TEST-GAP`） |

## 9. 函数族 → 失败模式 → 必须行为 汇总

| 函数族 | 典型失败模式 | 必须行为 | 相关规则 |
|---|---|---|---|
| 纯评估器 | 非法状态/轴/引用，非有限速率 | 抛 `ContractError`；不返回 `NaN`/零；不改输入 | FN-17,29,30,33 |
| 验证器 | 用户契约错误、后级摘要不符 | 返回 `ValidationReport`；不抛异常；阻断精确到作用域 | FN-18,71,74 |
| 构造/绑定 | 重复 ID、端口不兼容、单位/域错误 | 抛 `ContractError`；不返回半成品；输入不变 | FN-19,24,61,63 |
| 编译器 | 能力不足、不支持组合、非整除网格 | `REJECTED` + `E-CAP-001`/`E-TIME-002`；不换求解器、不发产物 | FN-20,56,54 |
| 模拟器 | 域越界、非有限值、非法 ensemble | `IncompleteResult` 或 `ContractError`；不静默裁剪 | FN-21,59,67,76 |
| 随机/集合 | 隐式 RNG、不可重放、成员串流 | 显式 RNG；固定 spawn 分配；记录完整 RNG 元数据 | FN-26,34,79 |
| 观测/似然 | 轴/单位/支持域不符，NaN 当缺测 | 抛 `E-OBS-*`/`E-UNIT-*`；非法观测不是零概率；证据绑定 | FN-38,46,60 |
| 约束/目标 | 缺证据、HARD 失败、全遮蔽 SOFT | `NOT_TESTABLE` 或拒绝目标；HARD 不降级；似然只入一次 | FN-28,42,43,44,49,75 |
| 拟合器 | 非可训练参数、缺证据、未收敛 | 门禁失败抛错；未收敛写 `disabled_claims`；不声称唯一识别 | FN-22,27,80 |
| 适配器 | 摘要不符、未注册格式、可执行负载 | `E-REF-001`/`E-CAP-001`；拒绝加载；返回带摘要声明 | FN-23,39,64 |

## 10. 一致性核对清单

下表是机器核验入口：`强制点` 必须能在当前源码中定位；`验证测试` 用 `文件::类.方法` 给出。标 `TEST-GAP` 的行是诚实缺口，不能当作已覆盖。

| FN | 强制点（函数/模块） | 验证测试（tests/ 下） | 状态 |
|---|---|---|---|
| FN-01 | 本文 §1（评审） | `TEST-GAP`：新增 `tools/verify/check_function_rules.py` 校验每行状态标记 | `IMPLEMENTED`（文档） |
| FN-02 | 本文 §1；`contracts.md` 头部 | `TEST-GAP`：文档评审 | `IMPLEMENTED`（文档） |
| FN-03 | `cytoweave/__init__.py::__all__` | `test_integration.py::PublicIntegrationTests.test_public_entry_point_and_reaction_digest` | `IMPLEMENTED` |
| FN-04 | 模块命名约定 | `TEST-GAP`：AST 扫描 `src/cytoweave/*.py` 模块名 | `TEST-GAP` |
| FN-05 | 函数命名约定 | `TEST-GAP`：AST 检查公开函数词形与前缀 | `TEST-GAP` |
| FN-06 | 类命名约定 | `TEST-GAP`：AST 检查类后缀 | `TEST-GAP` |
| FN-07 | `specs.py`/`errors.py` 枚举定义 | `test_specs.py::BackendContractTests.test_capabilities_use_explicit_enums`；`test_backends.py::CapabilityAndCompilationTests.test_machine_readable_capabilities` | `IMPLEMENTED` |
| FN-08 | `specs._valid_id/_check_id`；`lifecycle._check_unique_ids` | `test_specs.py::ModelValidationTests.test_duplicate_ids_and_dangling_references`；`test_lifecycle.py::ComposeTests.test_same_ids_are_rejected_even_when_declarations_are_equal` | `IMPLEMENTED` |
| FN-09 | `specs.ObservationSpec/InterventionSpec`；`constraints.ConstraintResidual` | `test_integration.py::PublicIntegrationTests.test_kernel_and_data_dual_identity_is_valid`；`test_observation.py::LogProbTests.test_conditional_binomial_value_and_groups` | `IMPLEMENTED` |
| FN-10 | `errors.BASE_ERROR_CODES/DEFAULT_ERROR_CATALOG`；`inference_contracts.INFERENCE_ERROR_CATALOG` | `test_errors.py::ErrorContractTests.test_catalog_is_versioned_and_covers_required_codes`；`test_inference_contracts.py::StageGErrorCatalogTests.test_new_codes_are_not_silently_reused_for_existing_errors`；成员校验 `TEST-GAP` | `IMPLEMENTED` |
| FN-11 | `specs.canonical_json/stable_digest`；`backends.CompiledProblem.digest` | `test_specs.py::ImmutableSpecTests.test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values`；`ProblemValidationTests.test_model_and_problem_digests_are_separate` | `IMPLEMENTED` |
| FN-12 | `tools/verify/check_docs_links.py` | 文档检查器（CI） | `IMPLEMENTED` |
| FN-13 | 评审 + 拒绝矩阵 | `test_constraints.py::ConstraintEvaluationTests.test_hardness_does_not_come_from_constructor_name`；`test_backends.py::CapabilityAndCompilationTests.test_machine_readable_capabilities`；AST 扫描 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-14 | `constraints._constructor`；`specs.ConstraintSpec.__post_init__` | `test_constraints.py::ConstraintEvaluationTests.test_hardness_does_not_come_from_constructor_name`；`test_specs.py::ImmutableSpecTests.test_missing_or_invalid_hardness_fails_at_construction` | `IMPLEMENTED` |
| FN-15 | `__init__.py` 导出与模块 `__all__`；兼容别名 | `test_inference_contracts.py::StageBCompatibilityTests.test_legacy_fit_entry_point_is_not_replaced`；`__all__`/弃用扫描 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-16 | 本文 §3（评审） | `TEST-GAP`：新增按类别分组的契约测试 | `TEST-GAP` |
| FN-17 | `reaction.state_change_matrix/propensities/propensity_jacobian` | `test_reaction.py::PropensityTests.test_negative_and_nonfinite_rates_are_not_masked`；`CLETests.test_drift_noise_and_diffusion_share_reaction_core` | `IMPLEMENTED` |
| FN-18 | `specs.validate_model/validate_problem`；`backends.validate_compilation` | `test_specs.py::ModelValidationTests.test_duplicate_ids_and_dangling_references`；`test_backends.py::CapabilityAndCompilationTests.test_compilation_revalidates_problem_and_bindings` | `IMPLEMENTED` |
| FN-19 | `lifecycle.compose/add_constraint/bind_problem`；`interventions.apply_*` | `test_lifecycle.py::ComposeTests.test_add_constraint_and_bind_problem_return_new_immutable_objects`；`test_lifecycle.py::BindingTests.test_incomplete_or_invalid_binding_raises_contract_error` | `IMPLEMENTED` |
| FN-20 | `backends.validate_compilation/compile` | `test_backends.py::CapabilityAndCompilationTests.test_unsupported_semantic_backends_are_rejected`；`test_backends.py::CapabilityAndCompilationTests.test_time_dependent_ssa_is_rejected`；`test_backends.py::CapabilityAndCompilationTests.test_cle_output_grid_must_match_fixed_step` | `IMPLEMENTED` |
| FN-21 | `backends._runtime_environment/simulate` | `test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_simulate_accepts_no_temporary_initial_or_intervention`；`ODEAndSharedCoreTests.test_wrappers_reject_different_theta` | `IMPLEMENTED` |
| FN-22 | `inference.fit` | `test_stage_b.py::SyntheticFitAndPredictiveTests.test_synthetic_refit_converges_without_mutating_input_problem`；`test_stage_b.py::SyntheticFitAndPredictiveTests.test_local_identifiability_and_disabled_claims_are_explicit` | `IMPLEMENTED` |
| FN-23 | `data.py`、`intensity_source.py`、`transcriptome_source.py`、`rhea_source.py` 适配器 | `test_data.py::CountDataTests.test_object_arrays_and_pickle_dependencies_are_rejected`；`test_data.py::CountDataTests.test_digest_mismatch_is_rejected_before_loading`；`test_transcriptome_source.py::SnapshotTests.test_expected_digests_are_enforced` | `IMPLEMENTED` |
| FN-24 | `errors.freeze_value`、`specs.FrozenSpec.updated`、`_ResultBase._readonly` | `test_specs.py::ImmutableSpecTests.test_nested_containers_are_copied_and_frozen`；`test_specs.py::ImmutableSpecTests.test_functional_update_returns_new_object`；`test_observation.py::DataBindingTests.test_attachment_does_not_modify_model_or_problem` | `IMPLEMENTED` |
| FN-25 | 各实现统一约定 | `test_errors.py::ErrorContractTests.test_raise_on_error_only_raises_for_errors`；`test_errors.py::ErrorContractTests.test_contract_error_helper_constructs_without_raising` | `IMPLEMENTED` |
| FN-26 | `backends._seed_sequence/simulate`、`reaction.brownian_increment` | `test_backends.py::SSATests.test_ssa_is_integer_nonnegative_and_fixed_seed_replays`；`test_reaction.py::RandomAndConstructorTests.test_brownian_zero_dt_does_not_consume_rng_and_seed_replays` | `IMPLEMENTED` |
| FN-27 | `backends.validate_compilation`；`inference_contracts.FitReadinessReport/IdentifyReadinessReport` | `test_inference_contracts.py::FitReadinessTests.test_untimed_and_pseudotime_requests_fail_with_time_code`；`test_inference_contracts.py::FitReadinessTests.test_unsupported_backend_and_likelihood_are_capability_errors` | `IMPLEMENTED` |
| FN-28 | `constraints.evaluate_constraints/_not_testable` | `test_constraints.py::ConstraintEvaluationTests.test_missing_data_is_not_a_zero_pass` | `IMPLEMENTED` |
| FN-29 | `reaction._environment`；`backends._runtime_environment` | `test_backends.py::ODEAndSharedCoreTests.test_wrappers_reject_different_theta` | `IMPLEMENTED` |
| FN-30 | `reaction._state_vector/_environment`；`specs.validate_model` | `test_reaction.py::PropensityTests.test_mapping_order_is_explicit_and_bad_axes_or_states_fail`；`test_specs.py::ModelValidationTests.test_shape_axes_coordinates_and_units_are_checked` | `IMPLEMENTED` |
| FN-31 | `specs.binding_value_in_declared_unit/normalized_parameter_bindings` | `test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_unit_bearing_binding_matches_the_declared_unit`；`test_backends.py::UnitBearingBindingTests.test_bounds_and_domain_use_the_converted_value`；`test_backends.py::CrossBackendScheduledEventTests.test_parameter_event_quantity_is_converted_to_declared_unit` | `IMPLEMENTED` |
| FN-32 | `specs.ModelSpec.{state_order,channel_order}`；`reaction._state_axis` | `test_specs.py::ModelValidationTests.test_channel_order_must_cover_channels_without_duplicates`；`test_data.py::CountDataTests.test_multistate_state_axis_requires_exact_order` | `IMPLEMENTED` |
| FN-33 | `specs._check_finite/_check_domain`；`reaction._state_vector`；`backends._state_vector` | `test_reaction.py::PropensityTests.test_negative_and_nonfinite_rates_are_not_masked`；`test_data.py::CountDataTests.test_float_negative_and_boolean_counts_are_rejected` | `IMPLEMENTED` |
| FN-34 | `backends._seed_sequence/simulate` | `test_backends.py::SSATests.test_invalid_ensemble_and_sensitivities_are_rejected`；`test_backends.py::SSATests.test_ensemble_members_use_replayable_spawned_substreams` | `IMPLEMENTED` |
| FN-35 | `specs._validate_events`；`backends._apply_events` | `test_specs.py::ProblemValidationTests.test_same_time_event_conflicts_and_explicit_total_order`；`test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_same_time_events_apply_in_order_exactly_once_on_every_backend` | `IMPLEMENTED` |
| FN-36 | `specs.validate_model/validate_problem` | `TEST-GAP`：`strict=False` 与 `strict=True` 的差异测试 | `TEST-GAP` |
| FN-37 | `specs._validate_bindings/_validate_initial`；`ConstraintSpec.__post_init__`；`lifecycle.bind_problem` | `test_specs.py::ProblemValidationTests.test_valid_problem_and_complete_parameter_binding`；`ImmutableSpecTests.test_missing_or_invalid_hardness_fails_at_construction` | `IMPLEMENTED` |
| FN-38 | `observation.log_prob`；`data.validate_count_data` | `test_observation.py::LogProbTests.test_illegal_observations_are_errors_not_zero_probability`；`test_observation.py::LogProbTests.test_mask_reduces_valid_groups_without_using_nan`；`test_data.py::CountDataTests.test_missing_mask_and_reasons_are_explicit` | `IMPLEMENTED` |
| FN-39 | `specs._canonical_value`；适配器拒绝逻辑 | `test_data.py::CountDataTests.test_object_arrays_and_pickle_dependencies_are_rejected`；通用解码器 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-40 | `reaction.state_change_matrix/propensity_jacobian`；`backends.diffusion` | `test_reaction.py::StoichiometryTests.test_water_synthesis_and_atom_directions`；`GeneratorTests.test_flow_diffusion_and_scalar_ito_formula`；`test_backends.py::ODEAndSharedCoreTests.test_ode_cle_drift_and_diffusion_share_one_reaction_core` | `IMPLEMENTED` |
| FN-41 | `backends._result_fields`；`ConstraintResidual.unit`；`LogProb.unit` | `test_observation.py::LogProbTests.test_axis_unit_and_simulation_summary_mismatch_are_rejected`；`test_integration.py::PublicIntegrationTests.test_propensity_units_are_parseable_and_checked_at_compile` | `IMPLEMENTED` |
| FN-42 | `errors.CompileStatus/TestStatus`；`ValidationReport.compile_status`；`ConstraintReport.status` | `test_errors.py::ErrorContractTests.test_warning_does_not_become_success_evidence`；`test_constraints.py::ObjectiveRoutingTests.test_hard_soft_test_are_strictly_separated` | `IMPLEMENTED` |
| FN-43 | `constraints.ConstraintReport/ConstraintResidual` | `test_constraints.py::ObjectiveRoutingTests.test_duplicate_contributions_and_all_masked_soft_are_rejected`；`test_constraints.py::ObjectiveRoutingTests.test_hard_soft_test_are_strictly_separated` | `IMPLEMENTED` |
| FN-44 | `constraints.objective` | `test_constraints.py::ObjectiveRoutingTests.test_log_prob_is_subtracted_once`；`test_constraints.py::ObjectiveRoutingTests.test_failed_or_untestable_hard_invalidates_objective` | `IMPLEMENTED` |
| FN-45 | `backends._ResultBase`；`inference.FitResult.digest` | `test_specs.py::ProblemValidationTests.test_model_and_problem_digests_are_separate`；`test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_compiled_recipe_and_result_arrays_are_immutable` | `IMPLEMENTED` |
| FN-46 | `observation.LogProb/_likelihood_evidence/to_dict` | `test_observation.py::LogProbTests.test_mathematical_zero_has_runtime_inf_and_serialization_tag`；`test_observation.py::LogProbTests.test_axis_unit_and_simulation_summary_mismatch_are_rejected` | `IMPLEMENTED` |
| FN-47 | `backends.SimulationResult/EnsembleResult/IncompleteResult`；`dae.DAEResult`；`spatial.RDResult` | `test_backends.py::CLEBoundaryTests.test_cle_domain_exit_is_not_silently_clipped`；`SSATests.test_ensemble_members_use_replayable_spawned_substreams` | `IMPLEMENTED` |
| FN-48 | `errors._diagnostic_key/ValidationReport.__post_init__` | `test_errors.py::ErrorContractTests.test_report_sorts_by_stage_path_and_code`；`test_errors.py::ErrorContractTests.test_merge_returns_new_sorted_report` | `IMPLEMENTED` |
| FN-49 | 分散强制（`compile/objective/_incomplete`） | `test_constraints.py::ConstraintEvaluationTests.test_missing_data_is_not_a_zero_pass`；`test_backends.py::CLEBoundaryTests.test_cle_domain_exit_is_not_silently_clipped`；汇总 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-50 | `errors.ValidationReport`；`constraints.ConstraintReport` | `test_errors.py::ErrorContractTests.test_warning_does_not_become_success_evidence`；`test_constraints.py::ObjectiveRoutingTests.test_failed_or_untestable_hard_invalidates_objective` | `IMPLEMENTED` |
| FN-51 | `specs.validate_problem`；`constraints.evaluate_constraints` | `test_specs.py::ProblemValidationTests.test_time_span_and_strict_output_grid`；空证据测试 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-52 | `specs._valid_span/validate_problem` | `test_specs.py::ProblemValidationTests.test_time_span_and_strict_output_grid` | `IMPLEMENTED` |
| FN-53 | `specs.validate_problem` | `test_specs.py::ProblemValidationTests.test_time_span_and_strict_output_grid` | `IMPLEMENTED` |
| FN-54 | `reaction.brownian_increment`；`backends.validate_compilation` | `test_reaction.py::RandomAndConstructorTests.test_brownian_zero_dt_does_not_consume_rng_and_seed_replays`；`test_backends.py::CapabilityAndCompilationTests.test_cle_output_grid_must_match_fixed_step` | `IMPLEMENTED` |
| FN-55 | `reaction.propensities`；`backends._simulate_ssa/_apply_events` | `test_backends.py::SSATests.test_absorbing_zero_total_propensity_remains_inactive`；`test_backends.py::CrossBackendScheduledEventTests.test_ssa_absorbing_state_reactivates_after_parameter_event` | `IMPLEMENTED` |
| FN-56 | `backends._SUPPORTED_BACKENDS/validate_compilation` | `test_backends.py::CapabilityAndCompilationTests.test_unsupported_semantic_backends_are_rejected`；`test_stage_c.py::DelayedRateTests.test_delayed_channels_do_not_enter_ode_ssa_or_cle` | `IMPLEMENTED` |
| FN-57 | `analysis.stability/jacobian_at` | `test_stage_c.py::QualitativeAnalysisTests.test_zero_jacobian_is_undetermined_not_stable` | `IMPLEMENTED` |
| FN-58 | `dae._branch_continuation`（单分支） | `TEST-GAP`：分支歧义与多根枚举测试 | `PLANNED` |
| FN-59 | `specs._check_finite`；`backends._incomplete`；`observation.LogProb` | `test_specs.py::ImmutableSpecTests.test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values`；`test_reaction.py::PropensityTests.test_negative_and_nonfinite_rates_are_not_masked` | `IMPLEMENTED` |
| FN-60 | `observation.log_prob`；`constraints._mask_for` | `test_observation.py::LogProbTests.test_mask_reduces_valid_groups_without_using_nan`；`test_constraints.py::ConstraintEvaluationTests.test_missing_data_is_not_a_zero_pass` | `IMPLEMENTED` |
| FN-61 | `specs._duplicates/validate_model`；`lifecycle._check_unique_ids`；`ConstraintReport` | `test_specs.py::ModelValidationTests.test_duplicate_ids_and_dangling_references`；`test_constraints.py::ObjectiveRoutingTests.test_duplicate_contributions_and_all_masked_soft_are_rejected` | `IMPLEMENTED` |
| FN-62 | `specs._validate_events` | `test_specs.py::ProblemValidationTests.test_same_time_event_conflicts_and_explicit_total_order`；`test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_same_time_events_apply_in_order_exactly_once_on_every_backend` | `IMPLEMENTED` |
| FN-63 | `specs.binding_value_in_declared_unit`；`lifecycle._validate_port_bindings` | `test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_unit_bearing_binding_matches_the_declared_unit`；`test_interventions.py::ProblemOverrideTests.test_parameter_overrides_with_equivalent_units_have_identical_dynamics`；`test_lifecycle.py::ComposeTests.test_port_units_axes_and_domain_are_checked` | `IMPLEMENTED` |
| FN-64 | `specs._canonical_value`；`validate_model` 的算子版本检查 | `test_data.py::CountDataTests.test_object_arrays_and_pickle_dependencies_are_rejected`；解码器 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-65 | `observation.LogProb.evidence`（无缓存 API） | `TEST-GAP`：缓存复用/证据不符拒绝测试 | `PLANNED` |
| FN-66 | `specs` 校验与边界字段约定 | `test_data.py::CountDataTests.test_missing_mask_and_reasons_are_explicit`；解码器 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-67 | `backends._simulate_cle/_simulate_ssa` | `test_backends.py::CLEBoundaryTests.test_cle_domain_exit_is_not_silently_clipped`；`test_stage_d.py::ReactionDiffusionTests.test_dirichlet_outward_flux_reduces_mass_with_discrete_balance` | `IMPLEMENTED` |
| FN-68 | `specs.validate_problem`；`backends._apply_events` | `test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_origin_shift_does_not_change_the_event_count`；`test_backends.py::CrossBackendScheduledEventTests.test_event_before_time_origin_is_rejected`；`test_backends.py::CrossBackendScheduledEventTests.test_initial_and_final_outputs_are_event_right_limits` | `IMPLEMENTED` |
| FN-69 | `errors.ErrorCatalog`；`inference_contracts.INFERENCE_ERROR_CATALOG` | `test_errors.py::ErrorContractTests.test_catalog_is_versioned_and_covers_required_codes`；`test_inference_contracts.py::StageGErrorCatalogTests.test_extension_catalog_is_versioned_and_adds_gauge_codes` | `IMPLEMENTED` |
| FN-70 | `errors.Diagnostic.__post_init__` | `test_errors.py::ErrorContractTests.test_diagnostic_payload_is_deeply_immutable`；`test_errors.py::ErrorContractTests.test_report_sorts_by_stage_path_and_code` | `IMPLEMENTED` |
| FN-71 | `errors.BlockingScope`；各验证器；`inference_contracts` 门禁 | `TEST-GAP`：单条 claim 失败不阻断无关正演的集成测试 | `IMPLEMENTED`（部分） |
| FN-72 | `errors._diagnostic_key/ValidationReport` | `test_errors.py::ErrorContractTests.test_report_sorts_by_stage_path_and_code`；`test_errors.py::ErrorContractTests.test_merge_returns_new_sorted_report` | `IMPLEMENTED` |
| FN-73 | `errors.CompileStatus/TestStatus`；`ValidationReport.compile_status`；`ConstraintReport.status` | `test_errors.py::ErrorContractTests.test_warning_does_not_become_success_evidence`；`test_errors.py::ErrorContractTests.test_raise_on_error_only_raises_for_errors`；`ConstraintReport.status` 聚合 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-74 | `errors.ContractError/contract_error` | `test_errors.py::ErrorContractTests.test_contract_error_helper_constructs_without_raising`；`test_errors.py::ErrorContractTests.test_raise_on_error_only_raises_for_errors` | `IMPLEMENTED` |
| FN-75 | `backends.compile`；`constraints.objective`；`ConstraintReport.valid` | `test_constraints.py::ObjectiveRoutingTests.test_failed_or_untestable_hard_invalidates_objective`；`test_backends.py::CapabilityAndCompilationTests.test_unsupported_semantic_backends_are_rejected` | `IMPLEMENTED` |
| FN-76 | `backends._incomplete` | `test_backends.py::CLEBoundaryTests.test_cle_domain_exit_is_not_silently_clipped`；终止时间字段 `TEST-GAP` | `IMPLEMENTED`（部分） |
| FN-77 | `specs.FrozenSpec`；`backends._ResultBase._readonly` | `test_specs.py::ImmutableSpecTests.test_nested_containers_are_copied_and_frozen`；`test_backends.py::ImmutabilityAndSimulationInterfaceTests.test_compiled_recipe_and_result_arrays_are_immutable` | `IMPLEMENTED` |
| FN-78 | `backends.CompiledProblem.digest` | `TEST-GAP`：缓存键组成与失效测试 | `IMPLEMENTED`（仅摘要） |
| FN-79 | `backends._seed_sequence/_member/simulate` | `test_backends.py::SSATests.test_ensemble_members_use_replayable_spawned_substreams`；`test_stage_b.py::SyntheticFitAndPredictiveTests.test_parametric_bootstrap_predictive_checks_replay_exactly` | `IMPLEMENTED` |
| FN-80 | 本文 §8（评审） | `TEST-GAP`：无需自动化，评审记录 | `IMPLEMENTED`（文档） |
| FN-81 | `interventions.apply_structural_intervention/apply_problem_override`；`ProblemSpec` 摘要 | `test_interventions.py::ProblemOverrideTests.test_parameter_override_preserves_model_and_changes_problem_digest`；`test_specs.py::ProblemValidationTests.test_model_and_problem_digests_are_separate` | `IMPLEMENTED` |
| FN-82 | `specs.canonical_json`；`observation.LogProb.to_dict` | `test_specs.py::ImmutableSpecTests.test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values`；`test_observation.py::LogProbTests.test_mathematical_zero_has_runtime_inf_and_serialization_tag` | `IMPLEMENTED`（信封 `PLANNED`） |
| FN-83 | `specs._canonical_value/stable_digest` | `TEST-GAP`：全算子类型编码覆盖测试 | `IMPLEMENTED`（部分） |
| FN-84 | 核心模块（评审） | `TEST-GAP`：以 monkeypatch 检测 core 对 `time/env/locale` 的依赖 | `TEST-GAP` |

> 实现差异：§5、§7、§8 中的以下契约目前只有声明与部分实现，不得当作已落地行为：(1) `{schema_version,kind,payload}` 持久化信封与解码器未实现，`canonical_json` 自述“不声称完整 RFC 8785”；(2) `LogProb` 虽绑定 `evidence`，但没有缓存复用 API，FN-65 的拒绝规则无强制点；(3) `IncompleteResult` 没有独立终止时间字段，只用 `time` 末值表达有效前缀；(4) DAE 只有单分支延拓，多值根/分支歧义报告未实现；(5) `ConstraintReport.status` 的全局聚合（FAIL 优先于 NUMERICALLY_UNRESOLVED 等）缺少直接测试；(6) `ErrorCatalog` 只做版本化声明，`Diagnostic.code` 未在运行期校验是否登记在目录中；(7) `density` 结果标签尚无可执行结果类，RD 场用 `field`，DAE 用 `dae_trajectory`。

## 11. 形式化审计增补规则（2026-12）

本轮审计（[报告](../audit/formalization-audit-2026-12.md)）新增或确认以下函数级规则，编号接续 §2–§9，并已并入 §10 的机器核对表。它们针对已复现的验证器缺陷、错误目录缺口与文档-代码偏差，而不是新的 API。

| 规则 ID | 规则 | 状态与强制点 | 相关审计条目 |
|---|---|---|---|
| FN-85 | **验证器必须全域可返回**：`validate_model / validate_problem / validate_compilation` 对任意可构造输入（含空、重复、乱序、同刻多事件、跨时刻事件组）只能返回 `ValidationReport`，不得抛 `TypeError/IndexError/KeyError`；实现内部不得用“某集合的全局索引”去索引另一集合。 | `IMPLEMENTED`（`specs._validate_events` 已修复；回归 `test_specs.py::ProblemValidationTests.test_several_ordered_events_at_multiple_times_do_not_crash_the_validator`） | F-CODE-01 |
| FN-86 | **错误码必须登记**：任何进入公开 `Diagnostic.code` 的字面码必须属于 `DEFAULT_ERROR_CATALOG` 或[数据边界 §5.2.1](../design/data-boundaries.md#521-扩展错误目录)登记的扩展目录；码格式为 `E-<FAMILY>-<3位数字>` 或 `W-<FAMILY>-<3位数字>`。历史别名（如 `E-SOURCE-CONFLICT`）只允许出现在已发布产物中，新代码不得使用。 | `PARTIAL`：目录与扩展目录已建立；运行期成员校验与“未登记码”扫描仍待接入 CI（`TEST-GAP`） | F-CODE-07 |
| FN-87 | **集合字段摘要必须与声明顺序无关**：`entities/parameters/channels/observations/interventions/constraints/approximations` 按 `id` 规范化后再进摘要；有语义的数组（`state_order/channel_order`、事件顺序、输出网格）保持顺序。 | `PLANNED`（当前 `canonical_json` 保留元组顺序；已登记为 [数据结构规范 DIFF-13](data-structure-spec.md#7-实现差异与待办)） | F-CODE-08 |
| FN-88 | **单位等价绑定应有单一证据身份**：同一物理约定（如 `60 1/min` 与 `1 1/s`）用于同一参数时，动态结果、边界判定与报告数值必须一致；若 `problem_digest` 仍对拼写敏感，必须在文档中明示“摘要不是物理等价类”，不得据摘要不等推断问题不同。 | `PARTIAL`：执行/边界已规范化；`problem_digest` 仍保留原始绑定拼写（[DIFF-16](data-structure-spec.md#7-实现差异与待办)） | F-CODE-08、本审计 §6 |
| FN-89 | **跨层结果必须自描述**：当 `approximations` 携带 `volume`/`scaling` 而状态被计算为 `x=X/Ω` 时，结果 `units`/`validity_domain` 必须随映射声明，不得继续标为 `molecule`/`nonnegative_integer`；否则须在结果诊断中显式写明“标签未随体积映射更新”。 | `PLANNED`（当前 `_result_fields` 直接取 `VariableSpec` 标签；[DIFF-18](data-structure-spec.md#7-实现差异与待办)） | F-CODE-14 |
| FN-90 | **越界倾向的处理必须显式**：倾向函数在非法后继上定义为 0 是计数过程的定义域约定，不等同于“声明速率在合法域内为正”的模型错误；编译期应区分两者，并在诊断/近似记录中说明，不得把数学上为正的速率静默改零而不留痕迹。 | `PARTIAL`：`reaction.propensities` 置零但未产出诊断；文档口径已在 §3.2 澄清（[约束系统](constraint-system.md#design-composition)） | F-CODE-03 |
| FN-91 | **跨层编译的近似声明分级**：只改变数值求解方式（同一状态语义的 ODE/CLE 时间推进）时，结果必须记录连续延拓与体积假设；改变状态语义（计数→浓度/密度、CME→CLE 声称极限）时必须携带 `ApproximationRecord`。不得用“能编译”代替“已声明近似”。 | `PARTIAL`：`validate_compilation` 尚不强制 ODE/CLE 的跨层记录；[DIFF-12](data-structure-spec.md#7-实现差异与待办) | F-CODE-12 |
| FN-92 | **能力表与后端注册必须同源**：文档中的后端能力矩阵只能由 `backend_capability` 生成或逐项核对；`NOT_IMPLEMENTED` 的后端（CME/FPE/通用 SDE/POP_DDE/hybrid）不得在文档中被读成可用能力。 | `IMPLEMENTED`（`backends._SUPPORTED_BACKENDS` 为唯一注册表；文档已按状态标记，见[约束系统 §8](constraint-system.md#8-后端能力与失败策略)） | F-CODE-02 |

## 12. 与其它规范的关系

- 数学定义、公式与验收门槛：[可组装约束系统](constraint-system.md)。
- 数据类型、不变量、生命周期与交换格式：[数据结构规范](data-structure-spec.md)。
- 数据接入、可识别性与拒绝条件：[数据语义边界](data-boundaries.md)。
- 本轮审计证据、修订清单与残余风险：[形式化审计报告](../audit/formalization-audit-2026-12.md)。
- 当本文与上述文档冲突时，按“实现事实 → 数据结构规范 → 本文 → 其他设计文档”的顺序判定，且必须在审计报告中登记冲突。

### 11.1 2026-12 开发实施状态（WP-1…WP-4）

2026-12 开发方向规划实施后，下列规则状态更新；新增 `FN-93`/`FN-94`。未列出的规则保持 §10 原状态。

| 规则 | 新状态 | 强制点/测试 | 说明 |
|---|---|---|---|
| `FN-85` 验证全域性 | `IMPLEMENTED` | `specs._model_collections_are_traversable`、`_validate_bindings` 早退、`_validate_events` 类型守卫；`tests/test_specs.py` 新增坏模型/集合/事件反例 | 无效嵌套声明与错误模型不再解引用；问题级独立字段仍检查 |
| `FN-86` 错误码登记 | `PARTIAL` | 静态扫描保持 CI；新 `W-MAP-001` 使用已登记码 | 运行期成员校验仍未接入 |
| `FN-87` 集合顺序摘要 | `PARTIAL`（新增旁路） | `identity.semantic_digest` 在 `semantic-v1` 投影内排序；原始摘要不变 | 排序是语义身份的一部分，不改原始**证据**摘要 |
| `FN-88` 单位等价证据 | `PARTIAL`（双身份） | `identity.semantic_digest` 归一等价绑定；`problem_digest` 仍敏感 | 语义等价的绑定共享语义身份，但不共享原始摘要；不得据语义摘要复用运行结果 |
| `FN-89` 结果自描述 | `IMPLEMENTED` | `backends.StateOutputSemantics`、`_result_fields`；`test_scaled_results_report_mapped_units_and_domain`、`test_incomplete_result_preserves_output_semantics` | 体积缩放未声明目标单位时报告 `unit="undetermined"` + `W-MAP-001`，永不静默复用 `molecule` |
| `FN-91` 跨层声明分级 | `IMPLEMENTED`（声明门） | `specs._validate_approximations`（`E-APPROX-001`/`E-UNIT-001`）；`test_claimed_density_without_mapping_is_rejected` | 改变状态语义（volume/level change）必须声明 mapping/assumptions/validity；集中状态机（`DIFF-12`）仍低优先 |
| `FN-93` 双身份规则（新增） | `IMPLEMENTED` | `identity.semantic_digest(spec, profile="semantic-v1")`；`tests/test_identity.py` | 原始摘要与语义摘要并存；语义摘要必须包含 profile 名与版本；未知 profile/未验证输入一律拒绝；不作为运行/缓存键 |
| `FN-94` 结果语义不变量（新增） | `IMPLEMENTED` | `backends._ResultBase.__post_init__` 校验 `units`/`validity_domain` 与 `output_semantics` 逐项一致 | 成功、集合、灵敏度与 `IncompleteResult` 共用同一投影；`output_semantics` 为派生字段，不进入编译摘要 |
| `FN-95` 严格交换往返（新增） | `IMPLEMENTED`（`RateDAG` 切片） | `serialization.encode_envelope/decode_envelope`；`tests/test_serialization.py` | 三字段信封 `{schema_version,kind,payload}`，只支持 `1.0.0`/`RateDAG`；重复键、未知字段、非有限数、非 NFC、超安全整数、未知算子一律拒绝；往返保持求值与 `stable_digest`；不声称 RFC 8785 或全模型交换 |

### 11.2 2026-12 修复实施状态（RP-1…RP-3）

2026-12 修复计划实施后新增以下规则与状态更新。未列出的规则保持 §10/§11.1 的状态。

| 规则 | 新状态 | 强制点/测试 | 说明 |
|---|---|---|---|
| `FN-96` 数值可表示性（新增） | `IMPLEMENTED` | `specs._representable_float`、`backends._finite_float`、`cross_scale._finite_real`；`tests/test_specs.py::test_huge_volume_returns_report` 等 | 进入验证/编译的数值字段不可表示时返回带 JSON-Pointer 的诊断；不得把 `OverflowError/ValueError` 泄漏给调用者。只覆盖已接入的字段边界，不等于所有模块全域证明 |
| `FN-97` 诊断幂等（新增） | `IMPLEMENTED` | `backends._ResultBase.__post_init__`；`tests/test_backends.py` 的 replace/截断/集合用例 | 结果派生警告按 `(code,stage,path)` 去重；原始失败诊断保留且顺序不变 |
| `FN-98` 输入入口一致性（新增） | `IMPLEMENTED`（`RateDAG` 交换切片） | `serialization.decode_rate_dag_payload`、`RateDAG.from_dict`（唯一严格入口）；`tests/test_serialization.py` | 同一合法 DAG 的 dict 与文本入口使用同一严格校验与同一指针；`RateDAG.from_dict(..., strict=False)` 与 `_from_legacy_dict` 已退役（调用抛 `TypeError`）；`RateNode.from_dict` 保留独立 `strict` 逃逸，不在该承诺内 |
| `FN-89` 结果自描述 | 保持 `IMPLEMENTED` | 同上 §11.1；新增 `W-MAP-001` 幂等与 `cross_scale.volume_unit` 对照 | 单位未确定仍显式标记，不因修复而放宽 |
| `FN-91` 跨层声明分级 | 保持 `IMPLEMENTED` | `_validate_approximations` 区分 same-scale relabel 与 count/density/concentration 物理主张 | same-scale 不要求 Omega；跨量纲降层仍要求 volume+mapping |
| `FN-86` 错误码登记 | `PARTIAL` | `E-BRANCH-001` 已登记；`LEGACY_ERROR_ALIASES` 只做路由映射 | 历史 `E-SOURCE-CONFLICT` 发射未改名；运行期码成员校验仍未全闭包 |

### 11.3 2026-12 残余修复状态（NX-1…NX-4）

2026-12 残余修复计划实施后新增以下规则；未列出的规则保持 §10/§11.1/§11.2 状态。

| 规则 | 状态 | 强制点/测试 | 说明 |
|---|---|---|---|
| `FN-99` 错误码运行期闭包（新增） | `IMPLEMENTED` | `errors.REGISTERED_ERROR_CODES`、`Diagnostic.__post_init__`；`tests/test_errors.py` | 未登记码（含动态拼接）在 `Diagnostic` 构造时拒绝；遗留别名经 `canonical_error_code` 接受但不改写原码；目录版本随成员快照升 minor |
| `FN-86` 错误码登记 | `IMPLEMENTED`（遗留迁移除外） | 同上 + CI 的 AST 扫描 | 原 `E-SOURCE-CONFLICT`/`E-ENTITY-MAP-001` 发射保持到维护者批准的兼容窗口结束（`DIFF-17`） |
| `FN-100` 公开节点读取严格（新增） | `IMPLEMENTED` | `RateNode.from_dict(strict=True)`、`serialization._decode_node`；`tests/test_serialization.py` | 公开 `from_dict` 默认严格；未知字段/非 NFC/超安全整数/非有限数/`__type__` 按 JSON Pointer 拒绝；`RateNode.from_dict(strict=False)` 是唯一保留的节点级弃用逃逸；`RateNode.to_dict()` 可严格往返 |
| `FN-101` 用户标量边界（新增） | `IMPLEMENTED`（覆盖清单） | `_numeric.representable_float`；`feasibility/observation/constraints/inference/omics/intensity_omics/pathway_omics/analysis/spatial/specs` 入口；`tests/test_scalar_boundaries.py` | 类型允许但不可表示的标量走原有拒绝路径，不泄漏 `OverflowError`；数组、求解器内部与未列模块不在本承诺内 |
| `FN-102` 派生标签确定性（新增） | `IMPLEMENTED` | `backends._output_semantics`；`tests/test_backends.py`、`tests/test_identity.py` | 派生 `approximation_ids` 与 `W-MAP-001.actual` 按 ID 排序；原始声明顺序、轴、摘要、数值不变；不承诺结果对象整体逐字节相同 |

### 11.4 2026-12 解冻状态（A…F）

2026-12 解冻计划实施后新增规则；科学门禁不变。

| 规则 | 状态 | 强制点/测试 | 说明 |
|---|---|---|---|
| `FN-103` 错误码单向迁移（新增） | `IMPLEMENTED` | 31 处发射改为 `E-SOURCE-003`/`E-SOURCE-004`；5 个精确断言、build 工具与 Notebook 同步；`tests/test_errors.py` 别名读取 | 源码不再发射旧拼写；历史输入经 `canonical_error_code` 读取；同一事件不得双码 |
| `FN-104` 声明门 API（新增） | `IMPLEMENTED` | `claims.validate_claims/ClaimGateReport`；`tests/test_claims.py` | 三态、缺失证据不 ALLOW、未知证据 `E-CLAIM-001`、确定性排序、JSON 安全报告 |
| `FN-105` 缓存 API（新增） | `IMPLEMENTED` | `cache.CompileCache`；`tests/test_cache.py` | opt-in 目录、内容寻址、原子写、严格读、不执行载荷、可重建等价编译物 |
| `FN-106` 生命周期守卫（新增） | `IMPLEMENTED`（前置守卫） | `lifecycle_state.ensure_transition/transition_table`；4 个入口；`tests/test_lifecycle_state.py` | 集中表 + 非法转移 `E-STATE-001`；不改签名/摘要；`backends/simulate` 尚未接线 |
| `FN-107` 声明信封（新增） | `IMPLEMENTED`（v1） | `serialization.encode_declaration/decode_declaration`；`tests/test_serialization.py` | 静态类/字段白名单、严格树校验、解码后验证；无迁移/无执行/数组按引用 |
