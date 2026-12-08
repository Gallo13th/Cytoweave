# Cytoweave Stage E：单位化、可插拔通路整合规范

> 版本：v0.6
> 状态：**E0–E3 `IMPLEMENTED`**。E0／E1 已支持同一模块的多实例化（`instance_id` 命名空间、实例级端口引用、约束处置、需求评估与证书重验）；E2 已实现 Reactome 固定 release／快照摘要适配、版本化实体映射、独立动力学覆盖与冲突报告；E3 已在同一合成 E1 潜在系统上实现转录组、蛋白组和代谢组的独立观测、单位校准、联合约束与条件似然聚合。真实记录只能经由 `PathwayModuleSpec` 进入 E1；真实组学观测接入的演示与观测核已分别实现（见 [Stage E 真实组学演示](stage-e-real-omics-demo.md) 与 [Stage F1 强度观测核](stage-f1-intensity-observation.md)），但真实参数拟合、绝对定量与唯一动力学识别仍未开启；联合观测仍不自动开启 `simulate / fit / identify` 门禁。
> 上游规范：[AIVC 可组装约束系统：数学形式化与函数设计](constraint-system.md#design-composition)；[AIVC 数据语义边界与可机器检查约束](data-boundaries.md)。  
> 数学优先级：反应通道、生成元、守恒、量纲和近似前提优先；数据库名称、通路名称和软件便捷性其次。

---

<a id="stage-e-core"></a>

## 0. 核心决定

Stage E 的目标不是建立一个包含所有通路的巨型方程组，而是建立一种**可编译的通路组装语言**：

1. **通路模块是带端口的开放系统。** 模块提供实体、变量、反应、调控、约束、端口和证据，不携带某个细胞问题的唯一初值或最终边界。
2. **细胞类型是情境，不是速率里的条件字符串。** 每个细胞类型或实验情境通过显式 `ContextProfile` 生成独立、不可变的组装计划。
3. **关注范围决定系统边界。** `FocusSpec` 选择通路、反应、区室、动力学层和研究断言；被排除的过程必须删除、替换或边界化，不能无声消失。
4. **结构选择与数值调制分离。** 模块是否存在是组装期结构操作；连续的情境依赖调制必须写成速率 DAG、参数或输入，不能用任意的 `context_score` 乘到所有反应上。
5. **解耦必须闭合端口。** 删除模块后暴露的变量、通量、输入和约束必须显式处理；有未闭合引用时拒绝编译。
6. **约束硬度不因情境改变。** 情境可以激活、排除或替换约束，但不能把 `HARD` 自动降级为 `SOFT`，也不能把数据库注释自动提升为 `HARD`。
7. **所有派生都是纯函数。** 选择、连接、解耦、替换和约化均返回新计划、新模型及新摘要，不修改父对象。
8. **通路模块不是第二套动力学格式。** 模块规范化后仍编译为现有 `ModelSpec`；CME、CLE、ODE、FPE、PDE 等继续由同一反应／生成元核心派生。

### 0.1 非目标

- 不以“覆盖全部数据库”作为首个里程碑。
- 不按基因名猜测蛋白、复合物、代谢物或反应身份。
- 不把调控邻接边直接写入计量矩阵。
- 不在 `simulate` 时临时切换通路、细胞类型或模型结构。
- 不把单细胞快照、伪时序或静态代谢物浓度解释为唯一动力学或通量证据。
- 不允许一个全局损失掩盖模块来源、约束冲突和不可检验项。

---

<a id="stage-e-math"></a>

## 1. 数学对象：从模块库到情境化问题

### 1.1 通路模块

第 \(m\) 个通路模块记为

\[
B_m=(\mathcal E_m,\mathcal X_m,\Theta_m,\mathcal R_m,
\mathcal K_m,\mathcal P_m,\mathcal Q_m,\mathcal V_m,\Pi_m),
\]

其中：

- \(\mathcal E_m\)：基因、转录本、蛋白、复合物、代谢物、区室等实体；
- \(\mathcal X_m\)：具有唯一所有者、单位、支持域和命名轴的变量；
- \(\Theta_m\)：参数声明，不在模块中绑定某个细胞问题的唯一数值；
- \(\mathcal R_m\)：反应通道及调控到通道节点的映射；
- \(\mathcal K_m\)：带作用域、阶段、证据和硬度的约束；
- \(\mathcal P_m\)：供其他模块连接的公开端口；
- \(\mathcal Q_m\)：模块成立所需的情境、输入、边界和近似前提；
- \(\mathcal V_m\)：来源、证据等级、版本和验证记录；
- \(\Pi_m\)：模块内部端口和速率 DAG 的连接定义。

对可表示为生化反应的模块，主事实仍是

\[
R_j:\sum_i m_{ji}S_i\rightarrow\sum_i n_{ji}S_i,
\qquad
\nu_j=(n_{j1}-m_{j1},\ldots,n_{jN}-m_{jN})^\top,
\]

以及非负倾向函数 \(a_j\)。不得为同一反应分别手写 SSA、ODE 和随机项后再叠加。

### 1.2 组装计划

一个组装计划写为

\[
A=(s,\mathcal C,\mathcal F,\pi,\beta,\alpha),
\]

其中：

- \(s\)：有序、带版本的模块选择与变体；
- \(\mathcal C\)：细胞／实验情境 `ContextProfile`；
- \(\mathcal F\)：研究范围 `FocusSpec`；
- \(\pi\)：显式端口连接；
- \(\beta\)：开放端口的边界闭合；
- \(\alpha\)：近似与约化记录集合。

组装结果是

\[
\mathcal M(A)=
\operatorname{Close}_{\beta,\alpha}
\left(
\bigoplus_{\pi}
\operatorname{Bind}_{\mathcal C,\mathcal F}(B_{s_i})
\right).
\]

\(\bigoplus_{\pi}\) 是偏运算：只有引用、单位、轴、支持域、所有权、时间／空间语义和约束前提相容时才有定义。

### 1.3 状态和通道的组合

经显式实体别名解析后，状态轴和通道轴分别为

\[
\mathcal X_A=\operatorname{AliasUnion}_{\pi}(\mathcal X_{s_i}),
\qquad
\mathcal R_A=
\bigcup_i\mathcal R_{s_i}
\;\cup\;\mathcal R_{\pi}
\;\cup\;\mathcal R_{\beta}.
\]

每个动态变量有且仅有一个所有者。其他模块可以：

- 读取该变量；
- 通过新反应通道贡献其变化；
- 通过已声明的端口修改某个速率节点；

但不能获得第二个状态所有权，也不能直接覆盖其方程。

在共同状态空间、共同时间尺度和来源去重完成后，连续漂移才可写为

\[
f_A=\sum_m P_m f_m+f_{\pi}+f_{\beta},
\]

其中 \(P_m\) 是把模块局部状态嵌入全局状态的显式映射。对反应系统，应优先使用 \(S_A,a_A\) 派生漂移，而不是把上式当作绕过反应核心的许可。

更一般的生成元加法同样只有在提升到同一个马尔可夫扩展状态、完成独立／共享噪声对齐并排除原生项与派生项重复后才成立。

---

<a id="stage-e-module"></a>

## 2. `PathwayModuleSpec`：模块的最小完整单元

### 2.1 建议声明

```yaml
PathwayModuleSpec:
  spec_version: string
  module_id: string
  module_version: string
  kind: gene_regulation | signaling | metabolism | biochemical |
        population | spatial | observation_adapter
  model: ModelSpec
  ports: [PortSpec]
  requirements: [RequirementSpec]
  variants: [ModuleVariantSpec]
  entity_map_ref: object
  evidence: [EvidenceRecord]
  validation: ModuleValidationSpec
  provenance: [ProvenanceRecord]
```

`model` 必须是完整的可复用结构，不含问题专属初值、输出网格或最终边界。模块内部的 `ModelBlock` 所有者、状态顺序和通道顺序必须明确。

### 2.2 模块完整性的最低要求

| 类别 | 必须声明 | 禁止 |
|---|---|---|
| 实体 | 类型、区室、外部标识符映射版本 | 以名称相同推断同一生物实体 |
| 变量 | 实体引用、唯一所有者、单位、支持域、轴 | 用基因名同时表示 mRNA 和蛋白 |
| 参数 | 单位、定义域、可训练性、情境依赖 | 将数据库未知值写成 1 |
| 反应 | 反应物、产物、计量变化、速率 DAG | 用调控边代替计量反应 |
| 调控 | 来源变量、目标通道和 DAG 节点、函数、证据 | 只有“激活／抑制”标签就生成速率 |
| 约束 | 作用域、阶段、前提、硬度、尺度和来源 | 从通路标签自动产生硬守恒 |
| 端口 | 类型、方向、单位、轴、所有者和闭合要求 | 隐式广播或按形状猜连接 |
| 证据 | 数据库／文献来源、版本、适用情境和证据等级 | 把有来源等同于在所有细胞中成立 |

### 2.3 模块变体

`ModuleVariantSpec` 用于表示数学语义不同的版本，例如：

- 完整随机反应模型与显式 ODE 近似；
- 酶可逆与不可逆反应模型；
- 显式蛋白合成与外部酶浓度输入；
- 动态代谢物平衡与声明稳态的通量模型；
- 显式快速变量与 QSSA／DAE 约化。

每个变体必须有独立 `variant_id`。改变状态、通道、计量、噪声或方程结构时，必须生成新模型摘要；属于近似的变体必须引用 `ApproximationRecord`，记录删去项、适用域、缩放、容差和被阻断断言。

---

<a id="stage-e-ports"></a>

## 3. 端口、耦合与所有权

### 3.1 端口类型

```yaml
PortSpec:
  port_id: string
  role: provider | acceptor | shared
  semantics: state | rate_modifier | flux | external_input |
             boundary | context_requirement
  variable_refs: [string]
  axes: [string]
  shape: [integer]
  unit: string
  domain: string
  owner: string
  time_semantics: physical | scaled | none
  space_semantics: object
  closure: required | optional | forbidden
```

端口连接必须检查：

1. 引用类型与 `role/semantics` 相容；
2. 命名轴、顺序、形状和坐标一致；
3. 单位相同，或存在显式转换器；
4. 离散计数、连续浓度、概率密度和数密度不混接；
5. 物理时间、无量纲时间和伪时序不混接；
6. 提供者和接受者的所有者关系唯一；
7. 不形成未声明的代数环或零时间循环。

### 3.2 允许的耦合方式

- **状态读取**：代谢模块读取基因表达模块拥有的酶浓度。
- **反应贡献**：转运模块通过新通道改变两个区室的变量。
- **速率修饰**：调控模块连接到目标通道中已声明的 DAG 节点。
- **通量边界**：环境模块为代谢网络提供摄取、分泌或交换通量。
- **外源输入**：未显式建模的调控因子由版本化输入过程提供。

不允许的“耦合”包括：直接覆盖另一个模块的右端项、复制同一反应、把两个噪声振幅矩阵直接相加、把观测值写回物理状态而不经过干预或状态赋值语义。

---

<a id="stage-e-context"></a>

## 4. 细胞情境与研究范围

### 4.1 `ContextProfile`

```yaml
ContextProfile:
  context_id: string
  organism_ref: object
  cell_type_ref: object
  tissue_ref: object
  developmental_stage_ref: object
  disease_state_ref: object
  culture_condition_ref: object
  compartments: [object]
  evidence_refs: [object]
  provenance: [ProvenanceRecord]
```

未知字段使用显式 `unknown + reason`，不能用空字符串或假定默认值。`batch_id` 不属于细胞类型情境；批次与技术获取设计继续由数据绑定记录。

### 4.2 `FocusSpec`

```yaml
FocusSpec:
  focus_id: string
  pathway_refs: [object]
  entity_refs: [object]
  reaction_refs: [object]
  compartments: [string]
  dynamic_layers: [CME | CLE | ODE | FPE | RD_PDE | POP_DDE]
  time_regime: transient | steady_state | equilibrium | unspecified
  space_regime: well_mixed | explicit_space | unspecified
  intended_claims: [string]
  closure_policy: explicit_required
```

`FocusSpec` 不是简单的“删基因列表”。它决定研究系统边界，并触发以下检查：

- 被保留速率是否引用已排除变量；
- 被保留约束的作用域是否仍完整；
- 开放系统是否需要交换、稀释或外部输入；
- `steady_state` 是否有显式声明及相应边界；
- 所选动力学层是否支持目标断言；
- 组学观测是否仍能映射到保留的潜在变量。

### 4.3 情境要求的三值判定

每个 `RequirementSpec` 在给定 \((\mathcal C,\mathcal F)\) 下返回：

- `SATISFIED`：所需情境、端口和前提均有证据；
- `UNSATISFIED`：存在明确冲突；
- `UNKNOWN`：证据不足。

`UNKNOWN` 可以允许浏览模块库，但不能通过依赖该前提的模拟、硬约束或科学断言门禁。细胞类型注释本身不是速率参数、蛋白活性或通路通量的证据。

### 4.4 多样本与逐细胞情境

一个 `ProblemSpec` 对应一个明确情境。不同细胞类型或实验条件应生成不同组装计划和问题，再通过样本清单比较。

若要在同一模型中描述多种细胞类型，必须把类型提升为显式群体轴或扩展状态，并声明迁移、分化和相互作用；不能在单细胞速率函数中循环读取每个观测细胞的标签来切换方程。

---

<a id="stage-e-constraints"></a>

## 5. 单位化的通路约束写入

### 5.1 模块内约束

模块约束继续使用现有 `ConstraintSpec`：

```yaml
ConstraintSpec:
  id: string
  kind: string
  scope: object
  stage: COMPILE | TRAJECTORY | DISTRIBUTION | POSTERIOR | QUALITATIVE
  requires: [string]
  semantics: object
  tolerance: object
  provenance: object
  hardness: HARD | SOFT | TEST
```

组装时必须将局部变量、通道、空间点和时间区间映射到全局作用域，生成带模块命名空间的约束 ID。禁止仅凭名称合并残差。

### 5.2 约束的四种结构状态

约束在组装计划中只有以下结构状态：

- `INHERITED`：随模块原样进入；
- `RESCOPED`：经显式别名和轴映射后进入，数学语义不变；
- `REPLACED`：由另一个带新 ID、版本和证据的约束替代；
- `EXCLUDED`：随模块或前提退出，并记录退出原因。

这些状态不改变 `hardness`。需要不同硬度时必须声明新的约束版本，而不是修改原对象。

### 5.3 条件约束

| 约束 | 激活前提 | 模块退出或边界改变后的处理 |
|---|---|---|
| \(CS=0\) 与线性守恒 | 所有跳变、连续项、源项、边界和事件均保持该守恒 | 重新计算结构并检查边界；不得沿用原证书 |
| \(Sv=0\) | 显式稳态、完整物种／区室和交换边界 | 瞬态或开放边界未闭合时拒绝 |
| 概率归一 | 明确概率测度、支持域和边界 | 数密度、截断或含源系统须重新声明 |
| QSSA／代数平衡 | 快速尺度分离和代数流形前提 | 作为约化记录；不一致初值不得静默投影 |
| FPE／RD-PDE 残差 | 物理时间、测度、空间网格和边界证据 | 单快照或缺导数时 `NOT_TESTABLE` |
| 组学统计 | 轴、坐标、掩码、尺度和预测证据完整 | 缺预测不得变成零残差 |
| 条件计数似然 | 原始计数、观测核和潜在状态 | 只经 `log_prob` 进入目标一次 |

### 5.4 硬约束证书不是模块永久属性

一个约束在完整模块中成立，不意味着它在任意子模块或新边界下仍成立。组装器必须将硬约束证书绑定到：

```text
module version + variant + selection + port bindings + closures
+ approximations + scheduled event semantics
```

任一相关部分变化，都要重验对应证书。

---

<a id="stage-e-decouple"></a>

## 6. 解耦、替换与边界闭合

### 6.1 解耦不是删除

对目标模块集合 \(Q\)，定义

\[
\operatorname{Decouple}_{Q,\beta}(A)=A',
\]

其中 \(\beta\) 必须覆盖 \(Q\) 退出后所有暴露端口。若仍有变量、速率节点、约束或观测引用指向已退出对象，组装失败。

### 6.2 允许的闭合方式

```yaml
ClosureSpec:
  closure_id: string
  target_port_ref: object
  mode: external_input | fixed_parameter | exchange |
        zero_flux | frozen_state | algebraic | steady_state
  value_or_input_ref: object
  unit: string
  approximation_ref: object
  evidence_refs: [object]
```

- `external_input`：用显式时间过程替代未建模上游。
- `fixed_parameter`：用有情境证据的固定值替代状态，不保留原动态变量。
- `exchange`：保留开放系统交换项及其单位、方向和边界。
- `zero_flux`：只有物理边界确实无通量时使用，不是默认删除方式。
- `frozen_state`：把动态状态改为外部固定量，必须记录结构变化和近似。
- `algebraic`：以代数约束代替快速动态，要求一致初值和指标检查。
- `steady_state`：只在显式稳态假设下启用，不得用于所有静态数据。

### 6.3 三种典型派生

1. **移除独立下游模块**：没有其余引用时可直接移除，保留变更记录。
2. **边界化上游模块**：用外部输入或固定参数替代上游状态，保留下游方程。
3. **替换模块变体**：以同一端口契约连接另一变体，重新检查单位、守恒、噪声和近似。

任何会改变动力学的裁剪、状态冻结、重归一化、QSSA、删除噪声或固定通量都必须进入 `approximations`，不能冒充原模型的硬保证。

### 6.4 运行期切换另行建模

“动态调整通路”默认指**组装期派生新问题**。若指随物理时间激活或解耦通路，则必须另用：

- 预声明 `ScheduledEvent`；
- 含时输入或速率 DAG；
- 或具有明确切换强度的混杂扩展状态。

不得在 `simulate` 调用时临时插拔模块，也不得根据当前观测残差即时删改方程。

---

<a id="stage-e-assembly"></a>

## 7. 组装算法与冲突规则

### 7.1 确定性流程

```text
validate module versions and entity-map versions
  → select modules and variants from context + focus
  → resolve explicit entity aliases and local renames
  → check requirements and variant conflicts
  → bind ports; verify units, axes, domains and ownership
  → close every required open port
  → compile module constraints into global scopes
  → revalidate conservation, probability and approximation certificates
  → emit ModelSpec + AssemblyPlan + AssemblyReport
  → bind ProblemSpec, observations and data separately
```

同一计划必须产生同一规范摘要；集合顺序、并行调度或数据库读取顺序不得改变状态轴、通道轴和贡献 ID。

### 7.2 默认拒绝的冲突

- 模块／变体版本无法解析；
- 同一动态变量出现多个所有者；
- 同名反应或约束未经显式改名、去重或替换；
- 同一反应的计量、速率或来源不同却要求静默去重；
- 端口单位、轴、支持域、时间或测度不相容；
- 两个情境绑定对同一参数给出不同值且无明确冲突解决声明；
- 同时选择互斥的瞬态与稳态、闭合与开放、原生与派生变体；
- 保留约束或观测引用已删除变量；
- 开放端口未闭合；
- 用近似变体却未登记近似记录。

### 7.3 实体共享与反应去重

共享生物实体必须先经过带版本的 `EntityMap`，再选择一个规范变量所有者；其他模块使用显式别名。基因—转录本—蛋白允许多对多映射，不允许压缩成一对一。

反应去重是独立的显式操作。只有规范反应标识、计量、区室、速率语义和来源版本均一致时，才允许提出去重；否则保留为不同通道或拒绝。不能因两个反应名称相似就合并倾向函数。

---

<a id="stage-e-omics"></a>

## 8. 多组学数据的接入位置

通路组装与数据绑定保持分离：

```text
PathwayModuleSpec → AssemblyPlan → ModelSpec → ProblemSpec
                                            ↓
                              ObservationKernel / ObservationSpec
                                            ↓
                          DataBinding / log_prob / constraints
```

- 转录组连接转录本变量，不直接连接蛋白或代谢通量。
- 蛋白组连接具体蛋白、修饰形态、复合体和区室，并声明仪器响应。
- 代谢组连接代谢物浓度或相对强度，不直接赋予反应通量。
- 通量数据连接明确的反应通量轴和稳态／瞬态假设。
- 空间组学还需几何、支持域和边界，不把空间图当作 PDE 边界。
- 单快照和伪时序只提供其证据层级允许的分布或排序约束。

不同模态共享同一潜在物理系统，但分别保留观测核、似然、统计残差、样本设计和不可识别声明。不得为了“多组学一致性”把不同数据归一化后放进一个裸 MSE。

E3 对连续浓度状态使用显式观测校准。对模态 \(m\) 的状态 \(s\)，条件计数均值写为

\[
\mu_{m,s}=\rho_{m,s}x_s,
\qquad
[\rho_{m,s}][x_s]=[\mu_{m,s}]=\mathrm{molecule}.
\]

`ObservationCalibration` 固定保存 \(\rho\) 的数值、单位、版本和证据；E1 的 `mM` 状态只有经过该校准视图才能进入计数核，不能直接作为 `molecule` 状态求似然。校准响应是观测前提，不因三种模态联合而自动可识别。

各模态原始计数分别经自己的 `log_prob` 进入联合目标，描述统计仍走独立 `omics_statistics` 残差：

\[
J=\sum_{m,k}w_{m,k}\lVert r_{m,k}/\sigma_{m,k}\rVert^2
+\sum_q\lambda_qR_q
-\sum_m\log p_m(y_m\mid x,\rho_m).
\]

求和只发生在已经分别评价的标量贡献层；每个 `contribution_id` 唯一，每个条件似然恰好进入一次。缺失或错位预测保持 `NOT_TESTABLE`，不能变成零残差。继承的轨迹／守恒约束仍需自己的物理轨迹证据，不能用细胞或样本快照代替。

---

<a id="stage-e-api"></a>

## 9. 函数契约与实现状态

```python
validate_pathway_module(module) -> ValidationReport

plan_assembly(
    modules,
    context,
    focus,
    selections,
    port_bindings=(),
    closures=(),
    approximations=(),
) -> AssemblyPlan

validate_assembly(plan) -> ValidationReport
assemble_pathways(plan) -> AssemblyResult

derive_assembly(
    parent_plan,
    selection_delta=None,
    port_delta=(),
    closure_delta=(),
    approximation_delta=(),
) -> AssemblyPlan

calibrate_observation_simulation(
    calibration,
    kernel,
    simulation,
) -> observation_simulation

inject_joint_omics_constraints(
    modalities,
) -> JointOmicsConstraintBundle

evaluate_joint_omics_constraints(
    bundle,
    predictions=None,
    simulations=None,
    likelihoods=None,
    results=None,
    data=None,
    regularizers=None,
) -> JointOmicsEvaluation
```

E3 的 `OmicsModalityInput` 分别保存模态名、`DataBinding`、`CountDataset`、`ObservationCalibration` 和该模态的统计／FPE 约束配置。联合绑定要求所有模态具有相同的基础模型与问题摘要，观测 ID 和新增约束 ID 全局唯一；联合评价按固定模态顺序保存各 `OmicsEvaluation`、`LogProb`、时间门禁原因和贡献 ID。

E0 已实现 `validate_pathway_module`、`plan_assembly`、`validate_assembly`，并额外实现 `build_assembly_report`。声明对象支持 `to_dict()`、`to_json()` 和内容寻址摘要；`REPLACED` 约束必须携带完整的新 `ConstraintSpec`、版本及证据，不能只写替换 ID。端口引用必须显式给出模块版本。

E0 与 E1 已支持**多实例模块**：`ModuleSelection.instance_id` 为空表示唯一默认实例，其全局命名空间即模块 ID；同一模块被实例化多次时，每个实例必须给出互不相同的非空 `instance_id`，且该命名空间不得与任何其他实例或模块 ID 冲突。`PortRef`、`ConstraintDispositionRecord` 与 `RequirementEvaluation` 都携带 `instance_id`；当某模块存在多个实例时，缺少 `instance_id` 的端口引用被判定为不可解析并拒绝，不会按选择顺序猜测实例。约束处置与需求评估按（模块 ID，实例 ID）一一对应，默认约束 ID 使用实例命名空间。

E1 已实现 `assemble_pathways` 与 `derive_assembly`。前者把合法计划编译为具有稳定状态轴、通道轴和 `model_digest` 的 `ModelSpec`；后者以纯函数方式承担模块激活、退出、变体替换、实例增删和解耦，不原地修改父计划。状态端口通过显式绑定重写，外源输入与固定值分别编译为 `input` 与 `constant` 节点；未支持的反应类型、延迟、空间或闭合语义会被明确拒绝。多实例组装时，状态、参数、通道、约束与块 ID 全部按实例命名空间重写，端口别名、闭合与守恒证书重验也按实例进行，因此两个实例不会共享状态所有者，也不会因同名而合并。`derive_assembly` 的 `selection_delta` 扩展了 `add_instances`（为库中已有模块版本增加新实例）与 `module_id#instance_id` 形式的单实例移除；移除某实例只丢弃引用该实例的绑定、闭合与约束处置，其伙伴实例若因此留下未闭合的必需端口则计划被拒绝。

可执行实例见 [E1 多实例组装](../../notebooks/stage_e1_pathway_assembly.ipynb)；契约测试位于 `tests/test_pathway_instances.py`。

E3 的 `ObservationCalibration` 执行时必须把 `response_unit × input_unit` 的乘积单位**换算到声明的输出单位**（`1 mM × 1 count/uM` 是 `1000 count`，不是 `1 count`）；量纲兼容不等于数值尺度相同。联合评价复用预计算 `LogProb` 时，必须同时提供其潜变量模拟并核对数据 SHA、观测设计摘要、问题摘要、模拟摘要与校准摘要，缺项或不一致即拒绝重用。

`AssemblyReport` 记录实际模型摘要、父子增删项和重验后的证书状态。`model_ready` 只表示结构模型已生成且计划门禁通过；由于尚未绑定初值、参数、输入和时间网格，`simulate_ready / fit_ready / identify_ready` 仍均为 `False`。

### 9.1 `AssemblyPlan`

至少保存：

- 有序模块引用、版本和变体；
- `ContextProfile` 与 `FocusSpec`；
- 实体别名和局部改名；
- 端口连接与所有闭合；
- 约束继承、重作用域、替换和排除记录；
- 近似记录、目标断言和计划摘要。

### 9.2 `AssemblyResult`

```yaml
AssemblyResult:
  model: ModelSpec
  plan: AssemblyPlan
  report: AssemblyReport
```

### 9.3 `AssemblyReport`

至少包含：

- `parent_plan_digest / plan_digest / model_digest`；
- 新增、保留、替换和移除的实体、变量、通道和约束；
- 端口连接、开放端口和闭合方式；
- 状态所有权、单位转换和实体别名；
- 近似、失效证书和受影响断言；
- `simulate_ready / fit_ready / identify_ready` 的分级诊断；
- 全部 `PASS / FAIL / NOT_TESTABLE / NUMERICALLY_UNRESOLVED` 检查。

报告必须能回答：“这个细胞问题为什么恰好包含这组方程，以及每个被省略过程去了哪里。”

---

<a id="stage-e-example"></a>

## 10. 最小纵向例：表达模块与代谢模块的插拔

采用全部连续浓度的教学例，避免在首个示例中混淆离散计数与浓度：

\[
\begin{aligned}
M'&=k_m-\gamma_mM,\\
E'&=k_pM-\gamma_eE,\\
A'&=u_A-v,\\
B'&=v-u_B,\\
v&=k_{cat}E\frac{A}{K_m+A}.
\end{aligned}
\]

其中 \(M\) 为 mRNA 浓度，\(E\) 为酶浓度，\(A,B\) 为代谢物浓度，\(u_A,u_B\) 是显式交换项。

### 10.1 模块拆分

- `gene_expression`：拥有 \(M,E\)，提供酶状态端口 `E`。
- `metabolic_conversion`：拥有 \(A,B\)，接受酶状态端口，包含催化通道及交换端口。
- `context closure`：提供 \(u_A,u_B\) 和所需的参数、初值及时间语义。

代谢模块不复制 \(E\) 的状态所有权，只读取其值。

### 10.2 完整耦合模型

组装后只有一个 \(E\) 变量；催化速率从该端口读取。表达模块和代谢模块的约束分别保留来源与作用域。

### 10.3 解耦表达模块

若研究重点仅为代谢响应，可派生边界驱动模型：

\[
M,E\text{ 模块退出},\qquad E=E_{\mathrm{ext}}(t),
\]

并保留

\[
A'=u_A-v,\qquad B'=v-u_B.
\]

此操作必须：

- 删除表达模块独有的变量和通道；
- 将代谢模块的酶端口闭合到 `E_ext`；
- 重验所有引用、单位和参数；
- 记录新的模型摘要和外部输入假设。

若 `E_ext` 是常数或由其他数据估计，不得据此声称已模拟转录／翻译动态。

### 10.4 稳态变体

只有额外声明稳态及交换边界时，才可使用相应通量平衡。静态代谢物观测本身不构成该前提；若改为稳态通量模型，必须使用新变体和新问题摘要。

---

<a id="stage-e-validation"></a>

## 11. 机器检查与验收用例

E0 的合成契约测试已覆盖模块 schema、端口类型、单所有者、情境选择、未知情境、开放端口闭合、变体谱系、约束重作用域和计划级确定性摘要。E1 进一步覆盖完整模型数值漂移、上游边界化、变体替换、模型轴与规范摘要重放，以及组装后线性守恒重验；运行时正性等没有结构证明的保证保持 `NOT_TESTABLE`。E2 已覆盖固定 release 与字节摘要、真实 Reactome 反应结构、独立动力学证据、精确重复去重、冲突阻断、一对多实体映射及 E1 衔接。E3 已覆盖三模态状态映射、共同问题摘要、单位校准、重复 ID 阻断、三个独立似然单次进入、联合目标求和、缺失／错位预测、单快照与伪时序 FPE 门禁，以及联合评价摘要的确定性重放。

| 用例 | 必须验证的性质 |
|---|---|
| `PE-MODULE-SCHEMA` | 缺实体类型、变量所有者、单位、速率映射或证据时拒绝 |
| `PE-PORT-TYPES` | 单位、轴、支持域、测度和时间语义不匹配时拒绝 |
| `PE-SINGLE-OWNER` | 共享变量只有一个所有者，贡献通道不形成第二所有权 |
| `PE-CONTEXT-SELECT` | 同一模块库可确定性地派生不同细胞情境模型 |
| `PE-UNKNOWN-CONTEXT` | 未知前提不会被默认为真，相关断言被阻断 |
| `PE-DECOUPLE-CLOSURE` | 删除上游后未闭合端口被定位；闭合后无悬空引用 |
| `PE-VARIANT-LINEAGE` | 变体替换生成新摘要并保留父计划与近似记录 |
| `PE-CONSTRAINT-RESCOPE` | 约束正确改名和重作用域，硬度不变 |
| `PE-CONSERVATION-REVALIDATION` | 模块或边界改变后重新检查守恒，不复用失效证书 |
| `PE-NO-DUPLICATE-REACTION` | 原生／派生反应及数据库重复通道不重复计数 |
| `PE-NO-CONTEXT-IF-CHAIN` | 情境派生不依赖速率函数中的细胞类型条件分支 |
| `PE-OBSERVATION-SEPARATION` | 通路组装不修改观测；数据绑定不修改反应结构 |
| `PE-OMICS-SINGLE-LIKELIHOOD` | 各条件似然只进入一次，统计残差独立报告 |
| `PE-TIME-GATE` | 快照和伪时序不能激活物理时间导数或绝对速率断言 |
| `PE-DETERMINISTIC-REPLAY` | 同计划得到相同轴、贡献 ID 和规范摘要 |

最低科学验收不是“模块越多越成功”，而是：每个被保留或删除的项都可解释，每个硬结论都有仍有效的证书，每个缺失证据都保持不可检验。

---

<a id="stage-e-roadmap"></a>

## 12. 实施切片

完整可执行示例链如下；四份 Notebook 均已保存执行输出和可视化结果，并互相提供相对导航链接。

| 切片 | 可执行实例 | 展示重点 |
|---|---|---|
| E0 | [模块声明与校验](../../notebooks/stage_e0_module_contracts.ipynb) | 模块／端口拓扑、确定性摘要、情境与诊断门禁 |
| E1 | [通路组装与解耦](../../notebooks/stage_e1_pathway_assembly.ipynb) | 完整模型、无交换变体、边界派生、漂移与证书重验 |
| E2 | [Reactome 受控来源适配](../../notebooks/stage_e2_reactome_adapter.ipynb) | 固定快照、结构与动力学证据分离、E1 回接与冲突阻断 |
| E3 | [三模态联合观测](../../notebooks/stage_e3_joint_omics.ipynb) | 单位校准、统计残差、条件似然分解与时间门禁 |

### E0：声明与验证层（`IMPLEMENTED`）

已实现 `PathwayModuleSpec / ContextProfile / FocusSpec / PortSpec / ClosureSpec / AssemblyPlan / AssemblyReport` 及摘要、序列化和验证，不接真实数据库。可执行实现位于 `src/cytoweave/pathway.py`，合成契约测试位于 `tests/test_pathway.py`。多实例声明（`ModuleSelection.instance_id`、实例限定的 `PortRef`／`ConstraintDispositionRecord`／`RequirementEvaluation`、命名空间唯一性与歧义引用拒绝）已实现，验收位于 `tests/test_pathway_instances.py`。

### E1：最小组装与解耦（`IMPLEMENTED`）

已实现本文第 10 节的合成表达—代谢例，以及完整耦合、上游边界化、变体替换、约束重验和确定性重放。组装器位于 `src/cytoweave/pathway_assembly.py`，合成模型位于 `src/cytoweave/pathway_e1_examples.py`，验收位于 `tests/test_pathway_e1.py`。多实例组装（`two_instance_plan`、按实例重写状态／参数／通道／约束／块、实例级端口别名与证书重验、`derive_assembly` 的 `add_instances` 与 `module_id#instance_id` 移除）已实现，验收位于 `tests/test_pathway_instances.py`，可执行实例见 [E1 通路组装与解耦](../../notebooks/stage_e1_pathway_assembly.ipynb) 第 4 节。适用范围仅为连续、well-mixed、瞬时 ODE 的 `ReactionSpec + RateDAG`；未接真实数据库，未开启 `simulate / fit / identify` 门禁。

### E2：一个受控通路来源适配器（`IMPLEMENTED`）

唯一来源为 Reactome Content Service。`load_reactome_snapshot` 强制核对 release 与快照字节 SHA-256；`adapt_reactome_snapshot` 将显式 `Reaction` 的方向、参与者、计量、单区室和文献证据适配为 `PathwayModuleSpec`。`EntityMapSpec` 保存版本化精确映射并保留一对多关系；`KineticOverlay` 独立提供速率 DAG、参数和证据，Reactome 记录本身不提供或暗示质量作用速率与参数值。

适配器位于 `src/cytoweave/pathway_source.py`，release-98 的真实最小实例位于 `src/cytoweave/pathway_e2_examples.py` 与 `tests/fixtures/reactome_mad1_release98.json`，验收位于 `tests/test_pathway_e2.py`。完全相同的重复记录折叠一次；同稳定 ID 的内容冲突、缺失映射、跨版本覆盖、缺失速率、未处理调控及多区室记录阻断模块生成。当前不支持催化／调控语义自动编译、跨区室转运或第二数据库；`simulate / fit / identify` 门禁仍未开启。

### E3：多组学联合实例（`IMPLEMENTED`）

已在同一 E1 表达—代谢潜在系统上接入转录组 → `gene_expression:M`、蛋白组 → `gene_expression:E`、代谢组 → `metabolic_conversion:A/B`。合成观测分别是 UMI 计数、蛋白谱计数和代谢物离子计数；谱计数与离子计数不被解释为转录本或反应通量。三个模态共享基础 `ProblemSpec`，但保留各自的观测核、数据摘要、样本设计、条件似然、描述统计残差和不可识别声明。

实现位于 `src/cytoweave/pathway_omics.py`，合成实例位于 `src/cytoweave/pathway_e3_examples.py`，验收位于 `tests/test_pathway_e3.py`。可执行可视化实例见 [E3 三模态联合观测 Notebook](../../notebooks/stage_e3_joint_omics.ipynb)，其中展示三模态校准、九项统计残差、条件似然分解以及缺预测和时间角色门禁。`ObservationCalibration` 用 `molecule/mM` 响应显式连接连续浓度和计数均值；未经校准的 `mM` 模拟输入会被现有单位门禁拒绝。`JointOmicsConstraintBundle` 只追加约束，不改状态轴或反应通道；`JointOmicsEvaluation` 分别保存三个 `LogProb`，再把它们与统计 SOFT 项聚合为一个完全分解的 `ObjectiveReport`。

当前 E3 合成路线仍只使用计数观测；真实蛋白组强度与代谢相对强度的观测核已在 Stage F1 实现（`lognormal_intensity_kernel`），真实记录的同细胞联合只作声明级演示，通量观测核仍未实现。单快照和伪时序 FPE 约束保持 `NOT_TESTABLE`；仪器响应、绝对分子数、绝对速率和唯一动力学仍不可识别，`simulate_ready / fit_ready / identify_ready / soft_differentiable_fit_ready` 均未开启。

真实通路和真实组学只有在上述合成契约通过后才进入；真实数据存储与模型运行按项目约定使用远端数据环境，本地仍保留轻量契约测试。

---

<a id="stage-e-invariants"></a>

## 13. 不可变不变量清单

1. 模块未闭合、引用悬空、单位不相容时，不生成可模拟产物。
2. 同一变量只有一个所有者，同一来源反应只进入一次。
3. 细胞类型和关注范围通过组装计划改变方程，不通过隐藏条件分支改变方程。
4. 所有解耦都有闭合记录，所有约化都有近似记录。
5. 约束可继承、重作用域、替换或排除，但硬度不被静默修改。
6. 模块或边界变化后，守恒、概率和硬结构证书必须重验。
7. 数据绑定不改变模型结构，原始计数似然不进入 SOFT 残差重复计算。
8. 快照、伪时序、相对强度和静态浓度不被升级为超出其证据层级的动力学事实。
9. 每次派生都保留父摘要、变更集、开放端口、近似和受影响断言。
10. 能组装不等于能模拟，能模拟不等于能拟合，能拟合不等于能唯一识别。
11. 同一模块的多个实例必须拥有互不相同的全局命名空间；任何引用都必须显式指向一个实例，不按名称、顺序或默认选择猜测。
