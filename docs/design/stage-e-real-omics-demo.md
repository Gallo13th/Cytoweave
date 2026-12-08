# Cytoweave Stage E 真实组学接入演示规范

> 版本：v0.1
> 状态：**演示链 `IMPLEMENTED`**。真实 Reactome 快照经 E2 适配为 `PathwayModuleSpec`，与显式声明的模块一起通过 E0 校验与 E1 组装；真实组学数据（10x PBMC 基因表达与同细胞表面蛋白 ADT 计数、PRIDE PXD006847 蛋白 LFQ 强度、PLOS Biology **Anopheles gambiae（按蚊）** 胚胎代谢物峰面积）作为真实观测绑定到组装后的模型，并通过支持计数与强度混合模态的联合观测路线评价。`simulate / fit / identify` 门禁与全部不可识别断言保持关闭。
> 上游规范：[Cytoweave Stage E：单位化、可插拔通路整合规范](stage-e-pathway-integration.md)；[Stage F0 真实转录组接入规范](stage-f0-transcriptome-integration.md)；[Stage F1 真实蛋白组与代谢组观测核规范](stage-f1-intensity-observation.md)；[AIVC 数据语义边界与可机器检查约束](data-boundaries.md)。

---

<a id="stage-e-real-scope"></a>

## 0. 范围与非声明

本演示只证明**真实数据可以经由 `PathwayModuleSpec` 进入 Stage E 并被真实观测评价**，不证明任何生物学结论：

- 允许：固定来源字节校验、真实 Reactome 结构适配、显式声明的动力学覆盖、声明模块、E0/E1 组装、真实数据绑定、统计约束注入、条件似然评价、门禁与拒绝报告。
- 不允许：把声明的动力学当作数据库事实；把声明的响应因子、噪声、检测限或初值当作已识别参数；跨生物学上下文联合观测；由计数或强度反演绝对分子数、绝对浓度、速率、通量或唯一动力学。
- 真实记录只能经由 `PathwayModuleSpec` 进入 E1（Stage E 不变量）；数据绑定不改变反应通道、状态轴或约束硬度。

---

<a id="stage-e-real-contexts"></a>

## 1. 三个声明上下文

| 上下文 ID | 真实数据 | 模块来源 | 模态 |
|---|---|---|---|
| `human-pbmc-10x-pbmc-1k-protein-v3` | 10x `pbmc_1k_protein_v3`（CC BY 4.0）同一批细胞的基因表达与表面蛋白 ADT 原始计数 | 真实 Reactome `R-HSA-373746`（SEMA4D interacts with CD45）+ 声明的转录模块 | 转录组计数 + 表面蛋白计数（**同上下文联合**） |
| `human-hela-pride-pxd006847` | PRIDE PXD006847 MaxQuant LFQ 蛋白强度（EBI Terms of Use） | 真实 Reactome `R-HSA-5691167`、`R-HSA-5227009` | 蛋白强度（单模态） |
| `anopheles-gambiae-embryo-plos-biology-3002960` | PLOS Biology LC-MS 代谢物峰面积（**Anopheles gambiae 按蚊胚胎 dsGFP 对照，NCBI taxon 7165**；CC BY 4.0） | 声明的代谢物模块（无数据库证据） | 代谢相对强度（单模态） |

> **物种来源说明：** 该 PLOS Biology 数据集是 **Anopheles gambiae（按蚊）** 胚胎的 dsGFP 对照样本，不是果蝇。本演示把它绑定到**声明的**代谢物模块，不绑定到任何 Rhea/Reactome 果蝇结构；Rhea/UniProt 的 *Drosophila melanogaster*（taxon 7227）证据是独立的跨物种结构来源，既不构成本演示的验证，也不参与此处的观测绑定。`drosophila-embryo-plos-biology-3002960` 与 `DROSOPHILA_CONTEXT_ID` 仅作为已废弃（DEPRECATED）的历史别名保留，内部等价于 `ANOPHELES_CONTEXT_ID`。

**上下文门禁**：联合注入要求所有模态声明同一 `context_id`；合法、非空的声明标签不同时（例如人 PBMC 与 HeLa、**Anopheles gambiae 按蚊胚胎**）**必须**被 `E-CONTEXT-001` 拒绝。**标签相同不是上下文相同或细胞配对的证明**——该门禁只比较调用方声明的标签，不核对样本对应表、来源清单或混杂结构，因此不等同于落实 [AIVC §1.3](data-boundaries.md) 的完整检查。三份真实数据来自分离的生物学上下文，因此本演示**不**声称跨模态联合生物学结论。

真实模块与声明模块的区分：

- 真实模块：结构、参与者、计量、单区室与文献证据来自固定 release、固定字节摘要的 Reactome 快照；动力学覆盖是独立声明的合成假设。
- 声明模块：mRNA 状态与代谢物状态由本项目显式声明（`declared_contract_structure`），仅用于让真实数据能够绑定；不主张任何数据库证据。

---

<a id="stage-e-real-math"></a>

## 2. 观测算子与联合评价的数学形式

### 2.1 计数模态：校准后的条件计数均值

潜状态为连续浓度 $C_{as}$（mM）。真实计数通过显式声明的响应进入计数核：

$$
\mu_{as}=r_a\,C_{as},
\qquad r_a\ \text{单位为}\ \mathrm{molecule}/\mathrm{mM},
$$

其中 $r_a$ 是**声明的假设**（未校准）。条件似然为

$$
Y_{as}\mid C_{as}\sim
\begin{cases}
\mathrm{Poisson}(\mu_{as}), & \text{ADT 计数},\\[2pt]
\mathrm{NB2}(\mu_{as},\alpha),\quad \mathrm{Var}(Y_{as}\mid C_{as})=\mu_{as}+\alpha\mu_{as}^{2},\ \text{size}=1/\alpha, & \text{转录组 UMI 计数},
\end{cases}
$$

$\alpha>0$ 为声明的观测过度离散（**不是** F0 的形状参数 $\theta$）。

**执行链**：联合评价对每个提供的潜变量模拟执行该换算（`calibrate_observation_simulation`），因此改变声明响应 $r_a$ 会改变被评价的核均值（见验收用例）。$\mu=rC$ 是**声明的物理观测模型**，不是潜在真实分子数。

**推论（观测模型的尺度对称性）**：固定其余核参数（尤其是 $\alpha$），对任意 $b_a>0$，

$$
(r_a,\ C_{a,:})\ \mapsto\ (b_a r_a,\ C_{a,:}/b_a)
$$

保持该分析物所有样本的条件观测分布不变。因此没有外部尺度信息时，观测模型不能分别识别响应与浓度。这是**观测模型**的尺度对称性，不是完整动力学系统的全局不可识别定理；若比较完整分布，除均值相同外还须离散度相同。

### 2.2 强度模态

沿用 [Stage F1 §3](stage-f1-intensity-observation.md#stage-f1-math)，其中 $r_aC_{as}>0$、$\sigma>0$、$L>0$：

$$
I_{as}=r_a C_{as} e^{\varepsilon_{as}},\qquad \varepsilon_{as}\sim\mathcal{N}(0,\sigma^{2}),
$$

$r_aC_{as}$ 是条件**中位数**（不是均值）。检测限左删失事件的贡献是概率 $\Phi\!\big((\ln L-\ln(r_a C_{as}))/\sigma\big)$，进入对数目标时取 $\log\Phi$。本演示在真实面板上**按声明的检测限与缺失机制**评价删失事件；该检测限不是独立测得的仪器 LOD。

### 2.3 联合目标

各模态独立评价后聚合，实现级目标为

$$
\mathcal{J}=\sum_{k\in K} w_k \sum_{i\in A_k}\left(\frac{d_{ki}}{s_{ki}}\right)^{2}
-\sum_{m\in M_L}\ell_m+\sum_j R_j ,
$$

其中 $K$ 为报告内状态为 **PASS 或 FAIL** 的 SOFT 块，$A_k$ 为该块的有效元素，$d_{ki}$ 与 $s_{ki}$ 为残差与尺度，$\ell_m$ 为模态 $m$ 的条件对数似然，$M_L$ 只包含实际提供了潜变量模拟或预计算 `LogProb` 的模态，$R_j$ 为正则项（本演示为零）。

- `NOT_TESTABLE` 等不可评价的 SOFT **不进入标量**，这不等于残差为零；TEST 不进入标量；非 PASS 的 HARD 会阻断计算，而不是被静默排除。
- 统计残差与似然是**不同路线**：同一计数似然不得再次作为 SOFT 残差进入目标。
- 同一数据产生的统计项是额外诊断／惩罚，**不是独立的新证据**；把各模态对数似然之和解释为联合对数似然，需要给定状态与设计后的条件独立。
- 每个模态只评价**它自己引入的约束**（data-only），继承约束不会在多个模态报告中重复；若同一可评价 SOFT 出现在两个模态报告中，聚合会因贡献 ID 重复而拒绝，而不是计算两次。

**无预测时**：统计残差保持 `NOT_TESTABLE`；描述统计只覆盖未掩码实测元素，不是删失前总体的矩。也不能仅凭 `prediction=None` 断定无预测，证据还可能来自 `data` 或 `result` 中的 `omics_prediction`。

### 2.4 声明潜变量路线

演示提供 `declared_latent_simulations`：为每个模态给出**声明的**潜变量（计数模态给出声明计数均值，强度模态给出声明浓度），用于展示条件似然分解可执行。该路线**不是拟合**：门禁仍为 `fit_ready = identify_ready = simulation_ready = False`。

---

<a id="stage-e-real-objects"></a>

## 3. 实现对象与门禁

- 真实 Reactome 模块：`pbmc_reactome_module()`、`hela_reactome_modules()`（E2 适配器 + 声明动力学覆盖 + 版本化实体映射）。
- 声明模块：`declared_transcription_module()`、`declared_metabolite_module()`（`declared_contract_structure` 证据、显式 `entity_map_ref` 版本与 `validation` 元数据）。
- 组装：`pbmc_assembly()`、`hela_assembly()`、`anopheles_assembly()`（E0 校验 + E1 组装 + 证书重验）。
- 真实绑定：`pbmc_joint_case()`、`hela_proteome_case()`、`anopheles_metabolome_case()`。
- 已废弃别名（DEPRECATED，仅为兼容旧代码保留）：`DROSOPHILA_CONTEXT_ID`（等于 `ANOPHELES_CONTEXT_ID`）、`drosophila_assembly()`、`drosophila_metabolome_case()`；后两者发出 `DeprecationWarning` 并委托到上文的按蚊 API，不得在新代码或叙述中使用。
- 联合路线：`real_joint_omics.inject_real_joint_omics_constraints` / `evaluate_real_joint_omics_constraints`（计数模态用 `omics`，强度模态用 `intensity_omics`）。
- 声明潜变量：`declared_latent_simulations()`、`evaluate_declared_latents()`。

**（a）联合注入直接拒绝**（`inject_real_joint_omics_constraints`）：

1. 所有模态必须绑定到**同一基础 `ProblemSpec`**（同一 `problem_digest` 与 `model_digest`）。
2. 所有模态必须声明**同一非空 `context_id`**；标签不同则 `E-CONTEXT-001`。
3. 模态名与观测 ID 必须唯一；新增约束 ID 不得与继承约束冲突。
4. 注入不得改变反应通道与状态轴（注入后复验）。
5. 统计量必须属于该数据集类型的白名单（计数：均值／方差／零比例；强度：均值／方差）。
6. 计数模态的校准 `state_refs` 必须与核一致；强度模态不得携带浓度—计数校准。
7. 每个模态声明的 `context_id` 必须与**绑定问题的 `context.context_id`** 以及**数据设计的 `design.context_id`** 一致；手填标签不能覆盖问题或数据的情境。
8. 若声明 `pairing="same_cells"`，所有模态必须声明同一配对，且细胞条码坐标必须完全一致、`design.cohort_id` 必须相同；独立条件似然求和本身不是配对证据。
9. 复用预计算 `LogProb` 必须同时提供其潜变量模拟并核对绑定证据。

**（b）示例工厂与上游加载时校验**（`pathway_real_omics_examples`、F0／F1 适配器与加载器）：

7. `intended_claims` 只能取 `distribution_fit`；必禁断言必须声明；响应参数不得列为可识别参数。
8. 来源字节、实体映射版本、掩码原因与占位约定、检测限与观测下界按 F0／F1 规则校验。

**（c）解释层禁止**（规范要求，非机器可普遍识别）：

9. 不得把声明模块表述为数据库证据；不得把相对强度表述为通量；不得把声明的响应、噪声、检测限或初值表述为已识别量。

---

<a id="stage-e-real-rejections"></a>

## 4. 拒绝条件清单

**联合注入直接拒绝**（见 §3(a)）：

1. 模态声明的上下文标签不同（`E-CONTEXT-001`）。
2. 模态绑定到不同基础问题或模型。
3. 模态名、观测 ID 或约束 ID 重复。
4. 统计量超出该数据集类型的白名单，或校准与核不一致。

**示例工厂／上游加载时校验**（见 §3(b)）：

5. 声明的响应因子、噪声、检测限或初值被列为可识别参数。
6. `intended_claims` 超出 `distribution_fit`，或省略必禁断言。
7. 掩码或删失元素携带插补值（沿用 F1 占位约定）。

**解释层禁止**（见 §3(c)）：

8. 真实计数被解释为绝对分子数；真实强度被解释为绝对浓度；静态代谢物强度被解释为通量。
9. 声明模块被表述为数据库证据。

---

<a id="stage-e-real-implementation"></a>

## 5. 实现与验收

- 演示实现：`src/cytoweave/pathway_real_omics_examples.py`、`src/cytoweave/real_joint_omics.py`、`src/cytoweave/intensity_omics.py`。
- 确定性写出：`src/cytoweave/deterministic_npz.py`（固定 zip 时间戳与条目顺序，使真实面板与绑定可确定性重放）。
- 固定夹具：`tests/fixtures/reactome_*_release98.json`、`pbmc_1k_protein_v3_gex_subset/`、`pbmc_1k_protein_v3_adt_subset/`、`stage_e_demo_proteome_subset/`、`stage_e_demo_metabolome_subset/`；生成脚本 `tools/data/make_reactome_snapshot.py`、`tools/data/make_citeseq_subsets.py`、`tools/data/make_stage_e_demo_intensity_subsets.py`。
- 契约测试：`tests/test_pathway_real_omics.py`。
- 可执行实例：`notebooks/stage_e_real_omics_demo.ipynb`。

验收覆盖：真实快照适配无阻断冲突、声明模块仅含声明证据、三条组装全部 `PE-*` 检查 `PASS`、同细胞同上下文联合注入与六项统计约束、无预测时全部 `NOT_TESTABLE`、声明潜变量路线每个似然只进入一次且贡献 ID 唯一、**声明校准确实被执行**（改变声明响应或声明浓度会改变被评价的似然）、每个模态报告只含自己引入的约束、跨上下文联合被 `E-CONTEXT-001` 拒绝、强度模态在真实面板上按声明检测限与缺失机制评价删失事件并保持观测下界、确定性重放，以及 `simulate / fit / identify` 保持 `False`。

本演示**禁止作出绝对量与唯一动力学的识别断言**；不可识别声明保留在每个观测规格中。

## 6. 与既有文档的关系

- §2.1 的校准计数路线与 Stage E3 的 `ObservationCalibration` 一致；§2.2 直接引用 Stage F1 的仪器响应与删失似然。
- §1 的上下文门禁落实 [AIVC 数据边界约束](data-boundaries.md) §1.3（batch、context 与生物状态不得合并为不可解释协变量）。
- §2.3 的"每个似然只进入一次"与 Stage E 不变量 7 一致。
- 本演示不改变 Stage E 的组装不变量，也不改变 F0／F1 的观测语义与拒绝条件。
