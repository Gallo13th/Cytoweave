# 架构与模块地图

本文面向复用 Cytoweave 的开发者与审阅者，说明编译链、包结构、模块职责，以及“能做什么 / 不能做什么”的判定位置。数学定义与验收细节以 [可组装约束系统：数学形式化与函数设计](design/constraint-system.md) 为准；本文仅作结构导航，不重复公式。

## 1. 统一编译链

```text
实体 / 变量 / 反应 / 调控 / 空间 / 群体模块
                ↓ compose + 类型检查
           ModelSpec（声明层，不可变）
                ↓ bind + apply intervention
           ProblemSpec（具体问题）
                ↓ compile + 近似记录
 ODE / DDE / DAE / SDE / SSA / CME / FPE / PDE 后端
                ↓ simulate / residual / log_prob
   Trajectory / Ensemble / Density / Field / Likelihood
```

四项不可妥协的设计决策：

1. **反应过程优先于右端项**：对可表示为生化反应的系统，唯一事实是状态改变向量与倾向函数，ODE/CME/FPE 等均由同一核心派生。
2. **约束有类型，组合是偏运算**：接口、单位或定义域不匹配时编译必须失败，而不是“尽力拼起来”。
3. **硬约束不写成大权重损失**：能由结构保证的约束直接由结构保证，只有无法精确保证的才进入软残差。
4. **观测、干预与动力学分离**：表达计数不是物理状态，扰动标签不是状态转移。

## 2. 包结构

```text
src/
└── cytoweave/          # 唯一实现，公共 API 由 __init__.py 显式导出
tests/                  # 单元/性质/回归测试 + 固定真实数据夹具
notebooks/              # 25 个带执行输出的可执行实例
docs/                   # 设计规范、教材数学骨架、审计记录、发布与数据文档
tools/
├── data/               # 真实数据下载/解包/夹具重建管线
├── verify/             # 夹具、审计、文档链接与安装验证
└── build_notebooks.py  # Notebook 生成与 --check 校验
```

全部代码统一使用 `import cytoweave as cw`；历史 `aivc` 兼容别名已在 2026-12 清理轮移除，不提供第二套实现。

## 3. 模块职责

### 3.1 声明、生命周期与错误契约

| 模块 | 职责 |
|---|---|
| `specs.py` | 不可变的 `ModelSpec`、`ProblemSpec`、`ObservationKernel`、`InterventionDirective` 等声明对象与基础契约校验 |
| `lifecycle.py` | 功能组合、问题绑定（`compose` / `bind_problem`）、编译入口与状态机 |
| `interventions.py` | 按阶段（`structure` / `override` / `event`）划分的干预算子与语义校验 |
| `units.py` | 无依赖的显式单位表达式代数；不做隐式量纲推断 |
| `errors.py` | 版本化、不可变的错误与警告目录（`E-*`）、`Diagnostic`、`ContractError`、`ValidationReport` |

### 3.2 反应数学与数值后端

| 模块 | 职责 |
|---|---|
| `reaction.py` | 离散/连续后端共享的反应核心：化学计量、状态改变矩阵、倾向函数 |
| `rates.py` | 纯数据速率表达式 DAG（质量作用、Hill、米氏等），区分离散与连续语义 |
| `backends.py` | 编译门禁与 ODE / DDE / SSA / CLE 后端 |
| `dae.py` | 半显式 index-1 DAE 约束与模拟（多根分支连续性检查） |
| `density.py` | 一维 Fokker–Planck 残差显式求值 |
| `spatial.py` | 一维有限体积反应–扩散后端（边界通量与守恒） |
| `population.py` | 离散加权群体源项与分裂算子（伴随配对与总量预算） |
| `reduction.py` | 版本化的线性与图谱谱方法物理解码器 |
| `cross_scale.py` | CME/SSA、CLE、ODE 跨尺度弱一致性检查 |
| `analysis.py` | 自治连续 ODE 的局部定性分析（平衡点、Jacobian、分岔扫描） |

### 3.3 约束与推断

| 模块 | 职责 |
|---|---|
| `constraints.py` | `HARD` / `SOFT` / `TEST` 结构化约束、求值报告与目标路由 |
| `inference.py` | Stage B 计数拟合、后验预测与约束诊断 |

### 3.4 观测与组学

| 模块 | 职责 |
|---|---|
| `observation.py` | 观测核、抽样、条件似然与数据绑定（含缓存摘要校验） |
| `data.py` | 原始计数观测的内容寻址 NPZ 接入 |
| `omics.py` | 可组合组学统计约束、单路径计数目标 |
| `deterministic_npz.py` | 真实数据适配器所用的逐字节确定性 NPZ 写出 |

### 3.5 Stage E：可插拔通路

| 模块 | 职责 |
|---|---|
| `pathway.py` | E0 模块/端口/情境声明与校验、确定性摘要 |
| `pathway_assembly.py` | E1 通路组装、解耦、边界闭合、证书重验与多实例命名空间 |
| `pathway_source.py` | E2 受控 Reactome 固定快照适配（结构证据与动力学覆盖分离） |
| `pathway_omics.py` | E3 联合组学观测、单位校准与证据聚合 |

### 3.6 Stage F：真实组学观测层

| 模块 | 职责 |
|---|---|
| `transcriptome_source.py` | F0 固定 10x 快照校验、版本化基因映射、原始 UMI 面板适配 |
| `intensity_source.py` | F1 真实蛋白组/代谢组强度表来源适配与分析物映射 |
| `intensity_data.py` | 连续强度观测的内容寻址 NPZ 接入 |
| `intensity_omics.py` | 强度分布级统计约束与评估、检测限左删失 |
| `rhea_source.py` | 固定 Rhea 反应结构与 UniProt 物种证据适配 |

### 3.7 示例与演示资产

`examples.py`、`stage_c_examples.py`、`stage_d_examples.py`、`pathway_e1_examples.py`、`pathway_e2_examples.py`、`pathway_e3_examples.py`、`transcriptome_examples.py`、`intensity_examples.py`、`pathway_real_omics_examples.py`、`real_joint_omics.py` 仅构造声明与演示对象，不隐藏门禁，也不把合成假设伪装成真实数据结论。

部分示例辅助函数（如 `load_mad1_snapshot()`、`pbmc_reactome_module()`、Rhea 演示入口等）默认从源码树的 `tests/fixtures/` 读取固定夹具，因此只在仓库检出中可用。wheel 与 sdist 只分发库本体、不包含夹具；从安装产物调用这些辅助函数时须显式传入夹具路径，或改为在仓库检出内运行。

### 3.8 交换、身份、声明门与缓存

| 模块 | 职责 |
|---|---|
| `identity.py` | 验证后声明的 `semantic-v1` 语义身份投影；原始 `model_digest`/`problem_digest` 不变，语义摘要不作运行或缓存键 |
| `serialization.py` | 严格三字段 v1 信封：`RateDAG`、`ModelSpec`、`ProblemSpec` 的编解码；重复键、未知字段、非有限数、非 NFC 与超安全整数一律拒绝 |
| `claims.py` | `ClaimGateReport` / `validate_claims`：声明级 allow/limit/evidence-gap 报告；缺失证据不得通过，编译成功不算证据 |
| `cache.py` | opt-in 显式目录的内容寻址编译缓存；严格读入、不执行载荷、无全局默认目录 |
| `lifecycle_state.py` | 集中生命周期转移表与前置守卫；不改公共签名、摘要或科学门禁 |

### 3.10 Stage H–K：可执行通路、发现与相对观测层

| 阶段 | 模块职责 | 关键边界 |
|---|---|---|
| Stage H | `stage_h_pathway.py` 把 Reactome/Rhea 结构、独立声明 overlay、固定 buffer/boundary 组装成可执行 ODE；`stage_h_overlay.py` 严格校验 overlay；`kegg_source.py` 提供 synthetic/local-only KEGG 结构适配 | 仅声明 overlay 的 `simulate_ready`；`fit_ready`/`identify_ready` 关闭 |
| Stage I | `stage_i_benchmark.py` 合成隐藏反馈基准；`stage_i_discovery.py` 候选拟合与边判定；`stage_i_identifiability.py` profile/秩/等价类；`stage_i_admission.py` G4 八项准入；`stage_i_design.py` 仿真 EIG | 合成可发现、真实数据 G4 `NO_GO`；拒答优先 |
| Stage J | `stage_j_catalog.py` 来源案头审查；`stage_j_adapter.py`/`stage_j_gate.py` 本地时序规范化与准入；`stage_j_model.py` MCF-10A 合成面板；`stage_j_recovery.py`/`stage_j_design.py` 候选比较与 EIG | 真实 MCF10A 数据 `NO_GO`；无校准不拟合 |
| Stage K | `stage_k_data.py` PXD062515 相对数据接收；`stage_k_gate.py` `CALIBRATION=RELATIVE_ONLY` 门禁；`stage_k_model.py` EGFR→ERK 候选/边表/E05 遮蔽；`stage_k_recovery.py` 合成恢复与回顾评分 | 只允许相对动态；绝对浓度/速率/因果仍关闭；真实 EV2 仅本地探索 |

这些模块的详细边界与验收见 [Stage H 设计](design/stage-h-executable-pathways.md)、[Stage I 设计](design/stage-i-discovery-and-data-admission.md)、[Stage J 设计](design/stage-j-real-data-recovery.md)、[Stage K 设计](design/stage-k-relative-data-discovery.md) 及对应实现说明。

### 3.10 内部共享模块与依赖方向

以下模块不是公共 API，只服务于包内复用；它们按“无依赖 → 基础 → 模型 → 后端 → 观测/适配”的方向被引用，避免把私有助手散落在业务模块或形成环：

| 模块 | 职责 |
|---|---|
| `_numeric.py` | 标量/数组的有限性与可表示性检查、只读数组复制；数值入口的统一边界 |
| `_jsonptr.py` | RFC 6901 JSON Pointer 转义与路径拼接；诊断路径的唯一实现 |
| `_backend_contract.py` | 单位类别分类、求解器选项校验、状态/结果投影的共享后端合同；`backends`、`analysis`、`dae`、`spatial` 不再互相导入私有名 |
| `_omics_checks.py` | 计数/强度观测共用的尺度、缺失原因、轴归约、缓存似然核对；概率模型仍留在各模态模块 |
| `_omics_report.py` | 组学约束 bundle 的 `constraint_ids`/`report` 公共 mixin |
| `_hashing.py` | 文件 SHA-256 与 provenance 文本读取的共享实现 |

依赖边界由 `tests/test_public_surface.py`（公共面）与 CI 的 `verify_formalization.py`（内部导入/遗留垫片检查）共同保护。

### 3.9 AIVC 数据接入流水线

AIVC 数据不直接进入模型矩阵；统一路径为：

```text
数据文件 → 来源/语义校验 → ObservationSpec → ObservationKernel
        → DataBinding → 条件似然或统计约束 → Claim Gate
        → 仅在能力与证据足够时进入 simulate / fit / identify
```

| 数据 | 观测核 / 入口 | 关键限制 |
|---|---|---|
| scRNA-seq / UMI 计数 | F0 原始计数观测核 | 只收原始整数 UMI；不收 log-normalized、batch-corrected 或 latent 值；捕获效率与尺度不可识别 |
| 蛋白组 / 代谢组强度 | F1 连续强度观测核（对数正态 + 检测限左删失） | 相对强度不等于绝对浓度；静态浓度不推出通量；分析物映射须版本化 |
| 空间组学 | 空间观测算子 | 须声明坐标单位、几何/支持域、掩膜、采样尺度与边界；空间相关不自动等于扩散 |
| 时间序列 / 伪时序 | 物理时间轴或排序坐标 | 伪时序只记录算法/版本/方向/根节点，不能估计真实速率、时滞或周期 |
| Perturb-seq / 药物 | 干预映射（channel/parameter/structure） | 只有标签的干预不授权机制外推；敲低不等于删除全部相关反应 |

绑定后先做观测级 `log_prob`/统计约束与 `validate_*`，再由各适配器的声明门禁判定 `simulation_ready`、`fit_ready`、`identify_ready`；观测绑定成功不代表可模拟、可拟合或可识别。字段级要求以[数据语义边界](design/data-boundaries.md)为准。

## 4. 门禁与“拒绝”发生在哪里

- **编译期**：单位、量纲、定义域或后端能力不匹配 → `ContractError` 或带 `COMPILED_WITH_WARNINGS` 的报告；不会静默降级。
- **科学门禁**：`simulate / fit / identify` 是独立能力位。真实数据接入只作用于观测层；缺少时间、校准、边界或机制证据时保持 `False` 或 `NOT_TESTABLE`。
- **证据校验**：来源字节摘要、快照 release、实体映射版本与缓存摘要均在适配器/绑定层校验，不匹配即阻断。
- **近似登记**：任何截断、裁剪与重归一化都必须生成 `ApproximationRecord` 并写入报告，不能冒充原模型保证。

## 5. 与设计文档的对应关系

| 架构部分 | 权威规范 |
|---|---|
| 声明层、编译链、数学定义 | [constraint-system.md](design/constraint-system.md) |
| 函数命名、分类、输入/输出、边界条件、错误与副作用 | [function-design-rules.md](design/function-design-rules.md) |
| 类型、不变量、生命周期、序列化 | [data-structure-spec.md](design/data-structure-spec.md) |
| 数据语义、观测/干预、可识别性 | [data-boundaries.md](design/data-boundaries.md) |
| 通路模块、端口、联合观测 | [stage-e-pathway-integration.md](design/stage-e-pathway-integration.md) |
| 原始计数观测核 | [stage-f0-transcriptome-integration.md](design/stage-f0-transcriptome-integration.md) |
| 连续强度观测核 | [stage-f1-intensity-observation.md](design/stage-f1-intensity-observation.md) |
| 真实组学接入演示 | [stage-e-real-omics-demo.md](design/stage-e-real-omics-demo.md) |
