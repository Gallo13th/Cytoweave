# 架构与模块地图

本文面向复用 Cytoweave 的开发者和审阅者：说明编译链、包结构、模块职责与"能做什么 / 不能做什么"的判定位置。数学定义与验收细节以 [可组装约束系统：数学形式化与函数设计](design/constraint-system.md) 为准；本文只做结构化导航，不重复公式。

## 1. 统一编译链

```text
实体 / 变量 / 反应 / 调控 / 空间 / 群体模块
                ↓ compose + 类型检查
           ModelSpec（声明层，深不可变）
                ↓ bind + apply intervention
           ProblemSpec（具体问题）
                ↓ compile + 近似记录
 ODE / DDE / DAE / SDE / SSA / CME / FPE / PDE 后端
                ↓ simulate / residual / log_prob
   Trajectory / Ensemble / Density / Field / Likelihood
```

四个不可妥协的设计决定：

1. **反应过程优先于右端项**：对可表示为生化反应的系统，唯一事实是状态改变向量与倾向函数，ODE/CME/FPE 等由同一核心派生。
2. **约束有类型，组合是偏运算**：接口、单位或定义域不匹配时编译必须失败，而不是"尽力拼起来"。
3. **硬约束不写成大权重损失**：能由结构保证的约束直接由结构保证，只有不能精确保证的才进入软残差。
4. **观测、干预与动力学分离**：表达计数不是物理状态，扰动标签不是状态转移。

## 2. 包结构

```text
src/
├── cytoweave/          # 唯一实现，公共 API 由 __init__.py 显式导出
└── aivc/               # 向后兼容别名：from cytoweave import *
tests/                  # 单元/性质/回归测试 + 固定真实数据夹具
notebooks/              # 16 个带执行输出的可执行实例
docs/                   # 设计规范、教材数学骨架、审计记录、发布与数据文档
tools/
├── data/               # 真实数据下载/解包/夹具重建管线
├── verify/             # 夹具、审计、文档链接与安装验证
└── build_notebooks.py  # Notebook 生成与 --check 校验
```

`src/aivc` 只为早期示例保留导入兼容，不包含第二套实现；新代码统一 `import cytoweave as cw`。

## 3. 模块职责

### 3.1 声明、生命周期与错误契约

| 模块 | 职责 |
|---|---|
| `specs.py` | 不可变的 `ModelSpec`、`ProblemSpec`、`ObservationKernel`、`InterventionDirective` 等声明对象与基础契约校验 |
| `lifecycle.py` | 功能组合、问题绑定（`compose` / `bind_problem`）、编译入口与状态机 |
| `interventions.py` | 按阶段（`structure` / `override` / `event`）区分的干预算子与语义校验 |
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
| `reduction.py` | 版本化线性与图谱谱方法物理解码器 |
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
| `data.py` | 原始计数观测的按内容寻址 NPZ 接入 |
| `omics.py` | 可组合组学统计约束、单路径计数目标 |
| `deterministic_npz.py` | 真实数据适配器使用的逐字节确定性 NPZ 写出 |

### 3.5 Stage E：可插拔通路

| 模块 | 职责 |
|---|---|
| `pathway.py` | E0 模块/端口/情境声明与校验、确定性摘要 |
| `pathway_assembly.py` | E1 通路组装、解耦、边界闭合、证书重验与多实例命名空间 |
| `pathway_source.py` | E2 受控 Reactome 固定快照适配（结构证据 vs 动力学覆盖分离） |
| `pathway_omics.py` | E3 联合组学观测、单位校准与证据聚合 |

### 3.6 Stage F：真实组学观测层

| 模块 | 职责 |
|---|---|
| `transcriptome_source.py` | F0 固定 10x 快照校验、版本化基因映射、原始 UMI 面板适配 |
| `intensity_source.py` | F1 真实蛋白组/代谢组强度表来源适配、分析物映射 |
| `intensity_data.py` | 连续强度观测的按内容寻址 NPZ 接入 |
| `intensity_omics.py` | 强度分布级统计约束与评价、检测限左删失 |
| `rhea_source.py` | 固定 Rhea 反应结构 + UniProt 物种证据适配 |

### 3.7 示例与演示资产

`examples.py`、`stage_c_examples.py`、`stage_d_examples.py`、`pathway_e1_examples.py`、`pathway_e2_examples.py`、`pathway_e3_examples.py`、`transcriptome_examples.py`、`intensity_examples.py`、`pathway_real_omics_examples.py`、`real_joint_omics.py` 只构造声明/演示对象；它们不隐藏门禁，也不把合成假设伪装成真实数据结论。

## 4. 门禁与"拒绝"发生在哪里

- **编译期**：单元/量纲/定义域/后端能力不匹配 → `ContractError` 或带 `COMPILED_WITH_WARNINGS` 的报告；不会静默降级。
- **科学门禁**：`simulate / fit / identify` 是独立能力位。真实数据接入只影响观测层；缺时间、校准、边界或机制证据时保持 `False` 或 `NOT_TESTABLE`。
- **证据校验**：来源字节摘要、快照 release、实体映射版本、缓存摘要都在适配器/绑定层校验，不匹配即阻断。
- **近似登记**：任何截断、裁剪、重归一化都必须生成 `ApproximationRecord` 并进入报告，不能冒充原模型保证。

## 5. 与设计文档的对应关系

| 架构部分 | 权威规范 |
|---|---|
| 声明层、编译链、函数契约 | [constraint-system.md](design/constraint-system.md) |
| 数据语义、观测/干预、可识别性 | [data-boundaries.md](design/data-boundaries.md) |
| 通路模块、端口、联合观测 | [stage-e-pathway-integration.md](design/stage-e-pathway-integration.md) |
| 原始计数观测核 | [stage-f0-transcriptome-integration.md](design/stage-f0-transcriptome-integration.md) |
| 连续强度观测核 | [stage-f1-intensity-observation.md](design/stage-f1-intensity-observation.md) |
| 真实组学接入演示 | [stage-e-real-omics-demo.md](design/stage-e-real-omics-demo.md) |
