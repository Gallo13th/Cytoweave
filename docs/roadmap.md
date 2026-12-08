# 路线图与能力状态

本文列出 Cytoweave 当前已实现的能力、**明确保持关闭**的门禁及后续可能的演进方向。本文仅作状态说明与设计约束，不构成交付承诺：任何新增能力均须先更新规范与契约测试，且不得默认开启 `simulate / fit / identify`。历史轮次与验收快照见 [里程碑与状态记录](history.md)。

## 1. 当前能力状态（v0.1.0）

| 层 | 状态 | 说明 |
|---|---|---|
| 声明与生命周期 | `IMPLEMENTED` | 不可变 `ModelSpec` / `ProblemSpec`、组合与绑定、干预、错误目录、单位代数 |
| 反应数学与后端 | `IMPLEMENTED` | 反应核心派生 ODE / DDE / SSA / CLE；DAE、FPE 残差、空间与群体、降维、跨尺度检查 |
| 约束与推断 | `IMPLEMENTED` | `HARD` / `SOFT` / `TEST` 约束、结构化残差、Stage B 合成数据拟合与后验预测 |
| 观测与组学 | `IMPLEMENTED` | 观测核、条件似然、数据绑定与缓存证据校验、合成组学约束注入 |
| Stage E0–E3 | `IMPLEMENTED` | 模块/端口/情境校验、组装与解耦、Reactome 固定快照、三模态联合观测 |
| Stage F0 / F1 | `IMPLEMENTED` | 原始 UMI 计数观测核与连续强度观测核（含检测限左删失） |
| Stage E 真实组学演示 | `IMPLEMENTED` | 真实 Reactome 模块 + 真实观测绑定 + 跨上下文拒绝 |
| 真实数据管线 | `IMPLEMENTED` | 四个公开来源的固定摘要下载、安全解包、确定性夹具重建与逐字节比较 |
| 审计修复与解冻项 | `IMPLEMENTED` | 形式化审计修订；`semantic-v1` 双身份；`RateDAG`/声明 v1 严格信封；`ClaimGateReport`；opt-in 编译缓存；生命周期状态机；错误码运行期闭包 |
| 工程验证 | `IMPLEMENTED` | 1000+ 项测试、16 个可执行 Notebook、Python 3.11–3.13 CI、文档链接检查、wheel 元数据与安装冒烟测试 |

“已实现”指代码、规范与测试三者一致；处于 `PLANNED` 状态的计划测试不会因已有结构而自动升级。

## 2. 保持关闭的能力

以下断言在当前版本中必须保持拒绝或 `NOT_TESTABLE`，不随数据接入而开启：

- 真实数据的 `fit` / `identify`，以及绝对分子数、绝对浓度、绝对速率；
- 从真实组学数据唯一识别动力学参数、反应通量或个体轨迹；
- 将仪器响应因子、捕获效率、噪声与检测限视为已识别量；
- 跨生物学上下文的联合观测；
- 将伪时序、横截面样本或排序样本解释为物理时间导数；
- 将数据库记录（Reactome/Rhea/UniProt）当作速率或参数证据。

## 3. 当前状态与下一步（2026-12 合并）

已完成轮次的里程碑见 [历史记录](history.md)。以下为仍然生效的下一步方向与门槛，按依赖顺序排列，不代表已排期。

### 3.1 Stage G：Rhea 通路到受约束拟合

- **G0–G2 已实现**：G0 提供声明式 `FitRequest`、`GaugeFixing` 与 fit/identify readiness、claim gate；G1 用固定 Rhea 快照构建四状态（UMP/UDP/UTP/UDP-glucose）、显式辅因子缓冲与独立 kinetic overlay 的 ODE 演示；G2 只做合成可行点扫描。旧 Stage B `fit` 语义不变。
- **G3 联合观测与可识别性**：在 E3 风格多模态目标上增加 gauge/尺度不可识别报告、SVD rank/null-space、profile likelihood、bootstrap 或条件区间、holdout，以及响应/捕获 nuisance 参数校准前后的对比。每个条件似然只能进入目标一次。
- **G4 真实数据决策门（保持 `NO_GO`）**：真实拟合默认关闭；GO 必须同时满足固定字节与许可证、spike-in/内标/校准曲线、覆盖实际观测范围、同一生物上下文（含同一物种）、重复测量、预注册参数/阈值/holdout、结构与动力学证据分离、结果不依赖跨上下文拼接。任一条件缺失即 `NO_GO`，不降低门禁。
- **G5 展示与发布**：新增通路摄取与受约束拟合两个可执行实例，展示结构、缓冲物种、守恒证书、合成拟合、profile/null-space、观测预测、holdout 与明确的 `NO_GO` 状态。

### 3.2 KEGG E4 结构扩展（synthetic + local-only）

真实 KEGG 不进入自动下载与再分发管线；首个切片使用项目自制、CC0 的 synthetic KEGG-like 夹具，真实 KEGG 由用户本地提供并固定 release/摘要/许可证。第一版只支持 organism-specific pathway、compound、精确 entity/reaction 映射、方程/方向/化学计量、pathway membership 与独立 kinetic overlay；以下必须阻断或显式记录：可逆反应无方向决定、KGML 调控弧自动变反应、KO/glycan/drug 自动展开、多区室转运、货币代谢物静默删除、EC 自动映射到单一酶、表达“未检测”自动删反应。cell type 只能通过 descriptor、证据、选择规则与 boundary declaration 进入 `ProblemSpec`，不能自动制造初值、参数或边界；缺少 exact mapping 或 kinetic overlay 时不产生可执行模块，`simulate_ready=False`，不默认使用质量作用率。

### 3.3 真实数据约束下的可行参数求解（前置条件未满足前不启动）

结果必须区分 `feasible_point` / `feasible_set` / `optimum_candidate` / `identifiable`，不把可行点表述为唯一参数向量。推断前须依次通过：数据与时间语义、后端能力、单位与定义域、gauge fix、结构/局部秩、参数数量与有效观测量、profile 与条件数、holdout、claim gate；局部满秩不是全局唯一识别证明。第一版只考虑物理时间、ODE、无事件、已固定或校准的 response scale、低维 turnover/衰减模型、对数正态或检测限左删失似然、解析/前向敏感度、profile 与 holdout；明确拒绝 untimed/伪时序动力学拟合、随机 likelihood 的第一版拟合、高维网络同时自由拟合、无 gauge 的响应因子拟合与真实数据的唯一机制声明。响应因子、捕获效率、噪声、检测限、初值与动力学参数不得在同一小数据集上同时自由拟合。

### 3.4 工程与文档

PyPI 发布、覆盖更多平台与版本矩阵、性能基准、持续改进错误信息与文档；补充可执行实例与外部复用案例，完善贡献流程。

### 3.5 需要人工决定

- **双身份还是替换公开摘要**？推荐保留原始摘要、另给 `semantic-v1` 语义身份；若要求替换，须先批准迁移与缓存失效方案。
- **旧 Ω 记录缺物理单位**是否允许作为显式无量纲表示？推荐只在显式声明时放行，不得默认解释为绝对浓度。
- **首个外部消费者**是否必须读取完整问题？若是，需另定最小合法/非法样本与支持矩阵，不能把 `RateDAG` 切片包装成整模型支持。
- **旧错误码**兼容窗口何时结束、历史 Notebook 输出是否重写；缓存清理与跨进程锁策略是否纳入下一轮。

### 3.6 明确不做

不把 CME 截断、通用 SDE/FPE、全量交换标准或集中状态机重写立为当前工作包；不开放真实拟合，不将 G2 synthetic recovery 当作 G4 证据；不联网补数据，不分发真实 KEGG，不跨物种绑定；不批量调整顶层导出或重写历史 Notebook；不以清理为理由删除已锁定的科学证据或重算锁定预测。

## 4. 决策原则

- **先解决审计阻塞项再扩展**：审计发现的阻塞项与条件性放行边界优先于新功能。
- **数据许可先行**：完整源数据不入库；夹具必须可重复获取、可校验，且许可允许再分发。
- **拒绝优先**：证据不足时返回拒绝或 `NOT_TESTABLE`，不使用默认值、启发式或“看似合理”的近似蒙混。
- **版本化与确定性**：快照、映射、摘要与夹具均固定版本与字节；重放结果必须可比较。
