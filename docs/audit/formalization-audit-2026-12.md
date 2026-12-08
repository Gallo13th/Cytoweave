# 形式化审计报告（2026-12）：定义、推导、函数契约与数据结构

> 基线：本地 `HEAD`（`35671db`）加工作区既有未提交改动；审计执行时的验证环境为 Python 3.12.2、NumPy 1.26.4、SciPy 1.15.3。
> 范围：数学形式化与公式推导的定义一致性、记号统一、推导前提与可验证结论；函数设计规则与数据结构规范。
> 方法：四路独立审计（核心形式化、独立重推导、代码-规范一致性、Stage/教材文档一致性）加根代理复核与机器核对。逐条发现的原始文件已按 2026-12 文档清理从活动文档树移除，以免与合并结论重复；本报告保留合并后的判定、最小反例与修订状态。原始逐条记录未全部纳入版本控制，需要时由维护者从审计轮工作副本恢复。
> 结论：**P0 两条已修复；P1 中 26 条已分别修复、澄清或登记为显式差异；未发现数学内核的公式错误**（24 条关键恒等式经独立重推导与数值验证一致）。科学门禁不因本轮修订而改变。

---

## 0. 结论摘要

1. **数学内核可靠，问题集中在定义与记号层。** 独立重推导覆盖 CME/SSA/CLE/FPE、跨尺度极限、Lyapunov 协方差、Stratonovich→Itô、Hill/米氏、时滞特征方程、空间通量、群体非局部算子、DAE 分支与约束目标；0 条判为 `WRONG`，12 条判为 `UNDERSPECIFIED`（缺前提或约定），24 条 `CONFIRMED`。
2. **两条 P0 均属“同符号异义/测度混用”，不是代数错误。**
   - 数据边界文档把“概率密度 `p`”与增殖源 `g·p` 组合，未写归一化反馈项，导致 `d/dt∫p = g∫p ≠ 0`；与核心规范 §1.4E 的归一化式直接矛盾。已改为数密度方程并显式给出概率密度替代式。
   - 权威记号表 `𝒟`=空间区域，但状态空间把 `𝒟` 用作时延/历史结构，空间区域又同时用 `ℬ`、`Ω_s` 表示。已统一为 `𝒟`=区域、`ℋ`=时延/历史、`ℬ`=边界结构。
3. **一个真实代码缺陷已修复并回归。** `validate_problem` 在同一时刻多事件分组时用全局索引索引同刻子列表，合法输入抛 `IndexError`；已修复并新增回归测试。
4. **两套新的权威规范已落地并与审计结果对齐：**
   - [函数设计规则](../design/function-design-rules.md)：92 条 `FN-xx`，覆盖命名、函数分类、输入/输出、边界条件、错误处理、副作用与确定性。
   - [数据结构规范](../design/data-structure-spec.md)：51 条 `INV-xx`、19 条 `DIFF-xx`，覆盖类型、约束、不变量、生命周期与序列化。
5. **可复核性已机器化：** 新增 [`tools/verify/verify_formalization.py`](../../tools/verify/verify_formalization.py)，把记号、公式、ID 完整性、错误目录闭包、验证器全域性与关键数值恒等式变成 CI 检查；同时新增 `tests/test_specs.py` 回归。
6. **不可声称的边界未变：** 本轮不新增任何真实数据证据；`simulate / fit / identify` 的门禁状态、绝对浓度/速率、唯一动力学与机制断言仍按各 Stage 文档保持关闭或 `NOT_TESTABLE`。

---

## 1. 范围、基线与方法

### 1.1 审计对象

| 类别 | 文件 |
|---|---|
| 核心形式化 | `docs/design/constraint-system.md`、`docs/design/data-boundaries.md` |
| 阶段规范 | `docs/design/stage-e-pathway-integration.md`、`stage-e-real-omics-demo.md`、`stage-f0-transcriptome-integration.md`、`stage-f1-intensity-observation.md`、`stage-g-*.md` |
| 教材数学骨架 | `docs/reference/textbook-math-ch01-03.md`、`docs/reference/textbook-math-ch04-06-appendix.md` |
| 集成指南 | 原 `docs/aivc-computation-and-data-integration.md`（已并入 `docs/architecture.md` §3.9 与 `docs/data-sources.md` §4.1） |
| 既有审计 | `docs/audit/foundations.md`、`second-derivations.md`、`contracts.md` |
| 实现 | `src/cytoweave/` 的反应、速率、后端、约束、观测、推断、群体、空间、DAE、通路与错误模块 |
| 逐条发现 | 四份原始逐条发现已移除；合并判定见本报告 §2–4，原始记录未全部纳入版本控制，需要时由维护者从审计轮工作副本恢复 |
| 验证设施 | `tools/verify/*.py`、`tests/`、CI 工作流 |

### 1.2 基线证据

| 检查 | 命令 | 结果 |
|---|---|---|
| 单元/回归测试 | `PYTHONPATH=src python3 -m pytest tests -q` | 706 passed（审计开始前）；修订后 707 passed |
| 文档链接与失效引用 | `python3 tools/verify/check_docs_links.py` | PASS |
| 既有审计修复复核 | `python3 tools/verify/verify_audit_fixes.py` | PASS |
| 环境 | Python / NumPy / SciPy | 3.12.2 / 1.26.4 / 1.15.3 |

审计开始前不存在未通过的既有门禁；因此本轮发现的缺陷不是“已知失败被重复报告”，而是四路独立审计新发现的定义层、文档-代码层与一个验证器崩溃。

### 1.3 方法

1. **不重复已结案项**：先读 `foundations.md`（17 条教材修正）与 `second-derivations.md`，把其中已settled的结论当作固定前提；只检查新文档是否与它们一致。
2. **穷举符号**：对核心文档中每个单/双字母符号 grep 全部出现位置，按节建立“符号→语义”表；冲突即报告。
3. **重推导 + 反例**：对每条公式给出独立推导或数值反例，要求反例严格可复现（含具体参数与数值）。
4. **执行代码**：文档-代码一致性不依赖 docstring，全部用 `PYTHONPATH=src python3` 片段实测形状、单位、错误码、不可变性、重放与崩溃路径。
5. **最小修订**：只改可判定错误；不把“风格偏好”当缺陷；对暂不实现的能力保留 `PLANNED`/`NOT_IMPLEMENTED` 标签，不静默降级。

### 1.4 严重度与处置状态

- **P0**：数学命题错误、测度错误或直接自相矛盾，会改变可检验结论。
- **P1**：定义/记号/前提不一致，或文档-代码契约矛盾，可能导致误用。
- **P2**：编辑、命名、状态标签或可维护性问题。
- 处置状态：`已修订`（文档改写）、`已修复`（代码改动并回归）、`已登记`（作为 `DIFF-xx`/`NOT_IMPLEMENTED` 明确保留）、`不成立`（复核后排除）。

---

## 2. 发现总表（58 条）

### 2.1 核心形式化（16 条：P0 2、P1 10、P2 4）

| ID | 严重度 | 发现 | 处置 |
|---|---|---|---|
| F-CORE-01 | P0 | 数据边界以概率密度 `p` 配增殖源 `g·p`，缺 `−ρ∫(sρ+𝒬ρ)dx`，`∫p=e^{gt}` 不归一 | 已修订：改为数密度方程，概率密度形式显式引用核心 §1.4E |
| F-CORE-02 | P0 | `𝒟` 在记号表=空间区域，在 §1.2=时延/历史；区域又用 `ℬ`、`Ω_s` | 已修订：`𝒟`=区域、`ℋ`=时延/历史、`ℬ`=边界结构 |
| F-CORE-03 | P1 | §7 用 `M` 表 mRNA（主文 `M`=通道数）、`P` 表蛋白（主文=概率）；`m,p` 未定义；`H_-` 实参不足 | 已修订：改为 `X_m/X_p`、`x_m/x_p`，补全 `H_-` 参数 |
| F-CORE-04 | P1 | CME/归一化用 `P(X,t)`、`ρ`，与注册的 `p_k(t)`/`p(x,t)` 不一致 | 已修订：离散质量统一 `p_k`/`p_X`；`ρ` 注册为归一化密度且仅 `N>0` |
| F-CORE-05 | P1 | `n,m,M,K,N,S` 多义（密度/Hill/计量/门控/mRNA/通道/噪声轴/核/物种） | 部分修订：新增“局部记号”表与逐节声明规则；未全局改名（教材原式保留） |
| F-CORE-06 | P1 | `b`（漂移/出生率/backend）、`s`（源/求解器）、`g`（同句 `gρ` 与 `sρ`）超载 | 已修订：Ready 改 `backend,solver`，`gρ`→`sρ`，`b/s/g` 入局部记号表 |
| F-CORE-07 | P1 | 数据边界本地记号 `C,t,r,v,g,B/D/I/O` 未映射到 §0.4 | 已修订：新增 §0.0 记号映射表（`C→x`、`v→b`、`g→s` 等） |
| F-CORE-08 | P1 | `σ²` 未定义；`(σ²/2)Δp` 把常各向同性特例当一般 FPE；`D` 兼作空间张量 | 已修订：一般式改 `(1/2)∂_i∂_j(D_qv,ij n)`，空间残差用 `K_sp` |
| F-CORE-09 | P1 | `D_x` 与 `D_x^*` 差体积因子 `Ω`，关系未声明 | 已修订：显式 `D_x^*=ΩD_x` 并声明不得代错 |
| F-CORE-10 | P1 | §0.4 的三态公式标签与公式 ID 在两文档中从未使用 | 部分修订：改为“默认标签 + 标注规则”，§10.4 与 foundations 对应；未逐式加 ID |
| F-CORE-11 | P1 | `E-STATE-001` 在核心=DAE 分支歧义，在目录=计数域错误 | 已解决：目录定义扩为“状态域或代数分支”，登记 `DIFF-19`（建议未来新增 `E-BRANCH-001`） |
| F-CORE-12 | P1 | 文档同时说“`raise_on_error=True` 才抛”与“统一抛 `ContractError`” | 已修订：统一为“返回报告；需异常时 `report.raise_on_error()`/`ContractError(report)`” |
| F-CORE-13 | P2 | 两文档“最小错误码集合”不一致（`E-UNIT-002`、`E-NOTATION-001` 等） | 已修订：数据边界 §5.2 为唯一权威目录；核心只引用已登记码 |
| F-CORE-14 | P2 | 捕获率 `q` 在 `(0,1]` 与 `[0,1]` 间不一致 | 已修订：统一 `(0,1]`，`q=0` 不作绝对反演 |
| F-CORE-15 | P2 | 缺 §1/§2/§4/§5 二级标题、缺 §5.7、`## 0.4`/`## 10.5` 层级错误 | 已修订：补齐章节标题，重编号 5.7，0.4/10.5/10.6 归位 |
| F-CORE-16 | P2 | §6 `linear_conservation` 行塞入另两函数的硬度策略，列语义错位 | 已修订：行恢复单函数，策略移入“硬度判定三原则” |

### 2.2 独立推导复核（12 条：P1 1、P2 11；另有 24 条 CONFIRMED）

| ID | 严重度 | 缺前提/约定 | 处置 |
|---|---|---|---|
| F-DER-01 | P1 | §2.5 未给 DAE index-1 判据 `det(∂g/∂z)≠0` 与隐藏约束处理；`g=z²−x` 有双分支，`ẋ=z, 0=x−sin t` 为指标 2 | 已修订：§2.5 增补 index-1 可解性前提与隐藏约束拒绝/降阶要求 |
| F-DER-02 | P2 | 组合倾向未声明 `m,n∈Z≥0`、`c≥0`；组合数连续延拓非负域有限（`binom(1/2,2)=−1/8`） | 已修订：§1.3 声明定义域与延拓非负域 |
| F-DER-03 | P2 | `dE[X]/dt=S E[a(X)]` 缺矩存在/测试函数域/连续延拓前提 | 已修订：§1.4D 补前提并声明离散 `X` 无逐路径导数 |
| F-DER-04 | P2 | “最一般随机积分表示”未排除完成时延/历史依赖 | 已修订：限定作用域并指向 §1.5 的历史/事件生成元 |
| F-DER-05 | P2 | 归一化 FPE 未明示 `∫Fρ=0`；“逻辑斯蒂不能用”过宽（全局逻辑斯蒂仍成立） | 已修订：补 `∫Fρ=0`，区分局部/全局逻辑斯蒂 |
| F-DER-06 | P2 | Lyapunov 协方差缺 `A(t)` 有界/守恒方向唯一性前提 | 已修订：补守恒切空间 `CΣ=0` 与有界性要求 |
| F-DER-07 | P2 | 文档无 Strang/Trotter 分裂定义与误差阶 | 已修订：§1.7 给 Strang 公式与 `ENGINEERING_FORM` 声明要求 |
| F-DER-08 | P2 | 纯虚边界 `a=ωcotω,b=−ω/sinω` 缺符号约定（`ẋ=ax+bx(t−τ)`） | 已修订：§2.2 明确两种约定，不得混用 |
| F-DER-09 | P2 | 年龄→DDE 只有函数名，无两支公式与 `h(0)=g(0)`、`β=0` 退化 | 已修订：§2.2 补两支解与相容/退化条件 |
| F-DER-10 | P2 | 空间通量符号未定义；`M'=J(0)−J(L)+∫f` 仅 `J=−K_sp∇u` 成立 | 已修订：§2.3 明确 `J=−K_sp∇u` 与端点翻转规则 |
| F-DER-11 | P2 | 分裂核未声明测度归一；行随机核在非均匀网格漏质量 | 已修订：§2.4 补 `Σ_j K_ij w_j=1` 的声明要求 |
| F-DER-12 | P2 | `CS=0` “必要/充分”措辞不一；`zero_channel` 置零列会使判定误报 | 已修订：§6 说明充要性并先剪除零速率列 |

### 2.3 代码-规范一致性（14 条：P1 9、P2 5）

| ID | 严重度 | 发现 | 处置 |
|---|---|---|---|
| F-CODE-01 | P1 | `validate_problem` 同刻多事件触发 `IndexError`，违反“验证器始终返回报告” | 已修复并回归：`src/cytoweave/specs.py` + `tests/test_specs.py` 新测试 |
| F-CODE-02 | P1 | §8 能力表把 CME/FPE/SDE/POP_DDE 列为后端，代码显式拒绝；FPE/PDE 合并与 §5.8 矛盾 | 已修订：§8 声明当前仅 ODE/DDE/DAE/RD_PDE/SSA/CLE，其余 `NOT_IMPLEMENTED` |
| F-CODE-03 | P1 | 越界正倾向被静默置零，无拒绝/近似记录 | 已澄清并登记：倾向在非法后继上定义为 0 属计数域约定（FN-90），编译期区分仍待办 |
| F-CODE-04 | P1 | `cross_scale_check` 缺协方差缩放、均值偏差量、近似记录 | 已登记：`DIFF`/后续；文档 §1.6/§1.7 保留“必须报告”要求（未降级） |
| F-CODE-05 | P1 | RD_PDE 不校验空间/扩散量纲（`unit="min"` 可编译） | 已登记：`DIFF`；文档要求保持，代码待补 |
| F-CODE-06 | P1 | `stratonovich_to_ito` 无解释标签/重复转换防护/Jacobian 校验 | 已登记：`NOT_IMPLEMENTED` 语义标注；文档要求保持 |
| F-CODE-07 | P1 | `E-SOURCE-*`、`E-GAUGE-*`、`E-KINETICS-001` 不在目录 | 已修复（部分）：新增 `SOURCE_ERROR_CATALOG`、文档 §5.2.1 登记扩展目录；`E-SOURCE-CONFLICT` 作为遗留别名登记 `DIFF-17` |
| F-CODE-08 | P2 | 摘要对集合声明顺序敏感，违背“集合字段按 ID 排序” | 已登记：`DIFF-13`/`INV-51`、`FN-87` |
| F-CODE-09 | P2 | `brownian_increment` 不记录 RNG 子流、`K` 有默认值 | 已登记：文档 §5.3 要求保留；实现待补 |
| F-CODE-10 | P2 | `drift/noise/diffusion` 签名与文档不一致；`rate_jacobian` 名称漂移；`cme_residual` 双义 | 已修订：§5.3 签名对齐代码；§5.5 标注未实现 API |
| F-CODE-11 | P2 | `history_generator_apply`、`validate_claims`、`identifiability_report`、交换信封未实现却无标签 | 已修订：§5.5 显式标 `NOT_IMPLEMENTED` |
| F-CODE-12 | P1 | CLE/ODE 跨层编译无 `ApproximationRecord`/体积/延拓门禁 | 已登记：`DIFF-12`、`FN-91`；文档改为“改变状态语义必须记录” |
| F-CODE-13 | P2 | `fit` 不返回“可识别组合”，只有局部 Fisher 秩 | 已登记：文档保留要求，实现待补 |
| F-CODE-14 | P1 | 带体积时结果单位仍为 `molecule`/`nonnegative_integer`（实际是浓度） | 已登记：`DIFF-18`、`FN-89`；文档要求结果自描述 |
| （附） | — | 已验证一致：`S[N,M]`、`2A→B` 倾向 `0,0,c`、解析 Jacobian、CLE `G/D`、CME 配对、Hill 端点、单位换算、不可变性、DAE 分支、RD 质量守恒、RNG 重放、`LogProb` 证据 | 证据见 §5.3 |

### 2.4 Stage/教材/集成文档（16 条：P1 6、P2 10）

| ID | 严重度 | 发现 | 处置 |
|---|---|---|---|
| F-DOC-01 | P1 | 两份教材摘要把 `B`/`G` 写反，违反 `D_qv=GG^T` 与“不得用 `B`” | 已修订：两份摘要在文首加“记号映射”说明，指出互换并要求映射后使用 |
| F-DOC-02 | P1 | 教材第 4 章 `X/T` 作空间/时间坐标，`T` 又作温度/周期 | 已修订：文首映射说明（坐标→空间分量、时间→`t_phys`、`T` 局部声明） |
| F-DOC-03 | P1 | `S` 兼作计量矩阵/物种/干细胞数/轴突周长 | 已修订：映射说明明确 `S` 仅计量矩阵、物种用 `E_i` |
| F-DOC-04 | P1 | 集成指南调用不存在的 `cw.bind_observation_kernel` | 已修订：改 `cw.bind_observation`；核心 §4.3 同步 |
| F-DOC-05 | P1 | `ObservationSpec` 示例字段/层级与契约和代码不符 | 已修订：示例改用 `design.context_key/batch_key`、`coordinates.time`、`identifiability.nonidentifiable_claims` |
| F-DOC-06 | P1 | Stage E 状态文字仍称“真实组学尚未接入”，与已 `IMPLEMENTED` 的 E 演示/F1 矛盾 | 已修订：状态文字与 F1 观测核、真实组学演示对齐 |
| F-DOC-07 | P2 | 集成指南把未实现的 `validate_claims` 列为推荐步骤 | 已修订：标注 `NOT_IMPLEMENTED` 并给出当前替代入口 |
| F-DOC-08 | P2 | `K` 多义（τ跳跃/米氏/结合/反馈/块索引/`K_sp`） | 已部分修订：核心局部记号表 + 教材映射说明 |
| F-DOC-09 | P2 | `c,N,M,V` 跨文件超载 | 已部分修订：映射说明与局部记号表给出推荐改名 |
| F-DOC-10 | P2 | `σ`=协方差 vs 对数噪声尺度 | 已修订：映射说明协方差统一 `Σ`；F1 `σ` 保留为对数噪声并注明无关 |
| F-DOC-11 | P2 | E3 校准符号 `ρ,x` vs `r,C`，且 `ρ` 撞归一化密度 | 已登记：以 `r,C` 为观测层局部符号；核心 `ρ` 仅归一化密度 |
| F-DOC-12 | P2 | `A/J/f/P/m/T` 次级超载 | 已部分修订：局部记号表给出裁决 |
| F-DOC-13 | P2 | Stage E 演示 §3/§4 列表编号与交叉引用错乱 | 未修订：编辑性，登记为待办（不影响公式） |
| F-DOC-14 | P2 | F1 文档把核关键字参数写成位置参数 | 已修订：签名补 `*` 与默认值 |
| F-DOC-15 | P2 | F0/F1 用 `simulate_ready`，数据层字段是 `simulation_ready` | 已修订：区分数据层与 E1 报告字段 |
| F-DOC-16 | P2 | 集成指南 §2.9 群体能力含无实现项 | 已修订：拆分“已实现工具接口”与 `PLANNED` |

---

## 3. 关键 P0/P1 的证据与修订

### 3.1 P0-1：概率密度与增殖源混用（F-CORE-01）

原文（数据边界 §4.2）：`∂_t p = −∇·(pv) + (σ²/2)Δp + g·p`。按核心 §0.4，`p(x,t)` 是概率密度；对 `v=0, σ=0, g=1` 得 `∂_t p=p`、`p(t)=e^t p_0`，于是 `∫p(t)=e^t`，在 `t=ln2` 时为 2，不再是概率密度。核心 §1.4E 已给出正确关系

\[
\partial_t\rho=\mathcal F\rho+s\rho+\mathcal Q\rho-\rho\int(s\rho+\mathcal Q\rho)\,dx ,
\]

末项不可遗漏。修订采用“数密度”为主式：`∂_t n = −∇·(bn) + (1/2)∂_i∂_j(D_qv,ij n) + s·n`，`N=∫n dx`；若报告概率密度残差，必须用带反馈项的归一化式。该修订同时消除了 `σ²`、`g`、`v` 三个未映射符号。

### 3.2 P0-2：`𝒟` 的两义与空间区域的三符号（F-CORE-02）

记号表：`𝒟`=空间区域；§1.2：`𝒟`=时延/历史、`ℬ`=空间区域；§2.3：区域写 `Ω_s`，而 `Ω` 已是体积。修订后：`𝒟`=区域、`ℋ`=时延/历史/事件、`ℬ`=边界/初边值结构；§2.3 的 `Ω_s` 改为 `𝒟`。这条不是“排版”，因为按 §0.4 的“先映射后编译”条款，原写法会使 `𝒟` 在状态元组中被解析为空间区域。

### 3.3 P1 代表：§7 规范例的符号冲突（F-CORE-03）

原例用 `M` 表 mRNA 分子数，但主文 §5.3/§8 的 `M` 是通道数；用 `P` 表蛋白，而 `P` 是概率质量；浓度层 `m,p` 从未定义；`H_-(P)` 只给 1 个实参，而 `H_-(x;K,n,V)` 需要 4 个。修订为 `X_m,X_p`（计数）与 `x_m,x_p`（浓度），补全 `H_-(X_p;K^{(X)},h)`、`H_-(x_p;K^{(x)},h)`，并声明 `h` 为 Hill 指数的局部记号。参数映射本身经数值复核正确（`k_m^{(x)}=k_m^{(X)}/Ω`、`K^{(x)}=K^{(X)}/Ω`、`H_-(Ωx_p;ΩK)=H_-(x_p;K)`），本条只改符号与定义。

### 3.4 P1 代表：验证器在合法输入上崩溃（F-CODE-01）

原 `_validate_events` 把 `(全局索引, event)` 存入按时刻分组的表，却用全局索引索引同刻子列表。可复现：`t=0.25` 三个有序事件、`t=0.5` 两个有序事件 → `IndexError`。修复为按目标保存“上一次写入的 order”，不再使用全局索引；新增回归测试 `test_several_ordered_events_at_multiple_times_do_not_crash_the_validator`。修复后同一输入返回 `ValidationReport(ok=True)`。

### 3.5 P1 代表：错误目录不能代表真实可发码（F-CODE-07）

代码实际发射 `E-SOURCE-001/002`、`E-KINETICS-001`、`E-GAUGE-001/002`，但不在 `DEFAULT_ERROR_CATALOG`。设计上 `E-GAUGE-*` 属于 Stage G 扩展目录（已有测试断言其不在基础目录），因此正确修法不是合并，而是建立“扩展目录 + 登记”制度：新增 `pathway_source.SOURCE_ERROR_CATALOG`（1.0.0），在数据边界 §5.2.1 登记两个扩展目录，并保留 `E-SOURCE-CONFLICT` 为已发布别名（`DIFF-17`）。验证脚本现在扫描源码（当时为顶层正则）并要求字面码属于某个已登记目录；该扫描当时并未覆盖多段家族名与子目录，已在 2026-12 残余修复轮 NX-1 中改为递归 AST 扫描与运行期 `Diagnostic` 成员校验。

### 3.6 P1 代表：DS_x 与 D_x^* 的因子 Ω（F-CORE-09）

§1.4C：`D_x=(1/Ω)S diag(f)S^T`；§1.6 的 Lyapunov 方程用 `D_x^*=S diag(f)S^T`。二者满足 `D_x^*=ΩD_x`，原文档未声明。数值例（`Ω=7.3`，`S=[[1,-1,0,0],[0,0,1,-1]]`）：`D_x[0,0]=0.06774`、`D_x^*[0,0]=0.49447`，比值 7.300。误代会使协方差极限小 `Ω` 倍。修订已显式写出关系并禁止代错。

### 3.7 P1 代表：教材摘要 `B`/`G` 互换（F-DOC-01）

第 1—3 章摘要用 `B`=二次变差、`G`=噪声振幅；第 4—6 章附录用 `B`=噪声振幅、`G=BB^T`=扩散矩阵。两者与核心 §0.4（`G` 噪声振幅、`D_qv=GG^T`、不得用 `B`）都不同。两份摘要是教材原符号的派生整理，不能为统一而改写原式；修订采用“文首映射说明 + 局部保留”的方案，并明确指出两文件间 `B/G` 约定相反，进入实现前必须映射。

### 3.8 P1 代表：Stage E 状态文字滞后（F-DOC-06）

Stage E 文档仍写“真实组学尚未接入”“尚未实现真实蛋白强度/代谢相对强度观测核”，而 `stage-e-real-omics-demo.md`、`stage-f1-intensity-observation.md` 与代码（`lognormal_intensity_kernel`、`real_joint_omics`）已标 `IMPLEMENTED`。修订把 E 文档的状态文字改为“真实观测核与演示已实现，但真实参数拟合/绝对定量/唯一识别仍关闭”，避免把“观测层实现”误读为“动力学识别”。

---

## 4. 已应用的修订

### 4.1 `docs/design/constraint-system.md`

- §0.4 重写为三部分：全局注册符号表（含测度/单位/禁止用法）、局部记号表（允许复用但须逐节声明）、公式状态标签规则（`SOURCE_VERBATIM`/`AUDITED_CORRECTION`/`ENGINEERING_FORM`）。
- §1.2 状态元组：`𝒟`→`ℋ`，`ℬ` 限定为边界结构；概率归一改为 `Σ_k p_k=1`。
- §1.3：补 `m_ji,n_ji∈Z≥0`、`c_j≥0` 与组合数连续延拓的非负域；限定随机积分表示的作用域。
- §1.4A：CME 用 `p_X(t)`；§1.4D：补矩存在/测试函数/连续延拓前提；§1.4E：补 `∫ℱρ=0` 与局部/全局逻辑斯蒂区别。
- §1.6：补 `D_x^*=ΩD_x`、守恒切空间 `CΣ=0`、`A(t)` 有界性。
- §1.7：补 Strang 分裂公式与 `ENGINEERING_FORM` 声明要求。
- §2.2：补单时滞符号约定、纯虚边界与年龄→DDE 两支解；§2.3：`𝒟` 代 `Ω_s`、定义 `J=-K_sp∇u` 与积分收支；§2.4：`gρ`→`sρ`、补核归一化 `Σ_j K_ij w_j=1`；§2.5：补 index-1 判据与隐藏约束。
- §3.5：`Ready(𝒫,backend,solver)`；§4.1/§5.1：`q∈(0,1]`；§5.3：签名与代码对齐；§5.5：未实现 API 标 `NOT_IMPLEMENTED`；§5.7：错误目录以数据边界为权威、`raise_on_error` 改为显式方法。
- §6：表格行拆分 + “硬度判定三原则”（含 `zero_channel` 剪列）。
- §7：`M/P`→`X_m/X_p`，补浓度层定义与 `H_-` 实参。
- §8：后端能力表加“当前仅 ODE/DDE/DAE/RD_PDE/SSA/CLE，其余 `NOT_IMPLEMENTED`”声明，FPE 与 RD_PDE 分列。
- 章节层级修复：补 `## 1./2./4./5.`，`0.4` 归为三级，`5.8`→`5.7`，`10.5/10.6` 归为三级。

### 4.2 `docs/design/data-boundaries.md`

- 新增 §0.0 记号映射（anchor `data-notation-map`）：`C→x`、`t→t_phys`、`v→b`、`g→s`、`σ²→D_qv` 标量特例、`D→K_sp|D_qv`、`B_k/D_k/I_k/O_k`、`N_k`。
- §4.2 含源 FPE 改为数密度方程并补概率密度替代式；`R_FP` 同步；含源 FPE 元数据从 `g` 改为 `s`。
- §4.5 `R_RD` 的 `D∇u`→`K_sp∇u`。
- §2.2 捕获率统一 `0<q≤1`。
- §5.2 `E-STATE-001` 定义扩为“状态域或代数分支”；新增 §5.2.1 扩展错误目录（`E-GAUGE-*`、`E-SOURCE-*`、`E-KINETICS-001`、遗留别名 `E-SOURCE-CONFLICT`）。

### 4.3 Stage 文档、教材骨架与集成指南

- `stage-e-pathway-integration.md`：状态文字与真实观测核/真实组学演示对齐。
- `stage-f0/f1`：`simulate_ready`→数据层 `simulation_ready`（并保留 E1 `AssemblyReport.simulate_ready`）；F1 核签名按代码补齐 `*` 与默认值。
- `textbook-math-ch01-03.md`、`textbook-math-ch04-06-appendix.md`：文首新增记号映射说明（`B`/`G` 互换、`X/T`、`S`、`σ`）。
- `aivc-computation-and-data-integration.md`：`bind_observation_kernel`→`bind_observation`；`ObservationSpec` 示例字段/层级修正；`validate_claims` 标 `NOT_IMPLEMENTED`；§2.9 能力清单拆分实现/规划。

### 4.4 代码修复与目录补全

- `src/cytoweave/specs.py::_validate_events`：同刻事件冲突检测改用 `last_order_by_target`，不再用全局索引索引同刻子表。
- `tests/test_specs.py`：新增多时刻有序事件回归测试。
- `src/cytoweave/pathway_source.py`：新增 `SOURCE_ERROR_CODES` / `SOURCE_ERROR_CATALOG` 与遗留别名常量 `LEGACY_CONFLICT_CODE`。

### 4.5 新增权威规范

- [`docs/design/function-design-rules.md`](../design/function-design-rules.md)：92 条 `FN-xx`；函数分类（评估器/验证器/构造器/编译器/模拟器/拟合器/适配器）、输入/输出规则、18 项边界条件检查表、错误与诊断、副作用/确定性/重放、函数族失败模式表、与测试的逐条映射，以及审计增补 `FN-85`–`FN-92`。
- [`docs/design/data-structure-spec.md`](../design/data-structure-spec.md)：51 条 `INV-xx`、生命周期状态机 T1–T8、交换配置 v1 与 RFC 8785 边界、19 条 `DIFF-xx`（含本轮 `DIFF-16`–`DIFF-19`）。
- [`tools/verify/verify_formalization.py`](../../tools/verify/verify_formalization.py)：本轮审计的机器化复核入口。

---

## 5. 验证

### 5.1 形式化核对脚本

`PYTHONPATH=src python3 tools/verify/verify_formalization.py` 覆盖：

| 组 | 检查 |
|---|---|
| 记号 | 注册表必需行；`𝒟` 不再表示时延；`ℋ` 表示时延；无 `Ω_s`；§7 不再用 `M/P`；`D_x^*=ΩD_x`；三态公式标签 |
| 结构 | 0–10 章标题唯一；`0.4`/`10.5`/`10.6` 层级；`5.8` 缺口关闭 |
| 数据边界 | 记号映射 anchor；数密度 FPE；`K_sp∇u`；`q∈(0,1]`；`E-STATE-001` 分支语义；扩展目录 |
| 规范完整性 | `FN-01..92`、`INV-01..51`、`DIFF-01..19` 连续无缺号 |
| 错误码 | 源码中所有字面 `E-*/W-*` 属于基础或登记的扩展目录；格式检查（遗留别名白名单） |
| 验证器 | 多时刻同刻事件组返回 `ValidationReport` 而非异常 |
| 数值恒等式 | 组合数 4950/5000；`2A→B` 倾向 `0,0,c`；CLE `D=GG^T`；`60 1/min≡1 1/s` 同轨迹；出生–死亡 Lyapunov 协方差=均值；Strangovich→Itô 修正；Hill 端点；非局部加权伴随配对为 0 |

### 5.2 既有门禁

修订后重新运行：`PYTHONPATH=src python3 -m pytest tests -q` → **707 passed**（706 条基线 + 1 条新增回归）、`python3 tools/verify/check_docs_links.py`、`python3 tools/verify/verify_audit_fixes.py`、`python3 tools/verify/verify_formalization.py`。结果见提交说明；本报告要求在合并前全部为 PASS。

### 5.3 独立复核覆盖（CONFIRMED 摘要）

重推导确认（数值/解析）：组合数展开与幂律常数；CME 配对与零增量相消；含时倾向的生存函数；`c_j∝Ω^{1−m}`（0/1/2 级→`Ω,1,Ω^{-1}`）；CLE `D_x=(1/Ω)Sdiag(f)Sᵀ`；`E[a(X)]≠a(E[X])`（二聚体 1/2 vs 0）；FPE 的 `1/2` 与反馈项（误差 <1e-7）；生成元可加性（重复计数为 2k）；`ΩCov→Σ` 与基因表达矩方程（<1e-12）；Stratonovich 路径级 `W(T)²/2`；Hill 端点与 `H′(K)=Vn/4K`；`div(K∇u)=2` vs `Δu=0`；非均匀网格父加权伴随恒等式（<1e-12）；DAE 分支延拓 vs 跳根；目标函数中 TEST 零梯度/HARD 否决/似然只进一次；`CS=0` 与边界/事件反例；零概率流≠零法向导。

---

## 6. 残余风险与未完成事项

以下事项**不**因本轮文档修订而消失；它们在 `data-structure-spec.md` 与 `function-design-rules.md` 中有稳定编号，必须按 `DIFF`/`NOT_IMPLEMENTED` 管理。本节保留审计时点的快照语义：其中交换 v1 信封、`ClaimGateReport`、错误码运行期闭包、`RateNode.from_dict` 严格化等已由后续 WP/RP/NX/解冻轮实现，当前实现状态见设计规范 §11/§9.7 与[里程碑记录](../history.md)，不以本节旧标签为准。

1. **交换配置 v1 未实现**（`DIFF-01`）：无 `{schema_version,kind,payload}` 编解码器；`canonical_json` 明确不声称完整 RFC 8785。
2. **摘要的顺序/单位敏感性**（`INV-51`、`DIFF-13`、`DIFF-16`）：集合字段按声明顺序入摘要；物理等价绑定（`60 1/min` vs `1 1/s`）产生不同 `problem_digest`。执行语义已一致，但证据身份未统一。
3. **跨层编译近似门禁**（`DIFF-12`、`FN-91`）：ODE/CLE 对计数状态编译时不强制 `ApproximationRecord`/体积/连续延拓声明；文档要求“改变状态语义必须记录”，代码尚未强制。
4. **结果自描述**（`DIFF-18`、`FN-89`）：带体积近似时结果单位/有效域仍按变量声明标签输出。
5. **未实现 API**：`history_generator_apply`、`validate_claims/ClaimGateReport`、`identifiability_report`、`compile` 之外的交换层、CME/FPE/POP_DDE/hybrid 后端、§10.4 教材函数 40+ 项，均为 `NOT_IMPLEMENTED`/`PLANNED`。
6. **错误码别名**（`DIFF-17`）：`E-SOURCE-CONFLICT` 仍存在于代码、测试与已保存 Notebook；已在目录中登记为 `E-SOURCE-003` 的遗留别名，改名需同步重建产物。
7. **真实数据科学门禁**：本轮不改变 `simulate / fit / identify`；所有真实组学仍只到观测/声明层，绝对浓度、速率、通量、机制与唯一识别继续 `NOT_TESTABLE`。

---

## 7. 使用边界与不可声称

- 本报告与两份新规范是**软件契约与数学形式化审计**，不是生物机制结论，也不构成对任何数据集、模型或干预的验证。
- 通过 `verify_formalization.py` 只证明“文档与实现满足已登记的契约与恒等式”；它不证明模型能拟合、能识别或能外推。
- 教材公式的“修正/限用/保留”结论来自既有 `foundations.md` 与本轮独立重推导；未核原页的转录不被当作教材勘误定论。
- 后续开发方向与实施状态见[路线图](../roadmap.md)与[里程碑记录](../history.md)；本轮审计结论不因后续修复轮次而改变。
- 任何新增公式、符号或错误码，必须同时更新：核心记号表（若涉及全局符号）、数据边界错误目录（若涉及码）、函数规则 `FN`/数据结构 `INV`/`DIFF`，并让 `verify_formalization.py` 覆盖；否则视为文档不完整。
