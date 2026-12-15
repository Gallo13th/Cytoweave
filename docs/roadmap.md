# 路线图与能力状态

> 2026-12-14 起按[开发审计及交付计划](audit/mechanism-first.md)和[机制优先规范](design/mechanism-first.md)推进。下表为历史阶段快照。现有 27 本 Notebook，新增 [P1.1 合成参考细胞](design/reference-cell.md) 和 [P1.2 通路收支与反馈](design/pathway-reference.md)，N 为静态回顾，O 真实 G2 失败、真实 G2b 不可检验，O-4 关闭。通用真实动力学拟合仍关闭，专项回顾估计只在各自协议内有效。

本文列出 Cytoweave 当前已实现的能力、**明确保持关闭**的门禁及后续可能的演进方向。本文仅作状态说明与设计约束，不构成交付承诺：任何新增能力均须先更新规范与契约测试，且不得默认开启 `simulate / fit / identify`。历史轮次与验收快照见 [里程碑与状态记录](history.md)。

**演示优先级**　[真实 EGFR 预测例](design/egfr-demo.md)作为首个入口，另有 27 本仓库内 Notebook。后续主例须保留完整原表、逐项结果、真实通路映射与未映射清单、留出比较、去约束对照和失败案例。合成例用于数值验证。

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
| Stage H 可执行通路切片 | `IMPLEMENTED` | 人类 HK→GPI→PFK 固定结构、独立 declared-synthetic overlay、精确 `LᵀN=0` 证书、显式 buffer/boundary；`fit_ready` / `identify_ready` 关闭、G4 `NO_GO` |
| Stage I 机制发现与数据准入 | `IMPLEMENTED` | 合成隐藏反馈基准、M0–M3 候选发现、G3 profile/局部可识别性、G4 真实数据准入门（保持 `NO_GO`）与仅仿真主动设计；真实数据 `fit`/`identify` 关闭 |
| Stage J 实测时间序列、机制恢复与数据准入 | `IMPLEMENTED` | J-1 元数据案头复审（PXD003660 `NO_GO`、`g4_evaluated=false`）、J-2 规范化/五项准入闸门、J-3 合成 MCF-10A 面板、J-4 合成候选恢复/G3、J-5 仅仿真主动设计；真实数据 `fit`/`identify` 与实验执行关闭 |
| Stage K 相对观测准入与机制发现 | `IMPLEMENTED` | K-1 合成相对数据重建、K-2 `CALIBRATION=RELATIVE_ONLY` 相对准入（合成 `GO` / 缺回执 `NO_GO`）、K-3 E05 训练视图遮蔽与评估锁、K-4 合成等价类恢复/对照/评分卡、K-6 离线 demo；真实 EV2 保持 `local_only` 与 `NO_GO`，绝对主张、真实 `fit`/`identify` 与 K-5 主动设计关闭 |
| Stage L 通路目录与细胞超类 | `IMPLEMENTED` | L-1 来源锁/受控获取、L-2 确定性 SQLite 结构目录（Reactome 98，仅 9606/4932）、L-3 `CellContextSpec`/CL/CLO/Uberon 投影与超类检索、L-4 E0–E2 SGD 证据索引、L-5 上下文查询与 H/I/K 纯数据接缝、L-6 离线 verifier/Notebook/CI；仅 `catalog_query_ready` 可开，真实数据读取与 `fit`/`identify`/`execute` 关闭 |
| Stage M 细胞系多组学状态与药物响应 | `IMPLEMENTED` | M-1 来源锁/预注册主张表、M-2 细胞系多组学视图与分组切分、M-3 留出预测/校准/四基线与五视图消融、M-4 判定/负对照/部分数据恢复、M-5 离线 verifier/Notebook/CI；仅声明留出细胞系可 `predict_ready`，真实 DepMap/PRISM 保持 `local_only`、RPPA 排除，因果/绝对/临床主张关闭 |
| 真实数据管线 | `IMPLEMENTED` | 四个公开来源的固定摘要下载、安全解包、确定性夹具重建与逐字节比较 |
| 审计修复与解冻项 | `IMPLEMENTED` | 形式化审计修订；`semantic-v1` 双身份；`RateDAG`/声明 v1 严格信封；`ClaimGateReport`；opt-in 编译缓存；生命周期状态机；错误码运行期闭包 |
| 工程验证 | `IMPLEMENTED` | 2000+ 项测试、23 个可执行 Notebook、Python 3.11–3.13 CI、文档链接检查、wheel 元数据与安装冒烟测试 |

“已实现”指代码、规范与测试三者一致；处于 `PLANNED` 状态的计划测试不会因已有结构而自动升级。

## 2. 保持关闭的能力

以下断言在当前版本中必须保持拒绝或 `NOT_TESTABLE`，不随数据接入而开启：

- 真实数据的 `fit` / `identify`，以及绝对分子数、绝对浓度、绝对速率；
- 从真实组学数据唯一识别动力学参数、反应通量或个体轨迹；
- 将仪器响应因子、捕获效率、噪声与检测限视为已识别量；
- 跨生物学上下文的联合观测；
- 将伪时序、横截面样本或排序样本解释为物理时间导数；
- 将数据库记录（Reactome/Rhea/UniProt）当作速率或参数证据；
- 将回顾性预测或文献关联表述为因果、机制、临床、前瞻验证或绝对药物敏感性/IC50。

## 3. 当前状态与下一步（2026-12 合并）

已完成轮次的里程碑见 [历史记录](history.md)。以下为仍然生效的下一步方向与门槛，按依赖顺序排列，不代表已排期。

### 3.1 Stage G：Rhea 通路到受约束拟合

- **G0–G2 已实现**：G0 提供声明式 `FitRequest`、`GaugeFixing` 与 fit/identify readiness、claim gate；G1 用固定 Rhea 快照构建四状态（UMP/UDP/UTP/UDP-glucose）、显式辅因子缓冲与独立 kinetic overlay 的 ODE 演示；G2 只做合成可行点扫描。旧 Stage B `fit` 语义不变。
- **G3 联合观测与可识别性**：在 E3 风格多模态目标上增加 gauge/尺度不可识别报告、SVD rank/null-space、profile likelihood、bootstrap 或条件区间、holdout，以及响应/捕获 nuisance 参数校准前后的对比。每个条件似然只能进入目标一次。
- **G4 真实数据决策门（保持 `NO_GO`）**：真实拟合默认关闭；GO 必须同时满足固定字节与许可证、spike-in/内标/校准曲线、覆盖实际观测范围、同一生物上下文（含同一物种）、重复测量、预注册参数/阈值/holdout、结构与动力学证据分离、结果不依赖跨上下文拼接。任一条件缺失即 `NO_GO`，不降低门禁。
- **G5 展示与发布**：新增通路摄取与受约束拟合两个可执行实例，展示结构、缓冲物种、守恒证书、合成拟合、profile/null-space、观测预测、holdout 与明确的 `NO_GO` 状态。

### 3.1b Stage H：真实通路的可执行化（H-1 至 H-5 已实现）

设计与验收说明见 [Stage H：真实通路的可执行化](design/stage-h-executable-pathways.md) 与 [Stage H 实现说明](design/stage-h-implementation.md)。首个切片是人类胞质 HK→GPI→PFK 连续入口模块：固定 Reactome release 98 结构、Rhea 方向交叉核验、独立 declared-synthetic kinetic overlay、显式 buffer/boundary，`simulate_ready` 只对声明 overlay 开启，`fit_ready / identify_ready` 关闭，G4 仍 `NO_GO`。

已实现范围：H-1 结构适配增强、H-2 人类糖酵解固定夹具、H-3a overlay schema/registry、H-3b 四状态 ODE 执行与精确 `LᵀN=0` 守恒证书、H-4 KEGG synthetic/local-only 适配器、H-5 离线 demo/verify/Notebook/CI 集成。H-2 夹具使用 Reactome CC0 与 Rhea/UniProt/ChEBI CC BY 4.0，调控边为 citation-only evidence，不包含速率参数。

仍然生效的残余风险：标量 ODE 单位仅为标签投影（数值缩放 1.0、参考浓度 1 mM）；全部动力学值是声明的 synthetic 演示值，非测量/拟合；ATP/ADP/AMP/Pi 为固定 buffer，仅适用声明短时尺度；切片缺 PK、醛缩酶与中段/NAD(H)，不是完整糖酵解；HK/PFK 催化剂为未分辨聚合。`fit_ready`/`identify_ready` 与 G4 真实数据决策门继续关闭。

### 3.1c Stage I：机制发现、时间扰动数据准入与主动实验设计（I-1 至 I-6 已实现）

设计与验收说明见 [Stage I 设计稿](design/stage-i-discovery-and-data-admission.md) 与 [Stage I 实现说明](design/stage-i-implementation.md)。已实现范围：合成隐藏反馈基准 M0–M3 与固定夹具、候选集发现引擎、G3 profile/局部观测信息/等价类、G4 八项真实数据准入门、仅仿真主动设计（EIG/成本/零增益负对照）、离线 demo/verify/Notebook/CI 集成。

当前结论：合成 M1 真值可恢复 `C⊣A`，M0/M2/M3 不误报，N0/N1 拒答；`gamma` profile 可识别且区间闭合。真实数据准入保持 `NO_GO`：首选复审候选 PXD003660 缺少覆盖目标分析物范围的外部定量锚、预注册与样本级上下文证据，不能以“首选候选”替代 G4 必检项。主动设计仅用于仿真排序，不执行真实实验。真实数据拟合/识别、真实机制恢复、因果方向与全局唯一性声明继续关闭；合成结果不代替实测证据。

### 3.1d Stage J：实测时间序列接入、机制恢复与数据准入（J-1 至 J-6 已实现）

设计与验收说明见 [Stage J 设计稿](design/stage-j-real-data-recovery.md) 与 [Stage J 实现说明](design/stage-j-implementation.md)。已实现范围：J-1 元数据案头复审与受控接收 CLI、J-2 只读盘点/规范表归一化/严格 Stage I 清单与五项 J 准入门、J-3 合成 MCF-10A EGF 面板与 J-M0–J-M3 候选、J-4 合成候选恢复/G3（含真值与结构负对照）、J-5 仅仿真主动设计（EIG/成本/零增益/排序稳定性）、J-6 离线 demo/verify/Notebook/CI 集成。

当前结论：PXD003660 为优先复审候选，但缺授权本地字节、覆盖目标分析物范围的外部定量锚、样本级上下文与预注册，J-1 案头复审保持 `NO_GO` 且 `g4_evaluated=false`；本仓库因此不运行真实 G4、不做真实数据 `fit`/`identify`。合成路线只在自制夹具上验证算法与拒答规则：`J-M1` 在登记候选内被支持、`gamma` profile 闭合、`J-M0/M2/M3` 无假阳性、`J-N0/J-N1/J-N4` 拒答；主动设计只产生条件仿真排序，不连接设备、不执行实验、不调用采购接口。真实数据路径默认 `local_only`，资产留在仓外 `CYTOWEAVE_STAGE_J_DATA`，只有逐授权本地包通过 `import-local` 字节/摘要校验后才进入复审。

### 3.1e Stage K：相对观测准入与机制发现（K-1 至 K-4、K-6 已实现）

设计与验收说明见 [Stage K 设计稿](design/stage-k-relative-data-discovery.md) 与 [Stage K 实现说明](design/stage-k-implementation.md)。已实现范围：K-1 相对数据接收与确定性重建（合成夹具、缺失/删失语义、匹配 untreated 的相对基线）、K-2 相对准入闸门（八项 G4 原序检查 + `CALIBRATION=RELATIVE_ONLY` 四子项、受控数值入口）、K-3 不完整 EGFR 有效池网络与 E01–E09 有向带符号边表（E05 训练视图遮蔽 + 评估锁）、K-4 合成回顾发现与评分（等价类恢复、对照/拒答、有向带符号评分卡与摘要重放）、K-6 离线 demo/verify/Notebook/CI 集成；K-5 仅仿真主动设计为可选项、本发行版未实现。

当前结论：合成相对路线只在自制夹具上验证算法与拒答规则——K-2 合成证据相对 `GO`、缺回执 `NO_GO` 且数值入口零调用；K-4 E05 以声明等价类 `{K-M2, K-M7.MEK, K-M7.TERM}` 判为 `RECOVERED`、精确分子节点不虚构，无反馈/观测等价基准拒答、反方向/错号不计真阳性。真实 EV2（PRIDE PXD062515，数据集 CC0 1.0、论文 CC BY 4.0）完整强度表与实测拟合产物仅 `local_only`、不入库；缺授权本地字节、逐输入线性证据与预注册时真实准入保持 `NO_GO`（`g4_evaluated=false`），`fit_ready`/`identify_ready` 恒为 `false`，探索性路线只是声明参照响应尺度下的诊断，不是 `GO`、绝对标定或因果结论。

### 3.1f Stage L：通路目录与细胞超类（L-1 至 L-6 已实现）

设计与验收说明见 [Stage L 设计稿](design/stage-l-pathway-catalog-and-cell-superclasses.md)。已实现范围：L-1 来源锁与受控获取（严格 schema v1、字节/摘要/许可绑定、离线 `--check --offline --fixture`、显式 opt-in 的 `--probe`/`--download` 仓外写入与 `--build-lock` 离线再钉定）；L-2 确定性 SQLite 结构目录（Reactome 98、仅 9606/4932、外键/完整性/层级环校验、无时钟无主机路径、逻辑内容摘要与 sidecar manifest）；L-3 细胞上下文与超类投影（`CellContextSpec`、CL/CLO/Uberon 语义区分、显式本体版本、人类 schema 骨架、机器可读拒绝）；L-4 SGD 证据索引（E0–E2 失败关闭分级、许可/字节绑定、同条件反向冲突保留、确定性报告与目录附加）；L-5 上下文查询与 H/I/K 纯数据接缝（只有 `catalog_query_ready` 可开、准入 `NO_GO`、数值入口调用前拒绝）；L-6 离线 `tools/verify/verify_stage_l_catalog.py`、`notebooks/stage_l_catalog_demo.ipynb`、`.github/workflows/stage-l.yml` 离线作业与本页状态。

当前结论：仓库内 Stage L 条目全部来自**自制合成夹具**（CC0 1.0），不下载、不读取、不提交真实 Reactome 98 / SGD / CL / Uberon / CLO 数据；真实全量来源保持 `local_only`。离线全量构建记录的聚合规模为 3,740 通路（人类 2,889 + 酵母 851）、26,905 实体、219,263 条 E0–E2 证据，但该规模**不是** Notebook 或 CI 的在线查询结果，也不构成生物学主张。目录只保存结构与来源证据，不提供速率、参数或可执行模型；E2 仅表示可追溯的 SGD phenotype 观察，不等于通路激活、动力学或因果。H/I/K 接缝准入恒为 `NO_GO`，`overlay_ready`/`g4_ready`/`fit_ready`/`identify_ready`/`execute_ready` 恒为 `false`；真实数据 `simulate`/`fit`/`identify`、绝对浓度/速率、人类 bulk 证据、跨物种或跨组织拼接继续关闭。

### 3.1g Stage M：细胞系多组学状态与药物响应回顾性检验（M-1 至 M-5 已实现）

设计与验收说明见 [Stage M 设计稿](design/stage-m-cell-state-multiomics.md) 与 [Stage M 实现说明](design/stage-m-implementation.md)。已实现范围：M-1 来源锁与预注册文献主张表（严格 schema、字节/摘要/许可绑定、离线 `--check --offline --fixture`、显式 opt-in 的 `--probe`/`--download` 与离线 `--build-lock`）；M-2 细胞系多组学加载/对齐/缺失语义、设计 §4 五视图与按细胞系分组并按组织分层的切分；M-3 训练折内 PCA/ridge 细胞状态模型、留出指标/校准/bootstrap、四基线与五视图部分数据消融；M-4 七条冻结主张的判定、组织混杂报告、四类负对照、部分数据恢复与 claim review 门禁；M-5 离线 `tools/verify/verify_stage_m_demo.py`、`notebooks/stage_m_cell_state.ipynb`、`.github/workflows/stage-m.yml` 离线作业与本页状态。

当前结论：仓库内 Stage M 数据全部来自**自制合成夹具**（CC0 1.0），不含 DepMap/CCLE/PRISM 真实字节或其切片；真实 DepMap Public 19Q4 v3 与 PRISM Repurposing 19Q4 v4 完整矩阵保持 `local_only`，fixture 锁中 5 个真实来源 `download_urls` 为空、逐文件字节/SHA-256 在显式 opt-in 下载前记为 `unverified`；CCLE RPPA 许可不继承，一期排除。合成夹具上的 M-3 留出 RMSE 0.508、MAE 0.358、Spearman 0.542；M-4 中 M-C01/M-C04/M-C05 为 `SUPPORTED`、M-C03 为 `NOT_TESTABLE`、M-C02/M-C06 为 `UNADJUDICATED`，四类负对照通过，部分数据恢复单独标注。这些数值不是真实药物响应性能；`predict_ready` 只在声明留出细胞系成立，`mechanism_claim_ready`/`causal_claim_ready`/`absolute_claim_ready` 恒为 `false`，真实数据读取、绝对 IC50、临床效用与前瞻验证继续关闭。

### 3.1h Stage N：ERK 通路机理模型与 PRISM 验证（已实现）

设计与结果见 [Stage N 设计](design/stage-n-erk-mechanistic.md)、[N-0 审计](reports/stage-n-n0-data-audit.md)、[真实验证报告](reports/stage-n-erk-validation.md)。范围：ERK 模块（EGFR→RAS→RAF→MEK→ERK + DUSP6 反馈），RAF/MEK 38 药、477 细胞系、16,623 AUC；357/120 细胞系分组留出。无黑箱稳态 AUC 模型 held-out RMSE **0.0501** vs 每药均值 0.0531（约 5.6%），Spearman 0.657；BRAF→RAF/MEK、KRAS/NRAS→MEK 方向 `SUPPORTED`，NRAS 单独 `NOT_TESTABLE`；负对照通过。边界：稳态有效参数，不恢复 ODE 时间常数/绝对浓度；仅 ERK 模块，PI3K/CDK/topo 未纳入。

### 3.1i Stage O：多模块机理网络（第一波完成，G2 FAIL，第二波未解锁）

设计见 [Stage O 设计](design/stage-o-multi-module-pathways.md)，第一波审计见 [Stage O G2 报告](reports/stage-o-wave1-g2-audit.md)。O-1 数据/双切分、O-2 四模块冻结结构/药物裁定、O-3 ERK 剂量级模型已实现；真实 G2 三项均 FAIL（模型 RMSE 0.8323 > 每药剂量均值 0.7874；宽度比 0.5414 vs 0.8028；尾差 1.5114 > 1.4680），因此 PI3K/CDK/DNA 与死亡通道未启动。失败原因是共享 gP + ERK-only 读出的结构性 under-dispersion，需先修订设计（药物级有效幅度或独立死亡通道）再开第二波；不采用黑箱补洞。

### 3.1j Stage O-3b：两臂幅度修订（合成 PASS，真实 NOT_TESTABLE）

设计/审计见 [Stage O-3b 设计](design/stage-o-3b-amplitude-revision.md)，报告见 [O-3b G2b](reports/stage-o-3b-g2b-audit.md)。已实现逐节点 ERK 求解器、两臂 A/B、训练-only contract、Huber profile/bootstrap 与预注册 G2b。合成研究 G2b PASS（B 臂 R/D/T 全面优于 A 与 B0）；真实数据缺独立靶抑制锚，Arm B 与绝对 e_j `NOT_TESTABLE`，历史 A 臂也因候选覆盖不足不可评分；O-4 未解锁。下一步需维护者提供锚、K_ref、候选/阈值签署，或把真实阶段限定为历史 A 臂复现。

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
