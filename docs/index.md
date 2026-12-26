# Cytoweave 文档导航

**当前开发依据**　[AIVC 数学规范 v1](math/aivc-spec.md) · [数学阶段 M 验收](math/aivc-stage-m.md) · [模型输入输出手册](aivc-model.md) · [D/F 数据、训练与校准结果](audit/df/README.md)

**MAE 约束下的 VCC 比较**　[公开模型、等预算复算与失效分层](audit/frontier/README.md)

**单细胞检测概率**　[计数生成、H1 评分和 WTC 迁移](audit/detection/README.md)

**从公开图谱到预测细胞**　[参赛模型的数据与 H1 消融](audit/atlas/README.md) · [响应先验与细胞计数约束](math/47-perturbation-atlas.md)

**VCC 标准化与参数更新**　[公开成绩审计与新参数](audit/vcc/README.md) · [可行性判据与推导](math/46-score-update.md)

**VCC 2026 赛后数据接入**　[验证期控制包、来源与核验](audit/vcc26/README.md) · [数据访问与未取得的缺口](vcc-access.md)

**AIVC 增补数据第二轮**　[H1 全基因组 Perturb-seq、供体/背景资源与泄漏清单](audit/data-round2.md)

**H1-screen 参数更新测试**　[冻结 D/F 与接入新数据的同口径评测](audit/h1screen-test.md)

**PDS/DES 主目标测试**　[有界 GO/KEGG 邻居混合与 H1-screen 留出](math/48-pds-des-objective.md) · [修复标签后的测试](audit/h1screen-pds-des-test.md)

**AIVC 评测基准调研**　[公开模型论文的 benchmark、指标与可执行矩阵](audit/aivc-benchmarks.md) · [Cytoweave 横评 v1](audit/benchmarks/README.md) · [性能报表](audit/benchmarks/report.md)

**两届 VCC**　[评分与能力边界](math/45-challenge-bounds.md) · [H1 与跨平台实测](audit/challenge-bounds.md)

**P5 独立实验验证**　[转录抑制与证据更新](audit/p5-validation.md) · [设计信息增益与周转差异](math/44-p5.md)

**挑战更新**　[H1 完整测试与七种外部模型](audit/challenge-refresh.md) · [逐题状态](audit/challenge-matrix.tsv)

**P4 真实 RNA 标记实验**　[跨研究评分与失败记录](audit/p4-validation.md) · [标记池边界与速率等价](math/43-p4.md)

**P3 受约束机制发现**　[负对照与跨环境验收](audit/p3-validation.md) · [机制等价与逐目标风险界](math/42-p3.md)

**P2 观测与推断**　[版本、实测误差与重放](audit/p2-validation.md) · [观测等价、锚点和参数推断](math/41-p2.md)

**P1 部署验收**　[任务、版本与重放](audit/p1-validation.md) · [结构证明、反馈与交换等价](math/40-p1.md)

**真实通路与后端核验**　[Boehm STAT5 的 48 条观测](audit/boehm-replay.md) · [SBML 与 PEtab 交换](audit/exchange-preflight.md) · [Lean 与 Gym 审计](audit/crnt-preflight.md)

**可控 AIVC 研发**　[阶段与验收规则](design/aivc-roadmap.md) · [任务表](design/aivc-tasks.tsv) · [现有能力](audit/local-capability-inventory.md) · [外部资产](audit/external-asset-disposition.tsv)

**K-562 读数校准**　[观测校准验证](audit/k562-calibration.md) · [三十九、读数校准与可识别性](math/39-k562-calibration.md)

**K-562 外部检验**　[独立终点与洗脱实验](audit/k562-external.md) · [三十八、更换观测算子后的外部检验](math/38-k562-external.md)

**K-562 时间外推**　[第三研究、预测与失败案例](audit/k562-kinetics.md) · [三十七、RNA 更新比例与边界偏差](math/37-k562-kinetics.md)

**人 K-562 多层证据**　[来源、隔离与通路留出](audit/k562-evidence.md) · [三十六、跨研究读出的约束](math/36-k562.md)

**2026-12-18 · 参数迁移**　[三十三、约束与更新](math/33-parameter-transfer.md) · [三十四、共享判据](math/34-sharing.md) · [三十五、未见扰动时序](math/35-perturbation.md) · [三组数据实测](audit/parameter-transfer.md)

**2026-12-18 · 多来源模型**　[论文基线、增量试验与生产条件](audit/transfer-results.md) · [三十二、终点响应迁移](math/32-transfer.md)

**2026-12-18 · 真实留出对照**　[H1 Test、Norman 论文模型与外部供体](audit/comparators.md) · [三十一、训练内标定与身份错配检验](math/31-comparators.md)

**第二阶段 · 2026-12-17**　[真实数据、官方评分与失败案例](audit/phase2-results.md) · [三十、预测优势与误差分解](math/30-validation.md)

**实证阶段**　[论文与公开数据首批复核](audit/paper-support.md) · [二十九、哪些改进能由数据支持](math/29-evidence.md)

**理论阶段验收 · 2026-12-16**　[27 项任务与反例](audit/challenge-coverage.md) · [二十八、从观测界限判断能否超过基线](math/28-decision.md)

**按任务查阅**　[扰动、剂量与反馈](math/22-response.md) · [谱系与命运](math/23-fate.md) · [空间与邻域](math/24-space.md) · [多模态与成像](math/25-modalities.md) · [预处理与表征](math/26-representation.md) · [调控与逆向目标](math/27-control.md)

**统一推导**　[十九、定义任务与可见记录](math/19-task.md) · [二十、由观测求目标界限](math/20-identification.md) · [二十一、同细胞配对实测](math/21-pairing.md)

[十七、JAK‑STAT 结构假设](math/17-jak.md) · [十八、挑战任务可识别性](math/18-challenges.md)

> 当前开发入口为[机制优先规范](design/mechanism-first.md)与[现状审计、优先级和验收计划](audit/mechanism-first.md)。

Cytoweave 是面向 AI 虚拟细胞（AIVC）的可组装、可审计数学约束与反应系统。本页为文档体系总入口；设计文档与代码契约一一对应，凡已写入设计但尚未实现的内容，文档中均显式标为 `NOT_IMPLEMENTED`。

[阶段总结 · 机制约束、跨研究验证与通路覆盖（2026-12-15）](reports/mechanism-and-transfer-2026-12.md)

## 从这里开始

**跨研究验证**　[随机动力学](math/11-stochastic.md) · [噪声与失拟](math/12-lack-of-fit.md) · [迁移条件](math/13-transfer.md) · [独立数据清单](math/14-study-screen.md) · [IFN‑β 外部预测实测](math/15-ifn-transfer.md) · [GO 与 KEGG 全面板评价](math/16-knowledge.md)

**预测理论**　[均值与可改善空间](math/07-risk.md) · [非线性可识别性](math/08-inverse.md) · [观测设计与共享](math/09-design.md) · [真实案例诊断](math/10-diagnostics.md)

**重复测量与误差**　[供体留出、曲线插值与验证噪声](math/06-replicates.md) · [评分约定](math/05-protocol.md)

**第一卷**　[虚拟细胞数学基础](math/README.md) · [实测算例](math/04-egfr.md)

**数学入口**　[实验观测与边界条件审计](audit/observation-boundaries.md) · [AIVC 数据与科学问题](design/aivc-questions.md)

**实测主例**　[HeLa EGFR 实测数据与数学说明](design/egfr-demo.md) · [评分脚本](../tools/analysis/egfr_demo.py) · [本地 Notebook](../tools/analysis/build_egfr_demo.py)

**P1.1 合成参考细胞**　[数学说明](design/reference-cell.md) · [脚本](../src/cytoweave/reference_cell.py) · [可执行 Notebook](../notebooks/reference_cell.ipynb)

**P1.2 通路收支与反馈**　[数学说明](design/pathway-reference.md) · [脚本](../src/cytoweave/pathway_reference.py) · [可执行 Notebook](../notebooks/pathway_reference.ipynb)

1. [项目 README](../README.md) — 定位、安装、快速开始、Notebook 索引、科学边界。
2. [架构与模块地图](architecture.md) — 编译链、包结构、模块职责、门禁与错误契约。
3. [里程碑与状态记录](history.md) — 2026-12 审计与修复轮次、当前权威文档、已结案与延期项。
4. [数据来源与许可](data-sources.md) — 真实数据夹具的来源、许可证、复现方式与版权政策。

## 权威设计规范

按数学对象 → 数据边界 → 分阶段实现的顺序阅读：

| 文档 | 主题 |
|---|---|
| [AIVC 研究总述](design/aivc-overview.md) | AIVC 为何需要动力学结构；研究目标与系统边界 |
| [可组装约束系统：数学形式化与函数设计](design/constraint-system.md) | 核心数学对象、统一编译链、函数契约、验收门槛、疑点双向追溯 |
| [函数设计规则](design/function-design-rules.md) | 命名、函数分类、输入/输出、边界条件、错误处理、副作用与可重放 |
| [数据结构规范](design/data-structure-spec.md) | 类型、约束、不变量、生命周期、序列化与实现差异（`INV`/`DIFF`） |
| [数据语义边界与可机器检查约束](design/data-boundaries.md) | 组学模态、观测/干预语义、时间角色、可识别性与拒绝条件 |
| [Stage E：单位化、可插拔通路整合规范](design/stage-e-pathway-integration.md) | E0 模块与端口、E1 组装与解耦、E2 Reactome 固定快照、E3 联合观测 |
| [Stage F0：真实转录组接入规范](design/stage-f0-transcriptome-integration.md) | 原始 UMI 计数、捕获 thinning、复合分布、尺度不可识别性 |
| [Stage F1：真实蛋白组与代谢组观测核规范](design/stage-f1-intensity-observation.md) | 对数正态仪器响应、检测限左删失似然、相对强度与分析物映射边界 |
| [Stage E 真实组学接入演示规范](design/stage-e-real-omics-demo.md) | 真实 Reactome 模块、真实观测绑定与跨上下文拒绝 |
| [Stage G 来源核验](design/stage-g-real-data-integration.md) | 果蝇酶证据与按蚊观测不能作为同物种动力学绑定 |
| [Stage H：真实通路的可执行化](design/stage-h-executable-pathways.md)（[实现说明](design/stage-h-implementation.md)） | 人类 HK→GPI→PFK 固定结构、独立 declared-synthetic overlay、精确 LᵀN 证书、显式 buffer/boundary 与关闭的 fit/identify/G4 |
| [Stage I：机制发现、时间扰动数据准入与主动实验设计](design/stage-i-discovery-and-data-admission.md)（[实现说明](design/stage-i-implementation.md)） | 合成隐藏反馈基准、M0–M3 候选发现、G3 profile/局部可识别性、G4 真实数据 `NO_GO` 与仅仿真主动设计 |
| [Stage J：实测时间序列接入、机制恢复与数据准入](design/stage-j-real-data-recovery.md)（[实现说明](design/stage-j-implementation.md)） | PXD003660 元数据案头复审 `NO_GO`、规范化/准入闸门、合成 MCF-10A 面板、J-4 候选恢复/G3 与 J-5 仅仿真设计；真实数据 `fit`/`identify` 关闭 |
| [Stage K：相对观测准入与机制发现](design/stage-k-relative-data-discovery.md)（[实现说明](design/stage-k-implementation.md)） | PXD062515 合成相对数据重建、K-2 `CALIBRATION=RELATIVE_ONLY` 相对准入 `GO`/`NO_GO`、K-3 E05 训练视图遮蔽、K-4 合成等价类恢复与有向带符号边评分；真实 EV2 保持 `local_only` 与 `NO_GO`，绝对主张关闭 |
| [Stage L：通路目录与细胞超类](design/stage-l-pathway-catalog-and-cell-superclasses.md)（[实现说明](design/stage-l-implementation.md)） | 离线 SQLite 结构目录（Reactome 98，仅 9606/4932）、SGD E0–E2 证据索引、`CellContextSpec` 与超类检索、人类 schema 骨架与机器可读拒绝、H/I/K 纯数据接缝 `NO_GO`；仅 `catalog_query_ready` 可开，真实数据读取与 `fit`/`identify`/`execute` 关闭 |
| [Stage N-0 数据与参数审计](reports/stage-n-n0-data-audit.md) | 已接收 DepMap 19Q4 + PRISM 19Q4 原始包；剂量级 LFC/AUC/IC50、478 系组学交集、RAF/MEK 31 药；结论：可做稳态/有效剂量响应机理模型，不能声称恢复完整时变动力学 |
| [通路图可视化规范](design/pathway-visualization.md) | 评估 KEGG/GO/Reactome/WikiPathways 后采用离线确定性 SBGN-inspired 渲染器；固定布局、字形/边语义、视觉验收与测试 |
| [Stage O-3b 两臂幅度报告](reports/stage-o-3b-g2b-audit.md) | 逐节点 ERK 求解器 + Arm A/B；合成 G2b PASS；真实数据缺独立靶抑制锚 → B `NOT_TESTABLE`，O-4 未解锁 |
| [Stage O 第一波 G2 失败审计](reports/stage-o-wave1-g2-audit.md) | O-1/O-2/O-3 已实现；ERK 剂量模型 G2 **FAIL**（RMSE 0.8323 vs 基线 0.7874、宽度比 0.5414 vs 0.8028、尾差 1.5114 vs 1.4680）；第二波未解锁 |
| [Stage O 多模块通路设计](design/stage-o-multi-module-pathways.md) | 从 ERK 扩展到 PI3K/AKT、CDK4/6-RB1、DNA 损伤/凋亡；共享剂量级 viability/apoptosis 读出；先 G2 幅度门，再模块接入；无黑箱、结构完整才预测 |
| [Stage N ERK 机理模型报告](reports/stage-n-erk-validation.md) 与 [Notebook](../notebooks/stage_n_erk_mechanistic.ipynb) | 真实 PRISM/DepMap：ERK 模块稳态 AUC 模型（无黑箱）；477 系/38 药、357/120 分组留出，RMSE 0.0501 vs 每药均值 0.0531；BRAF/KRAS 方向支持，NRAS NOT_TESTABLE |
| [Stage M 真实 PRISM/DepMap 验证报告](reports/stage-m-real-prism-validation.md) 与 [Notebook](../notebooks/stage_m_real_validation.ipynb) | Zenodo 24386492（CC BY 4.0）：376 细胞系/544 药物真实 AUC；Ridge 留出 RMSE 0.175（药物均值 0.175）；BRAF/MEK、KRAS/MEK 数据关联支持，模型方向未恢复 |
| [Stage M：细胞系多组学状态与药物响应回顾性检验](design/stage-m-cell-state-multiomics.md)（[实现说明](design/stage-m-implementation.md)） | DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 合成夹具上的部分组学状态模型、按细胞系分组留出预测、四基线与五视图消融、七条预注册文献主张判定、负对照与部分数据恢复；真实全量矩阵 `local_only`、RPPA 排除，因果/绝对/临床主张关闭 |
| [Stage K 真实数据验证 Notebook](../notebooks/stage_k_real_data_validation.ipynb) 与 [报告](reports/stage-k-pxd062515-validation.md) | 同时间重复对照、早期均值外推与同研究跨富集方法比较。历史口径见观测审计 |
| [Stage L 目录与上下文查询 Notebook](../notebooks/stage_l_catalog_demo.ipynb) | 合成夹具上的 SQLite 完整性/查询计数、酵母 E2/E1/E0 候选、人类 schema 与拒绝、超类扩展标志、解释/冲突、H/I/K `NO_GO` 与关闭就绪；记录离线全量 L-2/L-4 聚合规模但不在 Notebook 中查询真实数据 |
| [Stage M 细胞状态与药物响应 Notebook](../notebooks/stage_m_cell_state.ipynb) | 合成夹具上的来源锁/预注册主张表、多组学视图与分组切分、留出预测/校准/消融与基线对照、七条文献主张判定、负对照与部分数据恢复；记录 DepMap/PRISM local-only 与未解析下载 URL 边界，因果/绝对主张关闭 |
| [真实研究回顾性检验](reports/control-retrospective.md) | 固定对照数据、38 h 留出、重复列核对和不支持的解释 |
| [PXD062515 真实数据验证报告](reports/stage-k-pxd062515-validation.md) | 使用的 HeLa EGF 相对 pY 数据、训练/重复/时间/独立富集批留出、预测指标、已验证与未验证的发现 |

## 教材数学骨架

参考教材（雷锦志《系统生物学：建模、分析、模拟》，上海科学技术出版社，2010）的公式、前提与函数映射整理：

- [第 1—3 章](reference/textbook-math-ch01-03.md)
- [第 4—6 章及附录](reference/textbook-math-ch04-06-appendix.md)

这两份文档为**派生整理**而非教材原文；逐页转录稿与疑点登记表受版权限制，不随仓库分发。设计文档中的 `TR-NNN` 为疑点编号，可在本地研究记录中追溯。

## 审计与工程记录

| 文档 | 主题 |
|---|---|
| [形式化审计（2026-12）](audit/formalization-audit-2026-12.md) | 定义/记号/推导一致性、函数与数据结构规范、修订与残余风险（含合并后的逐条判定） |
| [数学基础审计](audit/foundations.md) | 教材公式的前提、修正与适用范围 |
| [软件契约审计](audit/contracts.md) | 从声明层到可核验结果的接口契约 |
| [第二轮推导审计](audit/second-derivations.md) | 独立推导复核 |
| [里程碑与状态记录](history.md) | 2026-12 轮次摘要、保留的权威报告与已关闭/延期事项 |

## 发布、路线与验收

- [发布清单](release.md)：研究演示基线与可发布库的工程门槛、必须留存的报告及不可更改的科学边界。
- [路线图](roadmap.md)：当前能力状态、保持关闭的门禁、G4 决策门与下一阶段方向。
- [端到端真实数据管线报告](reports/real-data-pipeline-report.json)：四个公开来源的下载摘要、解包与逐字节比对结果。
- [里程碑与状态记录](history.md)：形式化审计、WP/RP/NX 修复与解冻轮次、当前权威文档与延期事项。

## 可执行实例

[`notebooks/`](../notebooks/) 收录 23 个已保存执行输出的实例，打开即可查看数值与图形。索引与内容说明见 [README](../README.md#可执行实例)。

## 规范约定

- **文件名**：文档与脚本采用 ASCII 小写短横线命名；中文标题写入文件正文。
- **链接**：相对链接必须可解析，锚点使用显式 `<a id="...">`；由 CI 运行 [`tools/verify/check_docs_links.py`](../tools/verify/check_docs_links.py) 校验。
- **状态标记**：`IMPLEMENTED` / `NOT_IMPLEMENTED` / `NOT_TESTABLE` / `PLANNED` 严格按字面含义使用，不得互相替换。
- **数据**：仅确定性的真实子集夹具入库；完整来源数据与本地产物分别存放于 `local-data/`、`artifacts/`，均由 `.gitignore` 忽略。见 [数据来源与许可](data-sources.md)。
