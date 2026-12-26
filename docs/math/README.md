# 虚拟细胞数学基础

**当前开发依据**　[AIVC 数学规范 v1](aivc-spec.md) · [跨背景、混合群体与联合可达性](aivc-identification.md) · [数学阶段 M 验收](aivc-stage-m.md) · [模型输入输出手册](../aivc-model.md) · [D/F 数据、训练与校准结果](../audit/df/README.md)

**MAE 约束下的 VCC 比较**　[公开模型、等预算复算与失效分层](../audit/frontier/README.md)

**单细胞检测概率**　[计数生成、H1 评分和 WTC 迁移](../audit/detection/README.md)

**从公开图谱到预测细胞**　[参赛模型的数据与 H1 消融](../audit/atlas/README.md) · [响应先验与细胞计数约束](47-perturbation-atlas.md)

**VCC 标准化与参数更新**　[公开成绩审计与新参数](../audit/vcc/README.md) · [可行性判据与推导](../math/46-score-update.md)

**PDS/DES 主目标**　[有界 GO/KEGG 邻居混合、代理目标与 H1-screen 留出](48-pds-des-objective.md) · [第一次测试](../audit/h1screen-pds-des-test.md)

**四十五、挑战评分**　[条件最优值与边界](45-challenge-bounds.md) · [数据审计](../audit/challenge-bounds.md)

**P5 独立实验验证**　[转录抑制与证据更新](../audit/p5-validation.md) · [设计信息增益与周转差异](../math/44-p5.md)

**P4 真实 RNA 标记实验**　[跨研究评分与失败记录](../audit/p4-validation.md) · [标记池边界与速率等价](../math/43-p4.md)

**P3 受约束机制发现**　[负对照与跨环境验收](../audit/p3-validation.md) · [机制等价与逐目标风险界](../math/42-p3.md)

**P2 观测与推断**　[版本、实测误差与重放](../audit/p2-validation.md) · [观测等价、锚点和参数推断](../math/41-p2.md)

**P1 部署验收**　[任务、版本与重放](../audit/p1-validation.md) · [结构证明、反馈与交换等价](../math/40-p1.md)

**K-562 读数校准**　[观测校准验证](../audit/k562-calibration.md) · [三十九、读数校准与可识别性](39-k562-calibration.md)

**K-562 外部检验**　[独立终点与洗脱实验](../audit/k562-external.md) · [三十八、更换观测算子后的外部检验](38-k562-external.md)

**K-562 时间外推**　[第三研究、预测与失败案例](../audit/k562-kinetics.md) · [三十七、RNA 更新比例与边界偏差](37-k562-kinetics.md)

**人 K-562 多层证据**　[来源、隔离与通路留出](../audit/k562-evidence.md) · [三十六、跨研究读出的约束](36-k562.md)

**2026-12-18 · 参数迁移**　[三十三、约束与更新](33-parameter-transfer.md) · [三十四、共享判据](34-sharing.md) · [三十五、未见扰动时序](35-perturbation.md) · [三组数据实测](../audit/parameter-transfer.md)

**2026-12-18 · 多来源模型**　[论文基线、增量试验与生产条件](../audit/transfer-results.md) · [三十二、终点响应迁移](32-transfer.md)

**2026-12-18 · 真实留出对照**　[H1 Test、Norman 论文模型与外部供体](../audit/comparators.md) · [三十一、训练内标定与身份错配检验](31-comparators.md)

**第二阶段 · 2026-12-17**　[真实数据、官方评分与失败案例](../audit/phase2-results.md) · [三十、预测优势与误差分解](30-validation.md)

**实证阶段**　[论文与公开数据首批复核](../audit/paper-support.md) · [二十九、哪些改进能由数据支持](29-evidence.md)

**理论阶段验收 · 2026-12-16**　[27 项任务与反例](../audit/challenge-coverage.md) · [二十八、从观测界限判断能否超过基线](28-decision.md)

**按任务查阅**　[扰动、剂量与反馈](22-response.md) · [谱系与命运](23-fate.md) · [空间与邻域](24-space.md) · [多模态与成像](25-modalities.md) · [预处理与表征](26-representation.md) · [调控与逆向目标](27-control.md)

**统一推导**　[十九、定义任务与可见记录](19-task.md) · [二十、由观测求目标界限](20-identification.md) · [二十一、同细胞配对实测](21-pairing.md)

[十七、JAK‑STAT 结构假设](17-jak.md) · [十八、挑战任务可识别性](18-challenges.md)

**先问一个量是否由实验决定，再问能否精确估计它。** 本卷从实际采样单位出发。每一节给出能推出的命题、必要假设、反例和可复核的计算。首个贯穿实例为人 HeLa 的 [EGFR 时间序列](../design/egfr-demo.md)。

| 科学问题 | 数学对象 | 本卷结论 |
|---|---|---|
| [一、观测能决定哪些量？](01-observation.md) | 观测核、等价类、线性对比、计数与强度 | 用权重给出推导，或用零空间给出反例 |
| [二、初态、边界和通量如何区分？](02-balance.md) | 控制体、积分收支、动力学逆问题 | 端点变化只能约束净收支，识别反应量还需边界信息和秩条件 |
| [三、两个时点的分布能决定什么？](03-population.md) | 联合律、转移、选择、增殖、扩散 | 给出二元状态改变比例的锋利上下界，说明何时连这个问题都没有定义 |
| [实测算例、误差与验证](04-egfr.md) | 同一批预测的水平、形状与时段增量 | 去除参照平移后仍能检验曲线，增量胜负和幅度恢复分开报告 |

**第二组实测例**　[比较约定](05-protocol.md) · [重复测量、条件均值与外推风险](06-replicates.md)

**预测理论**　[七、超过均值的条件](07-risk.md) · [八、非线性逆问题](08-inverse.md) · [九、共享、实验设计与决策](09-design.md) · [十、实测检验](10-diagnostics.md)

**从噪声到外部验证**　[十一、随机过程与观测](11-stochastic.md) · [十二、噪声与失拟](12-lack-of-fit.md) · [十三、跨研究迁移](13-transfer.md) · [十四、研究清单与验证约定](14-study-screen.md) · [IFN‑β 外部预测实测](15-ifn-transfer.md) · [GO 与 KEGG 全面板评价](16-knowledge.md)

## 统一记号

实验设计 $\mathcal D$ 指定对象、操作、采样时间、分组、测量与缺失记录。一个候选解释 $m$ 给出初始分布、演化、边界、采样和观测。令 $P_m^{\mathcal D}$ 为**所有实际可见记录**的联合概率律，$\psi(m)$ 为所问的量。例如

$$
\psi_1=\mathbb E[\log_2 I_{15}]-\mathbb E[\log_2 I_5],\qquad
\psi_2=\int_5^{15} v(t)\,dt,\qquad
\psi_3=\Pr(X_{15}\ne X_5).
$$

三者分别涉及观测中心、物质通量和同一单位的跨时点联合分布。用三个时间序列画出相似曲线不会消除这些差别。

给定可接受的模型类 $\mathcal M$ 与观测律 $P$，定义

$$
\mathcal I_\psi(P)=\{\psi(m):m\in\mathcal M,\ P_m^{\mathcal D}=P\}.
$$

- 空集表示该观测律与模型类冲突。有限样本的经验分布一般不能直接代替真实观测律做此判定。
- 单点表示该目标在此观测律下唯一。若对所有可实现的观测律都唯一，则目标在此模型类上结构可识别。
- 多点时报告集合、可证界限或一对无法区分的解释。先验、正则项和求解器给出的唯一数值都不能独立证明结构可识别。

选取不同的 $\mathcal M$ 会改变结论。例如“所有输入均已知”和“输入只知名义标签”是两个不同的问题。

## 每项研究的最小交付

| 顺序 | 写清楚的内容 |
|---|---|
| 1 | 实验单位、目标总体、取样方案、输入和对照的来源 |
| 2 | 目标量、单位、时间支撑、预测时可用信息 |
| 3 | 能观测哪些随机变量，如何变换、聚合、选择和删失 |
| 4 | 系统域、状态、初态、边界和未知量，逐项区分指定、实测、假设、未知和不适用 |
| 5 | 可识别性证明或观测等价反例，再给出抽样误差和数值误差的处理 |
| 6 | 声明结论在哪个模型类、条件、背景和留出单位内成立 |

[原表与边界审计](../audit/observation-boundaries.md) · [AIVC 研究问题分类](../design/aivc-questions.md) · [精确计算模块](../../src/cytoweave/estimability.py) · [回归测试](../../tests/test_estimability.py)

当前程序可判定小型有理线性设计的目标可估性，计算[有限观测约束下的可行区间](../../src/cytoweave/identification.py)、联合配对界限和共同参照误差分解。一般非线性方程、带不等式约束的逆问题和未知采样机制仍需单独证明。下文数学命题不授予真实机制拟合权限。
