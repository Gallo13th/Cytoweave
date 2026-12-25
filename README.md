# Cytoweave

[![CI](https://github.com/Gallo13th/Cytoweave/actions/workflows/ci.yml/badge.svg)](https://github.com/Gallo13th/Cytoweave/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey)](LICENSES/CC-BY-4.0.txt)

**Cytoweave 是面向 AI 虚拟细胞（AIVC）的可组装、可审计数学约束与反应系统。**

**当前开发依据**　[AIVC 数学规范 v1](docs/math/aivc-spec.md) · [数学阶段 M 验收](docs/math/aivc-stage-m.md) · [模型输入输出手册](docs/aivc-model.md) · [D/F 数据、训练与校准结果](docs/audit/df/README.md)

它将基因、蛋白、代谢物、反应、调控、观测与干预组织为**可编译、可检查、可复现**的模型模块，而非预置一套覆盖所有细胞过程的巨型方程组。项目面向“用已知动力学结构约束 AIVC”的研究路线，提供一套可直接复用的“轮子”：可组合的规格、可验证的后端、明确的数学门禁与可追溯的证据边界。

> 能组装不等于能模拟，能模拟不等于能拟合，能拟合不等于能唯一识别。
>
> 模型结构、问题初值、观测、干预、近似和证据分别记录；任何科学结论都必须通过对应门禁。

**从真实数据开始**　[HeLa EGFR 时间序列与预测检验](docs/design/egfr-demo.md) · [脚本](tools/analysis/egfr_demo.py) · [Notebook 生成器](tools/analysis/build_egfr_demo.py)。本机打开 local-data/egfr-demo/index.html 可查询两张完整原表和逐位点预测。

**均值何时能被超越？**　[单细胞与碳同化实测例](docs/math/06-replicates.md) · [脚本](tools/analysis/replicate_study.py) · [Notebook 生成器](tools/analysis/build_replicate_study.py)。本地报告在 local-data/replicate-study/index.html。

**数学基础**　[从观测到可识别结论](docs/math/README.md) · [EGFR 时段增量检验](docs/math/04-egfr.md)

[阶段总结 · 机制约束、跨研究验证与通路覆盖（2026-12-15）](docs/reports/mechanism-and-transfer-2026-12.md)

## 特性概览

- **规格与生命周期**：不可变（含嵌套字段）的 `ModelSpec` / `ProblemSpec`、类型检查、确定性摘要、干预与观测绑定。
- **以反应为核心的数学后端**：从同一反应核心派生 ODE / DDE / DAE / CLE / SSA / CME / FPE / PDE 等后端；速率表达式具备显式的离散/连续语义。
- **约束系统**：`HARD` / `SOFT` / `TEST` 三类约束、结构化残差、证据报告；硬约束不允许静默降权。
- **观测与真实组学**：原始计数（10x UMI）、连续强度（LFQ / LC-MS）、检测限左删失、版本化实体映射与适配器级门禁。
- **通路组装**：Stage E0–E3 模块声明、组装与解耦、Reactome 固定快照适配、多模态联合观测；Stage H 人类 HK→GPI→PFK 可执行切片与独立 synthetic kinetic overlay。
- **可审计**：数学来源回链、审计回归、固定字节摘要、确定性夹具、含执行输出的 Notebook 实例链。
- **机制发现与数据准入**：Stage I 合成隐藏反馈基准、M0–M3 候选机制发现、G3 profile/局部可识别性、G4 真实数据准入门（当前 `NO_GO`）与仅仿真的主动实验设计。
- **明确拒绝**：`simulate / fit / identify` 不会因接入数据而自动开启；缺失时间、校准或机制证据时返回拒绝或 `NOT_TESTABLE`。

## 安装

需要 Python 3.11–3.13。

```bash
git clone https://github.com/Gallo13th/Cytoweave.git
cd Cytoweave
python -m pip install -e ".[notebooks]"
```

仅使用库本身（不运行 Notebook）时，执行 `python -m pip install -e .` 即可；运行时仅依赖 NumPy 与 SciPy。wheel 只分发库本体，不包含 `tests/fixtures/` 下的固定夹具；依赖默认夹具路径的示例辅助函数需要在仓库检出中运行，或显式传入夹具路径。

## 快速开始

```python
import cytoweave as cw

# 1. 声明问题：出生—死亡过程，初值 1，参数单位与定义域在声明层检查
problem = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)

# 2. 编译到明确后端；不支持的组合会抛 ContractError，而不是静默降级
compiled = cw.compile(problem, "ODE")

# 3. 模拟；同一个 ProblemSpec 可以在支持的多个后端上求值
result = cw.simulate(compiled, rng=20261204)
print(result.states[-1])  # 趋近平稳值 k_birth / k_death = 4.0
```

更多用法（约束注入、后验推断、DDE/DAE、空间与群体模型、真实组学观测核、通路组装）见 [`notebooks/`](notebooks/) 中的可执行实例。

## 文档

文档入口：[`docs/index.md`](docs/index.md)。

| 文档 | 内容 |
|---|---|
| [架构与模块地图](docs/architecture.md) | 编译链、包结构、模块职责、门禁与错误契约 |
| [AIVC 研究总述](docs/design/aivc-overview.md) | 研究目标、系统边界与总体路线 |
| [可组装约束系统：数学形式化与函数设计](docs/design/constraint-system.md) | 核心数学对象、函数契约、验收门槛、疑点双向追溯 |
| [函数设计规则](docs/design/function-design-rules.md) | 命名、函数契约分类、输入/输出、边界条件、错误与副作用 |
| [数据结构规范](docs/design/data-structure-spec.md) | 类型、不变量、生命周期、序列化与实现差异 |
| [数据语义边界与可机器检查约束](docs/design/data-boundaries.md) | 组学模态、观测/干预语义、可识别性与拒绝条件 |
| [Stage E：可插拔通路整合规范](docs/design/stage-e-pathway-integration.md) | 模块、情境、端口、来源适配与联合观测 |
| [Stage F0：真实转录组接入规范](docs/design/stage-f0-transcriptome-integration.md) | 固定 10x 快照、原始计数语义、捕获 thinning、尺度不可识别性 |
| [Stage F1：真实蛋白组与代谢组观测核规范](docs/design/stage-f1-intensity-observation.md) | 对数正态仪器响应、检测限左删失、相对强度与分析物映射边界 |
| [Stage E 真实组学接入演示规范](docs/design/stage-e-real-omics-demo.md) | 真实 Reactome 模块组装、真实观测绑定、跨上下文拒绝 |
| [Stage H：真实通路的可执行化](docs/design/stage-h-executable-pathways.md)（[实现说明](docs/design/stage-h-implementation.md)） | 人类 HK→GPI→PFK 固定结构、独立 declared-synthetic overlay、精确 LᵀN 守恒证书与关闭的门禁 |
| [Stage I：机制发现、时间扰动数据准入与主动实验设计](docs/design/stage-i-discovery-and-data-admission.md)（[实现说明](docs/design/stage-i-implementation.md)） | 合成隐藏反馈基准、M0–M3 候选发现、G3 profile/局部可识别性、G4 真实数据 `NO_GO` 与仅仿真主动设计 |
| [Stage J：实测时间序列接入、机制恢复与数据准入](docs/design/stage-j-real-data-recovery.md)（[实现说明](docs/design/stage-j-implementation.md)） | PXD003660 元数据案头复审 `NO_GO`、J-2 规范化/准入闸门、合成 MCF-10A 面板、J-4 候选恢复/G3 与 J-5 仅仿真设计；真实数据 `fit`/`identify` 关闭 |
| [Stage K：相对观测准入与机制发现](docs/design/stage-k-relative-data-discovery.md)（[实现说明](docs/design/stage-k-implementation.md)） | PXD062515 合成相对数据重建、K-2 `CALIBRATION=RELATIVE_ONLY` 相对准入 `GO`/`NO_GO`、K-3 E05 训练视图遮蔽、K-4 合成等价类恢复与有向带符号边评分；真实 EV2 保持 `local_only` 与 `NO_GO`，绝对主张关闭 |
| [Stage L：通路目录与细胞超类](docs/design/stage-l-pathway-catalog-and-cell-superclasses.md)（[实现说明](docs/design/stage-l-implementation.md)） | 离线 SQLite 结构目录（Reactome 98，仅 9606/4932）、SGD E0–E2 证据索引、`CellContextSpec` 与超类检索、人类 schema 骨架与机器可读拒绝、H/I/K 纯数据接缝（`NO_GO`）；只有 `catalog_query_ready` 可开，`fit`/`identify`/`execute` 与真实数据读取继续关闭 |
| [Stage M：细胞系多组学状态与药物响应回顾性检验](docs/design/stage-m-cell-state-multiomics.md)（[实现说明](docs/design/stage-m-implementation.md)） | DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 合成夹具上的部分组学状态模型、按细胞系分组留出预测、四基线与五视图消融、七条预注册文献主张的 `SUPPORTED`/`CONTRADICTED`/`NOT_TESTABLE`/`UNADJUDICATED` 判定、负对照与部分数据恢复；真实全量矩阵 `local_only`，RPPA 排除，因果/绝对/临床主张关闭 |
| [教材数学骨架（第 1—3 章）](docs/reference/textbook-math-ch01-03.md)、[（第 4—6 章及附录）](docs/reference/textbook-math-ch04-06-appendix.md) | 参考教材的数学对象、公式前提与函数映射（派生整理，非原文转录） |
| [数据来源与许可](docs/data-sources.md) | 真实数据夹具来源、许可证、复现方式与数据接入顺序 |
| [路线图与能力状态](docs/roadmap.md) | 当前能力、保持关闭的门禁、G4 决策门与下一阶段方向 |
| [里程碑与状态记录](docs/history.md) | 2026-12 审计与修复轮次、当前权威文档与已关闭/延期项 |
| [审计记录](docs/audit/formalization-audit-2026-12.md) | 形式化审计总报告、数学基础、独立推导与软件契约审计 |

## 包结构

| 路径 | 职责 |
|---|---|
| `src/cytoweave/` | 唯一实现：规格、反应数学、后端、约束、观测、推断、Stage E/F 与真实组学适配 |
| `tests/` | 1000+ 项单元/性质/回归测试与固定真实数据夹具 |
| `notebooks/` | 27 个含执行输出的可执行实例（教材定位与数值结果） |
| `docs/` | 设计规范、教材数学骨架、审计记录、发布与数据文档 |
| `tools/` | 数据管线、Notebook 构建、文档与安装验证脚本 |
| `LICENSES/` | 文档与第三方材料的许可证文本 |

新代码请统一使用 `import cytoweave as cw`。完整模块职责表见 [架构文档](docs/architecture.md)。

## 可执行实例

| 阶段 | Notebook | 内容 |
|---|---|---|
| P1.1 | [合成参考细胞](notebooks/reference_cell.ipynb) | [数学说明](docs/design/reference-cell.md) · [脚本](src/cytoweave/reference_cell.py) · ODE、SSA、CLE、干预与计数观测 |
| P1.2 | [通路收支与反馈](notebooks/pathway_reference.ipynb) | [数学说明](docs/design/pathway-reference.md) · [脚本](src/cytoweave/pathway_reference.py) · 开闭边界、ERK 解析解与双实现对照 |
| A | [出生—死亡过程](notebooks/birth_death.ipynb) | CME、SSA 与精确稳态对照 |
| A | [自抑制基因](notebooks/self_repressing_gene.ipynb) | 基因表达反应核心与跨后端语义 |
| B | [约束与推断](notebooks/stage_b_inference.ipynb) | 合成数据回拟合、后验预测与约束诊断 |
| C | [DDE 与稳定性](notebooks/stage_c_dde_stability.ipynb) | 历史语义、时滞特征方程与稳定边界 |
| C | [DAE 与分岔](notebooks/stage_c_dae_bifurcation.ipynb) | 代数约束、平衡点与定性分析 |
| D | [空间、群体与降维](notebooks/stage_d_spatial_population_reduction.ipynb) | 边界通量、群体密度与约化接口 |
| 组学 | [组学数据接入](notebooks/omics_data_ingestion.ipynb) | 数据语义、观测设计与门禁 |
| 组学 | [组学约束注入](notebooks/omics_constraint_injection.ipynb) | 观测约束、软残差与不可识别项 |
| E0 | [模块声明与校验](notebooks/stage_e0_module_contracts.ipynb) | 端口拓扑、确定性摘要、情境与诊断门禁 |
| E1 | [通路组装与解耦](notebooks/stage_e1_pathway_assembly.ipynb) | 完整模型、边界派生、漂移、证书重验与多实例组装 |
| E2 | [Reactome 受控来源适配](notebooks/stage_e2_reactome_adapter.ipynb) | 固定快照、结构/动力学证据分离与冲突阻断 |
| E3 | [三模态联合观测](notebooks/stage_e3_joint_omics.ipynb) | 单位校准、统计残差、条件似然分解与时间门禁 |
| F0 | [真实转录组接入](notebooks/stage_f0_real_transcriptome.ipynb) | 固定 10x 快照、原始 UMI 面板、观测绑定与关闭的门禁 |
| F1 | [真实强度观测核](notebooks/stage_f1_real_intensity.ipynb) | 真实蛋白组/代谢组强度面板、仪器响应核、检测限删失与门禁 |
| E 演示 | [真实组学接入 Stage E](notebooks/stage_e_real_omics_demo.ipynb) | 真实 Reactome 模块组装、同细胞联合观测、跨上下文拒绝 |
| 阶段 3 | [真实代谢组时间序列与 Rhea 通路](notebooks/real_metabolome_time_series.ipynb) | 按蚊（Anopheles gambiae）真实代谢组、独立果蝇（Drosophila melanogaster）Rhea 结构证据、自动化学计量与观测方程、8 代谢物全景动态 |
| H | [可执行人类通路切片](notebooks/stage_h_executable_pathway.ipynb) | 固定 Reactome 结构、声明 synthetic overlay、四状态 ODE、LᵀN 守恒证书、边界通量与拒绝案例 |
| I | [合成机制发现与数据准入](notebooks/stage_i_mechanism_discovery.ipynb) | 合成 M1 恢复、M0/M2/M3 负对照、N0/N1 拒答、profile 可识别性、仅仿真 EIG 排序与 G4 合成 GO/真实数据 NO_GO |
| J | [实测时间序列接入与机制恢复](notebooks/stage_j_real_data_recovery.ipynb) | PXD003660 元数据案头复审 NO_GO、合成 MCF-10A 面板、J-4 候选恢复/γ profile、J-5 仅仿真 EIG 排序、J-2 合成准入 GO/NO_GO 与关闭的真实 `fit`/`identify` |
| K | [相对观测准入与机制发现](notebooks/stage_k_relative_discovery.ipynb) | 合成 K-1 相对数据重建、K-2 相对准入 GO/NO_GO 与关闭的数值入口、K-3 E05 训练视图遮蔽、K-4 合成等价类恢复/对照/评分卡，以及真实 EV2 的 local-only 与探索性诊断边界 |
| K | [PXD062515 真实数据验证](notebooks/stage_k_real_data_validation.ipynb) | 真实 HeLa EGF pY 数据：训练 rep1–4 → 留出 rep5–6、15 min 与独立 FeIMAC 富集批；重复/时间/跨批预测指标、时序程序图与已知 EGFR→ERK 机制回顾，明确相对主张边界 |
| L | [离线通路目录与细胞上下文查询](notebooks/stage_l_catalog_demo.ipynb) | 合成夹具上的 SQLite 完整性/查询计数、酵母 E2/E1/E0 候选、人类 schema 与拒绝、超类扩展标志、解释/冲突、H/I/K 接缝 `NO_GO` 与关闭就绪标志；记录离线全量 L-2/L-4 聚合规模但不在 Notebook 中查询真实数据 |
| M | [细胞系多组学状态与药物响应回顾性检验](notebooks/stage_m_cell_state.ipynb) | 合成夹具上的来源锁/预注册主张表、细胞系多组学视图与分组切分、留出预测/校准/消融与基线对照、七条文献主张判定、负对照与部分数据恢复；记录 DepMap/PRISM 的 local-only 与未解析下载 URL 边界，因果/绝对主张关闭 |
| M | [真实 PRISM/DepMap 验证](notebooks/stage_m_real_validation.ipynb) | Zenodo 24386492（CC BY 4.0；PRISM 19Q4 + DepMap 24Q4）：376 细胞系 × 544 药物真实 AUC；Ridge 留出 RMSE 0.175，BRAF/KRAS 文献关联方向支持但模型未恢复 |
| N | [ERK 通路机理模型与 PRISM 验证](notebooks/stage_n_erk_mechanistic.ipynb) | 真实 PRISM/DepMap：ERK 模块、无黑箱稳态 AUC 模型、357/120 细胞系留出、模型 RMSE 0.0501 vs 每药均值 0.0531、BRAF/KRAS 方向支持、NRAS NOT_TESTABLE |

## 工具链

`tools/` 下为可复现构建与核验脚本，不属于运行时依赖：

| 脚本 | 用途 |
|---|---|
| [`tools/data/real_data_pipeline.py`](tools/data/real_data_pipeline.py) | 下载完整公开数据源、校验固定字节与 SHA-256、安全解包、重建并逐字节比对全部真实数据夹具 |
| [`tools/data/make_*.py`](tools/data/) | 从完整数据源构造单个固定夹具（支持独立数据根与输出根） |
| [`tools/verify/verify_real_data_snapshots.py`](tools/verify/verify_real_data_snapshots.py) | 用真实适配器核验全部计数、强度、Reactome 与 Rhea 夹具 |
| [`tools/verify/verify_audit_fixes.py`](tools/verify/verify_audit_fixes.py) | 复核数学基础与软件契约的审计修复是否持续生效 |
| [`tools/verify/verify_stage_i_admission.py`](tools/verify/verify_stage_i_admission.py) | 复核 Stage I G4 准入：合成完整清单 `GO`、负例清单 `NO_GO`、固定摘要与退出码 |
| [`tools/verify/verify_stage_i_demo.py`](tools/verify/verify_stage_i_demo.py) | 离线重跑 Stage I 合成发现/可识别性/仅仿真设计与 G4 准入，输出 JSON+Markdown 并检查重放确定性 |
| [`tools/data/stage_j_acquire.py`](tools/data/stage_j_acquire.py) | Stage J-1 受控接收 CLI：离线元数据案头复审、显式联网 opt-in 的元数据 `probe`、授权本地包 `import-local` 字节/摘要校验 |
| [`tools/verify/verify_stage_j_demo.py`](tools/verify/verify_stage_j_demo.py) | 离线重跑 Stage J J-1→J-5 全链路（案头 `NO_GO`、合成面板、恢复/profile、仅仿真设计、合成闸门），输出 JSON+Markdown 并检查边界与重放 |
| [`tools/data/stage_k_rebuild.py`](tools/data/stage_k_rebuild.py) | Stage K-1 相对数据重建 CLI：离线合成夹具逐字节 `--check --synthetic`，以及授权本地 EV2 的只读接收与摘要核验 |
| [`tools/verify/verify_stage_k_recovery.py`](tools/verify/verify_stage_k_recovery.py) | 复核 Stage K-4 合成恢复/拒答/等价类/评分卡/摘要重放，并检查关闭的数值入口与边界 |
| [`tools/verify/verify_stage_k_demo.py`](tools/verify/verify_stage_k_demo.py) | 离线重跑 Stage K K-1→K-4 全链路（合成重建、相对准入 GO/NO_GO、E05 遮蔽、合成等价类恢复/评分卡），输出 JSON+Markdown 并检查边界与重放 |
| [`tools/data/stage_l_sources.py`](tools/data/stage_l_sources.py) | Stage L-1 来源锁 CLI：`--check --offline --fixture` 离线校验元数据/字节/摘要；`--probe`/`--download` 为显式 opt-in 且只写仓外目录 |
| [`tools/verify/verify_stage_l_catalog.py`](tools/verify/verify_stage_l_catalog.py) | Stage L-6 离线集成复核：L-1→L-5 全链路夹具重放、目录完整性与查询计数、上下文/证据/查询期望、关闭门禁与 `NO_GO` 边界 |
| [`tools/data/stage_m_sources.py`](tools/data/stage_m_sources.py) | Stage M-1 来源锁/主张表 CLI：`--check --offline --fixture` 离线校验元数据/字节/摘要；`--probe`/`--download`/`--build-lock` 为显式 opt-in 且只写仓外目录 |
| [`tools/verify/verify_stage_m_demo.py`](tools/verify/verify_stage_m_demo.py) | Stage M-5 离线集成复核：M-1 来源锁/主张表、M-2 对齐/视图/分组切分、M-3 模型/基线/消融/预测就绪、M-4 判定/负对照/部分恢复/重放与边界，输出 JSON+Markdown 与分类退出码 |
| [`tools/verify/check_docs_links.py`](tools/verify/check_docs_links.py) | 校验文档相对链接、锚点与过期路径引用 |
| [`tools/build_notebooks.py`](tools/build_notebooks.py) | 重建或校验可执行 Notebook（`--check` 只校验，不清除既有输出） |
| [`tools/verify/verify_install.py`](tools/verify/verify_install.py) | 从隔离安装目录导入包并运行 ODE 模拟（安装冒烟测试） |

## 开发与验收

在仓库根目录执行：

```bash
python -m pip install -e ".[notebooks]"

# 单元与回归测试
PYTHONPATH=src python -m unittest discover -s tests -v

# 语法编译与文档一致性
python -m compileall -q src tests tools
python tools/verify/check_docs_links.py

# Notebook 执行输出与图形校验（不会重写 Notebook）
python tools/build_notebooks.py --check

# 真实数据夹具、审计回归与安装冒烟
python tools/data/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python tools/verify/verify_real_data_snapshots.py
python tools/verify/verify_audit_fixes.py
rm -rf .install-smoke
python -m pip install --no-deps --target .install-smoke/site .
(cd .install-smoke && python -I ../tools/verify/verify_install.py --site site)

# Stage H：结构夹具、KEGG-like 夹具与可执行演示（全部离线）
PYTHONPATH=src python tools/verify/verify_stage_h_fixtures.py
PYTHONPATH=src python tools/verify/verify_kegg_like_fixture.py
PYTHONPATH=src python tools/verify/verify_stage_h_demo.py

# Stage I：G4 准入与合成机制发现演示（全部离线）
PYTHONPATH=src python tools/verify/verify_stage_i_admission.py
PYTHONPATH=src python tools/verify/verify_stage_i_demo.py --json /tmp/stage-i-demo.json --markdown /tmp/stage-i-demo.md

# Stage J：元数据案头复审、J-4/J-5 复核与 J-6 集成演示（全部离线）
PYTHONPATH=src python tools/data/stage_j_acquire.py report --offline tests/fixtures/stage_j_catalog
PYTHONPATH=src python tools/verify/verify_stage_j_recovery.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_j_design.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_j_demo.py --offline --check-no-go --synthetic-smoke --json /tmp/stage-j-demo.json --markdown /tmp/stage-j-demo.md

# Stage K：相对数据重建、相对准入、合成发现评分与 K-6 集成演示（全部离线）
PYTHONPATH=src python tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stage_k_*.py'
PYTHONPATH=src python tools/verify/verify_stage_k_recovery.py --synthetic-smoke
PYTHONPATH=src python tools/verify/verify_stage_k_demo.py --offline --check-no-go --synthetic-smoke --json /tmp/stage-k-demo.json --markdown /tmp/stage-k-demo.md

# Stage L：来源锁、目录/上下文/证据/查询夹具与 L-6 集成复核（全部离线）
python tools/data/stage_l_sources.py --check --offline --fixture
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stage_l_*.py'
PYTHONPATH=src python tools/verify/verify_stage_l_catalog.py --offline --fixture --json /tmp/stage-l-verify.json --markdown /tmp/stage-l-verify.md

# Stage M：来源锁/主张表、M-2/M-3/M-4 测试与 M-5 集成复核（全部离线）
python tools/data/stage_m_sources.py --check --offline --fixture
PYTHONPATH=src python -m pytest tests/test_stage_m_*.py -q
PYTHONPATH=src python tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke --json /tmp/stage-m-demo.json --markdown /tmp/stage-m-demo.md
```

GitHub Actions 在 Python 3.11 / 3.12 / 3.13 下执行同一套检查，同时构建 wheel 并校验元数据，在仓库目录外导入独立安装产物并运行 ODE 解析解模拟。审计参考环境为 **Python 3.12.2、NumPy 1.26.4、SciPy 1.15.3**，仅用于复现审计结论，不替代跨版本 CI。

不带参数运行 `tools/build_notebooks.py` 会**重建全部 Notebook 并清除既有执行输出**，仅在需要重新生成实例时使用；日常查看或验收请只运行 `--check`。

## 完整真实数据来源

仓库仅携带确定性的真实数据子集夹具，完整原始文件不入库。如需重新下载并重建全部夹具，请在数据环境（或任意联网机器）中执行：

```bash
python3 -m venv "$HOME/aivc_data/pipeline-venv"
"$HOME/aivc_data/pipeline-venv/bin/pip" install 'openpyxl>=3.1,<4'
"$HOME/aivc_data/pipeline-venv/bin/python" tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

管线仅安全解包已声明的 10x 成员，在临时目录构造后逐字节比对，不会覆盖受版本控制的夹具；连接失败时允许一次 curl 回退，HTTP 错误、来源漂移或任何文件差异均会阻断执行。夹具的来源、许可证与处理脚本见 [数据来源与许可](docs/data-sources.md)。

## 科学边界

- 真实组学数据仅接入**观测层**：F0 采用固定的 10x Genomics PBMC 1k（v3，CC BY 4.0）原始 UMI 计数子集；F1 采用 PRIDE PXD006847 的 MaxQuant LFQ 蛋白强度（EBI Terms of Use）与 PLOS Biology 2024 的 LC-MS 代谢物峰面积（CC BY 4.0；来源为 **Anopheles gambiae 按蚊胚胎的 dsGFP 对照样本**，NCBI taxon 7165）。完整原始文件存放于本地数据环境，仓库仅保留确定性的真实数据子集。上述数据不构成真实细胞拟合，也不给出绝对分子数、绝对浓度、绝对速率或唯一动力学结论。
- E2 的真实数据部分仅限**固定 release、固定字节摘要的 Reactome 最小快照结构**；动力学覆盖属于独立登记的合成假设，数据库记录不会自动提供速率或参数。Rhea 适配同样仅提供固定反应结构、ChEBI 映射与 UniProt 酶证据；当前三条精确到底物的果蝇（**Drosophila melanogaster，taxon 7227**）酶注释均为 unreviewed (TrEMBL)，不得称为实验测得的动力学。该果蝇证据是**独立于按蚊数据**的结构来源，不是按蚊实验证据，也不构成同物种验证；把按蚊代谢组绑定到果蝇 Rhea 切片的集成路线因跨物种（taxon 7165 ≠ 7227）被 `E-CONTEXT-001` 拒绝，集成决策为 `NO_GO`，仅保留观测层分析。
- 通路组装与约束注入仅生成或评估规格，不会自动开启 `simulate / fit / identify`；缺失时间、校准、边界或机制证据时，相应断言保持拒绝或 `NOT_TESTABLE`。新增的代谢组物理时间轴仅标记独立横截面样本的采样时刻，不将其连成个体轨迹。
- 原始计数似然与 `SOFT` 统计残差分别计算，同一条件似然不得重复计入目标函数；观测或数据绑定不得改写反应结构。
- 捕获效率、仪器响应因子、对数尺度噪声与检测限、动力学覆盖与初值均为声明值，不由同一份数据识别；单切片面板不提供物理时间导数、速率或个体轨迹；相对强度不声称绝对浓度，蛋白丰度不等于蛋白活性，静态代谢物浓度不给出通量。
- Stage E 真实组学演示中的三份真实数据来自**互不重叠的生物学上下文**（人 PBMC、人 HeLa、按蚊（**Anopheles gambiae**）胚胎）：仅同细胞、同上下文的 PBMC 转录组与表面蛋白计数允许联合；跨上下文联合会被 `E-CONTEXT-001` 拒绝。
- 参考教材（雷锦志《系统生物学：建模、分析、模拟》，上海科学技术出版社，2010）仅作为数学对象与公式的参考来源；受版权限制，逐页转录稿与疑点登记表不随本仓库分发。
- Stage H 人类 HK→GPI→PFK 切片的反应结构来自固定 Reactome release 98（CC0 1.0），可执行参数则全部是项目**声明的 synthetic 演示值**，不是测量值、拟合值或数据库动力学；`simulate_ready` 只对该声明 overlay 成立，`fit_ready` / `identify_ready` 保持关闭，G4 仍为 `NO_GO`。切片止于 F16BP 显式边界，不含 PK、醛缩酶或中段/NAD(H)，不声称完整糖酵解或总碳守恒。
- Stage I 的机制恢复、可识别性与主动设计结果全部来自**自制合成基准与仿真**，不是真实数据拟合、真实机制恢复或因果声明；真实数据准入保持 `NO_GO`，PXD003660 只是优先复审候选（缺少覆盖目标分析物范围的外部定量锚、预注册等必检证据），主动设计仅用于仿真排序、不连接设备或执行实验。
- Stage K 的相对准入、隐藏边遮蔽与合成回顾发现同样只来自**自制合成夹具与合成基准**：K-1 合成夹具（CC0）逐字节重建，K-2 相对准入 `GO` 仅对合成证据成立，K-4 的 E05 只以声明等价类 `{K-M2, K-M7.MEK, K-M7.TERM}` 判为 `RECOVERED` 且不识别精确分子节点。真实 EV2（PRIDE PXD062515，数据集 CC0 1.0、论文 CC BY 4.0）的完整强度表、原始谱与实测拟合产物一律 `local_only`、不入库；缺少授权本地字节、逐输入线性证据与预注册时真实准入保持 `NO_GO`（`g4_evaluated=false`），`fit_ready`/`identify_ready` 恒为 `false`，探索性路线只是在声明参照响应尺度下的诊断，不是 `GO`、绝对标定或因果结论。
- Stage L 的通路目录、细胞上下文与证据级查询只用于**发现、解释与审查**：仓库内条目全部来自**自制合成夹具**（CC0 1.0），真实 Reactome 98 / SGD / CL / Uberon / CLO 完整数据保持 `local_only` 且不入库。记录的全量构建规模（3,740 通路、26,905 实体、219,263 条 E0–E2 证据）不构成任何 Notebook 或 CI 的在线查询结果。只有 `catalog_query_ready` 可能为真；`overlay_ready` / `g4_ready` / `fit_ready` / `identify_ready` / `execute_ready` 恒为 `false`，H/I/K 接缝保持 `NO_GO`。E2 仅表示可追溯的 SGD phenotype 观察，不等于通路激活、动力学或因果结论；目录记录不提供速率、参数或可执行模型。
- Stage M 的细胞状态预测与文献主张复核**只使用自制合成夹具**（CC0 1.0），不下载、不读取、不提交 DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 的真实字节；真实全量矩阵保持 `local_only`，fixture 锁中 5 个真实来源的 `download_urls` 为空且逐文件字节/SHA-256 在显式 opt-in 下载前记为 `unverified`。CCLE RPPA 的许可不随主资源继承，一期排除。模型只允许在声明留出细胞系上 `predict_ready`，合成验证只允许 `validation_ready`；`mechanism_claim_ready`/`causal_claim_ready`/`absolute_claim_ready` 恒为 `false`，结果不得表述为因果、临床、前瞻验证或绝对 IC50。合成 RMSE 0.508 与四处 `SUPPORTED` 判定都不是真实药物响应结论。

## 引用与许可

- 代码：Apache License 2.0（见 [LICENSE](LICENSE)）。
- 文档与 Notebook 叙述：CC BY 4.0（见 [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)）。
- 第三方数据与参考材料：见 [NOTICE](NOTICE) 与 [数据来源与许可](docs/data-sources.md)。
- 引用信息：[CITATION.cff](CITATION.cff)。

欢迎复用、组合与扩展。参与开发前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。
