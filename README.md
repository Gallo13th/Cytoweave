# Cytoweave

Cytoweave 是面向 AI 虚拟细胞（AIVC）的**可组装、可审计数学约束与反应系统**。项目以雷书中的数学公式及其成立前提为先，以忠实的函数契约为次，将基因、蛋白、代谢物、反应、调控、观测与约束组织成可验证的模块，而不是预置一个覆盖所有细胞过程的巨型方程组。

核心原则是：**能组装不等于能模拟，能模拟不等于能拟合，能拟合不等于能唯一识别。** 模型结构、问题初值、观测、干预、近似和证据分别记录；所有科学结论都受相应门禁约束。

## 当前实现范围

- **阶段 A—D**：不可变模型与问题规格、反应／生成元核心、ODE／SSA／CLE 等后端、约束与推断、DDE／DAE 与稳定性、空间／群体／降维接口。
- **组学数据与约束注入**：数据语义校验、观测核、模态约束、时间角色与可识别性门禁；现有可执行实例使用合成数据。
- **Stage E0—E3**：通路模块声明与校验、情境化组装与解耦（含同一模块的多实例化与实例级命名空间）、Reactome 固定快照适配、三模态联合观测与约束聚合。
- **Stage F0**：真实 scRNA-seq 原始 UMI 计数的固定快照校验、版本化基因实体映射、原始计数面板适配、真实观测绑定与适配器级声明门禁。
- **Stage F1**：连续强度观测核（`lognormal_intensity_response`）、检测限左删失、强度数据加载器，以及真实蛋白组（PRIDE PXD006847 LFQ）与代谢组（PLOS Biology LC-MS 峰面积）的来源适配、版本化分析物映射与绑定。
- **阶段 3 真实数据扩展**：统一管线从四个完整公开来源执行下载、固定摘要校验、安全解包、隔离子集重建与逐字节比较，覆盖计数、强度、Reactome 与 Rhea 的 13 组夹具；新增 PLOS 果蝇胚胎代谢组 6h／24h／38h 独立横截面切片，并接入 Rhea 2026_04 反应结构与 UniProt 果蝇酶证据。结构映射与动力学门禁分离，模拟、拟合和识别继续关闭。
- **Stage E 真实组学接入演示**：真实 Reactome 快照经 E2 适配为模块，与声明模块一起通过 E0／E1 组装；真实计数与强度数据绑定到组装后的模型，并通过支持计数／强度混合模态的联合观测路线评价（跨上下文联合被拒绝）。
- **可审计性**：数学来源回链、审计回归、确定性摘要、测试与带执行输出的 Notebook 实例链。

新代码统一使用：

```python
import cytoweave as cw
```

`src/aivc` 仅保留早期示例所需的向后兼容导入别名。

## 环境与快速验收

支持 Python 3.11、3.12 和 3.13。运行时及 Notebook 依赖的兼容上下界记录在 `pyproject.toml`；不要无上界升级后沿用旧验收结论。在项目根目录执行：

```bash
python -m pip install -e ".[notebooks]"
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src tests \
  working/build_notebooks.py working/verify_install.py \
  working/make_metabolome_time_subset.py working/real_data_pipeline.py \
  working/verify_real_data_snapshots.py
python working/build_notebooks.py --check
python working/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python working/verify_real_data_snapshots.py
python working/verify_aivc_traceability.py
python working/verify_audit_fixes.py
```

完整来源不进入 Git 仓库。在远端数据环境的仓库副本中，可用独立构造环境重新下载并重建全部真实夹具：

```bash
python3 -m venv "$HOME/aivc_data/pipeline-venv"
"$HOME/aivc_data/pipeline-venv/bin/pip" install 'openpyxl>=3.1,<4'
"$HOME/aivc_data/pipeline-venv/bin/python" working/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

管线只安全解包声明的 10x 成员，在临时目录构造后逐字节比较，不会覆盖版本化夹具。远端产物位于 `$HOME/aivc_data/rebuilt_fixtures/`，报告位于 `$HOME/aivc_data/real_data_pipeline_report.json`；本次验收报告也保存在 `working/real_data_pipeline_report.json`。连接错误允许一次 curl 回退，HTTP 错误、来源漂移和任何文件差异均阻断。该数据工具链的远端运行版本不扩展上述核心库支持矩阵。

独立安装冒烟使用隔离构建，并以 `python -I` 忽略 `PYTHONPATH` 和用户 site-packages；脚本还会断言 `cytoweave` 实际来自安装目标：

```bash
rm -rf .install-smoke
python -m pip install --no-deps --target .install-smoke/site .
(cd .install-smoke && python -I ../working/verify_install.py --site site)
```

GitHub Actions 对 Python 3.11／3.12／3.13 执行同一组检查，并从仓库外运行安装冒烟。每个版本的控制台输出和实际解析依赖作为 `validation-report-py*` 构件上传；远端结果必须针对待发布提交，不能用本地全绿代替。

审计参考环境为 **Python 3.12.2、NumPy 1.26.4、SciPy 1.15.3**。它是审计结论的复现参考，不表示其他受支持版本可以跳过 CI。当前项目仍是研究演示基线；研究演示与可发布库的工程门槛、所需报告及科学边界见 [发布清单](RELEASE.md)。

`notebooks/` 中的实例已保存执行输出，可直接打开查看。若需用当前环境重新执行全部实例：

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

`python working/build_notebooks.py` 会从生成脚本**重建全部 Notebook 并清除既有执行输出**，只在需要重新生成实例时使用；日常查看或验收不要运行无参数的重建命令。可用 `python working/build_notebooks.py --only real_metabolome_time_series.ipynb` 单独重建本轮新增实例，不影响其他 Notebook 的既有输出。

## 项目结构

| 路径 | 职责 |
|---|---|
| `src/cytoweave/` | 核心规格、数学后端、约束、组学、Stage E 通路、Stage F0／F1 真实组学与 Stage E 真实组学演示实现 |
| `src/aivc/` | `cytoweave` 的向后兼容导入别名，不是第二套实现 |
| `notebooks/` | 各阶段及每组实例的可执行说明、数值结果和可视化 |
| `tests/` | 单元测试、性质测试、负例门禁与固定测试夹具 |
| `audit/` | 对数学基础、函数契约和转录结果的审计材料 |
| `source/` | 教材、PDF、页图及提取数据等原始参考资料；整个目录仅作本地研究输入，不入库 |
| `working/` | Notebook 生成脚本、文档／链接验证脚本及本地可再生产物 |
| 根目录中文文档 | 研究、数学、数据边界与 Stage E 的权威设计文档 |

`working/` 中的脚本属于可复现工具链；`working/notebook_previews/`、`working/synthetic_omics/`、`working/stage_e2_reactome_adapter/` 和 `working/stage_e3_joint_omics/` 是运行产物，可由 Notebook 重新生成，不作为源码维护。固定测试夹具不属于这类临时产物。

## 权威文档

1. [AIVC 研究总述](AIVC研究总述.md)：研究目标、系统边界与总体路线。
2. [AIVC 可组装约束系统：数学形式化与函数设计](AIVC可组装约束系统_数学与函数设计.md)：核心数学对象、状态机、函数契约和验收门槛。
3. [AIVC 数据语义边界与可机器检查约束](AIVC数据边界约束.md)：组学模态、观测／干预语义、可识别性和拒绝条件。
4. [Cytoweave Stage E：单位化、可插拔通路整合规范](Cytoweave可插拔通路整合规范_StageE.md)：模块、情境、端口、来源适配与联合观测规范。
5. [Cytoweave Stage F0：真实转录组接入规范](Cytoweave真实转录组接入规范_StageF.md)：固定 10x 快照、原始计数语义、捕获 thinning 复合分布、尺度不可识别性与适配器门禁。
6. [Cytoweave Stage F1：真实蛋白组与代谢组观测核规范](Cytoweave真实蛋白组与代谢组观测核规范_StageF1.md)：对数正态仪器响应、检测限左删失似然、相对强度与分析物映射的可识别性边界。
7. [Cytoweave Stage E 真实组学接入演示规范](Cytoweave真实组学接入StageE演示规范.md)：真实 Reactome 模块与声明模块的组装、真实计数／强度绑定、混合模态联合目标与上下文门禁。
8. [雷书全书内容提取与精修](雷书全书内容提取与精修.md)：教材内容的完整提取入口。
9. [雷书数学约束汇总：第 1 至 3 章](雷书数学约束汇总_第1至3章.md)与[第 4 至 6 章及附录](雷书数学约束汇总_第4至6章及附录.md)：逐式转录、前提、疑点与函数映射。

## 可执行实例索引

| 阶段 | Notebook | 内容 |
|---|---|---|
| A | [出生—死亡过程](notebooks/birth_death.ipynb) | CME、SSA 与精确稳态对照 |
| A | [自抑制基因](notebooks/self_repressing_gene.ipynb) | 基因表达反应核心与跨后端语义 |
| B | [约束与推断](notebooks/stage_b_inference.ipynb) | 合成数据回拟合、后验预测与约束诊断 |
| C | [DDE 与稳定性](notebooks/stage_c_dde_stability.ipynb) | 历史语义、时滞特征方程与稳定边界 |
| C | [DAE 与分岔](notebooks/stage_c_dae_bifurcation.ipynb) | 代数约束、平衡点与定性分析 |
| D | [空间、群体与降维](notebooks/stage_d_spatial_population_reduction.ipynb) | 边界通量、群体密度与约化接口 |
| 组学 | [组学数据接入](notebooks/omics_data_ingestion.ipynb) | 数据语义、观测设计与门禁 |
| 组学 | [组学约束注入](notebooks/omics_constraint_injection.ipynb) | 观测约束、软残差和不可识别项 |
| E0 | [模块声明与校验](notebooks/stage_e0_module_contracts.ipynb) | 端口拓扑、确定性摘要、情境与诊断门禁 |
| E1 | [通路组装与解耦](notebooks/stage_e1_pathway_assembly.ipynb) | 完整模型、边界派生、漂移、证书重验与多实例组装 |
| E2 | [Reactome 受控来源适配](notebooks/stage_e2_reactome_adapter.ipynb) | 固定快照、结构／动力学证据分离与冲突阻断 |
| E3 | [三模态联合观测](notebooks/stage_e3_joint_omics.ipynb) | 单位校准、统计残差、条件似然分解与时间门禁 |
| F0 | [真实转录组接入](notebooks/stage_f0_real_transcriptome.ipynb) | 固定 10x 快照、原始 UMI 面板、观测绑定与关闭的门禁 |
| F1 | [真实强度观测核](notebooks/stage_f1_real_intensity.ipynb) | 真实蛋白组／代谢组强度面板、仪器响应核、检测限删失与门禁 |
| E 演示 | [真实组学接入 Stage E](notebooks/stage_e_real_omics_demo.ipynb) | 真实 Reactome 模块组装、同细胞联合观测、声明潜变量似然与跨上下文拒绝 |
| 阶段 3 | [真实代谢组时间序列与 Rhea 通路](notebooks/real_metabolome_time_series.ipynb) | Rhea 真实反应、果蝇酶证据、自动化学计量与观测方程、8 代谢物全景动态；6h／24h 约束与 38h 留出，动力学门禁持续关闭 |

## 科学边界

- E2 的真实部分仅限**固定 release、固定字节摘要的 Reactome 最小快照结构**；动力学覆盖是独立登记的合成假设，数据库记录不自动提供速率或参数。阶段 3 的 Rhea 适配同样只提供固定反应结构、ChEBI 映射和 UniProt 酶证据；当前三条精确到底物的果蝇酶注释均为 unreviewed (TrEMBL)，不得称为实验测得的动力学。
- 真实组学仅接入到**观测层**：F0 使用固定的 10x Genomics PBMC 1k（v3，CC BY 4.0）原始 UMI 计数子集；F1 使用 PRIDE PXD006847 的 MaxQuant LFQ 蛋白强度（EBI Terms of Use）与 PLOS Biology 2024 的 LC-MS 代谢物峰面积（CC BY 4.0）。完整来源文件存放在远端数据环境，本地只保留确定性真实子集夹具。这些数据不构成真实细胞拟合、绝对分子数、绝对浓度、绝对速率或唯一动力学结论。
- 通路组装和约束注入只生成或评价规格，不会自动开启 `simulate / fit / identify`；缺失时间、校准、边界或机制证据时，相应断言保持拒绝或 `NOT_TESTABLE`。新增代谢组物理时间轴只标记独立横截面样本的采样时刻，不把它们连成个体轨迹，也不开放速率、通量或唯一动力学识别。
- 原始计数似然与 SOFT 统计残差分别评价，同一条件似然不得重复进入目标；观测或数据绑定不得改写反应结构。
- 真实数据存储和较大模型运行按项目约定通过 `ssh "$REMOTE_HOST"` 连接远端数据环境；本地保留轻量、确定性的契约测试与合成实例。F0 的捕获效率、F1 的响应因子、对数尺度噪声与检测限、Stage E 演示的动力学覆盖与初值都是声明值，不由同一数据识别；单切片面板不提供物理时间导数、速率或个体轨迹；相对强度不声称绝对浓度，蛋白丰度不等于蛋白活性，静态代谢物浓度不给出通量。
- Stage E 真实组学演示的三份真实数据来自**分离的生物学上下文**（人 PBMC、人 HeLa、果蝇胚胎）：只有同细胞、同上下文的 PBMC 转录组与表面蛋白计数可以联合；跨上下文联合被 `E-CONTEXT-001` 拒绝，声明上下文标签相同并不证明上下文或细胞配对相同。
