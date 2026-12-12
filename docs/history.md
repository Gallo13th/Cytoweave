# 里程碑与状态记录

本页记录 Cytoweave 在 2026-12 各轮审计与修复中的里程碑，以及当前权威文档的位置。历史计划与逐条过程报告的原文已从活动文档树移除；其中部分文件未纳入版本控制，本页与保留的审计报告只收录其仍生效的结论，需要原文时由维护者从本轮工作副本或备份恢复。当前承诺与门禁以 [路线图](roadmap.md) 与 [发布清单](release.md) 为准，本页不重复计划细节。

## 2026-12 轮次

1. **形式化审计**：四路独立审计（核心形式化、独立重推导、代码-规范一致性、Stage/教材文档一致性）共 58 项发现，其中 P0 两项（含源 FPE 的测度错误、`𝒟` 记号冲突）与 26 条 P1 已修订、修复或登记；24 条关键恒等式经独立重推导与数值核对；同一时刻多事件分组的验证器崩溃已修复并回归。新增函数设计规则 `FN-01`–`FN-92`、数据结构规范 `INV`/`DIFF` 编号，并把记号、公式、ID 完整性与错误码闭包机器化为 `tools/verify/verify_formalization.py`。合并后的总报告见 [形式化审计（2026-12）](audit/formalization-audit-2026-12.md)。

2. **WP 轮（先保证结果可解释）**：WP-1 验证器全域性与数组 `bounds`；WP-2 跨层输出语义（成功与截断结果共用表示、单位与定义域，不再静默复用 `molecule` 标签）；WP-3 `semantic-v1` 语义身份旁路（原始摘要不变）；WP-4 `RateDAG` 严格 v1 信封。

3. **RP 轮（修复）**：RP-1 数值可表示性与诊断幂等、区分同尺度近似与体积主张；RP-2 冻结 `semantic-v1` 边界并补回归；RP-3 `dict` 与文本入口共用严格校验、新增 `E-BRANCH-001`、遗留错误码别名只做路由。

4. **NX 轮（残余）**：错误码运行期闭包与三个目录版本策略；`RateNode.from_dict` 默认严格；用户标量边界；派生标签确定性。

5. **解冻轮（A–F）**：DIFF-17 本仓发射切换到规范码并保留别名读取；`ClaimGateReport`；opt-in 持久编译缓存；集中生命周期状态机（前置守卫，不改公共签名）；数组/求解器标量审计；`ModelSpec`/`ProblemSpec` v1 信封。

6. **清理轮（去冗余/解耦/文档瘦身）**：移除历史 `aivc` 兼容别名与 `RateDAG.from_dict(..., strict=False)` 有损路径；文档树删除五轮计划/过程报告/五阶段复审/转录与逐条发现（权威结论并入本页、[形式化审计](audit/formalization-audit-2026-12.md)与[路线图](roadmap.md)）；后端私有导入改为 `_backend_contract.py`，观测/组学重复校验与报告收敛到 `_omics_checks.py`/`_omics_report.py`，指针、只读数组、哈希与文本助手收敛到 `_jsonptr.py`/`_numeric.py`/`_hashing.py`；新增 `tests/test_public_surface.py` 冻结公共面与关键签名。

7. **Stage H 轮（真实通路可执行化）**：H-1 增强 Reactome/Rhea 结构适配（方向、区室、调控/催化剂/角色证据与 exact map）；H-2 固定人类胞质 HK→GPI→PFK 结构夹具（Reactome CC0 1.0、Rhea/UniProt/ChEBI CC BY 4.0，调控边仅 citation-only evidence）；H-3a 独立 kinetic overlay schema/registry；H-3b 四状态 ODE 执行链路、显式 buffer/boundary 与精确 `LᵀN=0` 守恒证书；H-4 KEGG synthetic + local-only 适配器；H-5 离线 `tools/verify/verify_stage_h_demo.py`、17 个可执行 Notebook 中的 Stage H 实例、CI 离线门禁与本页/路线图状态。当前 `simulate_ready` 只对声明 synthetic overlay 开启，`fit_ready`/`identify_ready` 关闭，G4 仍为 `NO_GO`；残余风险为单位标签投影、声明合成动力学、固定 buffer、缺 PK/醛缩酶/中段与 NAD(H)、催化剂聚合未分辨。

8. **Stage I 轮（机制发现与真实数据准入）**：I-1 合成隐藏反馈基准（M0–M3 真值、干预臂、左删失观测、固定夹具）；I-2 候选集发现引擎（有界多起点、NLL/AIC/BIC、边界 LRT、冻结 holdout、逐边证据）；I-3 G3 profile/局部观测信息/等价类与 N0/N1 拒答；I-4 G4 八项真实数据准入门与自制 complete/partial/tampered/cross-context 清单；I-5 仅仿真主动设计（嵌套 Monte Carlo/精确有限 MI、成本约束与零增益负对照）；I-6 离线 `tools/verify/verify_stage_i_demo.py`、18 个可执行 Notebook 中的 Stage I 实例、CI 离线门禁与本页/路线图状态。真实数据准入保持 `NO_GO`（PXD003660 为优先复审候选但缺外部定量锚与预注册），真实数据 `fit`/`identify`、真实实验执行与主动设计外推均保持关闭。
9. **Stage J 轮（实测时间序列接入、机制恢复与数据准入）**：J-1 元数据案头复审（PXD003660 优先候选、八项固定 G4 阻断项、`decision=NO_GO`、`g4_evaluated=false`、不伪造 G4 报告）；J-2 只读盘点/规范表归一化/严格 Stage I 清单与五项 J 准入门（合成 bundle `GO`、缺回执与越界样本 `NO_GO`）；J-3 合成 MCF-10A EGF 面板（J-M0–J-M3 结构与固定夹具）；J-4 候选恢复/G3（合成 `J-M1` 支持、`gamma` profile 闭合、`J-M0/M2/M3` 无假阳性、`J-N0/J-N1/J-N4` 拒答）；J-5 仅仿真主动设计（EIG 排序/成本 Pareto/零增益负对照/排序稳定性）；J-6 离线 `tools/verify/verify_stage_j_demo.py`、19 个可执行 Notebook 中的 Stage J 实例、CI 离线门禁与本页/路线图状态。真实 PXD003660 准入保持 `NO_GO`（缺授权本地字节、外部定量锚与预注册），真实数据 `fit`/`identify`、真实实验执行与采购接口均保持关闭。
10. **Stage K 轮（相对观测准入与机制发现）**：K-1 相对数据接收与确定性重建（样本键、肽段→位点聚合、缺失/删失语义、匹配 untreated 的相对基线、逐文件 SHA-256 与 `--check --synthetic` 字节复核）；K-2 相对准入闸门（八项 G4 原序检查 + `CALIBRATION=RELATIVE_ONLY` 四子项、合成 `GO`、缺回执 `NO_GO`、关闭的受控数值入口零调用）；K-3 不完整 EGFR 有效池网络、九个拟合结构、E01–E09 有向带符号边表与 E05 训练视图遮蔽/评估锁；K-4 合成回顾发现与评分（E05 以 `{K-M2, K-M7.MEK, K-M7.TERM}` 等价类 `RECOVERED`、对照/拒答、有向带符号评分卡与摘要重放）；K-6 离线 `tools/verify/verify_stage_k_demo.py`、20 个可执行 Notebook 中的 Stage K 实例、`.github/workflows/stage-k.yml` 离线作业与本页/路线图状态。K-5（仅仿真主动设计）为可选项、本发行版未实现；真实 EV2（PXD062515）准入保持 `NO_GO`（缺授权本地字节、逐输入线性证据与预注册），完整强度表与实测拟合产物仅 `local_only`。
11. **Stage L 轮（通路目录与细胞超类）**：L-1 来源锁与受控获取（严格 schema v1、字节/摘要/许可校验、离线 `--check --offline --fixture`、显式 opt-in 的 `--probe`/`--download` 仓外写入与 `--build-lock` 离线再钉定）；L-2 确定性 SQLite 结构目录（Reactome 98、仅 9606/4932、外键/完整性/层级环检查、无时钟无主机路径、逻辑内容摘要与 sidecar manifest）；L-3 细胞上下文与超类投影（两个物种、CL/CLO/Uberon 语义区分、显式本体版本、人类 schema 骨架、机器可读拒绝）；L-4 SGD 证据索引（E0–E2 失败关闭分级、许可/字节绑定、同条件反向冲突保留、确定性报告与目录附加）；L-5 上下文查询与 H/I/K 纯数据接缝（`catalog_query_ready` 唯一可开、`NO_GO` 准入、数值入口调用前拒绝）；L-6 离线 `tools/verify/verify_stage_l_catalog.py`、`notebooks/stage_l_catalog_demo.ipynb`、`.github/workflows/stage-l.yml` 离线作业、22 个可执行 Notebook 中的 Stage L 实例与本页/路线图/来源文档状态。真实数据的 `fit`/`identify`/`execute`、E3/G4 与跨物种绑定保持关闭；仓库内只有自制合成夹具（CC0），全量来源数据 `local_only`。

12. **Stage M 轮（细胞系多组学状态与药物响应回顾性检验）**：M-1 来源锁与预注册文献主张表（严格 schema v1、字节/摘要/许可绑定、离线 `--check --offline --fixture`、显式 opt-in 的 `--probe`/`--download` 仓外写入与 `--build-lock` 离线再钉定）；M-2 细胞系多组学加载/对齐/缺失语义、设计 §4 五视图、按细胞系分组并按组织分层切分与泄漏检查；M-3 训练折内 PCA/ridge 细胞状态模型、逐药头、留出 RMSE/MAE/相关/校准/bootstrap 区间、全局均值/组织均值/仅组织/随机四基线与逐药均值辅助基线、五视图部分数据消融；M-4 七条冻结主张的 `SUPPORTED`/`CONTRADICTED`/`NOT_TESTABLE`/`UNADJUDICATED` 判定、组织/谱系混杂报告、四类负对照、`RECOVERED_FROM_PARTIAL_DATA` 单独报告与 claim review 门禁；M-5 离线 `tools/verify/verify_stage_m_demo.py`（17 项检查）、`notebooks/stage_m_cell_state.ipynb`、`.github/workflows/stage-m.yml` 离线作业、23 个可执行 Notebook 中的 Stage M 实例与本页/路线图/来源文档状态。真实 DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 全量矩阵保持 `local_only`、不入库，CCLE RPPA 因许可不继承而排除；因果、机制、临床、前瞻与绝对 IC50 主张关闭。

## 2026-12 清理轮结果

- 活动文档树从 42 份 Markdown 收敛到 26 份：删除五轮过程计划、执行日志、逐条发现、五阶段复审、转录审计与历史开发计划；保留并更新四份设计规范、形式化审计总报告、软件契约与数学基础报告、路线图/发布/来源/架构/入口与本页。
- 源码去冗余：消除后端/观测/报告/指针/只读数组/哈希/`_fail` 构造等重复实现（精确克隆组由 77 组降到 60 组，克隆函数体由 168 个降到 155 个）；新增内部模块 `_backend_contract.py`、`_omics_checks.py`、`_omics_report.py`、`_jsonptr.py`、`_hashing.py`，并扩展 `_numeric.py`。
- 解耦：`analysis`/`dae`/`spatial` 不再导入 `backends` 的私有名；`cache`/`claims` 的私有依赖已限制在少数明确边界（见 `docs/architecture.md` §3.10）。
- 历史包袱移除：删除 `aivc` 兼容别名与 `RateDAG.from_dict(..., strict=False)`/`_from_legacy_dict` 有损路径；错误码历史别名仅保留读取。
- 有意保留的重复：各报告类的 `digest` 属性样板、按 stage 绑定的 7 个 `_fail` 变体、模态特有的 `__post_init__` 与 `_brief` 默认 limit 差异；这些属于接口语义差异而非可合并实现。
- 公共面由 `tests/test_public_surface.py` 冻结；`tools/verify/verify_formalization.py` 增加清理检查（无 `src/aivc`、无 `docs/plans`、无有损 DAG 读取、无后端私有穿透）。

## 当前权威文档

- 形式化验收以四份设计规范为准：[约束系统](design/constraint-system.md)、[数据边界](design/data-boundaries.md)、[函数设计规则](design/function-design-rules.md)、[数据结构规范](design/data-structure-spec.md)；`verify_formalization.py` 直接绑定这四份与形式化审计总报告。
- 审计记录保留总报告与既有数学基础、独立重推导、软件契约报告；逐条发现、五阶段复审、转录审计与历史开发计划不再作为活动文档，其结论已并入本页与总报告。
- 状态、门槛与来源分别见 [路线图](roadmap.md)、[发布清单](release.md)、[数据来源与许可](data-sources.md)、[架构与模块地图](architecture.md)。

## 验证入口

```bash
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
python3 tools/verify/verify_audit_fixes.py
PYTHONPATH=src python3 tools/verify/verify_stage_h_fixtures.py
PYTHONPATH=src python3 tools/verify/verify_kegg_like_fixture.py
PYTHONPATH=src python3 tools/verify/verify_stage_h_demo.py
PYTHONPATH=src python3 tools/verify/verify_stage_i_admission.py
PYTHONPATH=src python3 tools/verify/verify_stage_i_demo.py
PYTHONPATH=src python3 tools/data/stage_j_acquire.py report --offline tests/fixtures/stage_j_catalog
PYTHONPATH=src python3 tools/verify/verify_stage_j_recovery.py --synthetic-smoke
PYTHONPATH=src python3 tools/verify/verify_stage_j_design.py --synthetic-smoke
PYTHONPATH=src python3 tools/verify/verify_stage_j_demo.py --offline --check-no-go --synthetic-smoke
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_stage_k_*.py'
PYTHONPATH=src python3 tools/verify/verify_stage_k_recovery.py --synthetic-smoke
PYTHONPATH=src python3 tools/verify/verify_stage_k_demo.py --offline --check-no-go --synthetic-smoke
python3 tools/data/stage_l_sources.py --check --offline --fixture
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_stage_l_*.py'
PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture
```

## 保持关闭与已结案

- **Stage H 保持关闭的科学主张（H-5 验收后仍关闭）**：人类 HK→GPI→PFK 切片只有声明 synthetic overlay 的确定性执行与结构守恒证书；实测动力学、真实通量、参数识别、完整糖酵解与总碳守恒、跨物种/跨情境绑定仍未开放。单位投影仅为标签投影，buffer 为固定参数，切片缺 PK/醛缩酶/中段与 NAD(H)，且 HK/PFK 催化剂为未分辨聚合。
- **Stage I 保持关闭的科学主张（I-6 验收后仍关闭）**：机制恢复、可识别性与主动设计数值全部来自自制合成基准或仿真；真实数据 `simulate / fit / identify`、真实机制/因果方向、全局唯一性、真实实验执行与设备控制均未开放。真实数据准入仍 `NO_GO`，PXD003660 仅为优先复审候选（缺覆盖目标分析物范围的外部定量锚、预注册等必检项），主动设计只产生仿真计划。
- **Stage J 保持关闭的科学主张（J-6 验收后仍关闭）**：J-4/J-5 数值全部来自自制合成面板或声明仿真；J-1 对 PXD003660 只做元数据案头复审（`NO_GO`、`g4_evaluated=false`），未取得授权本地字节，也未运行真实 G4、真实数据 `fit`/`identify`、机制恢复、主动设计外推、实验执行或采购。
- **Stage K 保持关闭的科学主张（K-6 验收后仍关闭）**：K-1 重建、K-2 相对准入与 K-4 恢复/评分数值全部来自自制合成夹具与合成基准；K-2 的 `GO` 只对合成证据成立，K-4 的 E05 只以声明等价类 `{K-M2, K-M7.MEK, K-M7.TERM}` 判为 `RECOVERED`，不识别精确分子节点。真实 EV2（PRIDE PXD062515，数据集 CC0 1.0、论文 CC BY 4.0）的完整强度表、原始谱与实测拟合产物仅 `local_only`、不入库；缺授权本地字节、逐输入线性证据与预注册时真实准入保持 `NO_GO`（`g4_evaluated=false`），`fit_ready`/`identify_ready` 恒为 `false`，探索性路线只是声明参照响应尺度下的诊断，不是 `GO`、绝对标定或因果结论。
- **Stage L 保持关闭的科学主张（L-6 验收后仍关闭）**：L-2 目录、L-3 上下文、L-4 证据索引与 L-5 查询全部只读取自制合成夹具（CC0 1.0），不下载、不读取、不提交真实 Reactome 98 / SGD / CL / Uberon / CLO 数据；真实全量来源保持 `local_only`。目录只保存结构、来源与 E0–E2 证据等级，不提供速率、参数、初值或可执行模型；E2 只是可追溯的 SGD phenotype 观察，不等于通路激活、动力学或因果。H/I/K 纯数据接缝的准入永远是 `NO_GO`，`overlay_ready` / `g4_ready` / `fit_ready` / `identify_ready` / `execute_ready` 恒为 `false`；真实数据的 `simulate` / `fit` / `identify`、绝对浓度/速率、跨物种或跨组织绑定继续关闭。记录的全量构建聚合规模（3,740 通路、26,905 实体、219,263 条 E0–E2 证据）是维护者离线本地构建值，不是 Notebook/CI 的在线查询结果，也不构成生物学主张。
- **Stage M 保持关闭的科学主张（M-5 验收后仍关闭）**：M-3 预测与 M-4 判定数值全部来自自制合成夹具（CC0 1.0），不含 DepMap/CCLE/PRISM 真实字节或其切片；真实全量矩阵保持 `local_only`，fixture 锁的 5 个真实来源不声明下载 URL，逐文件字节/SHA-256 在显式 opt-in 下载与本地再钉定前记为 `unverified`，CCLE RPPA 因许可不继承一期排除。合成 RMSE 0.508 与 M-C01/M-C04/M-C05 的 `SUPPORTED` 不是真实药物响应、因果机制或临床结论；7 条主张中 6 条仍未完成人工 review，未复核 claim 在评分中为 `UNADJUDICATED`。`predict_ready` 只在声明留出细胞系成立，`validation_ready` 只在合成夹具成立，`mechanism_claim_ready` / `causal_claim_ready` / `absolute_claim_ready` 恒为 `false`；真实数据 `simulate`/`fit`/`identify`、绝对 IC50、临床效用、前瞻验证与 RPPA 视图继续关闭。
- **G4 真实数据决策门保持 `NO_GO`（关闭）**：真实数据的 `simulate / fit / identify` 继续关闭；绝对分子数、绝对浓度、绝对速率、唯一动力学、反应通量与跨上下文联合仍为拒绝或 `NOT_TESTABLE`。工程验收与测试全绿不改变科学授权。
- 已结案：五阶段复审的 8 项 P1 全部修复，回归测试保留在 `tests/test_review_regressions.py`；形式化审计发现的验证器崩溃、记号冲突与测度错误已修复并有机器检查。
- 仍开放：缓存淘汰与跨进程锁策略；CME/FPE/POP_DDE 等模拟后端与通用交换标准；教材逐页转录的独立视觉核对（材料不随仓库分发）；`RateNode.from_dict(strict=False)` 节点级弃用逃逸的最终退役；历史错误码别名的读取期收尾（发射已切换为规范码）。

### 2026-12-12 Stage N：ERK 机理模型与 PRISM 验证

- 接收 PRISM 19Q4 + DepMap 19Q4 真实数据，完成 N-0 数据/参数审计。
- 实现冻结 ERK 模块、38 个 RAF/MEK 药物映射与无黑箱稳态 AUC 模型。
- 真实 held-out：477 系/38 药/16,623 AUC，357/120 分组切分；RMSE 0.0501 vs 每药均值 0.0531，Spearman 0.657。
- BRAF/KRAS 文献方向支持；NRAS 单独因验证样本不足 `NOT_TESTABLE`；负对照通过。
- 报告/Notebook/verifier/CI 已接入；仍不声称完整时变动力学或绝对浓度。

### 2026-12-12 Stage O 第一波：ERK 剂量模型与 G2

- 实现 O-1 PRISM/DepMap 长表与双切分（480 系、6.19M 行、369/111 细胞折、1087/362 药物折）。
- 实现 O-2 四模块冻结结构（35 节点/38 边）、参数注册表、药物裁定与完整性门。
- O-3 ERK 剂量级模型：18 admitted RAF/MEK 药、297/72 内层切分；真实 G2 **FAIL**：RMSE 0.8323 vs 基线 0.7874，宽度比 0.5414 vs 0.8028，尾差 1.5114 vs 1.4680。
- 第二波（PI3K/CDK/DNA）按设计停止，未解锁；无黑箱、无事后调参。

### 2026-12-12 Stage O-3b：两臂幅度修订

- 逐节点 ERK 求解器（RAF/MEK 分别 clamp，DUSP6 反馈残差≤1e−9）与两臂 A/B 拟合。
- 合成 G2b PASS：B 臂 R 0.0776 vs B0 0.1939/A 0.1194；D 0.0550 vs 0.1569/0.0749；T 0.0641 vs 0.2326/0.1284。
- 真实数据：13 个 RAF/MEK 候选需 13 个独立锚；无锚 → Arm B/绝对 e_j `NOT_TESTABLE`，历史 A 也因覆盖不足不可评分；无真实 G2b 数字。
- O-4 未解锁；要求维护者提供独立靶抑制锚与 K_ref/候选/阈值签署。
