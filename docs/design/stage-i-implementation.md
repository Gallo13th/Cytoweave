# Stage I 实现说明：合成机制发现、G3 可识别性与真实数据准入

> 状态：I-1 至 I-6 已实现并接入离线验收；本文只说明**已实现**的代码路径与仍然关闭的科学主张。设计动机、来源审计与逐项门禁见 [Stage I 设计稿](stage-i-discovery-and-data-admission.md)；路线图状态见 [路线图](../roadmap.md)。可执行实例见 [`notebooks/stage_i_mechanism_discovery.ipynb`](../../notebooks/stage_i_mechanism_discovery.ipynb)。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`）：

| 模块 | 公开对象 | 职责 |
|---|---|---|
| `cytoweave.stage_i_benchmark` | `generate_dataset`、`simulate_truth`、`truth_for_mechanism`、`main_design`、`n0_steady_state_design`、`n1_lumped_observable_design`、`load_fixture`；`BenchmarkDataset`、`BenchmarkDesign`、`BenchmarkTruth`、`TruthTrajectory`、`StageIFixture` | §2 合成隐藏反馈基准：声明真值、干预臂、采样网格、对数正态左删失观测、冻结夹具与摘要 |
| `cytoweave.stage_i_discovery` | `discover`、`discover_trials`、`compare_candidates`、`fit_candidate`；`DiscoveryReport`、`EdgeEvidence`、`CandidateFit`、`CandidateRank` | §3 候选集 M0–M3 有界多起点拟合、NLL/AIC/BIC 比较、冻结 holdout、零边界 LRT、逐边证据与拒绝 |
| `cytoweave.stage_i_identifiability` | `assess_identifiability`、`profile_likelihood`、`local_identifiability`、`bootstrap_profile_stability`；`IdentifiabilityReport`、`ProfileLikelihood`、`LocalIdentifiability`、`EquivalenceClass` | §4 G3 profile 区间、局部观测信息秩/零空间、N0/N1/N4 等价类与 gauge |
| `cytoweave.stage_i_design` | `search_designs`、`estimate_expected_information_gain`、`exact_design_information_gain`、`synthetic_exact_information_gain`；`DesignReport`、`DesignScore`、`DesignSearchConfig` | §7 仅仿真主动设计：嵌套 Monte Carlo EIG、精确有限 MI、抽象成本与零增益负对照 |
| `cytoweave.stage_i_admission` | `load_admission_manifest`、`evaluate_admission`、`assess_admission`；`G4AdmissionReport`、`G4Check`、`AdmissionManifest` | §6 G4 八项机器检查、`GO` 仅当全部 `PASS`、阻断项与补件路径 |
| `tools/verify/verify_stage_i_demo.py` | 离线确定性复核 | 重跑 benchmark→discovery→identifiability→design→admission 并输出 JSON/Markdown 与分类退出码 |
| `tests/fixtures/stage_i_synthetic/`、`tests/fixtures/stage_i_admission_synthetic/` | 固定字节夹具 | 合成基准（main/N0/N1）与 G4 自制清单（complete/partial/tampered/cross-context） |

根 `cytoweave.__all__` 已导出上述关键名；公共面快照测试为下界语义，额外导出不改变既有约定。

## 2. Readiness 矩阵（当前实现）

| 能力 | 状态 | 依据 |
|---|---|---|
| 合成基准生成 / `simulate_ready` | `true`（仅 `synthetic_only`） | 声明的 ODE、干预算子与观测核；不绑定任何真实数据 |
| 合成发现 / `fit_ready` | `true`（仅合成基准） | `DiscoveryReport.synthetic_only=True`、`real_data_allowed=False` |
| 合成可识别性 / `identify_ready` | `true`（仅合成基准） | profile/局部秩证据；不声称真实机制唯一性 |
| G4 真实数据准入 | `NO_GO` | 完整清单为自制 synthetic 夹具；PXD003660 必检项未满足 |
| 真实数据 `fit` / `identify` | `false` / `false` | 无真实数据绑定；G4 `NO_GO` 时下游门禁全部关闭 |
| 主动设计 | 仅仿真 | `scope=synthetic_active_design_simulation_only`，`real_experiment_executed=False` |

## 3. 合成恢复、可识别性与设计数值

固定 smoke（`standard` 网格、每臂每时点 4 重复、`sigma=0.05`、`n_starts=2/3` 同解；`tests/fixtures/stage_i_synthetic/manifest.json` 提供另一组 `sigma=0.15` 夹具）：

- **M1 真值恢复**：`RECOVERED_WITHIN_CANDIDATE_SET`、`edge_status=DISCOVERED`、边界 LRT Holm 校正 `p≈0`（浮点下溢）、holdout 对 null 的配对优势下界 `37.99 nats`；`gamma_hat=1.1951`（真值 1.2）、`k_AB=0.3654`（0.36）、`k_BC=0.2365`（0.24），BIC 选中 M1。
- **N3 负对照（M0/M2/M3）**：分别以 M0/M2/M3 生成 → `edge_status=ABSENT`，选中各自真值机制，无 `C⊣A` 假阳性；M2/M3 的方向错误只会指向其真实竞争方向。
- **N0/N1 拒答**：`discover` **不做任何候选拟合**即返回 `NOT_TESTABLE`，等价证书为 `analytic_observation_equivalence`（M1↔M4 稳态）与 `analytic_observable_degeneracy`（合并 A+B）；增加重复数无法解除。
- **G3 `gamma`**：profile 状态 `IDENTIFIABLE`，95% LR 区间 `[1.1596, 1.2289]` 闭合且含真值 1.2；局部观测信息秩 `3/3`、零空间维数 `0`、条件数约 `12.66`；N4 尺度 gauge 方向为 `(log_gamma, log_input_scale, log_response_scale)=(-1,+1,-1)`，`gamma` 单独不可识别、只报告尺度固定组合。
- **仅仿真主动设计**：13 个候选、12 个可行、1 个超预算（成本 147 > 60）；最佳 `u_cko_replicated` 的嵌套 MC EIG `0.5828 nats`；`u_cko_dense_b` 精确 EIG `0.2966` 与 MC 估计一致（差值 < 0.03）；先验退化时精确增益恰为 `0`；6 个声明零增益负对照（含合并 A+B 面板、vehicle-only、单时点/基线、B-drug）均 `≤ 0.02 nats`。

上述均为固定随机流与固定网格下的 smoke 数值，不代替 §2.3 的完整功效网格；完整功效报告留本地运行。

## 4. G4 真实数据 `NO_GO` 与 PXD003660 逐项缺口

2026-12-10 的元数据复审结论保持 **`NO_GO`**：首选候选 PXD003660（MCF-10A、24 h 饥饿后 EGF 0–80 s、TMT10 磷酸肽相对定量）具备同一细胞系与秒级物理时间，但必检证据未满足。该结论是**文档/元数据级决定**，本仓库没有授权本地文件，因此不运行真实 G4 报告、不做真实拟合或识别。

| G4 检查 | PXD003660 当前状态 | 缺口与可解锁材料 |
|---|---|---|
| `BYTES_LICENSE` | `NOT_TESTABLE` | 源字节/SHA 与逐文件许可范围待核；需本地授权文件、摘要与使用/派生/分发裁定 |
| `CONTEXT_NO_STITCH` | `NOT_TESTABLE` | 仅 study 级确认 MCF-10A，样本级 exact map 未锁；需 taxon、细胞系/系谱、培养批次表 |
| `TIME` | `NOT_TESTABLE` | 时间粒度充分但逐通道采样/处理时钟未绑定；需逐通道事件与处理时钟 |
| `INTERVENTION` | `NOT_TESTABLE` | EGF 有记录，抑制剂 target/efficacy 未核；需暴露、匹配对照、exact target map 与效能 |
| `REPLICATES` | `NOT_TESTABLE` | 多次实验已见但独立生物单位计数未验证；需生物/技术/plex 样本分配 |
| `CALIBRATION` | `FAIL` | 相对 TMT 缺少目标分析物覆盖范围内的外部定量锚，**足以单独阻断**；需内标、响应曲线或等价可溯源标定 |
| `PREREGISTER` | `FAIL` | 尚无冻结参数、硬约束、候选集、阈值与 holdout 的预注册 |
| `EVIDENCE` | `NOT_TESTABLE` | structure/kinetics/assay 三套独立摘要与逐行同上下文追溯未建立 |

synthetic 门禁分支由 `complete/`（8/8 `PASS` → `GO`）与 `partial/`、`tampered/`、`cross-context/`（分别缺证据、字节篡改、跨上下文 → `NO_GO`）验收；`GO` 也不会打开 `fit_ready`/`identify_ready`/`mechanism_claim_ready`。

## 5. 残余风险与仍关闭的主张

- 合成发现只对固定候选集 M0–M3 与声明设计成立；“恢复”不等于真实机制、因果方向或可迁移预测。
- smoke 网格不覆盖完整功效分层；标准格（每格 200 trial、Wilson 区间）需本地运行，阈值改动须新版本与独立种子。
- profile 区间是条件模型下的似然比区间，不是重复抽样覆盖证书；局部秩只说明声明坐标与设计下可识别。
- 主动设计 EIG 依赖声明的先验、参数网格与观测核；排序分辨率接近 0.02 nats 时只能并列，真实实验执行与设备控制未接线。
- G4 结论绑定当前元数据与日期；来源摘要、许可、校准或拆分变更触发重新准入，旧报告不可复用。
- 真实数据拟合/识别、全基因组边搜索、任意细胞拼接、伪时序速率估计、从相对读数导出通量与全局唯一机制声明全部保持关闭。

## 6. 验证命令

```bash
PYTHONPATH=src python3 tools/verify/verify_stage_i_demo.py --json /tmp/stage-i-demo.json --markdown /tmp/stage-i-demo.md
PYTHONPATH=src python3 tools/verify/verify_stage_i_admission.py
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/build_notebooks.py --check
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
```

`verify_stage_i_demo.py` 离线运行两次完整合成链路，校验 schema、夹具/API 来源漂移、M1 恢复与 M0/M2/M3 无假阳性、N0/N1 拒答、`gamma` profile 与局部秩、设计增益排序/零增益负对照、synthetic `GO` 与 partial/篡改/跨上下文 `NO_GO`、`synthetic_only`/`real_data_allowed` 标志与重放确定性，并以退出码区分 schema(1)、来源漂移(2)、恢复/拒答(3)、可识别性(4)、设计(5)、准入(6) 与重放(7) 失败。
