# Stage K 实现说明：相对观测准入、隐藏边遮蔽与合成回顾发现

> 状态：K-1 至 K-4 与 K-6 已实现并接入离线验收；K-5（仅仿真主动设计）为可选项，本发行版未实现。真实 EV2 为公开发表数据（CC0/CC BY），本发行版未在 CI/仓库中运行真实 G4，真实准入因此记为 **`NO_GO`**（`g4_evaluated=false`），并非许可障碍。设计动机、来源审计与逐项门禁见 [Stage K 设计稿](stage-k-relative-data-discovery.md)；路线图状态见 [路线图](../roadmap.md)。可执行实例见 [`notebooks/stage_k_relative_discovery.ipynb`](../../notebooks/stage_k_relative_discovery.ipynb)。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`；与 Stage J 同名的通用对象以 `StageK*` / `relative*` / `stage_k_*` 别名导出，避免静默覆盖）：

| 模块 / 工具 | 公开对象 | 职责 |
|---|---|---|
| `cytoweave.stage_k_data` | `check_synthetic`、`build_synthetic_products`、`build_products`、`build_sample_map`、`rebuild_local`、`write_outputs`、`verify_evidence_file`、`require_license_ack`；`Panel`、`SampleMap`、`PanelObservationRow`、`AggregatedEvidence`、`BuiltDataset`、`LocalRebuildReport` | §1.1 可重放接收：样本键、肽段→位点聚合、缺失/删失语义、匹配 untreated 的 log2 相对基线、逐文件 SHA-256 与确定性重建；本地 EV2 模式要求路径/字节/SHA/CC0 确认 |
| `cytoweave.stage_k_gate` | `load_admission_inputs`、`evaluate_relative_admission`、`relative_numeric_entry`；`RelativeAdmissionReport`、`RelativeCheck`、`CalibrationSubcheck`、`RelativeProducts`、`StageKNumericEntry`、`StageKNetworkContext` | §2/§2.1 八项 G4 原序检查 + `CALIBRATION=RELATIVE_ONLY` 四子项；`GO` 只开单一受审请求的 `relative_fit_ready` 与受控数值入口 |
| `cytoweave.stage_k_model` | `training_view`、`evaluation_lock`、`load_hidden_truth`、`validation_edges`、`hidden_edge`、`edge_table_tsv`、`check_relative_network_fixture`；`TrainingView`、`EvaluationLock`、`ValidationEdge`、`RelativeObservation` | §3/§3.1 不完整 EGFR 有效池网络、九个拟合结构、E01–E09 有向带符号边表、E05 训练视图遮蔽与评估锁、固定种子合成基准 |
| `cytoweave.stage_k_recovery` | `run_default_synthetic_recovery`、`run_relative_recovery`、`run_exploratory_recovery`、`analyse_dataset`；`SyntheticRecoveryReport`、`HiddenEdgeClaim`、`EdgeScorecard`、`BenchmarkVerdict`、`ExploratoryReport`、`StageKRecoveryConfig` | §4 多起点拟合、BIC/AIC、边界 LRT、`gamma` profile、冻结留出、有向带符号评分与拒答、预准入探索性诊断 |
| `tools/data/stage_k_rebuild.py` | `--check --synthetic`、本地 `--evidence` 模式 | K-1 离线逐字节复核 CLI 与 local-only 重建入口 |
| `tools/verify/verify_stage_k_recovery.py` | `--synthetic-smoke` | K-4 专项复核（恢复/拒答/评分卡/重放/边界） |
| `tools/verify/verify_stage_k_demo.py` | `--offline --check-no-go --synthetic-smoke` | K-6 全链路离线复核，JSON+Markdown、分类退出码 |

## 2. Readiness 矩阵（当前实现）

| 能力 | 状态 | 依据 |
|---|---|---|
| K-1 合成重建 | `ok`（仅自制 CC0 夹具） | 11 个成员逐字节一致；篡改/未声明成员被拒；CLI 退出 `0` |
| K-2 相对准入 | `GO`（仅自制合成证据） | 8/8 检查 `PASS`，`CALIBRATION=RELATIVE_ONLY` 4/4 子项 `PASS`；`fit_ready`/`identify_ready` 仍 `False` |
| K-3 网络与遮蔽 | `true`（仅合成） | 7 个夹具成员一致；E01–E09 边表；训练视图仅遮蔽 `E05`（12 个字段）；无锁不能加载真值 |
| K-4 合成发现/评分 | `true`（仅合成基准） | `RECOVERED`、对照/拒答、评分卡与摘要重放均固定 |
| 真实 EV2 准入 | `NO_GO`（未评估） | 公开发表数据、许可可用；本发行版未在 CI/仓库运行真实 G4，`g4_evaluated=false` |
| 真实数据 `fit`/`identify` | `false` / `false` | 数值入口仅在相对 `GO` 打开，真实路径在任何编译/拟合前拒绝 |

## 3. 合成结果（固定 smoke）

- **K-1**：30 个样本 × 9 个面板位点 = 270 个面板单元；观测 264、`missing_unknown` 6、删失未插补 0；相对观测 260、基线缺失 4；位点×样本单元 330；肽段行 419（接受 pY 389、排除非 pY 30）、排除账本 5 行；数据集摘要 `a0dc3807…`，面板摘要 `9be3bf3c…`。
- **K-2**：合成证据相对 `GO`（八项检查全 `PASS`）；移除启动回执 → `NO_GO`（阻断项 `PREREGISTER`），数值入口抛错且五类调用计数全 0；`relative_fit_ready=True`、`relative_edge_claim_ready=False`、`fit_ready=identify_ready=False`。
- **K-3**：9 条边（4 条公开骨架、1 条隐藏 `E05`、2 条竞争边等）、12 条带符号有向记录、8 个候选、9 个拟合结构、9 个位点（必需 5、条件必需 3、辅助 1）；`E05` 方向 `source_to_target`、符号 `-`，训练视图遮蔽 12 个字段，评估锁 `dce70aa1…`，隐藏真值下游结构 `K-M2`。
- **K-4**：`E05` 以声明等价类 `{K-M2, K-M7.MEK, K-M7.TERM}` 判为 `RECOVERED`，精确分子节点不虚构；选中最优结构 `K-M7.TERM`，反馈系数 `27.0607`，边界 LRT Holm `p=3.67e-07`，95% profile `[10.3592, 64.9328]`（闭合、不含零）；留出下界 `0.024969`（重复）与 `0.366740`（15 min）nats 均 ≥ 阈值 `0.02`；9/9 拟合数值收敛。
- **K-4 对照与拒答**：`BK-NO-FEEDBACK`/`BK-EQUIVALENT-UNOBSERVED` 判 `ABSTAIN`；反方向 `WRONG_DIRECTION`、错号 `WRONG_SIGN` 均不计真阳性；`N0` 合并末端仍 `PASS`、`N1` 移除末端 `NOT_TESTABLE`；评分卡 `TP=1, TN=3, FP=0, FN=0`，precision/recall/coverage 均 `1.0`，1 次方向错误 + 1 次符号错误，骨架 `E01–E04` 只记硬编码回放。
- **K-6**：`verify_stage_k_demo.py` 29 项检查全 `PASS`（schema 4、K-1 4、K-2 5、K-3 4、K-4 4、boundary 4、no-GO 4），两次缩减运行摘要逐字节重放；无网络导入、无运行时连接尝试、报告无真实数据标记/本地路径/URL。

## 4. 真实 EV2 的 local-only 状态与探索性路线声明

真实 EV2（PRIDE [PXD062515](https://www.ebi.ac.uk/pride/archive/projects/PXD062515)，数据集 CC0 1.0；Chang 等，*EMBO Journal* 2026，[doi:10.1038/s44318-026-00843-8](https://doi.org/10.1038/s44318-026-00843-8)，文章 CC BY 4.0）的完整转换结果、原始谱与实测拟合产物一律 `local_only`，仓库只提交自制合成夹具与元数据投影，不含真实强度字节。真实路径要求显式 `--evidence`、调用者钉定的 SHA-256 与字节数、文件层许可核验及 `--ack-license CC0-1.0`；输出目录不得位于仓库内。当前仓库/CI 不包含完整 EV2 字节，因此**不运行真实 G4、不做真实 `fit`/`identify`**；这是发行版范围与可复现性选择，不是数据许可限制。真实准入记为 `NO_GO`、`g4_evaluated=false`。

`run_exploratory_recovery` 是**预准入的探索性诊断**：显式确认令牌后只在声明参照响应尺度下给出相对候选排序与 profile 点估计，报告 `claim_scope=EXPLORATORY_RELATIVE_ONLY`，`go_claim`、`admission_evaluated`、`absolute_claims`、`concentration_estimable`、`causal_claims`、`hidden_truth_used` 恒为 `False`，且不联网、不写数据、不保留强度。它不能回填为 `GO`，也不能作为绝对标定或真实机制结论；未通过线性范围 QC 的必需位点必须保持 `NO_GO`。

## 5. 残余风险与仍关闭的主张

- 合成 `RECOVERED` 只在登记候选族 `K-M0…K-M7`、声明观测模型与固定种子的合成基准内成立；`E05` 的等价类意味着 ERK⊣RAF1、有效 RAF 抑制与末端去磷酸化不可区分，不能据此声称分子级反馈。
- `gamma`/系数与 profile 是条件似然区间，不是重复抽样覆盖证书；局部满秩不等于全局唯一识别；合成恢复不等于真实机制或可迁移预测。
- 相对响应尺度混合蛋白量、磷酸化变化与测量误差；未调整总蛋白时禁止声称占有率、位点化学计量或蛋白量已控制。
- 真实 EV2 的逐输入线性证据、文件层许可/署名与预注册仍需人工裁定；来源、面板、拆分或回执变更都会使旧记录失效。
- 绝对浓度/速率、催化/降解通量、全网络因果发现、跨研究/跨细胞系拼接、真实实验执行与 K-5 外推全部保持关闭。

## 6. 验证命令

```bash
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_stage_k_*.py'
PYTHONPATH=src python3 tools/verify/verify_stage_k_recovery.py --synthetic-smoke
PYTHONPATH=src python3 tools/verify/verify_stage_k_demo.py --offline --check-no-go --synthetic-smoke \
  --json /tmp/stage-k-demo.json --markdown /tmp/stage-k-demo.md
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/build_notebooks.py --check
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
```

`verify_stage_k_demo.py` 离线重放 K-1→K-4 全链路与两次缩减运行，校验：K-1 字节确定性与篡改拒绝；K-2 合成相对 `GO` / 缺回执 `NO_GO` / 零数值调用；K-3 边表与 E05 训练视图遮蔽、无锁真值拒绝；K-4 等价类恢复、对照/拒答、评分卡与摘要重放；真实 EV2 `NO_GO` 与探索性 `EXPLORATORY_RELATIVE_ONLY` 边界；并以退出码区分 schema(2)、K-1(3)、K-2(4)、K-3(5)、K-4(6)、boundary(7) 与 no-GO(8) 失败。
