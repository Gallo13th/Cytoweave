# Stage J 实现说明：实测时间序列接入、机制恢复与数据准入

> 状态：J-1 至 J-6 已实现并接入离线验收；真实数据决策保持 **`NO_GO`**。设计动机、来源审计与逐项门禁见 [Stage J 设计稿](stage-j-real-data-recovery.md)；路线图状态见 [路线图](../roadmap.md)。可执行实例见 [`notebooks/stage_j_real_data_recovery.ipynb`](../../notebooks/stage_j_real_data_recovery.ipynb)。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`）：

| 模块 / 工具 | 公开对象 | 职责 |
|---|---|---|
| `cytoweave.stage_j_catalog` | `load_catalog_fixture`、`load_catalog_review`、`build_desk_review_report`、`render_report_json`、`render_report_markdown`、`validate_local_import`；`CatalogFixture`、`CatalogReview`、`DeskReviewReport`、`LocalImportLock`、`LocalImportReport` | §1/§4 元数据案头复审（八项固定 G4 阻断项、`NO_GO`、`g4_evaluated=false`）与 `import-local` 字节/摘要校验 |
| `cytoweave.stage_j_adapter` | `StageJAdapter.inspect / normalize / build_admission / bind`；`StageJInventory`、`NormalizedBundle`、`AdmissionManifestPath`、`BoundProblem`、`ReviewedRequest`、`StageJPreregistration` | §2.1 只读字节盘点、六张规范表严格归一化、生成并校验 Stage I v1 清单与 J 扩展 sidecar、仅在重新验证后才绑定 |
| `cytoweave.stage_j_gate` | `evaluate_stage_j_gate`、`numeric_entry`；`StageJGateReport`、`StageJNumericEntry`、`StageJCheck`、`StageJStartReceipt` | §4 Stage I G4 + 五项 J 检查（校准、面板/窗口、混杂、拆分泄漏、预注册回执）；`GO` 才开受控数值入口 |
| `cytoweave.stage_j_model` | `load_synthetic_panel`、`check_fixture`、`simulate_states`、`simulate_truth_trajectory`、`readout_log_likelihood`；`SyntheticPanel`、`ObservationRow` | J-3 合成 MCF-10A 面板：6 臂、2 网格、3 生物块、声明测量模型与确定性夹具 |
| `cytoweave.stage_j_recovery` | `run_synthetic_recovery`、`run_truth_control`、`recover_dataset`、`assess_synthetic_fit_readiness`、`require_real_data_entry`、`attempt_real_data_recovery`；`RecoveryReport`、`EdgeClaim`、`G3Assessment`、`RecoveryConfig` | J-4 受约束多起点拟合、BIC/AIC、边界 LRT、冻结 holdout、G3 profile/局部秩、真值/结构负对照与真实入口关闭 |
| `cytoweave.stage_j_design` | `run_synthetic_design_report`、`estimate_expected_information_gain`、`j_design`、`j_design_cost`、`j_mechanism_models`；`JDesignReport`、`JPriorConfig`、`JCostBreakdown` | J-5 仅仿真主动设计：嵌套 Monte Carlo EIG、成本/Pareto、零增益对照、排序稳定性与关闭的执行/采购接口 |
| `tools/data/stage_j_acquire.py` | `report --offline`、`probe --allow-network`、`import-local` | J-1 受控接收 CLI；默认离线，`probe` 需显式联网 opt-in，`import-local` 绝不下载或复制 |
| `tools/verify/verify_stage_j_demo.py` | `--offline --check-no-go --synthetic-smoke` | J-6 集成复核：J-1→J-2→J-3→J-4→J-5 全链路、边界/重放与分类退出码 |
| `tests/fixtures/stage_j_catalog/`、`tests/fixtures/stage_j_synthetic/` | 固定字节夹具 | 元数据投影（无真实字节）与合成面板（7 个文件、1224 行、270 样本） |

## 2. Readiness 矩阵（当前实现）

| 能力 | 状态 | 依据 |
|---|---|---|
| J-1 案头复审 | `NO_GO`，`g4_evaluated=false` | 八项阻断项均为 `MISSING`/`UNVERIFIED`/`INADEQUATE`；未构造 G4 报告或证据摘要 |
| J-2 合成准入闸门 | `GO`（仅自制 synthetic bundle） | Stage I 八项 G4 `PASS` + 五项 J 检查 `PASS`；`fit_ready`/`identify_ready` 仍 `False` |
| J-3 合成面板生成 | `true`（仅 `synthetic_only`） | 固定种子、字节级重建通过；不绑定任何真实数据 |
| J-4 合成恢复 / 可识别性 | `true`（仅合成面板） | `RecoveryReport.real_data=False`、`real_data_path_closed=True` |
| J-5 主动设计 | 仅仿真 | `synthetic_surrogate=True`；`real_experiment_executed`、`device_connected`、`procurement_interface_available` 均 `False` |
| G4 真实数据准入 | `NO_GO` | PXD003660 必检项未满足；无授权本地字节 |
| 真实数据 `fit` / `identify` | `false` / `false` | 真实入口在任何编译/模拟/似然/拟合/profile 调用前拒绝 |

## 3. 合成恢复与设计数值（固定 smoke）

- **J-3 夹具**：7 个文件、1224 观测行、270 样本、6 臂、2 网格、3 生物块、每臂每时点 3 重复；292 行左删失、49 行缺失、0 行饱和；根种子 `72901`，`check_fixture` 字节级重建 `ok`。
- **J-4 J-M1 真值**：`SUPPORTED_WITHIN_REGISTERED_CANDIDATES`；BIC 选中 `J-M1`（`-857.593`，`J-M0` 为 `-826.023`）；边界 LRT Holm `p=1.35e-09`（`J-M2`/`J-M3` 为 `0.329`）；`gamma_hat=1.5643`（声明真值 `1.6`），95% profile `[0.7830, 2.6580]` 闭合、不含零且 `IDENTIFIABLE`；配对 holdout 优势下界 `0.020678 nats` ≥ 登记阈值 `0.02`。
- **J-4 对照**：`J-M0` 无反馈真值与 `J-M2`/`J-M3` 错误结构真值均为 `ABSENT` 且选中各自生成机制；`J-N0`/`J-N1`/`J-N4` 结构负对照 `NOT_TESTABLE` 且五类数值调用计数全为 0；未冻结预注册在 G0 被拒且零数值调用。
- **J-5 设计**：14 个候选（12 可行、2 超预算、4 未授权拒绝）；最佳 `u_min_rABC_rep1` EIG `1.2091 nats`（MC SE `0.0394`，熵上界 `1.3863`）；先验塌缩 EIG `0.0`，近等价机制对 `7.98e-05 nats`，vehicle-only/baseline-only 恰为 `0` 且 `NOT_DISCRIMINATING`；独立种子 top-k overlap `2`、Spearman `0.881`。
- **J-2 闸门**：自制合成 bundle 的 Stage I G4 `8/8 PASS → GO`，五项 J 检查全 `PASS → GO`；缺启动回执时 `NO_GO`（`J_PREREGISTER_RECEIPT`），五个数值动作全部被拒且实际执行 0 次。

## 4. G4 `NO_GO`、PXD003660 状态与 local-only 路径

PXD003660（MCF-10A、24 h 饥饿后 EGF 0–80 s、TMT10 磷酸肽相对定量）仍是**元数据级 `NO_GO`**，八项固定状态为：`BYTES_LICENSE=UNVERIFIED`、`CONTEXT_NO_STITCH=MISSING`、`TIME=MISSING`、`INTERVENTION=UNVERIFIED`、`REPLICATES=UNVERIFIED`、`CALIBRATION=INADEQUATE`、`PREREGISTER=MISSING`、`EVIDENCE=MISSING`。其中 `CALIBRATION`（相对 TMT 缺目标分析物范围内的外部定量锚）足以单独阻断；本仓库没有授权本地文件，因此不运行真实 G4、不做真实拟合或识别。

真实资产默认留在仓外目录 `CYTOWEAVE_STAGE_J_DATA`，仓库只保存自制合成夹具与经许可的元数据投影；Notebook 与报告不嵌入真实数据或本地绝对路径。获取授权本地包后，先经 `tools/data/stage_j_acquire.py import-local --root <dir> --lock <lock.json>` 校验字节、SHA-256、路径逃逸与逐文件许可范围，再由 `StageJAdapter` 归一化；分发状态默认 `local_only`，只有逐输入许可与衍生裁定通过后才另审可再发的最小夹具。

## 5. 残余风险与仍关闭的主张

- J-4 的“支持”只在登记候选集 `J-M0–J-M3` 与声明观测模型内成立；profile 是条件似然区间而非重复抽样覆盖证书；局部满秩不等于全局唯一识别，合成恢复不等于真实机制或可迁移预测。
- J-5 的 EIG 依赖声明先验、参数网格、观测核与抽象成本模型；排序分辨率接近 `0.02 nats` 时只能并列，真实实验执行、设备控制与采购接口从未接线。
- G4 结论绑定当前元数据、日期与摘要；来源字节、许可、校准、拆分或预注册变更会触发重新准入，旧报告不可复用；`GO` 只开单一已审请求的受控数值入口。
- 真实数据拟合/识别、全磷酸组因果网络、跨细胞系/跨项目拼接、绝对速率无锚估计、临床解释与真实实验执行全部保持关闭。

## 6. 验证命令

```bash
PYTHONPATH=src python3 tools/verify/verify_stage_j_demo.py --offline --check-no-go --synthetic-smoke \
  --json /tmp/stage-j-demo.json --markdown /tmp/stage-j-demo.md
PYTHONPATH=src python3 tools/verify/verify_stage_j_recovery.py --synthetic-smoke
PYTHONPATH=src python3 tools/verify/verify_stage_j_design.py --synthetic-smoke
PYTHONPATH=src python3 tools/data/stage_j_acquire.py report --offline tests/fixtures/stage_j_catalog
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/build_notebooks.py --check
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
```

`verify_stage_j_demo.py` 离线重跑 J-1→J-5 全链路并两次重放，校验：J-1 `NO_GO`/`g4_evaluated=false` 与关闭门禁；J-2 合成 `GO`/缺回执 `NO_GO` 且拒绝路径零数值调用；J-3 夹具字节确定性；J-4 `J-M1` 支持、`gamma` profile/CI、`J-M0/M2/M3` 无假阳性与结构负对照拒答；J-5 排序/零增益负对照；真实 PXD003660 `NO_GO` 与真实 `fit`/`identify` 关闭；并以退出码区分 schema(2)、catalog(3)、recovery(4)、design(5)、gate(6) 与 boundary/重放(7) 失败。
