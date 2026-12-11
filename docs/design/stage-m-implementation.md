# Stage M 实现说明：部分组学细胞状态、留出药物响应预测与预注册主张复核

> 状态：M-1 至 M-4 模块已实现，M-5 离线集成 verifier、执行版 Notebook、CI 与根导出已接入；仓库只提交自制合成夹具与元数据，真实 DepMap/CCLE/PRISM 全量矩阵一律 local-only。设计动机、来源核验、预注册主张与逐项门禁见 [Stage M 设计稿](stage-m-cell-state-multiomics.md)；可执行实例见 [`notebooks/stage_m_cell_state.ipynb`](../../notebooks/stage_m_cell_state.ipynb)。本文记录 M-1..M-5 的实现、合成夹具结果与 M-5 离线验收。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`；与既有阶段重名或跨模块重名的通用对象以 `StageM*` / `stage_m_*` / `STAGE_M_*` 别名导出，如 `StageMValidationReport`、`stage_m_data_digest`、`STAGE_M_NETWORK_ACCESS`，不静默覆盖既有根导出）：

| 模块 / 工具 | 公开对象 | 职责 |
|---|---|---|
| `tools/data/stage_m_sources.py` | `check_fixture`、`check_declared`、`check_lock_file`、`validate_source_lock`、`validate_claim_table`、`run_check`、`run_probe`、`run_download`、`run_build_lock` | M-1 严格 source-lock/claim-table schema v1、确定性离线核查、显式 opt-in 的元数据 probe/下载/本地重钉；默认不联网、不写数据 |
| `cytoweave.stage_m_data` | `load_dataset`、`coverage_report`、`build_views`、`group_splits`、`check_split_leakage`、`write_synthetic_fixture`；`MultiOmicsDataset`、`FeatureViews`、`SplitPlan`、`CoverageReport` | M-2 对齐/缺失语义、设计 §4 五视图、按细胞系分组并按组织分层切分；仅合成夹具或仓外锁定本地目录 |
| `cytoweave.stage_m_model` | `train_model`、`predict`、`predict_holdout`、`check_model_leakage`、`evaluate_holdout`、`ablate_views`、`run_stage_m_model`；`CellStateModel`、`StageMRunReport` | M-3 训练折内 PCA/ridge 细胞状态、逐药头、留出指标/校准/bootstrap、四基线 + 逐药均值、五视图消融 |
| `cytoweave.stage_m_validation` | `run_synthetic_validation`、`run_validation`、`run_local_validation`、`fit_partial_data`、`build_partial_recovery`、`resolve_claim_drug`、`map_claim_alteration`；`ValidationReport`、`ClaimResult` | M-4 冻结主张判定、样本/缺失与组织混杂报告、四类负对照、部分数据恢复（独立标签）、claim review 门禁 |
| `tools/verify/verify_stage_m_demo.py` | `--offline --synthetic-smoke`、`--json`、`--markdown` | M-5 离线确定性集成复核（M-1→M-4 + 重放 + 边界），分类退出码 |

## 2. Readiness 矩阵（当前实现）

| 能力 | 状态 | 依据 |
|---|---|---|
| M-1 离线 source lock（合成夹具） | `ok` | 7 个受管成员逐字节重放；lock SHA-256 `803045b9…`；20 个 unverified 字段显式登记 |
| M-1 预注册主张表 | `frozen` | 7 条 claim、5 敏感/1 抵抗/1 混杂；6 条未 review；2 处 PMID 修正被标记 |
| M-2 合成夹具加载/对齐/视图/切分 | `ok` | 24 细胞系 × 6 组织 × 7 谱系；5 视图；留出 18/6，6 组织各 1 系，泄漏 0 行 |
| M-3 `predict_ready` | 仅声明留出细胞系可 `true` | 预测范围限 `declared_cell_line_grouped_holdout`；训练侧/未声明细胞系只作诊断 |
| M-3 `mechanism/causal/absolute` | `false` / `false` / `false` | 6 条禁用主张（含 `absolute_ic50`、`prospective_validation`）恒在 |
| M-4 `validation_ready`（合成） | `true` | 合成夹具上完整判定 + 负对照通过；`real_data=false`、`network_used=false` |
| M-4 `validation_ready`（真实本地） | `false`（report-only） | `run_local_validation` 需显式许可确认与仓外字节锁定，且从不宣称 validation ready |
| 真实 DepMap/PRISM 读取 | `closed` | 仓库内目录或缺失目录均以 `E-SCHEMA-001`/`E-REF-001` 拒绝；全量矩阵 local-only |

## 3. 合成夹具结果（M-3 / M-4，CI 可复现）

- **M-3 留出模型**（`combined`，训练 18 系 → 留出 6 系、32 个已观测响应行）：RMSE **0.508**、MAE **0.358**、Pearson 0.508、Spearman **0.542**、校准斜率 **0.962**；分组细胞系 bootstrap 区间 RMSE [0.332, 0.709]、Spearman [0.314, 0.706]；0.95 预测区间覆盖率 0.875；二分类头 AUROC 0.623、AUPRC 0.687（患病率基线 0.562）。
- **基线对照**（同一留出行）：全局均值 0.584、组织均值 0.455、仅组织 0.457、随机 0.934、逐药均值 0.584；模型优于全局均值与随机基线，但**不优于组织均值/仅组织基线**，故不声明 `combined` 的优势。
- **部分数据消融**：`rna` 0.567、`mutation` **0.301**、`cn` 0.587、`combined` 0.508、`tissue_baseline` **0.297**。`mutation` 与 `tissue_baseline` 在本夹具上更强，说明该合成信号的药物响应主要由 driver 突变与组织谱系承载；这是夹具设计事实，不是真实数据结论。
- **M-4 判定**：`M-C01`（BRAF V600E → dabrafenib）、`M-C04`（ERBB2 扩增 → lapatinib）、`M-C05`（KRAS → trametinib 抵抗）为 `SUPPORTED`；`M-C03`（EGFR → erlotinib）因 2 个改变样本 `NOT_TESTABLE`；`M-C02`（未 review）与 `M-C06`（ALK 融合未映射）为 `UNADJUDICATED`；`M-C07` 组织混杂 claim 为 `SUPPORTED`。
- **负对照**：打乱响应、随机基因集、突变置换、仅组织基线四项全部通过，假支持数均不超过声明的二项零假设允许值。
- **部分数据恢复**：单独标注 `RECOVERED_FROM_PARTIAL_DATA`，M-C01 由 `mutation`/`combined` 恢复、M-C04 由 `cn` 恢复、M-C05 由 `mutation`/`combined` 恢复；M-C03 在各视图保持 `NOT_TESTABLE`。
- **M-5 验收**：`verify_stage_m_demo.py --offline --synthetic-smoke` 执行 **17 项**检查并退出 `0`；Notebook 13 个代码单元、4 个 PNG、无执行错误。

## 4. 真实数据边界与未解决的下载 URL

- 真实 DepMap Public 19Q4 v3（6,759,579,658 B）与 PRISM Repurposing 19Q4 v4（1,010,555,140 B）为 CC BY 4.0，但**全量矩阵 local-only、不入库**；仓库只提交来源锁、合成样本与构造代码。
- 提交的 fixture 锁中 5 个真实来源的 `download_urls` 为空：fixture 模式不联网、也没有把可变 portal URL 解析成固定下载地址。真实获取只能走显式 opt-in 的 `--probe`/`--download`（只写仓外目录）与随后的 `--build-lock` 本地再钉定；在这些步骤完成前，逐文件字节与 SHA-256 保持 `unverified`，不得把声明值当作已验证字节。
- **CCLE RPPA（899 × 214）一期排除**：其许可不随 DepMap/CCLE 主资源继承，锁中记为 `excluded=true`、`license.status=unverified`，`rppa_license_not_inherited=true`；文件级许可/字节/SHA 核验通过前不得作为视图加入（设计 §2/M-6）。
- 药物名与 PRISM 覆盖未在真实数据上核验；目标药物缺席时标 `UNADJUDICATED`，不得替换为“相近药”。文献主张不得作为训练标签，训练标签只有 PRISM 相对响应。

## 5. 残余风险与仍关闭的主张

- **合成夹具不可外推**：24 系、6 药、34 基因的规模只用于契约与流程验收；RMSE 0.508 等数值不是真实药物响应性能，bootstrap 区间较宽本身已说明小样本不确定性。
- **真实数据未运行**：真实 DepMap/PRISM 的准入、逐文件摘要、PRISM 化合物映射与组织混杂均未在真实字节上验证；真实路线仍为 report-only 且 `validation_ready=false`。
- **主张需人工复核**：7 条 claim 中 6 条仍 `unverified`，claim review 门禁会把未复核 claim 判为 `UNADJUDICATED`；两处 PMID（15118113、23714689）已改为核验后的替代引用，最终审阅人仍需签字。
- **混杂与基线**：组织/谱系混杂必须显式报告；本合成夹具上 `tissue_baseline` 与 `mutation` 视图已强于 `combined`，任何“联合视图更好”的说法都不成立。
- **无因果/临床/前瞻/绝对主张**：所有结果均为**回顾性预测与预注册关联复核**；`causal_ready`/`mechanism_ready`/`absolute_ready` 恒 `false`，不输出绝对 IC50、临床效用或前瞻验证结论。RPPA/蛋白组（M-6）、代谢组与扰动时序仍暂缓。

## 6. 验证命令

```bash
python3 tools/data/stage_m_sources.py --check --offline --fixture
PYTHONPATH=src python3 tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke \
  --json /tmp/stage-m-demo.json --markdown /tmp/stage-m-demo.md
PYTHONPATH=src python3 -m pytest tests/test_stage_m_*.py -q
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/build_notebooks.py --check
python3 tools/verify/check_docs_links.py
```

## 7. 真实数据补录（2026-12-11）

图形式 figshare/DepMap 下载被 WAF 阻断后，改用公开的 Zenodo **24386492** benchmark（CC BY 4.0；PRISM 19Q4 + DepMap 24Q4）：376 细胞系 × 544 药物、139,950 训练对 / 50,900 held-out 对（new_lineage/new_mechanism/new_both）、1,766 细胞特征 + 1,276 药物特征，自带 6 条文献 biomarker 关系。真实结果：

- Ridge 留出 RMSE **0.1754**、Spearman **0.3976**；expression-only 0.1752，mutation-only 0.1808；药物均值基线 0.1749、细胞均值 0.1892，**模型未超过药物均值**。
- 文献关系：BRAF→RAF/MEK、KRAS/NRAS→MEK 的观测方向与文献一致且 95% CI 排除 0；模型预测方向**未恢复**。SLFN11/PIK3CA/RB1 在验证子集中 `NOT_TESTABLE`；打乱标签负对照无 SUPPORTED。
- 结论：真实验证是**数据关联可复现、部分组学模型推导未通过**；不声称因果/临床/前瞻。完整报告见 [Stage M 真实报告](../reports/stage-m-real-prism-validation.md)，Notebook 见 [`notebooks/stage_m_real_validation.ipynb`](../../notebooks/stage_m_real_validation.ipynb)。
