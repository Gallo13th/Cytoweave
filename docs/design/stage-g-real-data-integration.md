# Stage G 真实数据观测分析规范：按蚊代谢组 + 独立果蝇 Rhea 结构证据

> 本文描述 `src/cytoweave/stage_g_real_data.py` 的实现与验收边界。
>
> **结论先行：** 数据 DOI `10.1371/journal.pbio.3002960` 是 **Anopheles gambiae（按蚊，NCBI taxon 7165）胚胎的 dsGFP 对照样本**，不是果蝇。本文的 Rhea/UniProt 结构侧是独立的 ***Drosophila melanogaster*（果蝇，taxon 7227）** 证据。两者属于不同物种：该模块完成的是**真实观测层的本地接入、身份映射与如实报告**，不是跨物种绑定，也不是拟合、推断或机制识别。按蚊数据与果蝇 Rhea 切片的绑定按 `E-CONTEXT-001` 被拒绝，`integration_decision = NO_GO`、`integration_blockers = ("cross_taxon_binding",)`；观测分析的 readiness 为 `observation_analysis_ready=True`、`observation_binding_ready=False`、`simulation_ready = fit_ready = identify_ready = False`。
>
> **Provenance / 修正说明：** 本模块早期版本曾把该数据上下文误标为果蝇并据此完成绑定。该行为已被修正并标记为 superseded；现行实现不再声称数据是果蝇，不再要求“同物种 taxon 一致”，也不把独立的果蝇结构证据当作按蚊数据的验证。历史误标不构成本阶段的验收依据。

## 1. 目标与范围

Stage G1 已给出固定 Rhea 2026_04 的四状态嘧啶切片（结构侧是果蝇证据）：

| G1 状态 | Rhea 分析物标签 | ChEBI |
|---|---|---|
| `UMP` | `UMP` | `CHEBI:57865` |
| `UDP` | `UDP` | `CHEBI:58223` |
| `UTP` | `UTP` | `CHEBI:46398` |
| `UDP_glucose` | `UDP- glucose` | `CHEBI:58885` |

`stage_g_real_data.py` 把仓库内已固定的 PLOS Biology 按蚊 LC-MS 峰面积表（6 h / 24 h / 38 h 三个独立横截面样本）接入**观测分析层**：

1. 复用 G1 的 Rhea 快照摘要、projection 摘要与实体映射摘要，不复制来源常量；
2. 通过 Stage-F1 强度适配器校验数据 manifest 字节、完整来源文件摘要与 `intensities.tsv` 字节；
3. 建立**精确、版本化**的“源分析物 → ChEBI → G1 限定状态 ID”**身份映射**（只用于观测/身份记录，不绑定模型）；
4. 显式列出切片之外的 4 个实测分析物，绝不静默丢弃；
5. 保留源样本 ID、物理时间标签与单位，写出确定性观测 NPZ；
6. 输出确定性的观测分析门禁报告（JSON / Markdown），其中分别记录数据物种（Anopheles gambiae, 7165）与结构物种（Drosophila melanogaster, 7227）；
7. 如实给出 `NO_GO` 集成决策与 `cross_taxon_binding` 阻断项，而不是把跨物种绑定包装成成功。

明确不做：跨物种绑定、模拟、拟合、参数估计、profile likelihood、可识别性、机制或因果声明、处理效应分析（本子集只有 dsGFP 对照，没有 dsTL2 处理比较）。`response_scale` 与 `sigma` 只作为**声明假设**记录，不是估计值。整个模块不调用 `cytoweave.fit`、`cytoweave.simulate` 或任何求解器。

**两个入口的语义必须区分：**

- `build_stage_g_real_data_observation(...)` → `StageGRealDataObservationAnalysis`：观测层分析入口；写确定性观测 NPZ，记录身份映射与门禁，**从不绑定**。
- `build_stage_g_real_data_integration(...)`：模型绑定入口；在**任何绑定之前**按 `E-CONTEXT-001` 硬拒绝跨物种（data taxon `7165` ≠ structure taxon `7227`）。该拒绝是本数据源的预期行为，不是 CLI 失败。

## 2. 固定来源与字节坐标

| 角色 | 固定标识 | 摘要 |
|---|---|---|
| Rhea 结构（果蝇证据） | release `2026_04`，reaction `RHEA:19890` / `RHEA:24401` / `RHEA:25099`，taxon `7227` | `71bcbe8b6aca12ac4d6a8596251dcfecfb02061d4070acfc030ef6196e70c000` |
| Rhea projection（果蝇证据） | 果蝇 taxon `7227`，4 个精确映射分析物 | `90e3c0b58ab2ea4a02fa62e499c6b8fa3d8027757315d84f723ac8ddcedecb62` |
| Rhea 实体映射（果蝇证据） | `rhea_pyrimidine_buffered` + Rhea 标签 / ChEBI | `243285c66703289f456d3abb9b015dd6b6e33514295728fd02d3b1177003895e` |
| 数据 manifest | `plos-biology-3002960-metabolome-time-subset`，**Anopheles gambiae（taxon 7165），dsGFP control**，CC BY 4.0 | `ca6d5743abd0200b25c3a1c30a3c6d3d04a9bb908259a33812645d2a67d5313a`（`snapshot.json` 字节 SHA-256） |
| 完整来源文件 | `plos_biology_s009.xlsx`（不入库） | `3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5` |
| 入库子集 | `intensities.tsv` | `84c3781f7b5789e6fcde9f6c58aca20ffdc45c273218192716624ab73dce0725` |
| 观测 NPZ | 确定性写出（固定 zip 时间戳与条目顺序） | `ef17e166ca1e10cc8ba86b1f476f35a5400b9df101e6d9fc5871e2c047546b2d` |

Rhea 侧摘要直接来自 `cytoweave.stage_g_rhea`（`G1_SNAPSHOT_DIGEST`、`load_g1_rhea_projection`、`g1_assembly`），因此路径与 Stage G1 验收完全一致。数据侧摘要在模块内以常量钉死，并由 `load_intensity_table_snapshot(expected_digests=...)` 在读取时逐字节校验。

报告（`schema = "cytoweave.stage-g-real-data-observation/v1"`）分别记录两组物种身份字段，禁止混用：

```text
data.context_id             = "anopheles-gambiae-embryo-plos-biology-3002960"
data.organism               = "Anopheles gambiae"
data.organism_common_name   = "African malaria mosquito"
data.taxon_id               = 7165
data.condition              = "dsGFP control"
rhea.organism               = "Drosophila melanogaster"
rhea.taxon_id               = 7227
rhea.role                   = "independent structural evidence; not the observation source"
cross_taxon.same_taxon      = false
cross_taxon.binding_refused = true
cross_taxon.code            = "E-CONTEXT-001"
```

`data` 分组还记录 citation、manifest/source/subset/observation-NPZ 摘要、样本 ID、物理时间与设计；`rhea` 分组记录 release、快照/projection/实体映射摘要、反应 ID 与上述独立结构角色。

`drosophila-embryo-plos-biology-3002960` 仅作为**已废弃（DEPRECATED）的历史别名**保留为 `G1_REAL_DATA_LEGACY_DROSOPHILA_CONTEXT_ID`，不参与任何门禁，也不代表当前物种声明。

## 3. 四状态身份映射

映射版本：`g1-rhea-metabolome-map-v1`。

| G1 状态 | 限定变量 ID | Rhea 分析物 | ChEBI | 源行号 |
|---|---|---|---|---|
| `UMP` | `rhea_pyrimidine_buffered:UMP` | `UMP` | `CHEBI:57865` | 4 |
| `UDP` | `rhea_pyrimidine_buffered:UDP` | `UDP` | `CHEBI:58223` | 7 |
| `UTP` | `rhea_pyrimidine_buffered:UTP` | `UTP` | `CHEBI:46398` | 6 |
| `UDP_glucose` | `rhea_pyrimidine_buffered:UDP_glucose` | `UDP- glucose` | `CHEBI:58885` | 5 |

映射规则：

- 只接受标签精确匹配（源分析物名 == Rhea 分析物标签），不做名称归一化、模糊匹配或按位置回退；
- ChEBI 身份来自固定 Rhea projection 的 `canonical_by_chebi`；
- 实体映射 `entity_id` 使用**限定状态 ID**（`module:state`），与 G1 组装模型的变量命名一致；
- `source_row` 记录映射在已验证源表中的位置，任何重排都可追溯；
- 该映射是**观测/身份层**记录：它说明按蚊实测分析物与固定果蝇 Rhea 标签/ChEBI 的身份对应关系，**从不把按蚊数据绑定到果蝇模型**，因此不携带任何跨物种动力学声明。

### 显式未映射分析物

| 分析物 | 源行号 | 原因 |
|---|---|---|
| `GABA` | 0 | 固定 Rhea 嘧啶切片中没有使用该实测分析物的反应 |
| `β-Alanine` | 1 | 同上 |
| `Xanthine` | 2 | 同上 |
| `Valine` | 3 | 同上 |

未映射不等于“生物学上不存在”。源峰面积保留在已验证表中，只是不进入四状态观测面板；这正是“缺失映射必须显式”的体现。

## 4. 样本与时间轴

| 字段 | 值 |
|---|---|
| 时间标签 | `(6.0, 24.0, 38.0)` |
| 单位 | `h` |
| 来源样本 ID | `dsGFP_6h_Rep 1`, `dsGFP_24h_Rep 1`, `dsGFP_38h_Rep 1` |
| 条件 | `dsGFP control`（对照；不含 dsTL2 处理重复，因此不做处理效应分析） |
| 时间原点 | `source study time labels; no alternative zero origin is inferred` |
| 设计语义 | `independent cross-sectional samples, not an individual trajectory` |

数据只声明为**独立横截面样本**，不是个体轨迹，也不是伪时序。物理时间标签来自源 manifest 的 `subset_rule.time`，实现会同时核对 `values`、`unit`、`origin`、`sample_ids` 与源表列顺序。

## 5. 接入链路

```python
from cytoweave.stage_g_real_data import (
    build_stage_g_real_data_integration,
    build_stage_g_real_data_observation,
)

observation = build_stage_g_real_data_observation(work_directory="/tmp/stage-g-real-data")
observation.report.to_dict()       # JSON-safe 报告
observation.report.to_markdown()   # 文档化报告
observation.dataset_ref           # 确定性观测 NPZ 摘要（无绑定数据集）
observation.integration_decision  # "NO_GO"
observation.blockers              # ("cross_taxon_binding",)

# 绑定入口对本数据源必须被拒绝（在任何绑定之前）：
try:
    build_stage_g_real_data_integration(work_directory="/tmp/stage-g-real-data")
except cytoweave.ContractError as error:
    assert "E-CONTEXT-001" in {item.code for item in error.report.errors}
```

`StageGRealDataObservationAnalysis` 暴露 `projection`、`snapshot`、`table`、`entity_map`、`panel`、`mapping`、`unmapped`、`gates`、`thresholds`、`times`、`samples`、`path`、`dataset_ref`、`report`，以及便捷属性 `integration_decision`、`blockers`、`readiness`、`data_organism`、`data_taxon_id`、`structure_organism`、`structure_taxon_id`、`mapped_state_ids`、`digest`。它**没有** `.dataset`：观测分析从不绑定，因此不产生 `IntensityDataset`。

内部步骤（观测分析）：

1. `load_g1_rhea_projection()` → 校验 Rhea 快照 release、字节摘要、license、完整来源摘要、精确映射与 UniProt 酶证据；
2. `load_intensity_table_snapshot(fixture, expected_digests=...)` → 校验 `snapshot.json` 字节摘要、`intensities.tsv` 字节摘要、calibration 声明、缺失机制；
3. `read_intensity_table()` → 解析源表，不插补、不归一化；
4. 生成四状态身份映射与显式未映射表；
5. 确定性写出观测 NPZ（`unit="1"`、坐标 `time` 为 6/24/38），报告记录 `dataset_sha256`；
6. 输出门禁报告并分别记录数据物种与结构物种；计算 `integration_decision = NO_GO`、`blockers = ("cross_taxon_binding",)`。

注意：本模块**不**调用 `bind_observation`、`bind_problem`、`attach_observation_data` 或 `load_intensity_data`；`response_scale` 与 `sigma` 只作为声明的无量纲仪器响应假设记录。绝对浓度、绝对分子数与绝对速率均未被声明。

## 6. 门禁与阈值

观测分析报告有 **10 个具名门禁**；除 `G1-REAL-CALIBRATION` 外均为阻断门禁。绑定入口另外提供 `G1-REAL-CROSS-TAXON`，并在本数据源上阻断。

| 门禁 | 代码 | 阻断 | 校验内容 |
|---|---|---|---|
| `G1-REAL-RHEA-STRUCTURE` | `E-SOURCE-002` | 是 | Rhea release `2026_04`、快照摘要、3 个反应、4 映射 + 4 未映射分析物、结构侧 taxon `7227`、`structure_ready` |
| `G1-REAL-SOURCE-IDENTITY` | `E-SOURCE-001` | 是 | 数据 snapshot_id、provider、license、DOI、manifest 字节摘要、完整来源文件摘要 |
| `G1-REAL-PHYSICAL-TIME` | `E-TIME-001` | 是 | `kind=physical`、`unit=h`、origin 非空、时间严格递增、样本 ID 与源表列一致、至少 3 个切片、设计为独立横截面 |
| `G1-REAL-ENTITY-MAP` | `E-MAP-001` | 是 | 版本化身份映射、4 个状态顺序、限定 ID、分析物顺序 |
| `G1-REAL-UNMAPPED-ANALYTES` | `E-MAP-001` | 是 | 4 个未映射分析物及其行号、原因均显式 |
| `G1-REAL-OBSERVED-VALUES` | `E-OBS-001` | 是 | 4×3 全部有限且严格为正、0 缺失、无检测限、与源表逐值完全一致 |
| `G1-REAL-SOURCE-BYTES` | `E-REF-001` | 是 | manifest、完整来源、入库子集、观测 NPZ 与 `dataset_ref` 摘要全部一致 |
| `G1-REAL-CLAIMS` | `E-CLAIM-001` | 是 | `intended_claims` 仅允许 `distribution_fit`；必禁断言全覆盖；无可识别响应参数 |
| `G1-REAL-READINESS` | `E-CLAIM-001` | 是 | `observation_analysis_ready=True`、`observation_binding_ready=False`、`simulation_ready=fit_ready=identify_ready=False` |
| `G1-REAL-CALIBRATION` | `E-CLAIM-001` | 否 | manifest 未声明 spike-in / 内标 / 校准曲线 → `NOT_TESTABLE` |
| `G1-REAL-CROSS-TAXON`（仅绑定入口） | `E-CONTEXT-001` | 是 | data taxon `7165` 与 structure taxon `7227` 不同 → 拒绝绑定 |

旧 `G1-REAL-CONTEXT` 门禁的旧语义（“单一果蝇胚胎上下文、taxon 一致”）已删除，属于错误物种声明。绑定路径为未来真正同物种的来源保留了一个同名 `G1-REAL-CONTEXT` 门禁，但其语义已修正为：数据必须声明为 **Anopheles gambiae 按蚊胚胎上下文**，且结构 taxon 必须与数据 taxon 一致（本数据源在更早的 `G1-REAL-CROSS-TAXON` 处即被拒绝，永远不会到达该门禁）。现行实现不再声称数据是果蝇，也不要求数据与结构**不同**物种——它要求**绑定**必须同物种；本数据源不满足该要求，因此如实返回 `NO_GO`。

预注册阈值（`G1_REAL_DATA_THRESHOLDS`）：

```text
required_reactions = 3
required_mapped_states = 4
required_unmapped_analytes = 4
required_time_slices = 3
required_source_samples = 3
required_source_rows = 8
time_unit = "h"
minimum_intensity = 0.0   # 实际要求严格大于
maximum_missing_values = 0
minimum_positive_values = 12
```

## 7. G4 决策与能力边界

源 manifest 明确声明：

```json
{
  "calibration_curve": "none declared by the source",
  "internal_standard": "none declared by the source",
  "note": "peak areas are relative intensities; absolute concentration is not calibrated"
}
```

因此：

- `calibration_state = "uncalibrated"`；
- readiness：`observation_analysis_ready = True`，`observation_binding_ready = False`，`simulation_ready = False`、`fit_ready = False`、`identify_ready = False`；
- `integration_decision = "NO_GO"`，`integration_blockers = ("cross_taxon_binding",)`；
- 除跨物种绑定外，本数据源本身仍不具备以下能力；它们在报告与 readiness 中体现为 `G1-REAL-CALIBRATION = NOT_TESTABLE` 与 `fit_ready = identify_ready = False`，不因本模块的观测分析而放宽：
  - `external_calibration`：无 spike-in / 内标 / 校准曲线；
  - `replicate_measurements`：子集每个时间点只有 `Rep 1`，不构成重复测量证据；
  - `preregistered_design`：本阶段没有预注册参数、阈值与 holdout；
  - `identifiability_evidence`：没有 G3 秩 / profile / holdout 证据。

报告构造器仍保留声明不变量：数据未校准却声明 `fit_ready=True` 或 `identify_ready=True`、未校准来源却给出 G4 `GO`、或 `NO_GO` 却没有阻断项（含把跨物种绑定报告为成功）都会直接抛出 `E-CLAIM-001`。

被禁声明（节选）：绝对浓度、绝对分子数、绝对速率、绝对通量、反应通量、个体轨迹、唯一动力学、唯一机制、蛋白活性、捕获效率、仪器响应识别、跨上下文拼接、跨物种绑定、真实数据参数拟合、全局可识别性。

## 8. 验收与复现

测试：`tests/test_stage_g_real_data.py` 已更新为断言**如实的 `NO_GO`**：观测分析阻断门禁全部 PASS、观测 NPZ 逐字节确定、映射/未映射显式、数据与结构物种字段相互独立、绑定入口在绑定前以 `E-CONTEXT-001` 拒绝且不产生 `IntensityDataset`，以及 `fit_ready/identify_ready` 保持 `False`。测试数量不钉死。

离线验证：

```bash
PYTHONPATH=src python tools/verify/verify_stage_g_real_data.py \
  --json /tmp/stage-g-real-data-report.json \
  --markdown /tmp/stage-g-real-data-report.md
```

期望输出（精确文本）：

```text
Observation: Anopheles gambiae (NCBI taxon 7165) | condition: dsGFP control
Structure: Drosophila melanogaster (NCBI taxon 7227) | independent structural evidence
Integration decision: NO_GO | code: E-CONTEXT-001 | blocker: cross_taxon_binding
STAGE G REAL-DATA OBSERVATION ANALYSIS: PASS
STAGE G REAL-DATA INTEGRATION: NO_GO (cross-taxon binding correctly refused before binding)
```

CLI 退出码为 0 当且仅当：观测分析的每个阻断门禁 PASS，且绑定入口确实以含 `E-CONTEXT-001` 的 `ContractError` 拒绝、期间没有任何绑定调用；否则退出 1。`NO_GO` 是本数据源预期的、被文档化的决策，不是 CLI 失败；CLI 从不打印 “integration PASS”。

## 9. 与其它阶段的边界

- **Stage G1**：提供 Rhea 结构与显式缓冲物种（果蝇结构证据）；本模块只复用其摘要与四状态模型的身份信息，不修改 G1 的合成率演示，也不把按蚊数据绑定到该模型。
- **Stage F1**：提供强度适配器与对数正态观测核；本模块只复用其加载器与 NPZ 写读路径，观测分析不进入绑定。
- **Stage E3**：联合组学仅提供条件似然的声明层；本模块不进入联合拟合，不把峰面积解释为浓度。
- **Stage G4**：本模块是该真实数据源的观测层预审；跨物种绑定、校准、重复测量、预注册与可识别性均缺失，结论是 `NO_GO`，不降低门禁。
- **Stage G2/G3**：可行性扫描与识别性证据尚未对真实数据开放；本模块不调用它们。

## 10. 现有真实数据适配器 readiness 审计

在本模块之前，真实数据能力边界分散在多个适配器各自的 report 中，没有一个跨适配器的集成门禁/报告。当前审计结果如下：

| 适配器 / 模块 | readiness 字段 | 实际语义与边界 |
|---|---|---|
| `transcriptome_source` + `data.load_count_data`（Stage F0，10x） | `observation_binding_ready=True`；`simulation_ready / fit_ready / identify_ready=False` | 原始 UMI 计数、untimed 快照；不得推断动力学、绝对分子数或捕获效率 |
| `intensity_source` + `intensity_data.load_intensity_data`（Stage F1，LFQ / LC-MS） | `observation_binding_ready=True`；`simulation_ready / fit_ready / identify_ready=False` | 相对强度；响应因子、噪声与检测限是声明假设；无绝对浓度 |
| `pathway_source.SourceAdaptationReport`（Stage E2，Reactome） | `module_ready` / `assembly_ready`；`simulate_ready / fit_ready=False`；无 `identify_ready` | 只提供结构与证据；动力学必须由独立 `KineticOverlay` 提供 |
| `rhea_source.RheaPathwayProjection`（Stage G1 结构） | `structure_ready` / `observation_mapping_ready=True`；`simulation_ready / fit_ready / identify_ready=False` | 固定 Rhea 结构与 UniProt 酶证据（果蝇 taxon 7227）；不含任何速率参数 |
| `stage_g_rhea.G1RheaSlice`（Stage G1 切片） | `synthetic_ode_executable=True`；`simulation_ready / fit_ready / identify_ready=False`；`real_kinetics_claimed=False` | 速率是任意声明演示值，不是测量或估计值 |
| `real_joint_omics` / `pathway_omics`（Stage E3 联合组学） | `fit_ready / identify_ready / simulation_ready=False` | `ObservationCalibration` 只是单位核对后的声明响应，不是外标/内标校准 |
| **`stage_g_real_data`（本模块）** | `observation_analysis_ready=True`；`observation_binding_ready / simulation_ready / fit_ready / identify_ready=False`；`integration_decision=NO_GO`（`cross_taxon_binding`） | 唯一把固定 Rhea 四状态身份映射与固定 6/24/38 h 真实按蚊强度数据接入并输出**观测分析**门禁报告的路径；不执行跨物种绑定 |

审计发现的缺口与本模块的处理：

1. `DataReadinessReport` 只覆盖“观测绑定”，不覆盖跨来源的固定字节、身份映射、上下文、校准与 G4 决策；
2. `SourceAdaptationReport` 没有 `identify_ready` 字段，不能直接作为集成门禁输入；
3. 没有统一报告记录“哪些源分析物被显式排除、为什么排除”；
4. 没有针对真实相对强度数据的“未校准 → fit/identify 关闭”的结构性不变量，也没有把“跨物种绑定必须拒绝”作为可机器检查的结构性约束。

本模块通过统一的 `StageGRealDataObservationAnalysis` 报告、10 个具名观测门禁、绑定入口的 `G1-REAL-CROSS-TAXON`、显式未映射表、字节摘要复用和报告构造器不变量补齐以上缺口；它不修改上述适配器，也不放宽任何既有边界。
