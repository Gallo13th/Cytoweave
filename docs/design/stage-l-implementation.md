# Stage L 实现说明：通路目录、细胞超类与离线查询骨架

> 状态：L-1 至 L-5 模块已实现，L-6 离线集成 verifier 与根导出已接入；仓库只提交自制合成夹具与元数据，真实 Reactome/SGD 全量数据一律 local-only。设计动机、来源审计与逐项门禁见 [Stage L 设计稿](stage-l-pathway-catalog-and-cell-superclasses.md)；可执行实例见 [`notebooks/stage_l_catalog_demo.ipynb`](../../notebooks/stage_l_catalog_demo.ipynb)。本文记录 L-1..L-5 的实现、真实构建计数与 L-6 离线验收。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`；与 Stage H/I/J/K 同名的通用对象以 `StageL*` / `stage_l_*` / `STAGE_L_*` 别名导出，避免静默覆盖既有根导出）：

| 模块 / 工具 | 公开对象 | 职责 |
|---|---|---|
| `tools/data/stage_l_sources.py` | `check_fixture`、`check_declared`、`check_lock_file`、`declared_source_lock`、`run_check`、`run_probe`、`run_download`、`run_build_lock` | L-1 严格 source-lock schema v1、确定性离线核查、显式 opt-in 的元数据 probe/下载/本地重钉；默认不联网、不写数据 |
| `cytoweave.stage_l_catalog` | `build_catalog`、`check_catalog`、`verify_catalog`、`load_catalog`、`Catalog`；`PathwayRecord`、`EntityRecord`、`PathwayNode` | L-2 确定性 SQLite 目录构建、sidecar manifest、结构只读查询；物种仅 9606/4932 |
| `cytoweave.stage_l_context` | `load_registry`、`resolve_context(s)`、`audit_executability`、`refuse_execution`、`check_fixture`；`CellContextSpec`、`ContextResolution`、`OntologyTerm` | L-3 本体投影、上下文校验、taxon/anatomy/本体版本拒绝码；超类只扩大检索 |
| `cytoweave.stage_l_evidence` | `build_evidence`、`attach_to_catalog`、`parse_phenotype_table`、`parse_go_slim_table`、`check_fixture`、`write_report` | L-4 SGD E0–E2 证据归一、实体/通路映射、缺失/冲突/许可拒绝账本 |
| `cytoweave.stage_l_query` | `query_candidates`、`explain_candidate`、`resolve_context_batch`、`build_structural_candidate`、`build_overlay_skeleton`、`build_admission_proposal`、`audit_pure_data`、`refuse_numeric_entry` | L-5 上下文查询骨架与 Stage H/I/K 纯数据接缝，readiness 默认关闭 |
| `tools/verify/verify_stage_l_catalog.py` | `--offline --fixture`、`--json`、`--markdown` | L-6 离线确定性集成复核（L-1→L-5），分类退出码 |

## 2. Readiness 矩阵（当前实现）

| 能力 | 状态 | 依据 |
|---|---|---|
| L-1 source lock（合成夹具） | `ok` | 6 个受管成员逐字节一致；lock SHA-256 `0af3b15e…`；策略字段与 unverified 字段显式 |
| L-2 目录构建（合成夹具） | `ok` | 16 个受管成员；`integrity_check`/`foreign_key_check` 均 ok；content digest `7c779ee6…` |
| L-3 上下文注册表（合成投影） | `ok` | 10 个 term、registry digest `6eb2b683…`；valid/schema_only/refused 状态齐备 |
| L-4 证据索引（合成夹具） | `ok` | 23 条证据（E2 9 / E1 5 / E0 9）、14 条 accepted 链接、1 个冲突组；payload digest `68c12285…` |
| L-5 查询骨架（派生期望） | `ok` | 7 类响应与夹具逐字节一致；拒绝码与响应 digest 固定 |
| `catalog_query_ready` | 目录查询成功后可 `true` | 只读结构查询本身无执行语义 |
| `overlay_ready` / `g4_ready` | `false` / `false` | 无 overlay、未执行 G4；admission 恒 `NO_GO` |
| `fit_ready` / `identify_ready` / `execute_ready` | `false` / `false` / `false` | 数值入口 `refuse_numeric_entry` 在调用前抛错，调用计数为 0 |
| `executable` / `evidence_admitted` / `numeric_entry_allowed` | 恒 `false` | 查询、解释、结构导出与接缝对象一律纯数据 |

## 3. 真实构建计数（维护者本机 local-only，CI 不可复现）

以下为 2026-12-11 在维护者本机对 Reactome 98 与 SGD 2026-12 快照的真实构建实测；仓库与 CI 不含这些字节，故离线验收只使用自制合成夹具。

- **L-2 目录**：接受 **3,740** 条通路（Homo sapiens **2,889** + Saccharomyces cerevisiae **851**，全物种原始 23,652 行按物种过滤）；**26,905** 个实体；**313,193** 条 `entity_pathway` 记录。实体/映射来自官方 All-Levels 文件，不是 SBML/BioPAX 事件解析。
- **L-4 证据**：SGD phenotype **202,998** 行 + GO-Slim **57,671** 行，归一为 **219,263** 条证据（E2 **65,220** / E1 **16,518** / E0 **137,525**）；**81,738** 条证据→通路关联被接受；**318** 个冲突组按条件保留，未合并为正向支持。
- 这些计数是"所钉定发布版中目标物种记录完整导入"的度量，不是反应数、动力学参数或生物学完备性声明。

## 4. 数据库、manifest 与完整性

- SQLite schema v1（独立于 Reactome 发布号）：`species`、`pathway`、`pathway_parent`、`event`、`event_pathway`、`entity`、`compartment`、`participant`、`xref`、`evidence`、`evidence_entity`、`evidence_pathway`、`cell_class`、`context_mapping`；官方 All-Levels 映射需要实体→通路关系，故按设计 §4 追加并显式记录 `entity_pathway` 表。
- 外键开启；构建后检查 `PRAGMA integrity_check`、`foreign_key_check`、必需物种、重复稳定 ID、孤儿关系、层级自环/环、grade/status 词汇与 `content_digest` 重算。
- JSON sidecar manifest 记录每个输入 URL/实际 URL/字节/SHA-256/ETag/Last-Modified/发布号/许可/解析器版本/行数与拒绝数，以及数据库 SHA-256、完整性、readiness 与结构性 `unverified` 字段；构建时间只写 manifest 且不参与 content digest，数据库内不写时间或主机路径。
- 合成夹具（`tests/fixtures/stage_l_*`）由代码确定性生成，CI 逐字节重放；任一成员被篡改或缺失即 fail closed，不静默接受。

## 5. 离线集成复核（L-6a）

`PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture` 对 committed 夹具执行 **50 项**检查，按类别返回可区分退出码：

| 类别 | 检查内容 | 退出码 |
|---|---|---|
| `schema` | 冻结报告 schema、digest 重放、两次完整运行逐字节一致 | 2 |
| `sources` | L-1 夹具重建、lock 摘要、声明模板真实行数 pin、offline CLI | 3 |
| `catalog` | SQLite 完整性、manifest 交叉校验、重建、篡改拒绝、查询 API、readiness | 4 |
| `context` | 本体投影逐字节、registry digest、valid/schema_only/refused、拒绝码 | 5 |
| `evidence` | E0–E2 计数、accepted/rejected/conflicted、missing/冲突组、digest | 6 |
| `query` | 7 类响应与期望逐项一致、拒绝码、接缝 `NO_GO`、数值入口零调用 | 7 |
| `boundary` | 运行时 socket 守卫、网络/数值模块导入审计、无主机路径、闭合 gate | 8 |

报告同时输出 JSON 与 Markdown（`--json` / `--markdown`），不含主机绝对路径与时间戳；`--offline --fixture` 缺失时拒绝运行。

## 6. 残余风险与仍关闭的主张

- **无 SBML/BioPAX 事件解析器**：L-2 的真实构建只解析 Reactome 官方通路/层级/All-Levels 映射文件；`event`/`participant`/`compartment` 计数保持 `unverified`，26,905 实体与 313,193 `entity_pathway` 是映射记录而非反应结构。结构 overlay 只能来自离线解析器产出的文档化 TSV 或合成夹具。
- **SGD 许可为站点级声明**：SGD 下载页 footer 的 CC BY 4.0 是站点级证据，文件体无逐文件许可头；manifest 记录 `license.scope=site_level`，真实全量数据 local-only，未获文件级许可核验前不得再分发。
- **人类仅 schema-only**：9606 无具体细胞类型证据，响应显示 E0 与 `human_evidence_missing`/`human_bulk_evidence_not_admitted`，不返回伪造候选；跨物种/跨组织迁移一律拒绝。
- **CL/Uberon/CLO 未核验**：L-3 只用自制合成投影，`terms.json` 明示 `real_ontology_export=false`；真实本体版本、许可与 accession 仍未验证，不能把内部 scope ID 冒充 CL term。
- **无任何可执行主张**：E0–E2 不是 overlay、G4 或数值入口；冲突组不合并为正向支持；admission 恒 `NO_GO`，`fit`/`identify`/`execute` 在任何编译、模拟或拟合前被拒绝。
- **计数与映射可审查不可外推**：同名通路映射仅凭稳定基因/实体交集建立，条件不同可并存；真实计数只证明目标发布版导入完整，不证明生物学完备性或因果机制。

## 7. 验证命令

```bash
python3 tools/data/stage_l_sources.py --check --offline --fixture
PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture \
  --json /tmp/stage-l-catalog.json --markdown /tmp/stage-l-catalog.md
PYTHONPATH=src python3 -m pytest tests/test_stage_l_*.py -q
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/verify/check_docs_links.py
```
