# Stage L 设计：通路目录与细胞超类

> 状态：设计待实施。Stage L 建立可查询的结构目录和证据索引；目录只用于发现、解释与审查，不是可执行模型。维护者已定：物种仅人（NCBI Taxonomy 9606）与出芽酵母（*Saccharomyces cerevisiae*，4932）；试点超类为真菌/酵母细胞；一期证据为 SGD pathways 与 phenotypes。本文锁定 Reactome 98 作为首个可重复构建版本。核验日期：2026-12-11（Asia/Shanghai）。

## 1. 目标与边界

Stage L 提供 SQLite 全量本地目录、JSON 构建清单、少量可分发元数据夹具，以及查询骨架。目录覆盖 Reactome 两物种所有结构记录：通路层级、事件/反应、参与者、实体、区室、物种、稳定标识符及来源记录。它只保存反应结构和来源注释，不赋予动力学含义。

| 明确包含 | 明确不包含 |
|---|---|
| Reactome 结构与层级的本地快照；SGD 通路/表型证据索引 | 速率、初始条件、质量作用律、模拟执行 |
| 受控物种与细胞上下文验证；候选通路发现 | 拟合、参数估计、识别、因果结论 |
| E0–E2 证据级别与缺失/冲突记录 | E3/G4、表达/磷酸化/扰动数据或自动激活 |
| 人类细胞类型字段与本体映射的 schema 骨架 | 人类 bulk 证据、跨组织拼接或跨物种推断 |

目录中的「完整」表示所钉定发布版中目标物种的结构记录完整导入，并非生物学完备性。无表达、磷酸化、扰动实验数据：这些数据会改变证据准入和测量语义，当前没有可审的稳定输入，不纳入一期。SGD GO 可作为可选的功能注释辅助层，但不得冒充表型实验；实现前必须通过来源、字节、许可和映射审查。

## 2. 数据来源核验与固定策略

### 2.1 Reactome

Reactome 下载页公开提供通路、层级关系、映射文件、BioPAX 和 SBML。Content Service `https://reactome.org/ContentService/data/database/version` 在核验时返回 `98`。本文选用版本化 URL `/98/`，严禁构建时跟随易变的 `/version/` 别名。

| 文件 / URL | 格式及用途 | 现场核验 |
|---|---|---|
| `https://download.reactome.org/98/ReactomePathways.txt` | TSV：stable ID、名称、物种；通路清单 | HTTP 200；1,596,703 bytes；ETag `587a5eb3582ae3eb4604761e99ca147d` |
| `https://download.reactome.org/98/ReactomePathwaysRelation.txt` | TSV：父子层级关系 | HTTP 200；635,604 bytes；ETag `90fcb137d0fe0da8e55d9e1ae1119bce`；23,762 行 |
| `https://download.reactome.org/98/all_species.3.1.sbml.tgz` | SBML Level 3 Version 1，多物种反应结构 | HTTP 200；219,663,229 bytes；ETag `97a03895d97bcd14b846f50b6fd3f42d-27`；源文件较大，导入仅提取 9606/4932 |
| `https://download.reactome.org/98/biopax.zip` | BioPAX Level 3 事件结构，备用解析/交叉检查 | HTTP 200；165,125,074 bytes；ETag `f2195ece977ac0f19b66044633a3090d-20` |
| `https://reactome.org/ContentService/data/database/version` | JSON/纯文本版本接口 | HTTP 200，响应 `98` |

通过下载并计数版本 98 `ReactomePathways.txt`：全物种 23,652 条；Homo sapiens 2,889 条；Saccharomyces cerevisiae 851 条。`ReactomePathwaysRelation.txt` 有 23,762 行。它们是通路和层级行数，不是 reaction 数。当前 HEAD 只验证内容长度/ETag，未取得版本 98 官方反应统计表；不得把这些数字称为反应数。首个 L-1 构建必须从 SBML/BioPAX 按物种统计唯一 reaction/event、entity、compartment，并把数量与 SHA256 固化到 manifest；在这步完成前相应统计字段标成 `unverified`，构建验收失败关闭，禁止猜数补齐。

Reactome 官网说明数据采用 Creative Commons 许可；其 License Agreement 指明知识库数据为 CC0 1.0。实现应保留来源引用与发布号，即使 CC0 不要求署名也要满足可追溯性。适用范围以每个具体文件的发布说明/文件内声明再次核对。官方下载页：`https://reactome.org/download-data`；版本接口与文件字节应作为审核证据，不应把动态网页内容作为构建输入。

### 2.2 SGD pathways、phenotypes 与可选 GO

SGD 首页确认公开下载入口、Biochemical Pathways 指向 `https://pathway.yeastgenome.org`，并提供 `https://downloads.yeastgenome.org/curation/literature/go_slim_mapping.tab`。但本次远程验证发现，网页抓取 SGD 下载首页失败，`downloads.yeastgenome.org/curation/literature/phenotype/` 和 `/curation/pathways/` 均返回 404；首页索引只确认 GO slim 链接。不能声称某个文件的版本、许可、字节数已核验，也不应把猜测路径写入锁文件。

| 数据层 | 可核验入口 / 当前状态 | 一期处理与锁定要求 |
|---|---|---|
| SGD pathway | `https://pathway.yeastgenome.org`；网页型 Biochemical Pathways。精确批量归档 URL、格式、版本、许可、长度本次未核实 | L-1 先按官网链接检查 SGD API/批量导出；保存原始链接、最后修改时间、Content-Length、ETag、SHA256 与许可证据；不可用则登记缺失 |
| SGD phenotype | 官网公开下载入口为 `https://downloads.yeastgenome.org`；旧 archive 连接/路径存在问题，归档文件当前未核实 | 只接受含标准菌株/基因、条件/表型、引用和实验注释的表格/API；明确每行来源、版本和许可后纳入。API fallback 需缓存、固定响应并纳入 manifest |
| SGD GO（可选） | 首页明确列出 `https://downloads.yeastgenome.org/curation/literature/go_slim_mapping.tab`；格式为制表文本；当前字节/版本/许可未取到 | 仅用作功能标签辅助匹配；GO-Slim 映射不是 GO 实验证据。先由 L-1 核对字段、来源和许可 |
| GO Annotation | QuickGO API `https://www.ebi.ac.uk/QuickGO/annotations?taxonId=4932&limit=1` 返回 HTTP 200，页面可达 | 若 SGD phenotype 归档持续不可用，可查询 SGD 注释/GO annotation API；保留 evidence code、引用、qualifier、日期、assigned-by。GO 不能替代表型证据 |
| Reactome yeast | 版本 98，851 pathways；官方下载与版本 API 可达 | SGD 证据无法下载时，可先展示无 SGD 证据的目录结构，全部记 E0；不得假称试点已有实验支持 |

SGD 数据常见发布许可及下载清单必须在运行时逐文件确认；若网站给出 CC BY 4.0 / 署名要求，manifest 应记录准确的 `license_id`、署名文本与再分发限制。未获得具体文件的可核验许可、版本与固定字节之前，完整 SGD 行只允许用户本地下载后处理（`local_only`），仓库仅放自造最小夹具和来源元数据。不要依赖网络实时查询作为 CI 前提。

### 2.3 细胞/解剖本体

| 资源 | 标识与格式 | 许可/使用约束 |
|---|---|---|
| Cell Ontology (CL) | OBO/OWL，`https://obofoundry.org/ontology/cl.html`；适用于细胞类型 | OBO Foundry 通常按 CC BY 4.0 发布；L-1 必须保存该版本元数据与 attribution，确认当前具体发行文件许可 |
| Uberon | OBO/OWL，`https://obofoundry.org/ontology/uberon.html`；组织/解剖部位，不等同细胞类型 | 以发行元数据许可字段为准；只用于人类组织定位，不从 Uberon 组织节点推断细胞类型 |
| Cell Line Ontology (CLO) | OBO/OWL，`https://obofoundry.org/ontology/clo.html`；细胞系标识 | 发行许可按该版本元数据核实；细胞系不是原代组织或细胞类型 |

OBO 页面和本次具体 OBO 文件 HEAD/大小未验证；不能把常见许可概括当作文件许可证明。实现仅使用稳定 ontology ID 和必要 label/parent 映射，不拷贝大本体；manifest 记录来源 URL、ontology version、SHA256、license、attribution。CL/Uberon/CLO 的版本必须互相兼容且显式固定。

## 3. 证据级别与映射规则

SGD 与 Reactome 的物种都是酵母，但同名通路不保证定义相同。映射分两步：先以 SGD gene systematic name/标准名对齐 Reactome yeast physical entity 的 UniProt/NCBI/Ensembl 标识；再聚合实体交集、通路名称/同义词、GO term 与引用。只凭名称字符串不得自动建立等价关系。

| Grade | 语义 | 允许展示 | 禁止推论 |
|---|---|---|---|
| E0 | 只有目录结构/映射候选；没有可审的 SGD 观察 | 路径和缺失项 | 支持、激活或执行 |
| E1 | 可追溯的 SGD pathway 注释/成员关联，或单个功能映射 | 标注为 annotation-level，列明映射实体 | 实验表型已证实；因果或定量 |
| E2 | 可追溯 SGD phenotype 实验/文献证据，基因实体映射有引用，条件和表型明确 | 按引用逐条并列展示正/负/条件化观察 | 通路整体激活、动力学或普适效应 |

一个 pathway annotation 最高 E1；phenotype observation 可达 E2，但不得因多个记录重复计数提升等级。每条证据存 source release、原始 accession、引用、实验条件、标准菌株/突变体、表型词、方向/qualifier、导入摘要。缺失项包括无映射基因、无文献、无培养/处理条件、非标准菌株和未解释术语。矛盾结果保留分组；条件不同可并存，无法归因的同条件冲突标 `conflicted`，该候选不得进入任何可执行路径。

| SGD 记录 | Reactome 目标 | 映射置信规则 |
|---|---|---|
| Pathway 名称/编号/成员 | Reactome `Pathway` 与层级节点 | 同义词 + ≥1 个稳定基因 ID 支持才给候选；需人工审查同名异义 |
| Phenotype 基因/术语/文献 | Pathway 的 gene/physical entity；可通过反向成员关系关联通路 | 只有明确基因实体交集时关联；记录是“关联证据”而非通路级实验 |
| GO-Slim/GO annotation | 实体功能或过程 term | 记录 evidence code 与出处；GO term 与 pathway 相似不能单独证明等价 |
| Reactome event/entity | SGD gene、UniProt、NCBI Gene | 存多对多 mapping、来源与匹配方法；歧义不得强制选一 |

任何证据许可不明、引用缺失、物种不符、基因映射歧义、实体跨区室冲突或输入摘要不匹配均拒绝 E1/E2。默认降级为 E0 并报告拒绝原因。不得自动将 E2 变成 pathway active=true。

## 4. SQLite 目录与 JSON manifest

数据库模式版本独立于 Reactome 发布号。DDL 固定排序、UTF-8、规范化换行；插入按主键/来源稳定排序，避免依赖下载顺序或哈希迭代顺序。禁止写入生成时间、主机路径等非确定字段到 SQLite；构建时间只写 sidecar manifest 的 `build_timestamp_utc`（不参与 content digest）。

| 表 | 核心字段与约束 | 用途 |
|---|---|---|
| `catalog_meta` | `schema_version PK`, `reactome_release`, `built_digest`, `species_scope_json` | 模式与来源锁 |
| `species` | `taxon_id PK`, `scientific_name` | 只允许 9606、4932 |
| `pathway` | `st_id PK`, `name`, `taxon_id FK`, `is_top_level`, `source_release` | 通路清单 |
| `pathway_parent` | `(parent_st_id, child_st_id) PK`, 两列 FK pathway | 层级边，禁止自环 |
| `event` | `st_id PK`, `display_name`, `class`, `taxon_id FK`, `stable_id_version` | reaction/其他 event 结构 |
| `event_pathway` | `(event_st_id,pathway_st_id) PK`, 双 FK | 所属通路关系 |
| `entity` | `st_id PK`, `name`, `entity_class`, `taxon_id FK NULL` | protein、small molecule、complex 等 |
| `compartment` | `st_id PK`, `name`, `go_id NULL` | 区室词汇表 |
| `participant` | `(event_st_id,entity_st_id,role,compartment_st_id) PK`; 三个 FK | 输入/输出/催化剂/调节者及所在区室 |
| `xref` | `(entity_st_id,db,id) PK`, FK entity | UniProt/NCBI/Ensembl/ChEBI 对照 |
| `evidence` | `evidence_id PK`, source, accession, grade, citation, conditions_json, conflict_group | SGD 原始证据索引 |
| `evidence_entity` | `(evidence_id,entity_st_id) PK`, 双 FK | 证据到实体的人工/规则映射 |
| `evidence_pathway` | `(evidence_id,pathway_st_id) PK`, method, confidence, status | 证据关联通路，status 可拒绝/冲突 |
| `cell_class` | `(ontology,term_id) PK`, label, parent_id | 固定本体投影 |
| `context_mapping` | `(context_id,ontology,term_id) PK`, scope, mapping_status | 细胞/组织上下文绑定 |

外键启用 `PRAGMA foreign_keys=ON`；建库后检查 `foreign_key_check`、`integrity_check`、必需物种、重复稳定 ID、孤儿关系、非法 grade 和 hierarchy cycle。索引至少包括 pathway(taxon_id,name)、event(taxon_id,class)、event_pathway(pathway_st_id)、participant(entity_st_id)、xref(db,id)、evidence(grade,source)、evidence_pathway(pathway_st_id,status)、context_mapping(term_id)。

JSON manifest 示例：

```json
{
  "catalog_format": "cytoweave-pathway-catalog",
  "schema_version": 1,
  "reactome_release": "98",
  "species_taxa": [4932, 9606],
  "sources": [{"name":"ReactomePathways.txt", "url":"https://download.reactome.org/98/ReactomePathways.txt", "bytes":1596703, "etag":"587a5eb3582ae3eb4604761e99ca147d", "sha256":"required-at-build", "license":"CC0-1.0"}],
  "counts": {"pathway_hsapiens":2889, "pathway_scerevisiae":851, "reaction_hsapiens":"computed-at-build", "reaction_scerevisiae":"computed-at-build"},
  "database_sha256":"computed", "integrity":"ok", "distribution":"local_only"
}
```

Manifest 每个输入必须写定 URL、实际响应 URL、字节数、SHA256、ETag/Last-Modified（若有）、发布日期/版本、许可、attribution、解析器版本、行数/拒绝数。Reactome已核对 byte/ETag，不代表 SHA256 已取；构建器下载后才计算 SHA256。发布版本更新必须提交显式 lock 改动并重新审查，不能静默更新。

常用只读查询：

```sql
SELECT st_id,name FROM pathway WHERE taxon_id=4932 ORDER BY st_id;
SELECT p.st_id,p.name FROM pathway p
JOIN evidence_pathway ep ON ep.pathway_st_id=p.st_id
JOIN evidence e ON e.evidence_id=ep.evidence_id
WHERE p.taxon_id=4932 AND e.grade='E2' AND ep.status='accepted';
SELECT e.evidence_id,e.source,e.citation,e.conditions_json,ep.status
FROM evidence e JOIN evidence_pathway ep USING(evidence_id)
WHERE ep.pathway_st_id=? ORDER BY e.evidence_id;
```

全量 DB、原始 SBML/BioPAX 和授权 SGD 文件在仓外数据目录，默认 local-only；仓库只保存 builder、source lock 模板、少量人造/许可核准 fixture、schema 验证器和短报告。fixture 必须自造或有明确可再分发许可，不能把官方大文件的切片当成无需许可的夹具。离线 CI 使用固定 fixture，不联网；全量本地构建另用显式 `--allow-network` 获取，随后离线可重复导入。

## 5. CellContextSpec 与超类语义

```python
@dataclass(frozen=True)
class CellContextSpec:
    taxon_id: int
    cell_class: OntologyTerm | None  # CL 或 CLO
    anatomy: OntologyTerm | None     # Uberon，仅适用物种解剖上下文
    strain_or_line: str | None
    evidence_scope: Literal["catalog_only", "sgd_evidence"]
    ontology_versions: Mapping[str, str]
```

第一阶段的细胞超类不是生物学继承机制，而是受限检索分组。试点选择 `fungal cell` → `yeast cell`；CL 中若没有适用于真菌/酵母的已审 term，使用 Cytoweave 内部命名的非本体 scope ID，并标记 `ontology_mapping=unresolved`，不伪造 CL accession。酿酒酵母物种约束必须由 taxon ID 强制校验。人类 schema 示例为 `CL:0000000`（不得作为真实具体细胞类型）与 Uberon 的组织槽位、可选 CLO 细胞系字段；真实项目须选定具体 CL term 才能请求上下文证据。

| 输入条件 | 校验结果 |
|---|---|
| `taxon_id=4932` 且 yeast cell scope | 接受目录查询；SGD 证据仅按同物种映射 |
| 4932 + human CL/Uberon 项 | `CONTEXT_TAXON_MISMATCH`，拒绝 |
| 9606 + fungal/yeast class | `CONTEXT_TAXON_MISMATCH`，拒绝 |
| 一个请求同时带人类与酵母 taxon | `CROSS_SPECIES_CONTEXT`，拒绝；拆成两个独立上下文后分别查询 |
| CL 与 CLO 表示不同材料（细胞类型 vs 细胞系） | 需显式声明两者关系，否则 `AMBIGUOUS_CELL_CONTEXT` |
| 人类细胞上下文没有具体 CL term | 只返回 schema/status，不返回组织证据或伪造候选匹配 |
| Uberon anatomy 与当前物种不兼容 | `ANATOMY_TAXON_MISMATCH`，拒绝，不做跨组织迁移 |

父类查询只用于扩大候选结构的检索范围，响应必须标明 `matched_via_superclass=true`。子类证据不自动继承到超类或兄弟类；超类、ontology parent、Reactome 物种均不具备可执行性。所有路径必须在实体、证据、上下文和阶段门禁逐项重审。

## 6. 查询和 Stage H/I/K 接缝

`resolve_context(spec, catalog) -> ContextResolution` 只做输入验证；`query_candidates(context, filters) -> CandidateSet` 返回结构目录和证据引用；`explain_candidate(id) -> CandidateExplanation` 显示 mapping method、grade、冲突、缺失、许可和来源。响应必须含如下 readiness 字段，初始及一期全部为 false：

```json
{
  "context_status":"valid",
  "candidates":[{"pathway_id":"R-...", "evidence":["..."], "grade":"E0", "missing":["SGD phenotype bytes not admitted"], "conflicts":[]}],
  "readiness":{"catalog_query_ready":true,"overlay_ready":false,"g4_ready":false,"fit_ready":false,"identify_ready":false,"execute_ready":false},
  "refusal_reasons":[]
}
```

与 Stage H 接缝：Reactome reaction/entity 只可导出为未执行的 `StructuralCandidate`，映射到 H 的 overlay skeleton 需显式标记缺少方向/参数/上下文。Stage I 接缝：来源 manifest 可被包装为 admission proposal，但未执行 G4 时永远 NO_GO；L 不提供 G4 通过断言。Stage K 接缝：phenotype 证据不能被视为相对磷酸化观察或隐藏边验证。H/I/K 没有专用 adapter 前只输出纯数据对象，不直接调用数值入口。只有人工提供完整、审查通过的 overlay 与 G4 后，另一个阶段才可重新判定门禁；L 数据永远不继承 overlay 的 `executable=true`。

## 7. 试点与演示

酵母试点优先选择以下四条通路；实际 pathway stable ID 和 SGD 证据须由 L-1 查询源文件后落锁，不能只凭名称确定。若某条 pathway 在版本 98 无独立节点或 SGD evidence 未通过许可核验，则保持 E0 并记 `missing`，不得以合成记录冒充真实证据。

| 候选主题 | Reactome 结构目标 | 期望 SGD 证据与约束 |
|---|---|---|
| Glycolysis / Gluconeogenesis | 糖酵解/糖异生通路及对应 reaction/entity | SGD pathway 成员注释 E1；可用的碳源/生长表型 E2，条件必须保留 |
| TCA cycle | 柠檬酸循环结构及线粒体区室参与者 | pathway 注释 E1；呼吸/碳源条件 phenotype E2，不能外推到所有培养条件 |
| Oxidative stress response | Reactome yeast 氧化应激/应激反应节点 | 若 SGD 提供氧化应激敏感/抗性表型和引用则 E2；名称/GO term 单独至多 E1 |
| Cell cycle | 细胞周期结构节点与 event 层级 | 细胞周期突变表型 E2；不得把周期表型解释为具体反应速率 |

人类 schema-only 示例：`taxon_id=9606`、示例组织 Uberon + 具体 CL term 待选，候选 EGFR/MAPK Reactome 通路只展示层级/实体。无一期人类细胞类型 bulk evidence，必须显示 `E0`、`human_evidence_missing`。演示 notebook `notebooks/stage_l_catalog_demo.ipynb` 展示一次酵母检索、一次人类上下文拒绝/骨架响应、冲突与许可拒绝；`tools/verify/verify_stage_l_catalog.py --offline --fixture` 校验确定性摘要、数据库完整性、禁用 readiness 字段和无网络行为。Notebook 只读夹具，不下载、不执行反应。

## 8. L-1 至 L-6 工作包（两波交付）

写入范围互不重叠；每个实现包含单元/验证测试，所有命令均离线执行。`tests/` 仅按各包注明新增 Stage L 用例，既有全套测试不是本任务要求。

| 顺序/波次 | 工作包、职责 | 独占写入范围 | 验收命令 |
|---|---|---|---|
| Wave 1 / L-1 | 来源调查与固定锁：版本、URL、许可、字节、SHA、行数；SGD 失败路径和本地接收约定 | `tools/data/stage_l_sources.py`；`tests/fixtures/stage_l_sources/` | `python3 tools/data/stage_l_sources.py --check --offline --fixture` |
| Wave 1 / L-2 | SQLite schema、SBML/BioPAX 解析、过滤与确定性构建 | `src/cytoweave/stage_l_catalog.py`；`tests/test_stage_l_catalog.py` | `PYTHONPATH=src python3 -m unittest tests.test_stage_l_catalog` |
| Wave 1 / L-3 | Ontology 投影、CellContextSpec、上下文拒绝规则 | `src/cytoweave/stage_l_context.py`；`tests/test_stage_l_context.py` | `PYTHONPATH=src python3 -m unittest tests.test_stage_l_context` |
| Wave 2 / L-4 | SGD E0–E2 证据归一、映射、冲突/缺失与许可拒绝 | `src/cytoweave/stage_l_evidence.py`；`tests/test_stage_l_evidence.py` | `PYTHONPATH=src python3 -m unittest tests.test_stage_l_evidence` |
| Wave 2 / L-5 | 查询响应与 H/I/K 纯数据接缝，readiness 默认关闭 | `src/cytoweave/stage_l_query.py`；`tests/test_stage_l_query.py` | `PYTHONPATH=src python3 -m unittest tests.test_stage_l_query` |
| Wave 2 / L-6 | 小型 fixture、离线集成 verifier、演示 notebook、文档验收 | `tools/verify/verify_stage_l_catalog.py`；`tests/fixtures/stage_l_catalog/`；`notebooks/stage_l_catalog_demo.ipynb`；`docs/design/stage-l-implementation.md` | `PYTHONPATH=src python3 tools/verify/verify_stage_l_catalog.py --offline --fixture`；`python3 tools/build_notebooks.py --check` |

Wave 1 是来源与结构底座；Wave 2 在 L-1/L-2/L-3 验收完成后并行推进证据和 query，再由 L-6 整合。文件分工需由维护者在共享任务板逐项拆分并设依赖：L-1→L-2；L-1→L-4；L-2+L-3→L-5；L-1…L-5→L-6。仅 L-6 写本表中集成 verifier/fixture/notebook/实现说明，避免多人改同一文件。

离线 CI 只验证已提交的小夹具；严禁下载外部源。完整验收还应运行 `python3 tools/verify/check_docs_links.py` 和 `PYTHONPATH=src python3 -m pytest tests/test_stage_l_*.py -q`，不运行全套测试作为 Stage L 前置。命令必须在实现后按项目现有 unittest package 布局校准；上述路径是提案，先确认 `tests` 可导入方式。

## 9. 风险、停止条件与严格门禁

| 风险 | 停止/拒绝条件 | 缓解措施 |
|---|---|---|
| SGD 归档不可达或路径迁移 | 无法取得可固定字节、版本或许可 | 记录 outage；API/GO/PO 映射 fallback 经审查后用；Reactome 结构可继续、SGD evidence 留空 |
| 版本 98 结构解析遗漏 | 行数/关系/参与者完整性不通过，解析器将 unknown class 丢弃 | fail closed；未知类原样保存或拒绝并计数，不能静默丢弃 |
| mapping 错配 | 同名异义、同源多基因或 species/taxon 不匹配 | 保留 ambiguous，回到 E0；人工复核并留审计记录 |
| Ontology 许可/版本不明 | 许可或版本 metadata 缺失 | 不打包 ontology term 投影，使用内部未映射 scope；阻断再分发 |
| 把候选结构误当模型 | 下游试图从 L response 直接执行 | 所有 readiness 字段 false；无 G4/overlay adapter；数值入口拒绝调用 |
| 上下文被超类扩大 | 跨物种、跨组织、细胞系与细胞类型混用 | 校验 taxonomy 与 anatomy；拒绝歧义，禁止隐式继承 |

以下是不可绕过的门禁：来源许可与输入 digest 必须存在；结构解析的未知项、拒绝项与行数差异必须可解释；冲突证据不得合并为正向支持；E0–E2 不能开启拟合/识别/执行；无明确物种与细胞上下文不得给证据结论；任何数据、版本、解析器更新都使旧 manifest 失效并重新审查。失败路径必须输出机器可读 `NO_GO` 与阻断项，而不是空列表或警告后继续。

## 10. 维护者决定与暂缓项

| 已定 | 实施时尚需确认 | 现在明确暂缓 |
|---|---|---|
| 酵母试点；物种限人+酵母；SGD pathway/phenotype；SQLite+JSON；小实体且真实数据丰富的超类选择标准 | SGD 的具体 phenotype/pathway 文件版本、精确归档 URL、文件许可/署名；是否把 GO 注释作为必需的 E1 辅助输入；Reactome 98 SBML 解析策略与 reaction/entity 计数；CL/Uberon/CLO 具体 ontology releases 与 license metadata | expression、phospho、perturbation；人类 bulk evidence；ontology 自动推理；动力学参数与模拟；拟合、识别、主动实验设计；跨物种/跨组织迁移 |

选择超类时评估「超类下实体数量少」与「有可审真实证据」两维：先以 yeast cell/fungal cell 作为窄范围试点，报告纳入的 pathway/entity/evidence 数量；不能用极少结构但无实验资料的类充数。任何扩展到人类细胞超类须提交独立来源与 context 证据评审，并经维护者批准。Stage L 交付可查询目录和可拒绝的证据解释接口后即达成，不以开放任何数值能力为目标。

## 核验来源

- Reactome 下载页、许可与版本化文件：<https://reactome.org/download-data>；<https://reactome.org/license>；<https://reactome.org/ContentService/data/database/version>。
- Reactome 98 路径及层级文件：<https://download.reactome.org/98/ReactomePathways.txt>；<https://download.reactome.org/98/ReactomePathwaysRelation.txt>；SBML <https://download.reactome.org/98/all_species.3.1.sbml.tgz>；BioPAX <https://download.reactome.org/98/biopax.zip>。
- SGD 下载页与 pathway portal：<https://www.yeastgenome.org/downloads>；<https://pathway.yeastgenome.org>；首页列出的 GO slim 映射 <https://downloads.yeastgenome.org/curation/literature/go_slim_mapping.tab>。
- QuickGO API：<https://www.ebi.ac.uk/QuickGO/annotations?taxonId=4932&limit=1>。
- OBO Foundry ontology 元数据：<https://obofoundry.org/ontology/cl.html>；<https://obofoundry.org/ontology/uberon.html>；<https://obofoundry.org/ontology/clo.html>。
