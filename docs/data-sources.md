# 数据来源、许可与复现

本仓库只包含**小型、确定性的真实数据子集夹具**（`tests/fixtures/`），完整的公开来源文件一律不入库。各夹具目录内的 `snapshot.json` 记录了来源 URL、许可证、版本、来源文件字节数与 SHA-256；代码只信任这些声明并逐项校验。

## 1. 夹具清单

| 夹具目录 | 来源 | 许可 | 构造脚本 |
|---|---|---|---|
| `pbmc_1k_v3_subset/` | 10x Genomics 1k PBMC v3 chemistry | CC BY 4.0 | `tools/data/make_pbmc_subset.py` |
| `pbmc_1k_protein_v3_gex_subset/`、`pbmc_1k_protein_v3_adt_subset/` | 10x Genomics 1k PBMC with surface protein (CITE-seq) | CC BY 4.0 | `tools/data/make_citeseq_subsets.py` |
| `pxd006847_proteome_subset/` | PRIDE PXD006847，MaxQuant LFQ 蛋白强度 | EBI Terms of Use | `tools/data/make_intensity_subsets.py` |
| `plos_biology_metabolome_subset/` | PLOS Biology 2024（[doi:10.1371/journal.pbio.3002960](https://doi.org/10.1371/journal.pbio.3002960)），**Anopheles gambiae（按蚊，NCBI taxon 7165）胚胎 dsGFP 对照**的 LC-MS 代谢物峰面积 | CC BY 4.0 | `tools/data/make_intensity_subsets.py` |
| `plos_biology_metabolome_time_subset/` | 同上，6h / 24h / 38h 独立横截面切片（同一 `Anopheles gambiae` 胚胎 dsGFP 对照样本） | CC BY 4.0 | `tools/data/make_metabolome_time_subset.py` |
| `stage_e_demo_proteome_subset/`、`stage_e_demo_metabolome_subset/` | 同上（PRIDE / PLOS） | 同上 | `tools/data/make_stage_e_demo_intensity_subsets.py` |
| `reactome_*_release98.json` | Reactome release 98 结构快照 | CC0 1.0（数据内容） | `tools/data/make_reactome_snapshot.py` |
| `rhea_dme_metabolite_pathways/` | Rhea 2026_04 反应结构、ChEBI 映射、UniProt 2026_04 果蝇酶记录 | CC BY 4.0 | `tools/data/make_rhea_snapshot.py` |
| `stage_h_human_glycolysis/` | Reactome release 98 人胞质 HK/GPI/PFK 结构快照；Rhea 2026_04 人反应方向与 UniProt 人酶证据（HK1/GPI/PFKM）；调控证据仅保留 PMID/DOI 元数据 | Reactome CC0 1.0；Rhea/UniProt/ChEBI CC BY 4.0 | `tools/data/make_stage_h_reactome_snapshot.py`、`tools/data/make_stage_h_rhea_snapshot.py` |
| `kegg_like_cc0/` | 项目自写 synthetic KEGG-like fixture（不含真实 KEGG 数据） | CC0 1.0 | `tools/data/make_kegg_like_fixture.py` |
| `stage_k_data/`、`stage_k_gate/`、`stage_k_network/` | **仅项目自写合成夹具**（不含真实强度字节）；真实参照为 PRIDE PXD062515（HeLa EGF 时间序列）的 Supplementary Dataset EV2 完整强度表；数据公开发表且许可允许使用，完整表因体积与仓库策略 **`local_only`、不入库**，使用时注明来源 | 合成夹具 CC0 1.0；真实 EV2 数据集 CC0 1.0，论文（Chang 等，*EMBO Journal* 2026）CC BY 4.0 | `tools/data/stage_k_rebuild.py`（合成 `--check --synthetic`；真实仅在授权本地路径 `--evidence` 下只读重建） |
| `stage_l_catalog/`、`stage_l_context/`、`stage_l_evidence/`、`stage_l_query/`、`stage_l_sources/` | Stage L 自制合成夹具：SQLite 结构目录、CL/Uberon/内部 scope 本体投影、SGD 证据索引、派生查询期望与来源锁模板；**不含真实 Reactome/SGD/CL/Uberon/CLO 字节或其切片**，目录/证据等级仅用于发现与解释 | 全部自造 CC0 1.0 | `cytoweave.stage_l_*` 的 `write_fixture()`/`--write-fixture` 与 `tools/data/stage_l_sources.py`（`--write-template`/`--write-fixture`，显式维护者模式） |
| `stage_m_data/`、`stage_m_sources/` | Stage M 自制合成夹具：24 个合成细胞系的 RNA/突变/拷贝数/相对药物响应、7 条预注册文献主张表、来源锁模板与 4 个合成样本文件；**不含 DepMap/CCLE/PRISM 真实字节或其切片** | 合成夹具与样本 CC0 1.0；真实来源 DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 为 CC BY 4.0，完整数据 `local_only` | `cytoweave.stage_m_data.write_synthetic_fixture()`；`tools/data/stage_m_sources.py --write-fixture`（维护者模式） |

### 1.1 Stage L 声明来源的版本、许可与限制（元数据，非数据字节）

Stage L 的来源锁模板只记录**声明层元数据**；真实完整文件不入库（`local_only`），未核验字段在锁中保持 `null` 并在检查报告中记为 `unverified`。`tests/fixtures/stage_l_sources/` 与 `tests/fixtures/stage_l_evidence/catalog/` 等目录中的字节全部为项目自造合成数据（CC0 1.0）。

| 来源 | 固定版本 / 锚点 | 许可 | 核验状态与限制 |
|---|---|---|---|
| Reactome | release **98**（仅用版本化 `/98/` URL，禁止跟随 `/version/` 别名） | **CC0 1.0** | 知识库数据；`ReactomePathways.txt` 1,596,703 bytes、ETag `587a5eb…`、SHA-256 与行数已固定（全物种 23,652 行：人类 2,889 / 酵母 851）；关系文件 23,762 行。这些是**通路行数**，不是 reaction/event 数；完整文件与 SBML/BioPAX 仅本地保存 |
| SGD phenotype | 无官方 release id；以 `Last-Modified` + SHA-256 为快照锚点 | **CC BY 4.0**（站点页脚 `rel="license"`） | 202,998 行；文件体无独立许可头，因此**每个发布版本都必须复核**许可；完整表 `local_only`，仓库只放合成行 |
| SGD GO-Slim | 同上（HTTP archive 与 downloads 主机均为备选入口） | **CC BY 4.0**（站点级声明，逐版本复核） | 57,671 行；GO-Slim 映射只是功能注释辅助，**永不作为表型实验证据**，也不能提升到 E2 |
| Cell Ontology (CL) | **v2026-11-13** 固定 OBO 资产（purl 仅作入口，不取可变 latest） | **CC BY 4.0** | 仅可投影稳定 ID/label/parent，不拷贝大本体；CL 尚无已审真菌/酵母细胞 term，因此试点超类使用 Cytoweave 内部 scope ID 并标记 `ontology_mapping=unresolved`，不伪造 accession |
| Uberon | **v2026-11-05** 固定 OBO 资产 | **CC BY 3.0**（注意：不是 CC BY 4.0） | 仅用于人类解剖槽位；Uberon 组织/器官节点**不等于细胞类型**，不得据此推断 CL cell class |
| Cell Line Ontology (CLO) | 无可固定版本（发布目标为可变 `master`） | CC BY 4.0（来自 OBO Foundry registry 元数据） | 2026-12-11 发布资产 TLS 连接失败，版本/字节/SHA-256 均无法固定，因此 **CLO 术语投影保持阻塞**；只保留可核验的 registry 许可元数据 |

### 1.2 Stage M 声明来源的版本、许可与限制（元数据，非数据字节）

Stage M 的来源锁同样只记录**声明层元数据**；真实完整矩阵不入库（`local_only`），未核验字段在锁中保持 `null` 并在离线检查报告中记为 `unverified`，因此**不得把声明字节数当作已验证字节**。fixture 模式下锁中 5 个真实来源的 `download_urls` 为空：既不联网、也没有把可变 portal 地址解析成固定下载 URL；真实获取只能走显式 opt-in 的 `--probe`/`--download`（只写仓外目录）与随后的离线 `--build-lock` 本地再钉定，完成后才能固定逐文件字节与 SHA-256。

| 来源 | 固定版本 / 锚点 | 许可 | 核验状态与限制 |
|---|---|---|---|
| DepMap Public（CCLE 多组学发布合集） | **19Q4 v3**（figshare doi `10.6084/m9.figshare.11384241.v3`） | **CC BY 4.0** | 声明总量 6,759,579,658 B；SHA-256 与逐文件字节未核验（`unverified`），完整合集 `local_only` |
| CCLE RNA 表达 / 拷贝数 / 突变 | **19Q4**，随 DepMap Public | **CC BY 4.0** | 声明规模 1,249 × 19,144（RNA）、1,682 × 27,639（CN）、1,666 × 18,798（突变）；逐文件字节与 SHA-256 未核验，`local_only` |
| PRISM Repurposing 二次筛选 | **19Q4 v4** | **CC BY 4.0** | 声明总量 1,010,555,140 B、1,448 化合物 × 最多 489 细胞系；化合物名映射与逐 claim 药物覆盖未在真实数据上核验，`local_only` |
| CCLE RPPA（蛋白） | 19Q4（899 × 214） | **许可未核验，且不随主资源继承** | 一期排除（`excluded=true`、`rppa_license_not_inherited=true`）；文件级许可/字节/SHA 核验通过前不得作为视图加入 |

来源许可参考：

- 10x Genomics 数据集使用条款：<https://www.10xgenomics.com/datasets>
- EBI Terms of Use：<https://www.ebi.ac.uk/about/terms-of-use>
- Reactome License Agreement：<https://reactome.org/license>
- SGD downloads（站点级 CC BY 4.0 许可声明）：<https://www.yeastgenome.org/downloads>
- OBO Foundry 本体登记（CL/Uberon/CLO 许可与版本元数据）：<https://obofoundry.org/>
- Cell Ontology：<https://obophenotype.github.io/cell-ontology/>；Uberon：<http://uberon.org>；CLO：<https://github.com/CLO-Ontology/CLO>
- Rhea license disclaimer：<https://www.rhea-db.org/help/license-disclaimer>
- UniProt license：<https://www.uniprot.org/help/license>
- ChEBI license：<https://www.ebi.ac.uk/chebi/aboutChebiForward.do>
- DepMap / CCLE：<https://depmap.org/portal/>；figshare 发布（DepMap Public 19Q4 v3）：<https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241>
- PRISM Repurposing：<https://depmap.org/repurposing/>
- Creative Commons CC0 1.0：<https://creativecommons.org/publicdomain/zero/1.0/>；CC BY 4.0：<https://creativecommons.org/licenses/by/4.0/>

第三方材料的完整归属声明见仓库根目录 [NOTICE](../NOTICE)。

## 2. 从完整来源重建夹具

仓库内置夹具足以离线复现全部契约测试与 Notebook。如需重新下载完整来源文件并逐字节重建夹具：

```bash
python3 -m venv "$HOME/aivc_data/pipeline-venv"
"$HOME/aivc_data/pipeline-venv/bin/pip" install 'openpyxl>=3.1,<4'
"$HOME/aivc_data/pipeline-venv/bin/python" tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

也可仅核对目录与摘要，跳过重建：

```bash
python tools/data/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python tools/verify/verify_real_data_snapshots.py
```

管线行为：

- 只解包 10x 压缩包中声明允许的文件，其余文件不写入磁盘。
- 在临时目录重建夹具后，与版本化夹具逐字节比对；一旦出现差异、来源漂移或 HTTP 错误即阻断执行。
- 连接失败时，可改用 `curl` 重试一次。
- 不会覆盖或“修复”仓库既有夹具，也不改写 `tests/fixtures/`。

最近一次端到端运行结果保存在 [reports/real-data-pipeline-report.json](reports/real-data-pipeline-report.json)。

## 3. 数据使用边界

这些夹具只用于**观测层契约演示**，不构成：

- 真实细胞拟合、绝对分子数、绝对浓度或绝对速率；
- 唯一动力学识别、反应通量或个体轨迹；
- 跨生物学上下文的联合观测。

跨生物学上下文（人 PBMC、人 HeLa、**Anopheles gambiae 按蚊胚胎**）的联合会被 `E-CONTEXT-001` 拒绝。 Stage K 的真实 EV2（PRIDE PXD062515）为公开发表数据（CC0/CC BY），完整表与实测产物因体积与仓库策略留在仓外 `local_only` 目录；真实准入在发行版未运行逐输入线性证据与预注册时保持 `NO_GO`，不产生绝对浓度/速率或因果结论。 Stage L 的 SQLite 目录、细胞上下文与 E0–E2 证据索引只用于发现、解释与审查：仓库内条目全部来自**自制合成夹具**（CC0 1.0），真实 Reactome 98 / SGD / CL / Uberon / CLO 完整数据保持 `local_only`，`fit`/`identify`/`execute` 与 E3/G4 声明继续关闭。Stage M 的细胞系多组学状态与文献主张复核只使用**自制合成夹具**（CC0 1.0），真实 DepMap Public 19Q4 v3 / PRISM Repurposing 19Q4 v4 全量矩阵保持 `local_only` 且不入库，CCLE RPPA 因许可不继承而一期排除；真实数据读取、绝对 IC50、因果/临床/前瞻主张继续关闭。具体断言见 [数据语义边界](design/data-boundaries.md)、[Stage E 真实组学演示](design/stage-e-real-omics-demo.md) 与 [Stage L 设计](design/stage-l-pathway-catalog-and-cell-superclasses.md)。

物种来源必须显式区分：上述 PLOS Biology 代谢组夹具属于 **Anopheles gambiae（按蚊，taxon 7165）**；`rhea_dme_metabolite_pathways/` 中的 Rhea 反应结构与 UniProt 果蝇酶记录属于 ***Drosophila melanogaster*（taxon 7227）**，是独立的结构/证据来源，不是按蚊实验证据，也不构成同物种验证。跨物种绑定按 `E-CONTEXT-001` 拒绝，仅保留观测层分析。

## 4. 新增数据夹具规范

提交新夹具前必须满足：

1. 来源为公开、可重复获取的固定版本（release / DOI / 固定文件），并记录 URL 与检索日期。
2. 在 `snapshot.json` 中记录每个来源文件的字节数、SHA-256 及适用许可证。
3. 只有许可证允许再分发时，才可提交派生数据；否则只能保留构造脚本，不得提交派生数据。
4. 只提交确定性的最小必要子集；完整来源文件存放在 `local-data/`，不得入库。
5. 构造脚本置于 `tools/data/`，且能通过 `tools/verify/` 中的真实适配器复核。
6. 若数据涉及个人可识别信息或受控访问（如 dbGaP、EGA），不得提交任何记录级数据。

### 4.1 接入新数据的推荐顺序

来源固定之后，数据接入按以下顺序推进；字段级要求与拒绝条件以[数据语义边界](design/data-boundaries.md)为准，模块与流水线见[架构文档](architecture.md#39-aivc-数据接入流水线)：

1. 固定原始数据、release/DOI 与许可证，计算 SHA-256 并建立 `dataset_ref`；
2. 清点轴、形状、单位与缺测掩码；
3. 建立版本化的实体/分析物映射；
4. 编写版本化 `ObservationSpec`，声明模态、观测变量、坐标、设计与 `intended_claims`；
5. 声明 `ObservationKernel`：计数用原始 UMI 计数核，强度用对数正态 + 检测限左删失核；空间数据另需坐标、支持域与边界；
6. 先做观测绑定并检查观测级就绪，用合成 latent state 对 `log_prob` 做单元测试；
7. 再绑定真实数据；运行 `validate_model` / `validate_problem` / `validate_compilation` 与声明门禁（`validate_claims` / `ClaimGateReport`）；
8. 先评估描述性分布目标；只有同时具备物理时间、充分观测设计、机制映射与后端能力时，才申请 `fit_ready` / `identify_ready`。

不得把归一化表达、batch-corrected 值、latent embedding 或伪时序坐标直接送入原始计数似然；不得由空间相关直接断言扩散，也不得把相对强度或静态代谢物浓度表述为绝对量或通量。

## 5. 参考教材与版权材料

设计文档引用了雷锦志《系统生物学：建模、分析、模拟》（上海科学技术出版社，2010）中的数学对象与公式。本仓库**只包含提炼整理的数学骨架**（[reference/](reference/)），不含逐页原文转录或疑点登记表；相关材料保存在维护者本地工作区（`private/`），不随仓库分发，也不通过 Issue/PR 接收。如需核对某条 `TR-NNN` 疑点，请引用设计文档标注的编号与页码，不要要求仓库提供原书内容。

| `stage_m_real`（Zenodo 24386492） | PRISM 19Q4 + DepMap 24Q4 药物响应/多组学 benchmark；完整矩阵 local-only，仓库只保留聚合报告/图 | CC BY 4.0（Zenodo、PRISM、DepMap） | `tools/analysis/stage_m_real_prism_report.py` |
| `stage_n`（PRISM 19Q4 + DepMap 19Q4） | 真实剂量响应（701,004 行）、剂量级 LFC、表达/突变/CN；完整矩阵 local-only，仓库只保留合成夹具、报告与代码 | CC BY 4.0（PRISM、DepMap） | `src/cytoweave/stage_n_drugs.py`、`stage_n_model.py`（本地只读；完整矩阵 local-only） |