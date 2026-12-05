# 数据来源、许可与复现

本仓库只携带**小型、确定性的真实数据子集夹具**（`tests/fixtures/`），完整公开来源文件一律不入库。每个夹具目录内的 `snapshot.json` 记录来源 URL、许可证、版本、来源文件字节数与 SHA-256；代码只信任这些声明并逐项校验。

## 1. 夹具清单

| 夹具目录 | 来源 | 许可 | 构造脚本 |
|---|---|---|---|
| `pbmc_1k_v3_subset/` | 10x Genomics 1k PBMC v3 chemistry | CC BY 4.0 | `tools/data/make_pbmc_subset.py` |
| `pbmc_1k_protein_v3_gex_subset/`、`pbmc_1k_protein_v3_adt_subset/` | 10x Genomics 1k PBMC with surface protein (CITE-seq) | CC BY 4.0 | `tools/data/make_citeseq_subsets.py` |
| `pxd006847_proteome_subset/` | PRIDE PXD006847，MaxQuant LFQ 蛋白强度 | EBI Terms of Use | `tools/data/make_intensity_subsets.py` |
| `plos_biology_metabolome_subset/` | PLOS Biology 2024（[doi:10.1371/journal.pbio.3002960](https://doi.org/10.1371/journal.pbio.3002960)），LC-MS 代谢物峰面积 | CC BY 4.0 | `tools/data/make_intensity_subsets.py` |
| `plos_biology_metabolome_time_subset/` | 同上，6h / 24h / 38h 独立横截面切片 | CC BY 4.0 | `tools/data/make_metabolome_time_subset.py` |
| `stage_e_demo_proteome_subset/`、`stage_e_demo_metabolome_subset/` | 同上（PRIDE / PLOS） | 同上 | `tools/data/make_stage_e_demo_intensity_subsets.py` |
| `reactome_*_release98.json` | Reactome release 98 结构快照 | CC0 1.0（数据内容） | `tools/data/make_reactome_snapshot.py` |
| `rhea_dme_metabolite_pathways/` | Rhea 2026_04 反应结构、ChEBI 映射、UniProt 2026_04 果蝇酶记录 | CC BY 4.0 | `tools/data/make_rhea_snapshot.py` |

来源许可参考：

- 10x Genomics 数据集使用条款：<https://www.10xgenomics.com/datasets>
- EBI Terms of Use：<https://www.ebi.ac.uk/about/terms-of-use>
- Reactome License Agreement：<https://reactome.org/license>
- Rhea license disclaimer：<https://www.rhea-db.org/help/license-disclaimer>
- UniProt license：<https://www.uniprot.org/help/license>
- ChEBI license：<https://www.ebi.ac.uk/chebi/aboutChebiForward.do>

第三方材料的完整归属声明见仓库根目录 [NOTICE](../NOTICE)。

## 2. 复现完整来源

仓库中的夹具足以离线重现全部契约测试与 Notebook。若要从完整来源重新下载并逐字节重建夹具：

```bash
python3 -m venv "$HOME/aivc_data/pipeline-venv"
"$HOME/aivc_data/pipeline-venv/bin/pip" install 'openpyxl>=3.1,<4'
"$HOME/aivc_data/pipeline-venv/bin/python" tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

也可只做目录/摘要核对而不重建：

```bash
python tools/data/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python tools/verify/verify_real_data_snapshots.py
```

管线行为：

- 只解包声明允许的 10x 成员，其他成员不会写出。
- 在临时目录重建后与版本化夹具逐字节比较；任何差异、来源漂移或 HTTP 错误都会阻断。
- 连接错误允许一次 curl 回退。
- 不会覆盖或"修复"仓库中的夹具，也不改写 `tests/fixtures/`。

最近一次端到端结果保留在 [reports/real-data-pipeline-report.json](reports/real-data-pipeline-report.json)。

## 3. 数据使用边界

这些夹具只用于**观测层契约演示**，不构成：

- 真实细胞拟合、绝对分子数、绝对浓度或绝对速率；
- 唯一动力学识别、反应通量或个体轨迹；
- 用于同一上下文之外数据的联合观测。

跨生物学上下文（人 PBMC、人 HeLa、果蝇胚胎）的联合会被 `E-CONTEXT-001` 拒绝。具体断言见 [数据语义边界](design/data-boundaries.md) 与 [Stage E 真实组学演示](design/stage-e-real-omics-demo.md)。

## 4. 新增数据夹具的政策

提交新夹具前必须满足：

1. 来源是公开、可再次获取的固定版本（release / DOI / 固定文件），并记录 URL 与检索日期。
2. `snapshot.json` 记录每个来源文件的字节数与 SHA-256，以及适用许可证。
3. 许可证允许再分发；不允许的（例如禁止再分发的数据）只能保留构造脚本，不得提交派生数据。
4. 只提交确定性、最小必要的子集；完整来源文件属于 `local-data/`，不得入库。
5. 构造脚本放在 `tools/data/`，并在 `tools/verify/` 中可通过真实适配器复核。
6. 若数据涉及个人可识别信息或受控访问（如 dbGaP、EGA），不得提交任何记录级数据。

## 5. 参考教材与版权材料

设计文档引用雷锦志《系统生物学：建模、分析、模拟》（上海科学技术出版社，2010）的数学对象与公式。仓库**只包含派生的数学骨架整理**（[reference/](reference/)），不包含逐页转录原文或疑点登记表；相关材料保存在维护者本地工作区（`private/`），不随仓库分发，也不通过 Issue/PR 接收。若你希望复核某条 `TR-NNN` 疑点，请引用设计文档中的编号与页码，而不是要求仓库提供原书内容。
