# AIVC 增补数据调研 · 第二轮

2026-12-25 · [上一轮 VCC 2026 接入](vcc26/README.md) · [D/F 校准审计](benchmarks/df-calibration.md) · [候选表](data-round2-candidates.tsv) · [GSE295214 机读记录](data-round2-gse295214.json) · [H1-screen 测试结果](h1screen-test.md) · [数据访问](../vcc-access.md)

## 0 结论

**第一优先是 `GSE295214`：Pan et al. 2026 的 H1 hESC 全基因组 CRISPRi Perturb-seq。**它是 H1 同细胞系、同 CRISPRi 读出，最多可把 143 个有效设计行的覆盖扩大到数千个目标。但它不是可直接无脑并表的“免费训练集”：目标基因与 VCC 2025 高度重叠，严格评测时必须做隔离。

本轮查到的规模与可获取性：

- `GSE295214`：2,978 个靶基因，85 个 10x H5 文库；GEO 的 `GSE295214_RAW.tar` 为 **8,340,520,960 字节**，已完整下载、解包并通过 85 个 H5 的结构核验。85 个矩阵合计 **1,521,921 个 barcode**、5,986,817,338 个非零计数、每文件 38,606 个 Gene Expression 特征和 6,638 个 guide 特征、370 个 non-targeting guide 特征。`0.93M` 是第三方汇总/论文分析过滤后的近似细胞数，不等于 GEO 矩阵的 barcode 总数；两者不要混写。
- **必须排除的标签重叠**：这 2,978 个靶中有 **131 个**已在 VCC 2025 非对照目标集里（Test 43/100、Validation 26/50、Training 62/150），另有 **66 个**在 VCC 2026 的 300 靶里。两者并集 188 个；排除后还剩 **2,790** 个干净靶，其中 2,489 个有 GO/KEGG 注释、301 个缺注释；2,489 个有注释靶中会有 **2,047 个新设计行**，不在现有 301 个 H1 设计行里。
- 全部 85 个 H5 已下载并解包到远端 `~/aivc_data/system_cell_aivc/local-data/external/pan2026-h1/raw/`；85 个 H5 的清单、逐文件细胞数、tar SHA-256 和 85 个 H5 的 SHA-256 已固定（见[机读记录](data-round2-gse295214.json)、[逐文件盘点](data-round2-gse295214-cells.tsv)和[文件哈希](data-round2-gse295214-raw.sha256)）。
- 第二优先是 **Feng et al. 2026 的 34 个 iPSC 系**（7,226 个靶、~200 万细胞，MIT，数据量 7.93 GB + 9.12 GB）和 **TeloHAEC 炎症状态 Perturb-seq**（864,115 个细胞、1,740 个扰动、CC BY 4.0）。它们用于供体/背景/刺激状态迁移，不是 H1 同背景替代品。
- **X-Atlas/Pisces**（25.6M 细胞、16 个背景）是应关注的新资源，但本次检查时 Hugging Face 仓库只有 README/LICENSE，数据仍是 `Coming Soon`；不能计入当前可用数据。已发布的 X-Atlas/Orion 有 559.7 GB、CC BY-NC-SA 4.0，体量不适合现在整包拉取。
- 本轮快速复查没有找到新的公开 `context_D/E/F` 或 `controls-final` 可下载文件；这与 [12 月 24 日的 2026 控制包记录](vcc26/search-log.md) 一致。

完整候选见 [data-round2-candidates.tsv](data-round2-candidates.tsv)。下面的“优先”是按**对当前 D/F 弱点的增益**排序，不是按论文知名度排序。

## 1 检索范围与方法

检索日期 2026-12-25。先用发现式检索找资源，再回到 GEO/E-utilities、Europe PMC、bioRxiv API、DataCite、Zenodo、Hugging Face 镜像和论文 XML 核对元数据。

| 源 | 主要用途 | 备注 |
|---|---|---|
| NCBI GEO GDS / E-utilities | accession、样本数、标题、摘要、补充文件 | 对 `GSE295214/GSE314342/GSE264667/GSE220974/GSE218566` 等逐条核验 |
| Europe PMC / bioRxiv API / Crossref | 论文、作者、年份、DOI、开放状态 | bioRxiv API 返回 `license: cc_by` 等字段 |
| DataCite / Zenodo | figshare/Zenodo 的标题、许可、字节数 | DataCite 可读；figshare API 在本机/远端都返回 403 |
| Hugging Face 镜像 | 数据集文件树、大小、dataset card | `hf-mirror.com` 可读；直连 huggingface 超时 |
| `web_search` | 发现近期论文、GEO、仓库 | 只作发现，未把摘要数当作验证结果 |

主要查询词（原样保留，便于重查）：

```text
H1 human embryonic stem cell CRISPRi Perturb-seq dataset public 2025 2026
GSE295214 H1 hESC CRISPRi Perturb-seq
A genome-scale single cell CRISPRi map of trans gene regulation across many human pluripotent stem cell lines
Genome-scale perturb-seq in primary human CD4 T cells
X-Atlas/Pisces dataset
X-Atlas Orion dataset download HCT116 HEK293T Perturb-seq
CRISPRai perturbation sequencing pairwise combinations
PerturbSci-Kinetics GEO data availability
time-resolved Perturb-seq dataset CRISPR single cell RNA-seq public GEO
CRISPR rescue Perturb-seq single cell dataset public
```

这不是一次 PRISMA 式的穷尽检索；没有命中数、没有许可证的条目都留在“待核”，没有写成已取得。正式的字节数/哈希以远端文件和 [候选表](data-round2-candidates.tsv) 为准。

## 2 第一优先：Pan et al. 2026 H1 hESC 全基因组 Perturb-seq

- **论文/数据**：Pan, Saunders, Replogle, Weissman, Zhuang；bioRxiv `10.64898/2026.05.16.725005`；GEO `GSE295214`；GEO 下载文件为 `ftp.ncbi.nlm.nih.gov/geo/series/GSE295nnn/GSE295214/suppl/GSE295214_RAW.tar`。
- **规模**：2,978 个靶、85 个文库；每个 H5 都有相同的 38,606 个 Gene Expression 特征与 6,638 个 guide capture 特征（含 370 个 non-targeting guide 特征）。85 个矩阵实测合计 **1,521,921 个 barcode**、**5,986,817,338 个非零计数**；逐文件细胞数 1,858–63,014。arXiv:2611.37759 的汇总表列约 **0.93M 细胞**，对应论文进一步要求单 guide、guide UMI ≥20、至少 500 个基因非零之后的过滤口径；本报告不把这个近似分析数当作 GEO 文件里的 barcode 数。
- **已验证的单元格结构**：抽查 `GSM8943725_jan_12_GEX_F8_sg_C5_filtered_feature_bc_matrix.h5`，1,858 个 barcodes、13,131,805 个非零计数、总 UMI 107,485,768；矩阵为 10x feature-barcode 格式，基因表达和 guide capture 在同一 H5 的 `feature_type` 中分开。38,606 个 Gene Expression 特征；与 VCC 18,080 个基因符号交集 **17,701**，因此进入现有 D/F 基因轴前必须做符号映射并处理 379 个缺失基因。
- **为什么值钱**：当前的 H1 D/F 设计只有 301 个操作、143 个独立行；这份新数据的 2,790 个干净靶中有 **2,047 个新设计行**。这直接对准上一轮审计的 `extension 95/100` 和“正确–错配增量只有 0.0199”的弱点，而不是再增加一批同设计的细胞。
- **泄漏风险（必须前置处理）**：

| VCC 目标面板 | H1 screen 中的重叠靶 / 面板大小 |
|---|---:|
| VCC 2025 Training | 62 / 150 |
| VCC 2025 Validation | 26 / 50 |
| VCC 2025 Test | 43 / 100 |
| VCC 2026（300 靶） | 66 / 300 |

  所以不能把它整体并入训练后再报 VCC 2025 Test。最保守的方案是从 screen 中删除与 VCC 2025+2026 的并集重合的全部 188 个靶；剩余 2,790 个用于新行覆盖/外部验证，并在预注册的 design-row/操作留出上报告增益。若只做 VCC 2025 重测，仍至少删除 131 个 VCC 2025 靶。交叉验证、feature 选择和基因轴映射都必须在留出之前冻结。
- **许可**：bioRxiv API 给出文章 `cc_by` (CC BY 4.0)；GEO 记录本身没有单独的 license 字段。把“论文 CC BY”与“GEO 数据使用条款”分开写，不把论文许可当作数据许可的自动替代。
- **采集状态**：完整 `GSE295214_RAW.tar`（8,340,520,960 B；SHA-256 `a925b04a1aafe8657cb91c232fe1f21cdb0dd9b35409462cd7667bddb5609787`）已落盘并解包；85/85 个 H5 的文件大小与 GEO filelist 一致，基因特征顺序在 85 个文件中完全相同。`cells.tsv` 与 `raw.sha256` 保存在远端原始目录。

## 3 其他候选

| 资源 | 背景 / 扰动 | 规模 | 入口 / 许可 | 本轮状态 |
|---|---|---|---|---:|
| Feng et al. 2026 iPSC map | 34 个 iPSC 系 / 26 个供体；7,226 个基因；全基因组 + targeted | 近 200 万细胞 | DOI `10.1016/j.xgen.2025.101076`；counts `10.6084/m9.figshare.27989294`，processed `10.6084/m9.figshare.26819743`；MIT | 元数据核验；未下载 |
| GSE314342 CD4+ T | 4 个供体、3 种刺激状态、rest/stim | 22M 细胞，577 个 GEO 样本 | GEO `GSE314342`；Cell 2026 DOI `10.1016/j.cell.2026.08.002`；原始 tar 160 GB | 元数据核验；未下载 |
| TeloHAEC | 内皮细胞、未处理 vs IL-1β+TNFα；1,740 个扰动 | 864,115 细胞 | Zenodo `10.5281/zenodo.18792213`；CC BY 4.0；全量 53.29 GB，state 7.31 GB | 元数据核验；未下载 |
| X-Atlas/Orion | HCT116 + HEK293T；~18,903 个蛋白编码基因；guide abundance 可作敲低代理 | 8M 细胞 | bioRxiv `10.1101/2025.06.11.659105`；data DOI `10.25452/figshare.plus.29190726`；CC BY-NC-SA 4.0；559.7 GB | 元数据核验；不立即整包下载 |
| GSE220974 CRISPRai | K562；CRISPRa + CRISPRi 成对组合 | 24,661 细胞 × 23,760 特征；292 个 guide_group/94 个 guide_group2；RNA matrix 286 MB gz | GEO `GSE220974`，SuperSeries `GSE220976`；Nat Biotechnol 2025 DOI `10.1038/s41587-024-02213-3` | 已下载全部 13 个补充文件（289 MB）并读到维度；适合检验 `组合扰动/交互` |
| GSE218566 PerturbSci-Kinetics | 人类细胞系；nascent + whole transcriptome + sgRNA | 98,315 细胞 × 59,429 基因；204 个 target_genes；699 个 guide 特征；RAW.tar 516 MB | GEO `GSE218566`；Nat Biotechnol 2024 DOI `10.1038/s41587-023-01948-9` | 已下载并解包；是动力学读出，不是严格时间序列 |
| X-Atlas/Pisces | 16 背景，7 个 CRISPRi screen；HCT116、HEK293T、HepG2、iPSC、Jurkat rest/active 等 | 25.6M 细胞 | bioRxiv `10.64898/2026.03.18.712807`；HF `Xaira-Therapeutics/X-Atlas-Pisces`；CC BY-NC-SA 4.0 | **仅 README/LICENSE，数据 `Coming Soon`，不可用** |
| GSE264667 TRADE 扰动图谱 | Jurkat + HepG2（day 7）；多 screen | 224 samples；RAW.tar 15 GB | GEO `GSE264667`；Nat Genet DOI `10.1038/s41588-025-02169-3` | 元数据核验；未下载；非 H1，降级备用 |

其他已存在的数据（VCC 2025 H1、Replogle 2022、Norman 2019、Adamson 2016、Norman 五划分等）已在[上一轮 AIVC 基准调研](aivc-benchmarks.md)和[横评](benchmarks/README.md)里登记，本轮不重复写进“新发现”。

**没有找到可直接复用的 CRISPR rescue 单细胞时间序列数据。**GSE220974 是双向/成对组合，GSE218566 是代谢标记的动力学读出，两者都不等于“扰动 + 救援”或“多时间点”。把这一点写成需求缺口，而不是拿近似数据集冒充。

## 4 数据增补顺序与验收

1. **先把 GSE295214 作为“新行”而不是“更多同一行”接入。**下载完成后核对 85 个 H5、guide target 列表、2,790 个干净靶，并生成冻结的 design-row manifest；先用 design-row / operation 分组留出验证，再决定是否重训。不要以 VCC 2025 Test 上的结果反复调。
2. **再拿 Feng 2026 iPSC map 做背景/供体扩展。**它适合回答“同一个靶在不同 iPSC 遗传背景里是否反转”；先将 34 个 cell line / 26 个 donor 作为分组变量，留出整组，不把同供体的多个 cell line 当作独立重复。MIT 许可比许多数据更干净。
3. **稀疏对照优先用 GSE220974（组合）、GSE218566（动力学）和 TeloHAEC（炎症状态）。**它们补的是“组合/时间/环境”维度，不能代替 H1 同背景数据；先做小规模接入和格式验证，再考虑全量。
4. **X-Atlas/Orion 与 X-Atlas/Pisces 先作为外部参考。**Orion 的 559.7 GB 和 NC 许可不适合立即全量训练；Pisces 数据尚未发布。它们最有价值的是 guide-level 敲低效率/剂量信息和 16 背景条件迁移，而不是“再多 2500 万个细胞”本身。
5. **本轮不下载 VCC 2026 controls-final。**公开入口未找到，不能把 2025 的 H1 或 A/B/C controls 伪装成 D/E/F；先只做 2026 目标集重合检查（H1 screen 66/300 已经做了）。

验收仍沿用上一轮：先在留出操作/设计行上超过原模型、零变化和质心；再报告 D/F 的 DES、PDS、MAE、正确减错配 DES、按真实 N 分层和固定预算。新增数据如果没有让**留出操作**而非训练 recall 增益，就不进入生产权重。

## 5 复算与落盘

远端已保存（不提交大矩阵进 Git）：

```text
~/aivc_data/system_cell_aivc/local-data/external/pan2026-h1/
  filelist.txt
  GSE295214_RAW.tar          # 8,340,520,960 B; sha256 in archive.sha256
  raw/*.h5                   # 85 files, 7.8 GiB
  raw.sha256                 # 85 per-H5 SHA-256
  cells.tsv                  # per-file cells, features, nnz, targets

~/aivc_data/system_cell_aivc/local-data/external/gse220974/
  # 13 files, 289 MB; RNA matrix is 23,760 x 24,661 with 98,324,326 nnz

~/aivc_data/system_cell_aivc/local-data/external/gse218566/
  GSE218566_RAW.tar           # 516 MB; extracted into raw/
  raw/*.mtx.gz, *.tsv.gz, *.csv.gz
```

可复算的小检查：

```python
import h5py, numpy as np
h = h5py.File("GSM8943725_jan_12_GEX_F8_sg_C5_filtered_feature_bc_matrix.h5", "r")
types = h["matrix/features/feature_type"][:].astype(str)
names = h["matrix/features/name"][:].astype(str)
assert len(h["matrix/barcodes"]) == 1858
assert sum(types == "Gene Expression") == 38606
assert sum(types == "CRISPR Guide Capture") == 6638
```

逐文件盘点见 [data-round2-gse295214-cells.tsv](data-round2-gse295214-cells.tsv)；tar 和逐 H5 的哈希分别见 [archive sha256](data-round2-gse295214-archive.sha256) 与 [raw sha256](data-round2-gse295214-raw.sha256)。两个小型数据集的下载哈希在 [GSE220974](data-round2-gse220974.sha256) 与 [GSE218566](data-round2-gse218566.sha256)。

候选元数据与来源：见 [data-round2-candidates.tsv](data-round2-candidates.tsv)。本轮没有修改模型权重，也没有把候选数据混入任何现有 VCC 评分或 D/F 权重。
