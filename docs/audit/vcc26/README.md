# VCC 2026 控制包：赛后接入与核验

[数据访问记录](../../vcc-access.md) · [固定指纹](pins.json) · [来源](sources.json) · [机读核验](controls.json) · [每背景摘要](controls.tsv) · [靶重叠](overlap.tsv) · [核验器](../../../tools/analysis/vcc2026_intake.py)

2026 挑战赛已在 2026-11-05 结束。门户的 `vcc datasets download` 需要已登记账号的令牌，这份工作里没有取得过令牌，因此没有走官方下载。这里记录 2026-12-24 从**公开镜像**取回并逐字节核验的部分，以及没有取得的部分。

## 已取回：验证期 controls（A、B、C）

远端目录：`biocourse-glt:~/aivc_data/cytoweave-dev/20261221-p0/vcc2026/controls/`。六份文件的字节数和 SHA-256 固定在 [pins.json](pins.json)；合计 662,118,034 字节。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `context_A.h5ad` | 224,973,316 | `f22e7196…31fe3e` |
| `context_B.h5ad` | 210,966,111 | `41557555…c782380` |
| `context_C.h5ad` | 226,056,691 | `e090e7c7…0c02e0` |
| `gene_names.csv` | 119,295 | `25bfa667…f0e47201` |
| `pert_counts.csv` | 1,906 | `f57edd7b…373b3276` |
| `manifest.json` | 715 | `2c2b5d42…1cc676f5` |

**来源。** 主下载是 GitHub 公共仓库 `zihanye-med-sys/virtual-cell-challenge-2026`（commit `061eb1d9c5b76b5b0f4465469801210ca628faca`）里的 Git LFS 对象。下载后的 SHA-256 与各 LFS pointer 的 `oid` 完全相同，字节数也与 pointer 的 `size` 相同。另从 Hugging Face 镜像 `bendidiihab/vcc-2026-data`（revision `4602ef24…`）重下了 `sources/context_{A,B,C}.h5ad`，三份摘要相同；Kaggle `davideferrante11/vcc-official-controls-r1` 报告的三个 h5ad 字节数也相同（只核了文件列表）。镜像不是 Arc 官方分发，使用仍受原 VCC 数据条款约束，见 [sources.json](sources.json)。

**Manifest。** `season=2026`、`partition=val`、`panel_id=vcc2026-val-1`、contexts `A/B/C`、18,533 个基因、300 个靶、每个背景 18,400 个对照细胞、每个操作 400 个细胞、46 个 `ntc_id`。

**结构核验。** 用 [vcc2026_intake.py](../../../tools/analysis/vcc2026_intake.py) 按 pins 和 manifest 检查，没有读入响应真值：

| 背景 | 细胞 | 基因 | nnz | 深度中位数 | 深度 min / max | 最大单计数 | `ntc_id` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 18,400 | 18,533 | 109,910,478 | 20,109 | 3,275 / 52,420 | 977 | 46 × 400 |
| B | 18,400 | 18,533 | 101,546,777 | 19,946 | 710 / 42,666 | 1,753 | 46 × 400 |
| C | 18,400 | 18,533 | 108,213,983 | 20,034 | 3,447 / 50,965 | 2,462 | 46 × 400 |

三份矩阵的 `X` 都是 CSR、只存正值、整数计数；`obs` 只有三列 `target_gene`（全部为 `non-targeting`）、`context`（与文件名一致）、`ntc_id`；`obs` 索引唯一；`var` 名称与 `gene_names.csv` 的 18,533 个符号同序且无重复。`pert_counts.csv` 的 300 个靶唯一、全在基因轴内、不含对照。

**对现有 D/F 的含义。** 这 300 个靶与现有 H1 检查点 `arms` 的 300 个非对照操作只重合 25 个：15 个 `in_span`、10 个 `extension`，列在 [overlap.tsv](overlap.tsv)。该检查点最多能对这 25 个靶给出已登记的支持状态；其余 275 个连 2025 年那张注释设计的行空间都没有进入。这里没有新增模型结论，也**没有**把 2026 的 300 个靶偷偷混入 2025 的 arms/支持表。

## 未取得

- **`controls-final`（D、E、F）**：2026-12-24 在 GitHub 仓库/README 检索、Hugging Face 全文检索、Kaggle、Zenodo 和 GEO 中都未找到可核验的公开副本（[检索记录](search-log.md)）。没有下载，也没有用别的背景拼成它的替代品。
- **真值**：验证和决赛的扰动后细胞表达都没有公开，leaderboard API 只有汇总分数。不能把任何公开的 2025 H1 标签或 PIE 摘要当成 2026 标签。

## 重放

在持有该包的远端运行。脚本只读 662 MB 包并写小表；不重新下载、不复制矩阵进仓库。

```bash
cd ~/aivc_data/cytoweave-dev/20261221-p0/work
PYTHONPATH=src:. ../refresh/env/bin/python -m tools.analysis.vcc2026_intake \
  ~/aivc_data/cytoweave-dev/20261221-p0/vcc2026/controls \
  --out docs/audit/vcc26/controls.json --tsv docs/audit/vcc26/controls.tsv
PYTHONPATH=src:. ../refresh/env/bin/python -m pytest -q tests/test_vcc2026_intake.py
```

`docs/audit/vcc26/controls.json` 是这一次运行的机器可读记录，含六个文件的摘要、manifest、基因轴、操作清单和逐背景计数。改动 pins 的任何一项、manifest 的字段或任一矩阵，核验都会抛异常。
