# 2026-12-24 公开检索：`controls-final` 与真值

这些是找 A/B/C 包时顺带查过的公开渠道，**不是不存在证明**。任何一处找到后都还要走 [pins.json](pins.json) 与 `vcc2026_intake.py` 的核验。

| 渠道 | 查询 / 范围 | 看到了什么 |
|---|---|---|
| GitHub 仓库搜索 | `"Virtual Cell Challenge 2026" in:readme`（87 个）、`vcc 2026 virtual cell challenge`（16 个）、`"controls-final" in:readme vcc`（24 个）、`"vcc2026 final" in:readme` 等 | 逐仓库的文件树/README：多为脚本和提交，没有 `context_D/E/F.h5ad` 或 `controls-final` 的字节副本 |
| GitHub issue/PR 搜索 | `vcc2026 context D`、`"vcc 2026" controls` 等 | 找到 final-phase 提交记录，未见数据附件 |
| Hugging Face 数据集搜索 | `vcc`（34）、`vcc2026`（6）、`virtual cell` 等 | 验证包的 A/B/C 出现在 `bendidiihab/vcc-2026-data`；其它为来源/预测表 |
| Hugging Face 全文检索 | `vcc2026`（12）、`Virtual Cell Challenge 2026`（2541）、`context_D`（135）、`context_D.h5ad`（0）、`controls-final`（0） | 无 D/E/F 或 controls-final 的命中 |
| Kaggle 数据集搜索 | `vcc controls`、`vcc final controls`、`vcc official controls` 等 | `davideferrante11/vcc-official-controls-r1`（只有 A/B/C 的 h5ad，用于字节数旁证）；`loxigicck/*` 为预测/profile 表 |
| Zenodo API | `virtual cell challenge 2026`、`vcc2026` | 只有 2025 的 `Virtual Cell Challenge Dataset`；无 2026 控制包 |
| GEO `esearch` | `"Virtual Cell Challenge"` | 30 条命中，摘要均不是 2026 比赛数据 |
| 官方接口 | `GET /api/cli/datasets`（无令牌） | `401 {"error":"missing_token"}`；官网说明下载需账号 |

另外检查了 3 个公开的 Git LFS 副本的验证期元数据：`zihanye-med-sys/virtual-cell-challenge-2026`（完整六文件）、
`KunaalAgarwal/virtual_cell_notebooks`（三份元数据 oid 一致）、`bendidiihab/vcc-2026-data`（三份 h5ad 摘要一致）。
它们都没有 D/E/F。
