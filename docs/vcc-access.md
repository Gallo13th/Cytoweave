# VCC 2026 数据访问（赛后）

[控制包与核验](audit/vcc26/README.md) · [固定指纹](audit/vcc26/pins.json) · [来源](audit/vcc26/sources.json) · [核验器](../tools/analysis/vcc2026_intake.py)

2026 挑战赛在 2026-11-05 结束。官网的下载入口 `vcc datasets download` 只在登录且通过资格审核后可用；这里没有账号令牌，直接访问 `/api/cli/datasets` 返回 `401 missing_token`。2026-12-24 的替代路径和边界如下。

## 已取回：验证期 controls（A、B、C）

`biocourse-glt:~/aivc_data/cytoweave-dev/20261221-p0/vcc2026/controls/`

- `context_A.h5ad`、`context_B.h5ad`、`context_C.h5ad` 各 18,400 个非靶向对照细胞 × 18,533 个基因的原始计数；
- `gene_names.csv`（18,533 个符号的固定顺序）、`pert_counts.csv`（300 个靶）、`manifest.json`（`vcc2026-val-1`）。
- 六份文件的字节数和 SHA-256 见 [pins.json](audit/vcc26/pins.json)。来源与复核：[audit/vcc26/README.md](audit/vcc26/README.md)、[sources.json](audit/vcc26/sources.json)。

来源是公开镜像而不是 Arc 官方分发：GitHub `zihanye-med-sys/virtual-cell-challenge-2026` 的 Git LFS 对象，摘要与 LFS pointer 的 oid 一致；另从 Hugging Face `bendidiihab/vcc-2026-data` 重下三份 h5ad，SHA-256 相同。镜像使用仍受原 VCC 数据条款约束。

## 未取得

- **`controls-final`（D、E、F）**：没有找到可核验的公开副本。
- **验证/决赛真值**：没有公开；leaderboard API 只有汇总分数。

没有用 2025 H1 标签、PIE 摘要或自造背景填补这两项缺口。现有 H1 检查点的 300 个非对照 arms 只覆盖 2026 验证靶中的 25 个，不能把这批控制细胞当成该检查点的响应数据。

## 原官方入口（仅存档；需要合法账号）

1. 在 [VCC 门户](https://virtualcellchallenge.org/)登录或注册，按页面要求完成比赛登记。
2. 在 [Account → Credentials](https://virtualcellchallenge.org/app/credentials) 生成或使用已有的 API key。[官方 CLI 文档](https://vcc-cli-wiki.virtualcellchallenge.org/)说明新密钥只显示一次，重新生成会撤销旧密钥。不要将它发到聊天、写入脚本或保存到仓库。
3. 远端已安装 `vcc-cli 0.3.0`（`…/20261221-p0/df/cli/bin/vcc`）。在自己的终端运行 `tools/analysis/vcc_download.sh`；脚本用子进程环境变量做认证，先 `vcc whoami`、`vcc datasets list`，再按提示选择 `controls`（A–C）或 `controls-final`（D–F）。
4. 同一阶段的 ZIP、基因表、操作清单与 manifest 应一起保留，不能跨阶段混用；脚本不上传、不提交、不改账号。

官方包一旦到手，直接用 `tools/analysis/vcc2026_intake.py` 核验。它按 `docs/audit/vcc26/pins.json` 检查字节和 manifest，并拒绝对不上的任何文件。
