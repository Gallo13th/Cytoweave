# Cytoweave 本地能力清单

2026-12-21，范围为新增调度文件前的工作树。对应[任务表](../design/aivc-tasks.tsv) P0.1–P0.4。状态只覆盖表中注明的检验范围。

## 基线与复核

- 分支 `main`，HEAD 为 `e5b788e7d517e7f6afee565375e3533dffc85636`。暂存区无变更。已有修改涉及 CI、文档导航、数学目录和 AIVC 问题清单。另有 126 个未跟踪文件，涉及 docs 53、src 10、tests 15、tools 48。仅从提交或 GitHub 版本恢复会丢失这部分工作。
- 在 `biocourse-glt:~/aivc_data/cytoweave-dev/20261221-p0/` 保留 `baseline/`、独立运行副本与 `proof/pre/` 下的分支、提交历史、状态、差异及文件清单。按 Git 跟踪与未忽略的未跟踪文件取并集，共 765 项。清单 SHA-256 为 `8cb46ea3b215be25868990542725becca81592a7c28b38d24b3ba1607fa7ef61`。在远端基线目录用 `sha256sum -c ../proof/pre/snapshot.sha256` 逐文件通过。此快照不包含 Git 历史对象、忽略的数据或环境。
- 对比 `dist/evidence-69ef2c90/cytoweave-0.1.0-py3-none-any.whl` 与基线。归档 SHA-256 为 `69ef2c907b9b6350e307c3f94bc82ee9d40f4da9d7ba22f172003b0043056489`。按包内相对路径和字节比对，118 个 Python 文件完全一致。其他同版本构件不可按版本号代替该构件。此比较未覆盖非代码资源及干净环境安装测试。
- 远端 Python 3.12 隔离环境，安装上述 wheel 后以 `PYTHONPATH=src:.` 检验快照源码。收集 3,575 项。基线 CI 明列的 24 个 pytest 文件，加上 KEGG 来源、公共接口和环境测试，合计 276 项通过，另有 14 项子测试通过和 6 条警告。依赖、收集和回归记录见 `proof/env.txt`、`proof/collection.log`、`proof/baseline-tests.log`。

## 基线缺陷与重放

修改前副本 `baseline-suite/` 使用 Python 3.12.10、NumPy 2.5.5、SciPy 1.18.1、SQLite 3.49.2。执行 `PYTHONPATH=src:. python -m pytest -q` 得到 **3,516 通过、49 失败、10 跳过**。完整日志 `proof/full.log` 的 SHA-256 为 `ab5c898dcc278e8f310770b4ab7100c7b002157da66226741b92ae8217854d14`。以下为重建到临时目录后的差异，详见远端 `proof/inspect_baseline.py` 和 `proof/inspect.log`。

| 模块 | 失败数 | 可复核现象 |
|---|---:|---|
| Stage I benchmark | 1 | 三份 NPZ 只有 value_intensity 数组变化。main、n0、n1 的最大绝对差分别约为 1.78×10⁻¹⁵、1.25×10⁻⁹、1.67×10⁻¹⁶ |
| Stage J model / recovery | 17 + 20 | 重建 observations.tsv 有 24 个 response_value 不同，最大绝对差约 2.2×10⁻⁹。摘要不一致会令下游加载失败 |
| Stage K model | 5 | network.json 中 max_abs_separation 等字段末位变化，并改变清单摘要 |
| Stage L catalog / evidence | 4 + 2 | catalog.sqlite 只在偏移 98、99 不同，写入版本号为 3046000 与 3049002。两份 SQL 逻辑导出逐行相同。清单及依赖该摘要的证据校验失败 |

**控制复跑。** 只将 NumPy、SciPy 切换至 Stage I 清单中的 1.26.4 和 1.15.3，重跑原失败用例，49 项仍失败。临时重建复查得到相同的上述差异。见 `proof/replay.log` 和 `proof/inspect-replay.log`。只固定这两个依赖不足以解决问题。Python 补丁版本、平台、数学库等因素尚未隔离，也未证明差异对下游判定无影响。

本轮增加调度检查后，单独复跑与首批相同的回归集合并加入 29 项新测试，**305 项通过**。见 `proof/regression-final.log`。该范围未包含上表失败用例。

## 复用决策

| 能力 | 状态 | 已有入口与处置 |
|---|---|---|
| 任务定义、边界与预测界 | LOCAL_VERIFIED | [数学目录](../math/README.md) 已到第 39 章。保留 identification、estimability、prediction_bounds 及其已测例子。每个命题的 Lean 证明另验 |
| 多来源迁移与跨研究比较 | LOCAL_VERIFIED | 复用 parameter_transfer、transfer、comparators、response_baselines 的回归案例及[参数迁移实测](parameter-transfer.md)。生产迁移仍需独立留出 |
| 模型与速率语义 | LOCAL_UNVERIFIED | specs 中的 ReactionSpec、ModelSpec、ProblemSpec、ObservationKernel 与 rates 中的 RateDAG 作为源端。需逐项验证外部投影，禁止仅从净矩阵还原复合物 |
| 证据和结论 | LOCAL_UNVERIFIED | pathway、stage_l_evidence、stage_o_graph 各有 EvidenceRecord。先写兼容映射和碰撞测试，再接 claims。保留旧数据的可读性 |
| 通路和分层数据 | LOCAL_VERIFIED | 复用 knowledge_graph、pathway_reference、kegg_source 的受测接口。[人 K-562 多层证据](k562-evidence.md) 覆盖 RNA、核糖体足迹、蛋白、代谢物及 KEGG hsa00010。参考通路、GO 注释和 Rhea 反应分别登记，不能用共注释推定活性 |
| 发现、恢复与设计 | LOCAL_UNVERIFIED | 先复核 stage_i_discovery、stage_j_design、stage_j_recovery、stage_k_recovery 的假设空间及负对照。已有模拟不能充当独立真实验证 |
| K-562 校准 | LOCAL_VERIFIED | 已测代码及既有[校准报告](k562-calibration.md)。本次基线测试未重做原始数据分析 |
| 独立机制发现 | BLOCKED | 既有研究已看过终点，主检验部分材料同团队同日。须另找合格留出并审查隐藏机制泄漏 |
| 数学与推断后端 | UPSTREAM_UNVERIFIED | 快照未见 Lean 子工程。首批三项固定输入见下，其他外部候选仍待分批核验 |
| 证书绑定与跨后端对照 | PLANNED | P1.2–P2.6 为已有对象加适配层，保持核心 wheel 可独立使用 |

数据沿用远端 `~/aivc_data/system_cell_aivc/local-data/` 与 `~/aivc_data/k562-calibration/`。源数据、授权材料、构建缓存和完整日志留在远端。仓库记录来源、脚本、版本、摘要和允许公开的结果。

**已有失败案例。** 两个主检验的等权基因 RMSE，校准动力学分别为 0.2231 和 0.2098，校准末值为 0.2225 和 0.2082。动力学超过训练均值，但在两组均输给校准末值。逐基因多数获胜与总体损失升高可以同时成立。后续保留末值和直线对照，按研究、时间和读数分层，拒绝用同一结果事后选优势区间。

## 首批来源审查

[资产表](external-asset-disposition.tsv) 中 PINNED 仅表示冻结源码和声明。CANDIDATE 的短横线表示未知。只有独立构建、测试和人工审查均通过才升级为 VERIFIED。优先级 P0 中其余资产在各自首次使用前冻结。

| 项目 | 可复核的上游输入 | 审查结果 |
|---|---|---|
| Mathlib | [版本来源](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/lake-manifest.json) · [工具链](https://github.com/leanprover-community/mathlib4/blob/5ed2965256430c3649e86755f9576b54eca72435/lean-toolchain) · [许可](https://github.com/leanprover-community/mathlib4/blob/5ed2965256430c3649e86755f9576b54eca72435/LICENSE) | 采用 CRNT-Lean 锁定的修订。Lean 4.34.0，Apache-2.0 |
| CRNT-Lean | [包配置](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/lakefile.toml) · [许可](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/LICENSE) | MIT，Lean 4.34.0，Mathlib v4.34.0。排除清单无有效条目，仍需运行公理审计 |
| CRNT-Gym | [包配置](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/pyproject.toml) · [后端](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/crnt_gym/backend/lean.py) · [许可](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/LICENSE) | MIT，Python ≥3.10。与本项目 ≥3.11、<3.14 的交集含 3.12。持久 REPL 需同版 Lean，首验采用独立进程 |

远端 `upstream/` 两份 codeload ZIP 的提交标识与锁定值一致，归档完整性检查通过。

| 归档 | SHA-256 |
|---|---|
| crnt-lean.zip | `1e84d1074fa8318ec4b0d54f7fd8ff6bc4a8ae26d049956bc0e77caba66ccb12` |
| crnt-gym.zip | `11e16edcd8f1f8cc7727bd9a3023cbbdde45f3208770298b3688a0807926f5ed` |

本项目为 Apache-2.0。当前仅计划独立依赖和进程适配，尚未复制上游源码。按顶层许可保留版权、许可、适用的 NOTICE 和修改记录，移植或分发前复查逐文件声明、传递依赖和数据条款。远端初查 PATH 缺少 Lean、Lake 及 Julia。版本声明层面相符，运行兼容性、证明范围和第三方再分发仍待单独核验。
