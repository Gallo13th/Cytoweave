# P1 验收记录

2026-12-21 · biocourse-glt · [数学说明](../math/40-p1.md) · [阶段任务](../design/aivc-tasks.tsv) · [资产锁](external-asset-disposition.tsv)

## 结论与复现

六项按受限接口验收。部署在远端研究目录，保留上游原件和失败日志。未发布到 PyPI，未替换系统 Python。以下命令在已部署主机重放，不下载数据。

```sh
ssh biocourse-glt
cd ~/aivc_data/cytoweave-dev/20261221-p0
bash work/tools/verify/replay_p1.sh "$PWD"
```

[脚本](../../tools/verify/replay_p1.sh)按环境隔离两个 Lean 版本。最终验收记录在 proof/replay-p1-final.log 和 proof/p1-replay.fkSM6Y2H/。Cytoweave 0.1.0 的安装目录为 p1/runtime，复用远端已有科学计算依赖。p1/dist-project 内 wheel 的 SHA-256 为 66edfdd49c960dabdc464bffa4eb8c5264bc387d61837ef1f50c6cfb920c6523。该版本号沿用项目声明，区分构建请使用文件摘要。测试数据与上游后端单独部署。安装后首次四池测试依赖默认源码目录而失败，现显式给出测试文件所在目录。原记录在 proof/wheel-crnt-default-fixture.log。

| 测试组 | 实测 | 验收内容 |
|---|---:|---|
| wheel.log | 160 通过，11 个子测试 | 模型投影、求值、Lean、旧门禁、观测交换和参考模型 |
| gym.log | 190 通过 | 适配包运行上游原测试 |
| grn.log | 5 通过 | 含 3 个内核判定 |
| conformance.log | 31/31 | GRN 原始互操作案例 |
| catalog.log | 470 通过，19 个子测试 | Stage L 原件、重建、篡改、CLI、Reactome 98 |

上述重放无跳过。另行扩展回归 proof/p1-expanded.log 有 516 项通过、6 条警告。普通环境跳过的 4 项 Lean 测试已在上述各自的工具链通过。不能外推为全仓库无失败。Stage I–K 的既有重建差异仍留在 P3.5。

## 可直接检查的正反例

[示例脚本](../../tools/verify/p1_certificate.py)在已部署根目录执行。proof/p1-certificate.json 保存两份完整模型、反应网络、计量矩阵、数值结果、生成的 Lean 文本、公理、记录和两份 ClaimGateReport。

```sh
export PATH="$PWD/p1/lean-4.34.0-linux/bin:$PATH"
export GIT_CONFIG_GLOBAL=/dev/null
export CRNT_LEAN_PATH="$PWD/upstream/crnt-lean-7386777488a41efd92e6abc2bccf889fb611660e"
p1/runtime/bin/python -I work/tools/verify/p1_certificate.py
```

原模型经 validate_model 校验，弱可逆性证据状态为 proved，结构请求获 ALLOW。将正向速率换成单独的状态叶后，网络相同而模型摘要发生变化。该速率缺少声明的质量作用参数，申请全局稳定性得到 NOT_TESTABLE。早期反例只删除变量，导致实体引用先在投影阶段被拒绝，见 proof/replay-p1.log。最终测试另用同时缺失实体和变量的结构投影检验模型门禁。

## P1.1 至 P1.4

1. [上游独立验证](crnt-preflight.md)记录 Mathlib 与 CRNT-Lean 工具链。1,397 个声明的公理报告没有缺项或未批准项。Gym 原版 186/190，验收仅覆盖独立适配版本。
2. [真实双路径测试](../../tests/test_crn_evidence.py)从 ModelSpec 一路调用固定 SHA-256 的 analyze，另一路生成匿名整数网络，在锁定 Lean 项目内运行内核并逐条检查公理。未调用神经网络。单向网络证明弱可逆的否定，可逆网络证明弱可逆和零亏格。另测假命题、超时、缺失工具、协议错配、证据污染和模型变更。只存证据指纹，不从磁盘缓存直接放行。
3. [语义投影测试](../../tests/test_crn_projection.py)覆盖出生死亡、重复通道、跨区室、同净变化异复合物、重命名，以及仓库 Stage H 人糖酵解四池的五个通道。与原生 state_change_matrix 逐项比较。当前只接受显式、标量、有序反应网络。
4. [Claim Gate](../../src/cytoweave/claims.py)的 validate_structural_claim 接收模型和证据，返回原有 ClaimGateReport。只允许重新验证的指定极性结构命题。Pathway、Stage L、Stage O 的同名记录通过 from_source 转为来源记录。来源、未决、模型错配以及结构证据申请稳态或振荡一律不能放行。质量作用资格检查仅针对声明，未对具体初值或观测成立性作出承诺。

### Stage L 可复现条件

相同逻辑内容不保证 SQLite 字节相同。系统 3.49.2 的文件头不同，pysqlite3 3.46.0 的未占用区域也不同。远端使用 [SQLite 3.46.0 原始归档](https://www.sqlite.org/2024/sqlite-amalgamation-3460000.zip)，SHA-256 为 712a7d09d2a22652fb06a49af516e051979a3984adb067da86760e60ed51a7f5。仅在校验子进程预载以下构建，原件及断言不变。

```sh
cd p1/sqlite
gcc -fPIC -shared -DSQLITE_ENABLE_COLUMN_METADATA=1 -DSQLITE_SECURE_DELETE=1 sqlite-amalgamation-3460000/sqlite3.c -o libsqlite3.so -lpthread -ldl -lm
```

[Reactome 通路](https://download.reactome.org/98/ReactomePathways.txt)和[层级](https://download.reactome.org/98/ReactomePathwaysRelation.txt)均匹配 [Stage L 登记摘要](../../src/cytoweave/stage_l_catalog.py)。人 2,889 条、酿酒酵母 851 条、层级边 3,751 条。未据通路目录推断动力学参数。

## P1.5 与 P1.6

[受限交换及真实 MAPK 数据](exchange-preflight.md)单列支持矩阵。Boehm 真实测量与 BioModels 公开方程的检验目的不同。

GRN-Lean 使用 Lean 4.31.0，内含 CRNT 依赖 99137993e729c8add247388718a22a0e0f393dab，和主线隔离。直接 Git 获取失败后按清单从 GitHub codeload 获取十份归档，核验 git get-tar-commit-id，重放副本把依赖定位改为本地路径。该改动会产生依赖类型提示。Mathlib 在其根目录恢复 8,542 个缓存文件。完整 GRN 与 analyze 构建 17,157 个作业成功，有未使用变量警告。日志在 grn/archive.log、root-cache.log、archive-cert.log、archive-build.log。原测 31/31，独立生成负自环、三节点负环和两次抑制的正环并在内核通过。

[有符号图测试](../../tests/test_signed_graph.py)包含 1,200 节点长环、200 节点全正稠密图和预算耗尽反例。一般混合符号图的简单环枚举最坏仍为指数级。内核接口限制 8 个节点和 16 条边，只核验具体有符号图，不为生物调控来源或振荡背书。
