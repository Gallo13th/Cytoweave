# VCC 公开成绩审计与参数更新

[数学判据与更新方程](../../math/46-score-update.md) · [上一版 H1 边界](../challenge-bounds.md) · [来源快照摘要](sources.json)

## 哪些成绩需要质疑

按 [2025 官方存档](https://virtualcellchallenge.org/2025)、[2026 官方决赛接口](https://virtualcellchallenge.org/api/leaderboard?get_final=true)及[规则 3](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics-brief.md)核对。公开表共 1032 行，跨表有重复队伍。**现有证据中没有一条已报数值违反已核对的硬边界**。仍缺私有预测、背景级评分与完整测试锚点，不能就此证明每个模型的可复现性。

| 已附逐行表 | 行数 | 数值矛盾 | 有缺项 | 口径 |
|---|---:|---:|---:|---|
| [2025 决赛](25_final.tsv) | 100 | 0 | 0 | 官方公开前百，100 个操作 |
| [2025 验证](25_validation.tsv) | 100 | 0 | 0 | 50 个操作，单独比较 |
| [2025 Generalist](25_generalist.tsv) | 25 | 0 | 6 | 六行缺显著数 Spearman，保留空值 |
| [2026 决赛](26_test.tsv) | 807 | 0 | 0 | 测试 D/E/F，锚点均为 r1 |

status 列中 untrusted 表示本行值与协议矛盾，flags 给出原因。incomplete 表示缺项，compatible 表示通过所列必要条件。pct_ 列将同表有值条目映射到 0 至 1，越高越好，并列取中秩。2025 的 pds_skill 以均匀名次为零点。2026 的 score_ 为官方已标度值，overall 为公开总分。Generalist 排名沿用存档 rank，不能用原三项总分代替。

2026 全部 807 行总分都与六项平均一致，最大差约 3.33×10⁻¹⁶。标度 MSE 有 523 行为零，标度 NMAE 有 18 行落在 −6，需用原始误差区分截断后的并列。原始 MSE 最大 2472.19，NMAE 最大 76.52，均代表高误差，不能按比例指标判为越界。2025 决赛 DES 最低 0.088915，Generalist 最低 0.121472，两张表不能混用。

## H1 参数从 0.5 更新到 1

[拟合记录](h1-update.json) · [细胞评分明细](h1-detail.tsv) · [配对比较](h1-paired.tsv) · [调用量上界](h1-updated-budget.tsv)

训练 150 个操作，按留一法最小化全基因响应平方误差，通路权重达到允许区间右端点。无 GO/KEGG 重叠时仍用均匀权重。验证和测试组计数 MSE 分别从 0.003482、0.002918 降至 0.003467、0.002887。组计数测试 MAE 从 0.024432 略升至 0.024446。以下是另一种测量口径，按前一轮完全相同的训练细胞样本、随机数、400 个预测细胞与 cell-eval 0.8.2 重新生成并评分。

| H1 Test | 原权重 | 更新后 | 改善的面板内 95% 区间 | 公开前百中原始值更好的条目数 |
|---|---:|---:|---:|---:|
| DES ↑ | 0.001498 | 0.004527 | [0.001816, 0.004523] | 100 |
| MAE ↓ | 0.031805 | 0.031293 | [0.000331, 0.000691] | 2 |
| PDS ↑ | 0.5146 | 0.5258 | [0.0011, 0.0244] | 98 |

更新后 2656 个显著调用，1268 个命中，固定调用量的宏平均 DES 上界升至 0.109925。100 项逐项检查通过。该上界可超过公开前百最低 DES，但当前只实现约 4.12%。BECN1 和 STXBP1 仍然无调用。采用种子 42 配对重抽 5000 次，区间描述本面板内的变化，未包含跨研究、共享对照和生成随机性。此前已经看过测试结果，因此属回顾性开发。同口径假设下的数值比较不能换算为官方名次。保留原默认模型，更新权重作为可显式加载的候选参数。

## K562 的两种数据约束

**新时间点。** [GSE268768](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE268768) 新下载 GSM8298664、GSM8298665 两份人源 3 h 表。沿用 [P5](../p5-validation.md) 原有分组和 Count 列过滤，比较快组和慢组的中位 log₂ 变化差。先保存 6 h 推出的 3 h 预测，随后读入新时间点。原 P5 三点假设与本次连续参数模型分开保存。

| 参数或观测 | 数值 |
|---|---:|
| 连续工作先验均值 | 0.500000 |
| 6 h 后均值 | 0.459917 |
| 3 h 条件预测 | −0.996199 |
| 3 h 两重复 | −1.377008、−1.374478 |
| 联合后验均值 / 精度 | 0.479133 / 130.213617 |

新预测的绝对误差约 0.380，比固定一半迁移的 0.290 更差。时间线性假设需要继续验证，更新后的参数不能再用同一 3 h 数据证明泛化。[连续参数记录](p5-update.json) · [六份表的哈希](counts-sha256.json)

**跨研究。** 将[已锁定的 PIE Replogle 数据](../../math/transfer-sources.tsv)中 K562 的 DDX6、GEMIN5 响应与 [GSE330222](../gse330222.tsv) 对齐。GFI1B 缺同操作源响应。只保留两项均受检、有唯一 HGNC 映射、双平台共有且去掉三靶点的 6433 个基因。源端使用预处理 delta_p，目标端采用各平台组计数按一万归一化再取 log1p 减对照，两端预处理不保证完全相同。仅在另一操作的另一平台拟合一个缩放系数。

| 目标 | 操作 | 系数 | 零变化 MSE | 直接迁移 | 校准后 |
|---|---|---:|---:|---:|---:|
| Parse | DDX6 | 0.3084 | 0.004259 | 0.011866 | 0.004372 |
| Parse | GEMIN5 | 0.3577 | 0.001379 | 0.004180 | 0.001477 |
| 10x | DDX6 | 0.1443 | 0.006205 | 0.009184 | 0.005343 |
| 10x | GEMIN5 | 0.1367 | 0.002674 | 0.004183 | 0.002416 |

[四个留出结果](cross-update.tsv)均优于直接迁移，只有 10x 两项优于零变化。目标研究内部两平台同批分池，源研究也只有一份，不能按四个独立研究统计。下一次检验应保留整项研究，在同平台独立重复上估计噪声，再交叉交换平台和研究，检验缩放是否稳定。

## 跨细胞背景留出

[四背景参数与结果](contexts.tsv)使用已锁定的 [PIE Replogle–Nadig](https://huggingface.co/datasets/arcinstitute/PIE_replogle_nadig_essential) 预处理响应。取四种细胞共同的 638 项操作，去掉全部相应靶基因后保留 6004 个维度。每轮只用三个源背景，在其内部轮流用两个背景的同操作均值预测第三个，合并平方损失估计单一缩放参数。随后用三个源背景的同操作均值乘此系数，预测整份留出背景。共同操作和受检轴是已知的面板设计信息，留出响应只评分。表中均为 MSE。

| 留出背景 | 系数 | 源端所有操作均值 | 零变化 | 同操作直接均值 | 更新后 |
|---|---:|---:|---:|---:|---:|
| HepG2 | 0.4640 | 0.006366 | 0.007021 | 0.006026 | 0.005565 |
| Jurkat | 0.4838 | 0.006256 | 0.006477 | 0.006036 | 0.005220 |
| K562 | 0.5156 | 0.004376 | 0.003804 | 0.005063 | 0.003247 |
| RPE1 | 0.4833 | 0.010375 | 0.012145 | 0.009461 | 0.010062 |

更新后四个背景均优于零变化和源端所有操作均值。RPE1 不及同操作直接均值。各折共享数据，不能将它们视为四次独立临床或实验室验证。这里的响应 MSE 与 2026 的带噪声抵扣、背景锚点和细胞提交要求的比赛 MSE 不可互换。

## 远端重放

工作目录为 biocourse-glt 上的 ~/aivc_data/cytoweave-dev/20261221-p0/bounds。依赖[既有环境](../../math/phase2-environment.txt)、[前轮输入](../challenge-refresh.md)和[双平台原始文件](../challenge-bounds.md)。下列命令在重放目录运行，D 指向远端 local-data，REPO 指向代码树，P5、FAST 指向原始 P5 目录和前轮 H1 输出。输入计数、官网快照和预测 DE 表均保留在远端。来源网页更新可能改变快照摘要。

~~~bash
export PYTHONPATH="$REPO/src:$REPO" OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8 POLARS_MAX_THREADS=4
python -m tools.analysis.vcc_reports
python -m tools.analysis.p5_update "$P5" >p5-update.json
python -m tools.analysis.k562_update
python -m tools.analysis.h1_update >h1-update.json
mkdir -p calibrated
ln -sf "$(realpath "$FAST/labels.npy")" "$(realpath "$FAST/norm.npy")" calibrated/
(cd calibrated && python -c 'import json; from tools.analysis.h1_vcc import score; score(json.load(open("../h1-weight.json"))["weight"])')
python -m tools.analysis.h1_bounds calibrated --updated
python -m tools.analysis.h1_paired_update "$FAST" calibrated 25_final.tsv
cp calibrated/updated/detail.tsv h1-detail.tsv
~~~
