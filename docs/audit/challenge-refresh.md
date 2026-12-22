# AIVC 挑战更新 · 2026-12-22

[逐题状态](challenge-matrix.tsv) · [定义与来源](challenge-coverage.md) · [配对差值](challenge-gaps.tsv) · [上一轮数据审计](comparators.md)

逐项对齐原 27 项和 [Open Problems 的 14 个入口](https://www.openproblems.bio/benchmarks/)。这份目录混合科学目标、任务和赛事。未取得同题预测的行保留未评分。以下均为公开数据回顾。模型选择和数据历史已曝光，不能把本轮当成新盲测。

## Arc 2025 H1

[官方数据](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md)。Test 共 100 个操作、132,670 个扰动细胞、38,176 个共享对照、18,080 个基因。本次补齐细胞级分布输入。每个训练操作沿用原有随机 16 细胞样本，模拟每个测试操作 400 个细胞，另取训练文件中 400 个对照。注释混合权重为均匀与归一化 Jaccard 各一半，无重叠退回均匀。模板、均匀混合和注释混合共用随机种子。模板是独立的 400 个训练对照。取样数不同于测试观测，每行指标按操作等权。

| 细胞预测 | DES ↑ | MAE ↓ | PDS ↑ |
|---|---:|---:|---:|
| GO/KEGG 注释混合 | .001498 | .031805 | .5146 |
| 均匀训练混合 | .000635 | .032074 | .5119 |
| 对照模板 | .000916 | .034294 | .5103 |

三组各 100 行无缺分。原评分器报告真实矩阵 178,449 个无限 log₂ 倍数变化，三组预测分别有 86,495、86,300、84,900 个。沿用其默认处理，未自行填入伪计数。

相对均匀抽样，注释混合的 MAE 改善 .000269 [.000132,.000403]，68 胜 32 负，NSDHL、HMGCS1 改善最多，COASY、EPHX1 退步最多。DES 收益 .000863 [.000387,.001373]，47 胜 36 平 17 负，但绝对命中仍很低。PDS 收益 .0027 [−.003,.009]。计算只用一个抽样种子。均匀混合是细胞生成基线；[直接使用默认均值的比较](comparators.md)只有两项组均值指标，不混合口径。

使用 [cell-eval](https://github.com/ArcInstitute/cell-eval) 0.8.2 vcc 三项原始分量和 pdex 0.3.0。真实矩阵按全组深度中位数 54125.5 归一化取 log1p，与此前独立组均值逐元素最大差 3.56e-8。[秩计算](../../tools/analysis/h1_ranks.py)复用排序后的共享对照。对目标值 x，贡献为对照中小于 x 的个数加一半等值个数。并列修正从每组 t³−t 改为合并后组大小的同一函数。每个操作每隔 127 列与原内核核对 U 与 p；另有全并列、分离、实际对照规模测试。官方指标函数原样使用。该加速和细胞构造均属本地复算。[赛事总结](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up)列出 BM_xTVC 获胜，缺同版本逐操作预测及归一化锚点，不能反推参赛名次。

另一个问题是对组计数做 log₂(1+CPM) 后减对照。核岭对合并均值 MSE 从 .025649 减到 .024427，100 个操作只赢 34 个，平均收益 .001222 的 95% 区间为 [−.000276,.003053]。这个模型没有生成细胞分布，不把它的 MSE 当作 VCC 成绩。

## Arc 2026 跨背景

按[官方赛后报告](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up)，测试为 AC16、MOLM13、U-87MG，300 个靶点中 171 个未在验证面板出现。六项逐细胞系以背景均值和拆半参考归一化后等权。下表均为官方归一化收益，高者更好。

| 团队 | 总分 | PDS | MSE | NMAE | Fidelity | Reach | Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| BioInsight AI Lab | .4399 | .8313 | .6842 | .4399 | .1908 | .4288 | .0642 |
| FlowState | .3348 | .8363 | .3632 | .3286 | .1695 | .3128 | −.0018 |
| X-team | .3263 | .7346 | .4681 | .3038 | .0659 | .3186 | .0667 |

本轮查验 [Arc 公开桶](https://storage.googleapis.com/storage/v1/b/arc-institute-virtual-cell-atlas/o?prefix=virtual-cell-challenge%2F&delimiter=%2F)仅列 2025。未取得三系完整真值和同版评分锚点。Cytoweave 的分数与距冠军差值均未定义，[H1 上移用六项评分器](phase2-results.md)不能代替它。

## 同题论文和供体迁移

[Norman 复算](comparators.md)使用作者 5 折共 155 条 test 损失，先按组合平均到 97 个单位。固定单臂已知，用训练双臂估计全局缩放，平均 L2 为 2.4583。相对原加性降低 .2637 [.1401,.3960]，相对 Geneformer 降低 .9600 [.7303,1.1891]，相对 GEARS 降低 1.5648 [1.3591,1.7597]，相对 scGPT 降低 2.1733 [1.9227,2.4245]。七个外部方法均用作者逐条损失，未重新训练。优势仅对应此归一化、已测单臂和双组合切分。

IFN 跨来源先在供体内平均细胞类型，再按五位供体等权。全基因标定分类型模型 MSE .33857 对合并均值 .46810，5/5 改善，收益 .12953 [.11511,.14154]。样本少且同一研究，不能外推到五家实验室。另见 [P4 跨平台失败](p4-validation.md)。

## 重放

使用 [Python 环境](../math/phase2-environment.txt)，D 指向远端 local-data，PYTHONPATH 包含项目根和 src。工作目录需容纳标准化矩阵。原始来源和输入见[既有协议](comparators-plan.md)。

```bash
export NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
python -m tools.analysis.h1_test
python -m tools.analysis.h1_vcc
python -m tools.analysis.challenge_refresh
```

[差距计算](../../tools/analysis/challenge_refresh.py)用已有逐例结果复算并纳入新评分。gain 正值表示本方法更好。仅取双方有定义的配对，报告有效分母，种子 42 配对重抽 5000 次。排名依赖共同候选、组合共享单臂，区间描述给定面板内的变化，未做多重校正。
