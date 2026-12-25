# 四十九、MAE 约束下的 H1 模型选择与外部比较

**历史试验**　下文的候选筛选和阈值建议已归档。后续验收按 [AIVC 数学规范 v1](../../math/aivc-spec.md) 执行。

[全部 100 个对手与差值](peers.tsv) · [逐操作结果](audit.tsv) · [400 对 400](Test-matched-metrics.tsv) · [配对区间](guard.tsv) · [失效分层](strata.tsv)

## 距离公开参赛模型还有多远

采用 [2025 官方存档](https://virtualcellchallenge.org/2025) 的[决赛公开前百](../vcc/25_final.tsv)。表中每项均为原始分，分项位置按把候选单独插入这 100 行后的严格优于者数量加一计算。公开表只包含部分参赛队伍，不能换算成完整赛事名次。对手各自提交的细胞数和逐题结果未知。gap 列正数表示 Cytoweave 更好。

| 模型 | DES ↑ | PDS ↑ | MAE ↓ |
|---|---:|---:|---:|
| BM_xTVC | .34882 | .8720 | 1.02587 |
| 公开前百各项中位数 | .25222 | .67695 | .86359 |
| Harlan Stevens | .30882 | .5177 | .02406 |
| pcode | .25863 | .5896 | .02981 |
| lexical-g | .19965 | .5999 | .03893 |
| Cytoweave，1200 对 4800 | .12327 | .5748 | .02702 |
| Cytoweave，400 对 400 | .04186 | .5748 | .02702 |

主设置的分项位置为 DES 96、PDS 95、MAE 2。未发现三项同时优于本模型的公开条目，本模型也未三项同时胜过任一条目。以 pcode 为同等误差附近的参照，MAE 领先 .00279，PDS 仍差 .0148，DES 差 .13535。下一次验收应同时满足本轮 MAE 上限、PDS ≥ .5896 和 DES ≥ .25863，并继续单列固定预算表现。

## 如何选择预测

仅用训练分区 221273 个细胞，按深度 53912 归一化取逐细胞 log1p，再求组均值。对照均值为 $b$，训练效应矩阵 $Y$ 为各操作减对照，自身靶点处清零。令 $M$ 为逐基因中位数，$Y_c$ 为按列中心化的矩阵。对测试操作预测

$$\hat u=[b+aM+rK_{qt}(K_{tt}+0.2I)^{-1}Y_c+
sC_{qt}(C_{tt}+0.25I)^{-1}Y_c+eZ]_+.$$

$K$ 为 GO/KEGG 集合 Jaccard，$C$ 为两目标基因在训练操作上的中心化响应余弦的四次方，保留了强正相关与强负相关，未假定它们有相同的因果功能。$Z$ 是[已拟合两份外部图谱](../atlas/README.md)对通路预测的残差修正，乘 $\min(b_g,0.9)$ 近似换到单细胞对数均值尺度。自身靶点另取 $0.1b_g$，属于固定假设。候选库使用已知训练表达，测试操作只用名称。H1 训练、验证和测试共享对照，历史测试结果已曝光，本轮属于回顾性比较。

[192 组验证候选](screen.tsv)有 144 组通过 MAE ≤ .029345，门槛取自[此前最低平均误差](../detection/README.md)向下取整。验证集的 PDS 和 MAE 直接按均值计算。筛选时对标准差 $\sigma_g$ 使用训练对照估计，以 $|\hat u_g-b_g|\sqrt{960}/\max(\sigma_g,0.01)$ 的双侧正态检验加 BH 近似显著列表，按统计量排序计算近似 DES。960 是 1200 和 4800 两组的有效样本数。选取最大化 $\min(\widehat{DES}/.288238,PDS/.7152)$ 的可行候选，计算使用[验证榜](../vcc/25_validation.tsv)的精确中位数。并列先取低 MAE，再按名称排序。

[冻结选择](gate.json)为 $(a,r,s,e)=(1.5,1,1,1.5)$。估计 DES .18930，[实际验证重放](Validation-metrics.tsv)为 .13037，MAE .02827，PDS .5856。筛选近似高估了 DES，不能作为参赛结果。没有依据测试分数改选参数。

## 从预测均值到细胞

本轮使用 2025 评分器允许处理的归一化对数表达，未强制整数计数或逐细胞总量守恒，不能直接用于 2026 原始计数任务。固定种子 42，从训练对照无放回抽模板和独立的参考子集。对每基因，设模板检出率为 $p$，目标均值为 $\mu$。先按 $p\mu/\max(b,10^{-9})$ 截入 [0,1] 后随机舍入成阳性数，并至少保留 $\lceil n\mu/4\rceil$ 个，最多 $n$ 个。按模板表达从高到低选位置，零值随机打破并列。保留原阳性强度，新阳性初始化为 $\log 2$，其余清零。每列乘 $\mu/\bar x$ 校准均值，零目标列取零。预测文件的对照以训练对照均值同比校准，未观察到的列仍为零。该操作会改变方差和零比例，不能把生成细胞当作独立生物学证据。

用 pdex 0.3.0 在生成的每个细胞上重新检验，按原排序内核抽列验证。对 DES 调用 cell-eval 0.8.2 的 overlap 函数，并按基因集合逐项独立核对。对 MAE 和 PDS 将生成细胞的均值与已缓存的全量真实均值送入对应指标函数。没有向主办方提交。

## 等预算检验和失败案例

固定均值、候选和训练对照来源。400 对 400 与主设置使用嵌套子样本，阳性位置重新抽取。两者 MAE 和 PDS 基本相同，DES 差 .08142，操作内配对重抽区间 [.05895,.10423]。相比前轮相同预算的 unit，400 对 400 的 PDS 增益 .0531 [.0209,.0882]，MAE 降低 .00240 [.00134,.00347]，DES 变化 −.01393 [−.02632,.00071]。新方案没有证明等预算 DES 改善。MAE 逐操作 76 胜 24 负，HMGCS1 退步最大。重抽 10000 次、种子 42，固定候选检索面板，未覆盖模型选择、多重比较或其他研究。没有其他参赛队的逐操作结果，不能据此检验与其差距的统计显著性。

按真实显著数事后四等分，每层 25 项。最弱层真实平均 61 个，预测约 689 个，DES .0312，PDS .8180。最强层真实平均 7567 个，预测约 2637 个，DES .2122，PDS .3356。弱响应容易过报，强响应容易被误认。真实分层只能诊断，不能作为预测输入。优先从训练操作交叉拟合响应强度与可重复性，按强度分层校准基因调用和检索距离，保留固定预算作为硬验收项。

## 复算

沿用[图谱工作目录](../atlas/README.md)与[检测模型](../detection/README.md)的训练、验证、测试准备文件。真实评测缓存位于 ../../refresh/fast 与 D/comparators。中间矩阵均在 biocourse-glt 上计算。

~~~bash
export PYTHONPATH="$REPO/src:$REPO" OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=6 POLARS_MAX_THREADS=4
python -m tools.analysis.h1_reference
python -m tools.analysis.h1_frontier
python -m tools.analysis.h1_constrained freeze
python -m tools.analysis.h1_constrained Validation
python -m tools.analysis.h1_constrained Test
python -m tools.analysis.h1_constrained Test --matched
python -m tools.analysis.h1_external_audit
~~~

[选择与投影](../../../src/cytoweave/mae_gate.py) · [均值预测](../../../tools/analysis/h1_frontier.py) · [细胞评分](../../../tools/analysis/h1_constrained.py) · [公开对照](../../../tools/analysis/h1_external_audit.py)
