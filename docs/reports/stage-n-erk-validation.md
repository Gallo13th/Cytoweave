# Stage N 真实数据报告：ERK 通路机理模型与 PRISM 剂量响应验证

> 数据：DepMap Public 19Q4 + PRISM Repurposing 19Q4（CC BY 4.0），local-only。模型范围：ERK 模块（EGFR→RAS→RAF→MEK→ERK + DUSP6/ERK 负反馈）；**无黑箱预测**。日期：2026-12-12。

## 1. 使用了什么真实数据

| 项目 | 内容 |
|---|---|
| PRISM | `secondary-screen-dose-response-curve-parameters.csv`：701,004 行、480 细胞系、1,502 药物；RAF/MEK 模块 **38 药** |
| DepMap | `CCLE_expression.csv`（19,144 基因）、`CCLE_mutations.csv`（1,253,648 行）、`sample_info.csv` |
| 建模子集 | **477** 个细胞系（有表达+突变）、**38** 个 RAF/MEK 药物、**16,623** 个 cell–drug AUC；多个 screen 行按中位数聚合，仅用 `passed_str_profiling=True` |
| 切分 | 按细胞系分组、按 BRAF/KRAS/NRAS 分层：**357 train / 120 validation** |


## 1.1 AUC 的定义

本数据中的 `auc` 是 PRISM 对每个 cell line × drug 的**剂量–响应曲线下面积**（area under the dose-response curve），不是 ROC/AUPRC。PRISM 用 8 个剂量点（4 倍稀释，最高 10 µM）拟合约 4 参数剂量–响应曲线（`drc`），再输出 `auc`、`ec50`、`ic50`。

- **方向**：AUC 越高 = 越不敏感/越抵抗；越低 = 越敏感。
- 本模型在拟合时使用 `auc/(1+auc)` 保证数值稳定；报告同时给出原始 AUC 指标。RMSE 0.0501 是变换尺度，原始 AUC RMSE 为 0.1945。
- 该 AUC 不是分类指标，不与 ROC AUC 混用。

## 2. 模型（无黑箱）

```text
u_c = exp(b0 + b_BRAF·BRAF_mut + b_KRAS·KRAS_mut + b_NRAS·NRAS_mut
          + b_EGFR·z_EGFR + b_RAF1·z_RAF1 + b_MAP2K1·z_MAP2K1
          + b_MAPK1·z_MAPK1 + b_MAPK3·z_MAPK3 + b_DUSP6·z_DUSP6)
AUC_cd = sigmoid(a_d + log(u_c) - logK_d)
```

- 结构：N-1 冻结的 ERK 模块（6 节点、5 激活边 + DUSP6⊣ERK 反馈）。
- 参数：`b` 为通路输入系数（class-specific：RAF/MEK 各一组）；`a_d`、`logK_d` 为药物级有效参数；训练折内 z-score；**无逐细胞自由参数、无黑箱**。
- 输出使用 PRISM AUC 的单调变换 `auc/(1+auc)`；原始 AUC 指标同时报告。
- 由于数据只有终点剂量响应、无时间分辨动态，这是**稳态有效 AUC 模型**，不声称恢复 ODE 时间常数或绝对浓度。


## 2.1 通路图

ERK 模块图由 `src/cytoweave/pathway_diagram.py` 生成（固定坐标、SBGN-inspired、离线确定性；不嵌入 KEGG/Reactome 外部图片）。图见 [`assets/stage-n/erk_pathway.png`](assets/stage-n/erk_pathway.png)，Notebook 中由 `erk_diagram_spec()` + `draw_pathway_diagram()` 直接渲染。视觉规范与选型见 [pathway-visualization.md](../design/pathway-visualization.md)。

## 3. 真实结果

### 3.1 留出预测

| 指标 | 模型 | 每药均值基线 | 全局均值基线 |
|---|---|---|---|
| RMSE（变换后） | **0.0501** | 0.0531 | 0.0704 |
| MAE | 0.0384 | — | — |
| Pearson | 0.701 | — | — |
| Spearman | **0.657** | — | — |
| 校准斜率 | 0.964 | — | — |
| 原始 AUC RMSE | 0.1945 | — | — |
| 原始 AUC Pearson | 0.669 | — | — |

- 相比每药均值基线，held-out RMSE 改善约 **5.6%**（Δ = −0.0030）。
- 分层：RAF 类 RMSE 0.0455，MEK 类 RMSE 0.0534。


### 3.1.1 预测/真实散点图

全体验证点（120 个 held-out 细胞系 × RAF/MEK 药物）：[pred_vs_obs_scatter.png](assets/stage-n/pred_vs_obs_scatter.png)。

每个 held-out 细胞系一个小面板（该细胞系全部药物的 observed vs predicted AUC）：[per_cell_scatter.png](assets/stage-n/per_cell_scatter.png)。

### 3.2 文献关系回顾

| Claim | 验证集突变/野生型细胞 | 观测 AUC 差 [95% CI] | 模型预测差 | 判定 |
|---|---|---|---|---|
| N-C01 BRAF → RAF/MEK | 11 / 109 | **−0.0516 [−0.0734, −0.0273]** | −0.0451 | **SUPPORTED** |
| N-C02 KRAS/NRAS → MEK | 25 / 95 | **−0.0233 [−0.0397, −0.0080]** | −0.0238 | **SUPPORTED** |
| N-C03 NRAS → MEK | 7 / 103 | −0.0170 [−0.0469, 0.0117] | −0.0404 | **NOT_TESTABLE**（验证集仅 7 个 NRAS 突变细胞） |

- 负对照（打乱细胞标签/突变/随机特征）全部通过，未产生假 SUPPORTED。
- 原始 AUC 尺度上的观测差同样为负：N-C01 −0.166、N-C02 −0.073。


散点图（[pred_vs_obs_scatter.png](assets/stage-n/pred_vs_obs_scatter.png)）显示模型预测范围明显窄于真实 AUC 范围（预测约 0.5–1.4，真实可达 2.7）：模型能捕捉排序/方向，但对极端抵抗细胞系的幅度预测不足。这是当前稳态 AUC link 的已知限制，不应把 RMSE 改善解读为幅度校准良好。

## 4. 结论与边界

1. 在该真实数据与 ERK 模块范围内，无黑箱的机理 AUC 模型在 held-out 细胞系上**略优于每药均值基线**，并恢复了 BRAF→RAF/MEK、KRAS/NRAS→MEK 的方向；NRAS 单独 claim 因样本不足拒答。
2. 这是**稳态有效模型**：`a_d/logK_d` 是有效参数，不是绝对 IC50/浓度；没有时间分辨数据，不能声称完整时变动力学。
3. 模型只覆盖 ERK 模块；PI3K、CDK、topoisomerase 等未纳入，不能把结果外推到未建模通路。
4. 数据 local-only；仓库只保留代码、报告和图；不提交原始矩阵。

## 5. 复现

```bash
PYTHONPATH=src python3 -m cytoweave.stage_n_model \
  --data-dir /path/to/stage_n --json /tmp/stage_n_report.json
PYTHONPATH=src CYTOWEAVE_STAGE_N_DATA=/path/to/stage_n \
  jupyter nbconvert --to notebook --execute notebooks/stage_n_erk_mechanistic.ipynb
```

报告生成器/模型：`src/cytoweave/stage_n_model.py`；Notebook：[stage_n_erk_mechanistic.ipynb](../../notebooks/stage_n_erk_mechanistic.ipynb)。
