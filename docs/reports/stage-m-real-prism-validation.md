# Stage M 真实数据报告：PRISM/DepMap 细胞系多组学与文献药物响应回顾

> 使用公开发表的 Zenodo 数据集 *Drug sensitivity of held-out cancer lineages and mechanism classes*（DOI [10.5281/zenodo.24386492](https://doi.org/10.5281/zenodo.24386492)，**CC BY 4.0**）；底层为 PRISM Repurposing 19Q4 与 DepMap Public 24Q4（均 CC BY 4.0）。数据 local-only，仓库只保留聚合报告与图。

## 1. 使用了什么数据

| 项目 | 内容 |
|---|---|
| 数据集 | Zenodo 24386492（2026-11 版本）；PRISM AUC + DepMap 24Q4 细胞特征 + 药物特征 |
| 细胞系 | 376（297 train / 79 validation）；组织谱系见 `cells.csv` |
| 药物 | 544（505 train / 39 validation） |
| 细胞特征 | 1,766：1,532 表达 + 204 damaging 突变 + 30 hotspot 突变 |
| 药物特征 | 1,276：1,024 分子指纹 + 244 target + 8 描述符 |
| 训练对 | 139,950 (cell, drug) AUC |
| 验证对 | 50,900：new_lineage 37,172、new_mechanism 10,854、new_both 2,874 |
| 文件 SHA-256 | 已在报告生成器中固定并记录（cell_features `9c0a9f75…`、drug_features `2c9491d1…`、train `fc65659b…`、validation `01687f68…` 等） |

## 2. 方法

- 模型：在 cell+drug 拼接特征上拟合 Ridge（α=100，LSQR）；细胞状态由 1,766 维组学特征表示，药物由指纹/靶点/描述符表示。
- 对照：全局均值、药物均值、细胞均值、谱系均值；部分数据消融：仅表达、仅突变。
- 切分：使用数据集自带的 held-out 细胞系/机制类别（new_lineage/new_mechanism/new_both），随机按 cell line 分组，药物不共享训练/验证。
- 文献回顾：使用数据集自带的 6 条预注册 biomarker 关系；按规则选细胞，按 MOA/target 选药物，计算验证集中 biomarker 阳性 vs 阴性的 AUC 差（负值=更敏感），并检验模型预测方向是否一致；500 次 pair bootstrap 95% CI；负对照打乱验证 AUC。

## 3. 真实结果

### 3.1 留出预测

| 模型/基线 | RMSE | MAE | Pearson | Spearman |
|---|---|---|---|---|
| **combined Ridge** | **0.1754** | 0.1280 | 0.3884 | 0.3976 |
| expression-only | 0.1752 | 0.1278 | 0.3903 | 0.3996 |
| mutation-only | 0.1808 | 0.1322 | 0.3820 | 0.4112 |
| drug mean | 0.1749 | 0.1189 | 0.4003 | 0.4267 |
| cell mean | 0.1892 | 0.1297 | 0.1163 | 0.0942 |
| lineage mean | 0.1903 | 0.1301 | 0.0457 | 0.0321 |
| global mean | 0.1905 | 0.1302 | 0.0 | n/a |

分层：new_lineage RMSE 0.1688、Spearman 0.410；new_mechanism 0.1902/0.414；new_both 0.1992/0.256。

**诚实结论**：真实数据上，组学细胞状态模型优于全局/细胞/谱系均值，但**没有超过简单的药物均值基线**；combined 与 expression-only 几乎相同，mutation-only 在 new_lineage 的 Spearman 更高但 RMSE 更差。不能声称“多组学联合显著优于单组学或药物基线”。

### 3.2 文献 biomarker 回顾

| Claim | 验证集阳性细胞/对 | 观测 AUC 差 [95% CI] | 方向符合文献 | 模型预测方向 | 判定 |
|---|---|---|---|---|---|
| BRAF hotspot → RAF inhibitor | 7 / 59 | **−0.0552 [−0.1004, −0.0101]** | 是（更敏感） | 否（+0.0156） | **数据支持；模型未恢复** |
| BRAF hotspot → MEK inhibitor | 7 / 107 | **−0.0731 [−0.1149, −0.0313]** | 是 | 否（+0.0099） | **数据支持；模型未恢复** |
| KRAS/NRAS hotspot → MEK inhibitor | 50 / 762 | **−0.1227 [−0.1487, −0.0920]** | 是 | 否（+0.0206） | **数据支持；模型未恢复** |
| SLFN11 high → topoisomerase inhibitor | 15 / 83 | −0.0058 [−0.0432, 0.0313] | 方向对但不显著 | 是（−0.0239） | NOT_TESTABLE |
| PIK3CA hotspot → PI3K inhibitor | 10 / 117 | −0.0101 [−0.0392, 0.0183] | 方向对但不显著 | 是（−0.0015） | NOT_TESTABLE |
| RB1 loss → CDK4/6 inhibitor resistance | 28 / 298 | +0.0149 [−0.0044, 0.0355] | 方向对但不显著 | 否（−0.0095） | NOT_TESTABLE |

- **数据本身回顾性支持**三个经典关系：BRAF 热点 → RAF/MEK 抑制剂更敏感、KRAS/NRAS 热点 → MEK 抑制剂更敏感（与 Davies 2002、Solit 2006 等一致）。
- **从部分组学训练的细胞状态模型没有恢复这三条方向**；模型预测的 biomarker 差异接近零/反向。因此“能否从部分数据推导文献现象”在当前 Ridge 模型下的答案是：**数据关联可复现，但模型推导未通过**，不能把模型预测当作验证成功。
- 负对照（打乱验证 AUC）未产生任何 SUPPORTED；打乱后大多 `CONTRADICTED`/`NOT_TESTABLE`，说明支持信号不是随意出现的。

## 4. 结论与边界

1. 真实 PRISM/DepMap 数据上，细胞状态组学模型有中等预测力（Spearman≈0.40），但未超过药物均值基线；这是可报告的负结果。
2. 文献关联（BRAF/MEK、KRAS/MEK）在真实数据中方向一致且 CI 排除 0；模型未恢复，说明仅靠当前 partial-omics + 线性模型不足以推导这些关系。
3. 不声称因果、临床、前瞻验证或机制；细胞系不是患者。
4. 数据 local-only；仓库只保留聚合 JSON/图/报告，未提交原始矩阵。

## 5. 复现

```bash
python tools/analysis/stage_m_real_prism_report.py \
  --data-dir /path/to/zenodo-24386492 \
  --json /tmp/stage_m_real_report.json \
  --figures /tmp/stage_m_figs
```

图表：[预测 vs 观测](assets/stage-m/pred_vs_observed.png)、[模型与基线](assets/stage-m/baselines.png)、[biomarker 回顾](assets/stage-m/claims.png)。
