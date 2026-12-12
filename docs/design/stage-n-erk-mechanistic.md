# Stage N：ERK 通路机理模型与 PRISM 剂量响应验证

> 状态：实施中。范围限定 ERK 模块（EGFR→RAS→RAF→MEK→ERK + DUSP6/ERK 负反馈）与 RAF/MEK 抑制剂；不使用黑箱预测。数据：DepMap 19Q4 + PRISM 19Q4（真实，local-only）。核验日期：2026-12-12。

## 1. 目标与边界

- 用真实 PRISM 剂量响应与 DepMap 多组学，拟合 ERK 通路的**缺失有效参数**；已知结构/参数不得被不可解释模型替代。
- 由于 PRISM 只有终点剂量响应、没有时间分辨数据，首版采用**稳态/有效 AUC 机理模型**：ERK 通路活性 → 药物抑制 → AUC。不得声称恢复完整时变 ODE 时间常数。
- 仅建模 ERK 模块；PI3K/CDK/topoisomerase 后续各自独立模块，不混入未建模通路。
- 无 target/MOA 的药物标 `UNADJUDICATED`，不强行映射；任何规避机理的拟合不得进入报告。

## 2. 通路结构与参数

节点：EGFR、RAS-GTP、RAF、MEK、ERK、DUSP6。边：EGFR→RAS、RAS→RAF、RAF→MEK、MEK→ERK、ERK→DUSP6、DUSP6⊣ERK（负反馈）。参数分为：

| 类别 | 处理 |
|---|---|
| 结构/方向 | 固定（本文件与模块常量） |
| 已知文献速率/反馈 | 若引用可核则固定；缺失则拟合 |
| 细胞系输入（突变/表达/CN） | 通过声明式、少量全局参数的映射进入通路活性；不允许逐细胞自由参数 |
| 药物 potency/efficacy | 按药物从训练数据拟合；属药物参数，不是黑箱 |
| 下游 viability→AUC 链接 | 声明式 Hill 函数；参数全局拟合 |

## 3. 首版有效模型

对细胞系 c、药物 d：

```text
u_c = exp(b0 + b_BRAF·BRAF_mut + b_KRAS·KRAS_mut + b_NRAS·NRAS_mut
          + b_EGFR·z_EGFR + b_RAF1·z_RAF1 + b_MAP2K1·z_MAP2K1
          + b_MAPK1·z_MAPK1 + b_MAPK3·z_MAPK3 + b_DUSP6·z_DUSP6)
AUC_cd = sigmoid( a_d + log(u_c) - logK_d )
```

- `a_d`、`K_d` 为药物级参数；`b_*` 为全局通路输入参数；全部由训练数据拟合。
- 这是**稳态 ERK 活性到 AUC 的声明式链接**；不包含时间常数，因此不声称完整动力学。
- 药物 target/MOA 用于分类 RAF/MEK；无 target 不映射。

## 4. 数据与切分

- PRISM `secondary-screen-dose-response-curve-parameters.csv`（701,004 行；480 系 × 1,502 药）；RAF/MEK 38 药、477 系、约 16.6k cell–drug AUC。
- DepMap `CCLE_expression.csv`、`CCLE_mutations.csv`、`sample_info.csv`。
- 按细胞系分组切分（75/25），同一细胞系所有药物只在一边；报告按药物/类别分层。
- 基线：每药训练均值、全局均值；模型必须与之比较；不预设模型更优。

## 5. 验证

- 指标：RMSE、MAE、Pearson/Spearman、校准；按 RAF/MEK 分层。
- 文献关系：BRAF hotspot → RAF/MEK 更敏感（AUC 更低）、KRAS/NRAS hotspot → MEK 敏感性；计算观测与模型预测的组间 AUC 差、bootstrap CI、方向是否一致。
- 负对照：打乱细胞系 AUC/突变标签；随机基因集；模型不得产生假阳性方向。
- 判定：`SUPPORTED`/`CONTRADICTED`/`NOT_TESTABLE`；若模型未超过基线，报告 `NO_IMPROVEMENT` 而非调参掩盖。

## 6. 工作包

| 包 | 范围 | 验收 |
|---|---|---|
| N-1 | `src/cytoweave/stage_n_pathways.py`、`stage_n_drugs.py`、测试 | 通路结构/参数表、药物映射、细胞系特征；确定性；无黑箱 |
| N-2 | `src/cytoweave/stage_n_model.py`、测试 | 拟合/评估/基线/claim；收敛/不收敛拒答 |
| N-3 | `tools/analysis/stage_n_real_report.py`、报告、Notebook、verifier | 真实数据 local-only 报告；图（通路图、原始/预测 AUC 热图、claim 对照）；可复现 |
| N-4 | 文档/导出/CI | 全量测试、docs links、formalization；推送 |

## 7. 停止条件

- 若模型在 held-out 上未超过每药均值基线，不得声称预测成功；只能报告 `NO_IMPROVEMENT`。
- 若参数不可识别/不收敛，返回 `NOT_TESTABLE`。
- 若某药物无 target/MOA 或无剂量数据，标 `UNADJUDICATED`。
- 不声称因果、临床、绝对浓度或完整时变动力学。
