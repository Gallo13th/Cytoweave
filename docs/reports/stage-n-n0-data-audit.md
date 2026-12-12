# Stage N-0 数据与参数审计：PRISM/DepMap 剂量响应与通路建模

> 数据来自维护者下载的 DepMap Public 19Q4（`11384241.zip`）与 PRISM Repurposing 19Q4（`9393293.zip`），均为公开数据（CC BY 4.0）。完整矩阵 local-only，不入库。审计日期：2026-12-12。

## 1. 文件清单与规模

| 包 | 文件数 | 总字节 | 关键文件 |
|---|---|---|---|
| DepMap 19Q4 | 24 | 6,759,579,658 | `CCLE_expression.csv`（300,483,142 B；19,144 基因）、`CCLE_gene_cn.csv`（668,746,385 B；27,639 基因）、`CCLE_mutations.csv`（290,175,594 B；1,253,648 行）、`sample_info.csv`（1,756 系） |
| PRISM 19Q4 | 17 | 1,010,555,140 | `secondary-screen-dose-response-curve-parameters.csv`（701,004 行；480 系 × 1,502 药）、`secondary-screen-replicate-collapsed-logfold-change.csv`（489 系 × 13,008 剂量列）、treatment/cell-line info |

- PRISM 剂量响应参数：`auc`、`ic50`、`ec50`、`slope`、`r2`；`passed_str_profiling=True` 占 690,192/701,004（98.4%）。
- 剂量级矩阵为 `log2 fold-change`（相对 DMSO），列名 `broad_id::dose::screen_id`，可与 treatment info 精确连接。
- 剂量数：RAF/MEK 类 31 药/360 列、PI3K 类 28 药/256 列、CDK 类 23 药/264 列、topoisomerase 类 26 药/224 列、EGFR 类 71 药/832 列。

## 2. 细胞系与组学覆盖

- PRISM 489 系；与 DepMap 表达交集 **478**、与突变交集 481、二者同时 478。
- 在 PRISM 系中：BRAF hotspot 54、KRAS hotspot 101、NRAS hotspot 24、PIK3CA hotspot 73、RB1 13、EGFR hotspot 11。
- 通路相关基因表达列齐全：EGFR、BRAF、RAF1、MAP2K1、MAPK1、MAPK3、DUSP6 等；CN 列可用。
- 因此 **ERK 模块**（EGFR/RAS/RAF/MEK/ERK + DUSP6 反馈）具备“结构 + 细胞系分子输入 + 剂量响应表型”三要素，可作为 Stage N 第一完整模块。

## 3. 数据是否足以做“完整通路 + 参数拟合”

| 需要 | 状态 |
|---|---|
| 通路结构（实体/反应/方向/调控） | 可用 Reactome/文献构建；ERK 模块可完整列出 |
| 细胞系分子输入 | 可用突变/表达/CN；需声明映射规则 |
| 表型（剂量响应） | 可用 PRISM 剂量级 LFC 与 AUC/IC50 |
| 已知动力学参数 | **数据本身不提供**；需从文献/数据库（BioModels、SABIO-RK、BRENDA）固定或拟合 |
| 时间分辨动态 | **没有**；只有终点剂量响应，不能唯一识别完整 ODE 的时间常数 |

**结论**：可以做“通路结构完整、参数部分固定/部分由剂量响应拟合”的**稳态/有效剂量响应机理模型**；不能声称从该数据唯一恢复完整时变动力学。所有未由数据覆盖的参数必须标为声明值或固定文献值，不得用黑箱替代。

## 4. 建议的 Stage N 范围

1. **N-1 ERK 模块（第一完整通路）**：EGFR→RAS→RAF→MEK→ERK + DUSP6/ERK 负反馈；按文献固定/拟合有效参数；细胞系输入由 BRAF/KRAS/NRAS 突变与表达/CN 映射；药物为 RAF/MEK 抑制剂；输出剂量级 LFC。
2. **N-2 药物扰动映射**：31 个 RAF/MEK 药物的 target/MOA、potency 参数；无 target 的药物标 `UNADJUDICATED`。
3. **N-3 参数估计与验证**：留出细胞系/药物；与“每药平均曲线”基线比较；BRAF/KRAS 方向 claim；负对照。
4. **N-4 PI3K、CDK、topoisomerase** 分别作为独立完整模块扩展；不把未建模通路混入同一预测。
5. **N-5 集成**：Notebook（通路图、原始/预测剂量响应热图、任务-文献对应）、报告、verifier、CI。

## 5. 原型状态与风险

- 已跑通数据加载、剂量级长表、突变/表达对齐、RAF/MEK 子集（164,075 行、477 系、31 药）；**机理拟合尚未通过**：当前简化 Hill 模型参数尺度/可识别性不足，未达到可用预测，不能作为结果。
- 风险：无时间分辨数据导致 ODE 时间常数不可识别；药物 potency 需按药物固定/拟合；细胞系输入映射需声明；文献参数版本/许可需逐项记录。
- 下一里程碑：**N-1 完整 ERK 通路结构 + 参数表 + 可识别性检查**，然后才允许拟合与预测；若结构/参数不足，保持 `NOT_TESTABLE`。
