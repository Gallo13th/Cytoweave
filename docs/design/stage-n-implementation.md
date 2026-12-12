# Stage N 实现说明：ERK 机理模型

> 状态：N-1 通路/药物映射、N-2 机理拟合与验证已实现；真实 PRISM/DepMap 数据 local-only。本阶段只覆盖 ERK 模块，不含 PI3K/CDK/topo。

## 1. 实现范围

| 模块 | 内容 |
|---|---|
| `stage_n_pathways.py` | 冻结 ERK 结构（EGFR/RAS-GTP/RAF/MEK/ERK/DUSP6，5 激活边 + 反馈）、20 参数注册表、细胞系 hotspot/表达特征、`pathway_activity`、`auc_link` |
| `stage_n_drugs.py` | PRISM treatment/dose-response 严格加载；MOA 分类 RAF/MEK；无 MOA/无剂量→`UNADJUDICATED`；38 药 |
| `stage_n_model.py` | 机理 AUC 模型拟合（闭式 SVD 最小二乘）、cell-line 分组分层切分、基线、claims、negative controls、真实 local runner |
| `tools/verify/verify_stage_n_model.py` | 离线 `--synthetic-smoke` 验证器（9 checks） |

## 2. Readiness 与边界

| 项 | 值 |
|---|---|
| `prediction_ready` | true（仅声明稳态 AUC 范围） |
| `mechanism_claim_ready` | false（有效参数不是绝对机制） |
| `time_resolved_claim_ready` | false（无时间分辨数据） |
| `causal_claim_ready` / `absolute_claim_ready` | false |
| `black_box` | false |
| `per_cell_parameters` | false |

## 3. 真实结果（详见报告）

- 477 细胞系、38 药、16,623 AUC；357/120 grouped split。
- Held-out RMSE **0.0501** vs per-drug mean **0.0531**（−5.6%）；Spearman 0.657；raw AUC RMSE 0.1945。
- BRAF→RAF/MEK、KRAS/NRAS→MEK `SUPPORTED`；NRAS 单独 `NOT_TESTABLE`；负对照通过。

## 4. 残余风险

- 稳态 AUC link，不识别 ODE 时间常数；`a_d/logK_d` 是有效参数，非绝对浓度/IC50。
- 仅 ERK 模块；未建模通路不得外推。
- 真实数据依赖本地大文件；CI 只用合成夹具。
- 文献 claim 的统计功效受验证集突变细胞数限制（NRAS 7 个）。

## 5. 通路图

ERK 模块图由 `src/cytoweave/pathway_diagram.py` 渲染：固定坐标、SBGN-inspired 字形、激活/抑制/反馈/转录边、质膜/cytosol 区室、图例；`erk_diagram_spec()` 与 Stage N 声明的 6 节点/边一致。`validate_diagram` 检查边界/重叠/端点，PNG/SVG 输出确定性；Notebook 与报告均使用该组件。选型与视觉规范见 [pathway-visualization.md](pathway-visualization.md)。
