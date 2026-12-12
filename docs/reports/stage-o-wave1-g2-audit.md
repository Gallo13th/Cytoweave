# Stage O 第一波报告：ERK 剂量模型与 G2 幅度门

> 状态：**G2 FAIL，第二波未解锁**。本报告是诚实失败审计，不是 Stage O 多模块预测结果。数据 local-only（PRISM 19Q4 + DepMap 19Q4）。日期：2026-12-12。

## 1. 范围

按 [Stage O 设计](../design/stage-o-multi-module-pathways.md) 的第一波：只检验 ERK 模块的剂量级幅度模型；PI3K、CDK4/6、DNA 损伤/凋亡模块以及共享 death 通道（第二波）**未启动**，因为 G2 未通过。

- O-1：PRISM/DepMap 长表与双切分；
- O-2：四模块冻结结构/参数/药物裁定（第二波模块只做结构，不预测）；
- O-3：ERK 剂量级模型与 G2 幅度门。

## 2. 数据与切分

| 项目 | 结果 |
|---|---|
| PRISM 矩阵 | 489 × 13,008；6,360,912 点；NA 486,683 |
| 有效细胞系 | 480（排除 8 STR-failed + 1 all-NA） |
| 长表 | 6,192,480 行；观测 5,755,431；缺失 7.06% |
| 化合物 | 1,449 canonical（1,502 Broad IDs） |
| ERK 候选药物 | 32 → **18 admitted**（7 RAF、11 MEK）；14 UNADJUDICATED |
| 内层切分 | O-1 外层训练侧 369 系 → **fit 297 / inner holdout 72**；外层 validation 111 系封存 |
| 观测 | 39,814 train / 9,808 inner holdout；20 剂量；HTS002 35,534 / MTS010 14,088 |

## 3. 模型（无黑箱）

```text
u = exp(b·x)
f = 1 − q(d), q = d^n/(K^n + d^n)
E = u f / (1 + γ u f)
E0 = u / (1 + γ u)
ŷ = gP·(E − E0)
```

- 9 个可拟合输入系数（BRAF 表达系数按 O-2 冻结为 0）+ 每化学实体一个 `log10K` + RAF/MEK 各一个 Hill + γ + gP；
- 无每药截距、无每细胞参数、无黑箱；
- 加权 Huber 最小二乘；参数 profile/秩/边界拒答；
- 拟合：31 个自由参数，rank 31/31，cond 48.31，多起点一致；4 个参数在边界被拒答（selumetinib/AS-703026 logK、RAF Hill、γ→0）。

## 4. G2 结果：FAIL

| 准则 | 模型 | 每药每剂量基线 | 判定 |
|---|---|---|---|
| LFC RMSE（越小越好） | **0.8323** | **0.7874**（global 1.0381；carrier 1.3143） | **FAIL**（模型更差） |
| 预测/观测 Q90−Q10 宽度比（越接近 1 越好） | **0.5414** | **0.8028** | **FAIL**（模型仍明显 under-dispersed） |
| 强抑制十分位平均绝对偏差（越小越好） | **1.5114** | **1.4680** | **FAIL** |

- G2 overall **FAIL**；readiness：g1 PASS、g2 FAIL、g3 分析完成但 **parameter-ready FAIL**、g4 closed；
- 第二波（PI3K/CDK/DNA 与死亡通道）**不解锁**；
- 未做任何事后换模型、调阈值或使用留出结果改模型。

## 5. 解释与下一步

失败原因是**结构性的**：单个共享 `gP` 且 ERK-only 读出只能产生非正 LFC，无法再现不同药物的幅度/平台差异；gP–K 存在尺度权衡，导致 under-dispersion。继续加模块不能修复这个一阶问题。

下一步需要先修订设计（不是直接实现第二波）：

1. 允许**药物级有效幅度/平台**作为药理参数（非每细胞截距、非黑箱），或引入共享 death/arrest 通道的独立可观测量；
2. 明确 ERK-only 读出不能解释正 LFC，需在模型中登记该边界或拒答正 LFC 曲线；
3. 对 gP–K 尺度做显式重参数化/固定，先通过 G2 再扩展；
4. 重新预注册 G2 阈值与基线，冻结后再看留出。

## 6. 复现

```bash
PYTHONPATH=src python3 -m cytoweave.stage_o_data --root /path/to/stage_n --audit
PYTHONPATH=src python3 -m cytoweave.stage_o_dose --root /path/to/stage_n --pilot erk --out /tmp/stage-o.json
PYTHONPATH=src python3 tools/verify/verify_stage_o_dose.py --synthetic-smoke --fixture
```

代码：`src/cytoweave/stage_o_data.py`、`stage_o_graph.py`、`stage_o_registry.py`、`stage_o_dose.py`；真实数据 local-only。
