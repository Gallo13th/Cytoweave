# Stage M：从部分组学推断细胞系状态，并回顾性检验药物响应

> 状态：M-1 至 M-5 已实现并接入离线验收；真实 DepMap/PRISM 数据保持 local-only，完整下载 URL 尚待维护者解析。目标是用**同一细胞系资源内的多类组学**建立可预测的细胞状态表示，并检验能否从部分数据推导文献中已报道的表型/药物响应关系。只做预测与回顾性验证，不声明因果、机制或绝对动力学。核验日期：2026-12-11（Asia/Shanghai）。

## 1. 目标与边界

Stage M 选择一个**公开、同资源、多组学、带药物响应表型**的细胞系集合：DepMap/CCLE Public 19Q4 + PRISM 19Q4。用转录组、突变、拷贝数（CN）等部分或联合视图学习细胞系状态表示，预测 PRISM 药物敏感性；再把文献中已报道的生物标志物—药物响应关系作为**预注册回顾性检验集**，回答：

1. 仅用部分组学能否预测留出细胞系的药物响应；
2. 能否从部分数据重建文献报道的方向性关系（如 BRAF V600E → BRAF/MEK 抑制剂敏感）；
3. 在数据不足、组学视图缺失或组织谱系混杂时，系统是否会拒答。

| 包含 | 不包含 |
|---|---|
| 同一 DepMap/PRISM 资源的细胞系、组学矩阵、药物响应 | 跨研究/跨资源拼接、文献表格直接当数据 |
| 细胞状态隐表示、留出预测、校准与基线 | 因果机制、绝对 IC50/临床结论 |
| 文献主张预注册、部分数据消融、负对照 | 通路动力学参数、真实扰动实验执行 |
| 来源/许可/字节/SHA 与本地只读数据 | 真实原始数据入库、CI 联网 |

## 2. 数据资源与许可（已核验事实）

| 资源 | 版本/内容 | 规模 | 许可 |
|---|---|---|---|
| DepMap Public | 19Q4 v3 | 6,759,579,658 B | CC BY 4.0 |
| CCLE RNA 表达 | 19Q4 | 1,249 细胞系 × 19,144 基因 | 随 DepMap Public |
| CCLE 拷贝数 | 19Q4 | 1,682 × 27,639 | 随 DepMap Public |
| CCLE 突变 | 19Q4 | 1,666 × 18,798 | 随 DepMap Public |
| PRISM 二次筛选 | 19Q4 v4 | 1,010,555,140 B；1,448 药物 × 最多 489 模型 | CC BY 4.0 |
| CCLE RPPA（蛋白） | 19Q4 | 899 × 214 | **许可不随主资源继承**；一期不纳入，待单独文件级核验 |

- 真实原始/完整矩阵 **local-only**，仓库只提交来源锁、合成夹具和聚合结果；`docs/data-sources.md` 记录 URL、release、字节、SHA、许可与 attribution。
- 同一 cell line ID（ACH/CCLE 名）对齐；缺失保持缺失，不插补为零；药物响应以 PRISM 提供的相对活性/敏感度字段为准，不重算绝对 IC50。
- RPPA 只有在文件级许可、版本和字节均可核验后，作为二期独立视图加入；不得因同属 CCLE 就推定许可继承。

## 3. 预注册的文献主张与验证集

文献主张在拟合前冻结；每条包含：生物标志物、药物/药物类、方向、证据 PMID、可判定条件、允许的谱系/组织范围。实现时先核对 PRISM 是否包含该药；不包含则标 `UNADJUDICATED`，不替换成“相近药”。

| Claim | 文献方向 | 数据映射 | 角色 |
|---|---|---|---|
| BRAF V600E → BRAF 抑制剂敏感 | 敏感 | BRAF hotspot 突变 × dabrafenib/vemurafenib（若 PRISM 含） | 主正例 |
| BRAF V600E → MEK 抑制剂敏感 | 敏感 | BRAF hotspot × trametinib 等 | 主正例 |
| EGFR 激活突变 → EGFR TKI 敏感 | 敏感 | EGFR kinase 域突变 × erlotinib/gefitinib | 主正例 |
| ERBB2 扩增 → HER2 抑制剂敏感 | 敏感 | ERBB2 CN × lapatinib（若含） | 主正例/条件 |
| KRAS 突变 → MEK 抑制剂抵抗 | 抵抗 | KRAS hotspot × MEK 抑制剂 | 负向/抵抗 |
| ALK 融合 → ALK 抑制剂敏感 | 敏感 | 融合注释 × crizotinib（若含） | 条件正例 |
| 组织谱系 → 药物响应 | 混杂/非特异 | tissue/lineage 基线 | 混杂对照 |

- 文献引用以 PMID 为准；实施时由 M-1 的 claim 表逐条核对标题/物种/癌种/药物，未核对通过不得进入评分。
- 同一 claim 在训练/测试细胞系上的可判定样本数、缺失和药物覆盖必须先报告；样本不足直接 `NOT_TESTABLE`。
- 主验证：留出细胞系（按 cell line 分组，不能把同一系的不同药物拆到训练/测试）上的方向/效应；辅助验证：全资源上的预注册关联（明确标注非独立）。
- 负对照：随机打乱药物响应、随机基因集、仅组织谱系预测、随机突变置换；这些不得优于基线。

## 4. 细胞状态模型

| 视图 | 输入 | 用途 |
|---|---|---|
| `rna` | 高变基因/通路得分（训练折内选择） | 部分数据主视图 |
| `mutation` | 预注册 driver/hotspot 二值矩阵 | 生物标志物/部分数据 |
| `cn` | 基因级 CN（重点癌基因/抑癌基因） | 部分数据 |
| `combined` | RNA + mutation + CN | 联合视图 |
| `tissue_baseline` | 组织/谱系 one-hot | 混杂基线 |

- 状态表示：训练折内拟合的 PCA/因子模型或正则化线性模型；预测头为药物响应的回归/分类；所有特征选择、标准化、缺失策略只在训练折拟合。
- 基线：全局均值、组织均值、仅组织、随机；模型必须与这些基线比较。
- 部分数据消融：分别用 `rna`、`mutation`、`cn`、`combined` 训练/预测，报告性能差与拒答边界。
- 校准/不确定性：至少报告留出误差、校准斜率/覆盖率或 bootstrap 区间；样本量不足时返回 `NOT_TESTABLE`，不输出点估计。
- 数据切分：按 cell line 分组 K-fold/留出；同一细胞系所有药物只在一边；组织分层报告；禁止随机按行切分造成泄漏。

## 5. 回顾性验证与判定

| 指标 | 定义 |
|---|---|
| 方向一致 | 预注册方向与数据/模型估计方向一致，且 bootstrap 区间不含 0 |
| 效应量 | 组间均值差/标准化差或 odds ratio；同时给样本数与缺失 |
| 判别力 | 必要时 AUROC/PR（二值敏感/抵抗），附基线 |
| 覆盖/拒答 | 可判定 claim 数、`UNADJUDICATED`/`NOT_TESTABLE` 数 |
| 部分数据推导 | 用某视图训练→预测留出药物响应；检验能否恢复预注册 claim 的方向/排序 |

判定：`SUPPORTED`、`CONTRADICTED`、`NOT_TESTABLE`、`UNADJUDICATED`；文献已知但模型由部分数据恢复成功，记为 `RECOVERED_FROM_PARTIAL_DATA`，与“数据本身关联”分开报告。任何后验新增 claim 只能进探索记录，不能改写预注册结果。

## 6. 准入与门禁

- 数据许可/字节/SHA/上下文（cell line 来源、组织、癌种）必须先过来源锁；真实完整数据 local-only，CI 只用合成夹具。
- 预测模型可以 `predict_ready=true`（限定留出/已声明范围），但 `mechanism_claim_ready=false`、`causal_claim_ready=false`、`absolute_claim_ready=false`。
- 不允许把文献关联直接当训练标签；训练标签只有 PRISM 响应。
- 组织/谱系混杂必须显式报告；若 claim 可由组织基线解释，降级为 `NOT_TESTABLE`。
- 不进行真实实验、不联网取数、不把回顾性关联表述为前瞻验证。

## 7. 工作包

| 波次 | 包 | 独占范围 | 验收 |
|---|---|---|---|
| A | M-1 来源锁与主张表 | `tools/data/stage_m_sources.py`；`tests/fixtures/stage_m_sources/` | `--check --offline --fixture`；许可/字节/SHA/claim 表固定 |
| A | M-2 数据加载与视图 | `src/cytoweave/stage_m_data.py`；`tests/test_stage_m_data.py`；`tests/fixtures/stage_m_data/` | 合成矩阵对齐/缺失/分组切分；无网络 |
| A | M-3 状态模型与预测 | `src/cytoweave/stage_m_model.py`；`tests/test_stage_m_model.py` | 留出预测、基线、校准、消融 |
| B | M-4 文献主张验证 | `src/cytoweave/stage_m_validation.py`；`tests/test_stage_m_validation.py` | 预注册 claim/负对照/拒答；无事后挑选 |
| B | M-5 集成 | `notebooks/stage_m_cell_state.ipynb`；`docs/design/stage-m-implementation.md`；`tools/verify/verify_stage_m_demo.py`；CI | 离线合成 demo；真实数据只读报告；无网络 |
| 可选 | M-6 蛋白/RPPA 视图 | 独立许可核验后加入 | 文件级许可/字节/SHA 通过才纳入 |

## 8. 风险与停止条件

- DepMap/PRISM 许可/版本变化：锁文件必须显式更新；不允许静默升级。
- RPPA 许可不继承：未核验即停止，不得默认纳入。
- 药物名称映射失败/PRISM 不含目标药：标 `UNADJUDICATED`，不得用旁支药物替代。
- 组织混杂/细胞系重复：按 cell line 分组切分；若无法分组，停止。
- 小样本 claim：`NOT_TESTABLE` 优先，不做后验挑样本。
- 文献主张与数据方向冲突：报告 `CONTRADICTED`，不调阈值掩盖。
- 任何结果不得表述为因果、临床或前瞻验证。

## 9. 暂缓与人工决定

暂缓：RPPA/蛋白组未核验前不纳入；代谢组、磷酸化、扰动时序另立阶段；跨资源拼接；因果/机制声明；真实实验设计执行。
人工决定：DepMap/PRISM 固定 release 与文件清单；claim 表最终审阅人；PRISM 药物映射白名单；部分数据消融的最低性能/拒答阈值；是否在二期加入 RPPA。
