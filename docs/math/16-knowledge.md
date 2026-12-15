# 十六、GO 与 KEGG 如何约束跨研究评价？

[原实验](15-ifn-transfer.md) · [图解析](../../src/cytoweave/knowledge_graph.py) · [数据核验](../../tools/analysis/knowledge_audit.py) · [全量评分](../../tools/analysis/knowledge_scores.py) · [报告](../../tools/analysis/build_knowledge.py)

本章沿用第十五章的人类 IFN‑β 数据。问题是既有预测对哪些功能集合成立。已看到前次结果，扩展评分属于探索性分析。没有用外部响应重新选择权重。GO 和 KEGG 用于定义评分集合、检查结构及可观测范围，模型仍是源研究估计的均值、收缩及零变化。

## 1. 数据对象

- [Gene Ontology Consortium](https://geneontology.org/docs/download-ontology/) 的 go-basic.obo（2026-07-26）含 38,092 个有效术语。生物过程 23,974、细胞组分 4,077、分子功能 10,041。保留 71,496 条关系。使用 GO Basic 的有向无环视图，范围不含 GO Plus 的跨本体公理。[GO 许可与引用](https://geneontology.org/docs/go-citation-policy/)为 CC BY 4.0。本项目做了筛选、映射及祖先汇总。
- [人类 GO 注释](https://current.geneontology.org/annotations/goa_human.gaf.gz)生成日期为 2026-05-21。按 GAF 2.2 排除 NOT 1,501 行、ND 300 行，162 行术语无法解析，51,735 行产品未按唯一 UniProtKB 映射接入，保留 852,747 行。排除统计按程序顺序互斥。GAF 与本体日期不同，旧 ID 仅用明确的 alt_id 归一。未收录不代表无功能。
- [KEGG REST](https://www.kegg.jp/kegg/rest/) 的人类目录 373 张图，PATHWAY 信息页快照标注 2026-12-10 更新。40,087 条通路成员对应中 39,338 条可用 HGNC 唯一映射到 Ensembl。逐图核对 [KGML](https://www.kegg.jp/kegg/xml/docs/) 原生 hsa 基因 ID 与 link 表，无集合差异。总计 50,055 个图节点、22,430 条关系、4,170 条反应记录，跨图有重复。限本次人类目录，未包含其他物种或全部 KEGG 数据库。
- 使用第六章本地 HGNC 表，先保留 Approved 且有唯一 Ensembl ID 的行，再按对应外部 ID 唯一匹配。原始 OBO、GAF、KGML 和成员表保留，便于追溯证据、限定词和布局。聚合后仅表示有相应正注释，含电子注释，不推断激活方向。GO 的细胞组分标签也不自动指定模型区室。

## 2. 形式化

设直接注释集合为 $D_t$。仅沿 [is_a 与 part_of](https://geneontology.org/docs/ontology-relations/) 自子项向父项汇总，令

$$
G_t=\bigcup_{u:\,u=t\ \mathrm{or}\ u\leadsto t}D_u.
$$

多条路径只计一次。regulates 及正负调控关系保留在边表，不进入祖先闭包。此集合用于宽口径功能分组，不等价于每个基因都直接参与父过程。KEGG 使用官方成员表。KGML 的 group 组件、多基因 entry、relation 子类型和 reaction 两侧分别保存。一个多基因节点的边不产生所有基因对之间的直接作用。反应方向标签不能补足化学计量、边界输入、速率律或参数。进入求解器仍须通过[既有执行约束](../design/stage-h-executable-pathways.md)。

在共同可测宇宙 $U$ 的 17,700 个基因上重新计算源端预测。沿用原来的分母、8 位开发供体、5 位外部供体和 B、CD14 两类。令 $W_{tg}=1\{g\in G_t\cap U\}$，$n_t=\sum_g W_{tg}$。各供体、类型、模型的集合损失为

$$
L_{itc}(f)=\frac{1}{n_t}\sum_g W_{tg}(Y_{icg}-f_{cg})^2,
\qquad G_{tc}=\frac15\sum_i[L_{itc}(b)-L_{itc}(f)].
$$

此处 $b$ 为合并均值，$f$ 为分类型均值。零成员时记录缺失。20,772 个 GO 术语和 373 张 KEGG 图至少有一个共同可测成员。小集合得分不稳定，祖先和子项高度重叠，不能视为独立重复。评分以基因为单位，不能量化蛋白活性、反应通量或功能激活概率。

## 3. 为什么换面板会反转？

令 $I$ 为共同可测成员与原 Reactome 67 基因面板的交集，$A$ 为其余共同可测成员。因每个基因的预测与响应固定，

$$
G_{tc}=\frac{|I|G_{Ic}+|A|G_{Ac}}{|I|+|A|}.
$$

下表为 CD14 单核细胞的 MSE 改善，正数表示分类型均值更好。

| 集合 | 原交集数 | 扩展后可测数 | 交集改善 | 新增部分改善 | 总改善 |
|---|---:|---:|---:|---:|---:|
| GO:0034340 | 29 | 83 | 0.7374 | −0.3326 | 0.0413 |
| GO:0071357 | 27 | 76 | 0.9775 | −0.2921 | 0.1589 |
| [JAK‑STAT](https://www.kegg.jp/pathway/hsa04630) | 22 | 158 | 0.0814 | −0.2938 | −0.2415 |
| MAPK | 0 | 287 | 缺失 | −0.0732 | −0.0732 |

JAK‑STAT 的 168 个成员有 10 个不在共同可测集合。158 项上合并、分类型、收缩、零变化的 RMSE 分别为 0.8559、0.9870、0.9742、0.7357。五人均未从分类型修正获益。反向例子是 B 细胞 hsa04060，扩展至 277 项后五人均改善，但零变化仍有更低 RMSE。此次发现揭示评价集合敏感性，不支持按外部成绩挑选通路后宣称泛化成功。

## 4. 离线重放

先完成第十四、十五章。数据根目录 local-data/knowledge。GO 文件来自[本体](https://current.geneontology.org/ontology/go-basic.obo)和上述 GAF 链接。已缓存时跳过下载。仅符合[KEGG 使用条款](https://www.kegg.jp/kegg/legal.html)的学术用户用于学术研究时运行以下采集命令。原始 KEGG 和派生表仅保留本地，未放入 wheel。

~~~bash
python tools/data/fetch_human_maps.py --academic-use
~~~

以下命令离线运行，依赖同第十五章。重建会更新本地输出，应保留旧快照以便比较。

~~~bash
PYTHONPATH=src python tools/analysis/knowledge_audit.py
PYTHONPATH=src python tools/analysis/knowledge_scores.py
PYTHONPATH=src python tools/analysis/build_knowledge.py
~~~

本次 snapshot.json 摘要为 6eab32f2c0f512acd2b88ba20c7108a20e460c55623920d44258caae7f3eb100。源预测 forecast.tsv 摘要为 0947b2107c433390bd876f068bec1905960455bff8818aebb267215da4862ee7。使用 SHA-256。脚本复核原 670 项共同分母案例。index.html 和 study.ipynb 展示结果，tables.html 检索术语、边、通路、评分。go_members.tsv.gz 保留直接注释标志，graphs.json.gz 保存 KGML 结构。完整原始矩阵见第十五章。
