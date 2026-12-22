# K562 外部检验　哪些结论能迁移

[数学推导](../math/38-k562-external.md) · [检索表](k562-external-search.tsv) · [输入与指纹](k562-external-sources.tsv) · [主约定](k562-external-plan.md) · [追加检验](k562-external-transfer.md) · [NanoString 约定](k562-external-nano.md) · [预测指纹](k562-external-predictions.sha256)

**原任务尚无完整独立复现。** 此轮没有找到同时满足独立团队、未扰动 K562、全细胞连续标记、可复核的逐时新 RNA 比例与三个早期时点加晚期终点的外部数据。三项补充检验分别回答更窄的问题。下表均为基因等权 RMSE，越低越好。同一行比较同一批样本，各行测量定义不同。

| 检验及读数 | 基因 | 末值 | 早期均值 | 直线 | 零截距指数 | 带截距指数 |
|---|---:|---:|---:|---:|---:|---:|
| NASC 外部 120 分钟 | 10,941 | .2525 | .2557 | .3437 | .3533 | .3059 |
| 原研究终点，共同面板 | 10,877 | .1828 | .2476 | .1644 | .1579 | .1403 |
| NASC 终点，共同面板 | 10,877 | .2506 | .2542 | .3418 | .3500 | .3038 |
| 独立洗脱 8 小时 | 15,741 | .2320 | .3124 | .1859 | .1741 | .1667 |
| 独立洗脱 12 小时 | 15,646 | .2832 | .3704 | .1880 | .1681 | .1772 |
| 同论文 NanoString 120 分钟 | 19 | .1886 | .3144 | .2125 | .1288 | .1450 |

## 外部终点未通过

用 [GSE207924](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207924) 全细胞 WT 两个重复的 15、30、60 分钟列生成 24,174 条预测，先写指纹后读取外部样本评分。模型在原研究上开发，早已见过原结果。冻结记录是项目内可复核文件，没有第三方时间戳。未在外部结果上调整尺度。

北京大学团队的 [GSE269100](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269100) 只有两个正时长，按系列说明取 50 μM 两小时全部 10 个 WT 单细胞。仅保留跨细胞一致的唯一 Canonical 转录本。Ensembl 基因去版本号，未合并多个异构体。分母为零视为不可测。发布列 Count.Nascent 与 Count.Exists 逐行和等于 Count。系列未列关联 PMID，元数据给出的 nasctools 仓库本次访问返回 404，无法确认其标记检出校准。独立片段比例只能评价读数迁移。39 个零标记三小时对照的保留行汇总比例为 711,216 / 32,634,226，即 2.18%，目标组为 880,069 / 8,521,048，即 10.33%。这是片段加权比例，与按基因等权的平均偏差口径不同。

外部面板中带截距模型只在 2,876 个基因上优于末值，8,065 个受损。秩相关 .262，高于末值 .237，低于原尺度直线 .277。分母至少 100 时仍输给末值，RMSE 为 .2255 对 .1699。糖酵解 37 基因上无一胜过末值，早期均值最好，RMSE .0848。具体到 LDHA，外部读数下相对末值的均方损失增益为 −.000769。

共同面板保持预测、输入重复和基因不变。原终点平均比外部终点高 .15379。按第三十八章，末值的三项 MSE 分解为 .03343 + .08448 − .05513，带截距模型为 .01969 + .08448 − .01188。末值在原研究中的低估抵消了更多读数差异。此结果不能定位为单一平台偏差或生物变化，也不能把单细胞汇总当作独立样本对。

## 洗脱实验中，优势取决于预测时长和读数深度

[独立研究 GSE229304](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE229304) 的两个重复各自用 1、2、4 小时预测 8 和 12 小时。按[论文](https://doi.org/10.1093/narcan/zcae039)与 GEO 描述，计数是 3′ UTR 上经过分类的读数。目标取 1 减标记读数比例。该终点不等同于连续标记下的真实新 RNA 比例。三项研究 BioSample 编号共 160、143、13 个，集合两两不交。不同机构、不同建库方式及独立编号支持来源独立，不能排除所有隐含依赖。

8 小时 35,247 行在四时点都有正分母，其中 5,545 行因早期出现零标记计数而无法对数外推，实际评分 29,702 行。带截距模型相对末值赢 13,232 个基因，输 2,396 个，另 113 个近似平局。12 小时可评分 29,537 / 34,925 行，零截距模型总体 RMSE 更低。带截距模型在 8、12 小时的秩相关分别为 .665、.572，均高于其余四个对照。

四时点总读数均至少 100 的子集中，8 小时 8,129 个基因的带截距、零截距和末值 RMSE 分别为 .0610、.1060、.1659。12 小时 8,028 个基因分别为 .0781、.0924、.2396。阈值包含终点深度，不能作为事前挑选样本的规则。糖酵解通路 38 个基因中，8 小时有 34 个胜过末值，RMSE 从 .1531 降至 .0722。LDHA 在 8、12 小时均优于末值。结论限于可评分基因和该读数定义。

## 同论文跨平台及筛选排除

[GSE207925](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207925) 与原研究为同一篇[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11315470/)，按 Methods 从 10 个全细胞 RCC 文件计算，两个重复分别归一。24 个 Endogenous 行去掉外源参照及文献排除的四个探针，剩 19 个。带截距模型胜过末值，输给零截距，不能算独立论文验证。[GSE207926](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207926) 是相关 SuperSeries，不重复计数。

检索 NCBI GDS，K562 与 SLAM-seq、SLAMseq、4sU、Timelapse-seq、RNA labeling、RNA stability、RNA half-life、NASC-seq、metabolic labeling、RNA turnover、RNA decay、RNA dynamics 取交集，其中术语间用 OR，限定 GSE，返回 97 个系列，包含父子系列。检索表保留命中项，未逐项完成全文核查。另查论文与补充材料。

- [GSE194357](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194357) 容易误读。[补充图 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC9992361.1/41467_2023_36902_MOESM1_ESM.pdf) 的 30 分钟、1、2 小时为 IAA 处理时长，不能按文件名当作新 RNA 标记时间。
- [GSE128273](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128273) 中 K562 仅 60 分钟，其他时点包含 Jurkat。[GSE272219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE272219) 以核区室为对象。[GSE126522](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126522) 为洗脱 CPM，无法直接作为连续标记比例。

## 复算

先按[前轮说明](k562-kinetics.md)生成冻结的 pulse.tsv 等输入。在项目根目录使用同一 Python 环境。缺失原始文件时加 --fetch，当前元数据与快照字节不同将中止，避免自动替换。文件落在 local-data/k562-external 中，冻结预测、逐样本追溯、汇总读数、失败案例、工作簿和网页均可离线查阅。

    export PYTHONPATH=src
    python tools/analysis/k562_external.py --predict-only
    python tools/analysis/k562_external.py
    python tools/analysis/build_k562_external.py
    python tools/verify/check_k562_external.py
    python -m pytest -q tests/test_k562_external.py
