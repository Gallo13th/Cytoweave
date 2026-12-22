# 第二阶段 · 真实数据、评分复现与跨研究验证

后续已接入 [H1 Test、论文外部模型与标定实验](comparators.md)。下文保留当日验证范围。

2026-12-17 · [评测约定](phase2-plan.md) · [观测、动力学和损失推导](../math/30-validation.md) · [论文复核](paper-support.md) · [Notebook 生成器](../../tools/analysis/build_phase2.py)

**最有力的增益来自测过同一供体的短时响应。** 对 3 位供体留出 3 个较长时段，沿用 4 h 值在干扰素通路的 9 次比较中全部胜过早期合并均值，RMSE 下降 22.96%。换到外部研究，同一通路按类型预测仅改善 2.41%，全基因预测则输给零变化。两个任务使用的信息不同。

本次完成下列公开任务的本地评测。Arc 2025 使用公开验证集，另有[公开测试集](https://arcinstitute.org/news/virtual-cell-challenge-2026)未纳入本次计算。[Arc 2026](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up) 的真实任务是六个未见细胞背景，本次未取得对应的原始评价包。H1 移用结果只验算程序。没有提交竞赛、重建历史服务器、复训全部论文模型或验证全部 27 类挑战的经验表现。

## 1　数据和独立性

| 记录 | 实际进入分析的内容 | 可比性 |
|---|---|---|
| [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) → [GSE306664](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306664) | 人外周血 B 与 CD14，IFN‑β。源 8 人 7,958 个细胞，目标 5 人 20 库 225,909 个标注细胞 | 两个来源，6 h → 21 h，SLE → 健康，富集和检测平台改变。匿名供体跨库去重有限。前期看过部分结果 |
| [GSE226572](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226572) | 24 份原始 H5，141,170 个条形码通过总计数 ≥1,000。0 h 两库并组，2、4 h 训练，12、24、36 h 评分，1、8 h 仅清点 | 3 人混合 PBMC。剂量及时长见[来源审计](../math/14-study-screen.md)。不得计为第三个同类型外部复现 |
| [Norman 的公开矩阵](https://figshare.com/ndownloader/files/44477939) | K562，84,986 个细胞 × 19,264 个基因，227 个原始条件。另重新读取两篇论文的[原表与评分](paper-support.md) | 5 次划分的同一数据，原论文基线重算 310 × 2 条 |
| [Arc H1](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md) | 训练 221,273 行，验证 98,927 行，18,080 基因，150 与 50 个操作 | 38,176 个对照 ID 全部共享，组计数一致，合计 282,024 个唯一 ID。留操作，未留细胞背景 |

原始文件存放在工作区 local-data 下。phase2/raw 保存新增文件，replicate-study 和 study-screen/h5 保存既有两队列，knowledge 保存[GO 和 KEGG 快照与映射](../math/16-knowledge.md)。[样本及 SHA-256](../math/phase2-sources.tsv)、[外部矩阵校验](../math/hiris-sha256.tsv)、[Arc 文件版本和 CRC32C](../../tools/analysis/phase2_fetch.py)固定本地副本。下载和使用遵循各来源条款，KEGG 按本项目获准的学术研究用途访问。仓库不包含原始矩阵或 KEGG 副本。

## 2　模型在哪些条件下有效

表内均为组计数 log₂(1+CPM) 差的 RMSE。跨研究的「分组」按细胞类型，留时长按本人 2、4 h 均值。末值仅适用于留时长。ODE 半时固定 4 h。比较没有引入神经网络。

| 任务与面板 | 零变化 | 合并均值 | 分组 | 收缩 | 末值 | ODE |
|---|---:|---:|---:|---:|---:|---:|
| 外部，共同 17,700 | **0.5396** | 0.6842 | 0.7788 | 0.7292 | — | 1.1679 |
| 外部，Reactome 67 | 2.4524 | 1.9444 | **1.8975** | 1.9064 | — | 3.4023 |
| 外部，KEGG JAK‑STAT 158 | **0.6492** | 0.8131 | 0.9056 | 0.8677 | — | 1.3936 |
| 留时长，共同 17,700 | 0.4991 | 0.4112 | 0.4070 | 0.4030 | **0.3872** | 0.9801 |
| 留时长，Reactome 67 | 2.1139 | 0.6171 | 0.5457 | 0.5674 | **0.4754** | 2.9211 |
| 留时长，KEGG JAK‑STAT 158 | 0.7665 | 0.6853 | 0.6483 | **0.6124** | 0.6230 | 1.4069 |

- **定量与稳健性**　外部干扰素面板按类型相对均值的 MSE 降幅为 0.1800，删一位目标供体后为 0.1482 至 0.2163。B 细胞 RMSE 从 1.1214 升至 1.1888，CD14 从 2.5107 降至 2.4058。CD14 的零变化仍更强。留时长同面板末值的 MSE 降幅为 0.1548，删一位供体后为 0.1207 至 0.1852。区间仅表示删人敏感性。
- **半定量**　外部干扰素面板七档准确率的收缩模型为 61.94%，合并均值 60.15%，零变化 50.90%。留时长同面板个人早期均值 73.96%，末值仅 71.14%。全基因两任务均由零档占优。
- **方向与排序**　留时长 JAK‑STAT 末值方向准确率 84.67%，合并均值 77.66%。Spearman 从 0.5531 升至 0.6767。方向按实测绝对变化至少 0.5 评分，无法在预测前据此挑选基因。
- **分布**　外部干扰素面板按类型预测的平均边际 W1 为 2.0518，合并均值 2.0824，10 个供体类型组合中改善 9 个。B 细胞相对零变化从 2.8055 降至 2.0484，CD14 从 1.7312 升至 2.0553。该平移模型无法重建新的细胞亚群。
- **失败原因**　跨研究全基因分类型预测的平方幅度 0.7839 超过两倍实测内积 0.4685。ODE 进一步放大。留时长干扰素面板 ODE 的 Spearman 达 0.9400，RMSE 却达 2.9211。高排序能力与错误幅度可并存。噪声和机制各自的贡献尚不能从这组数据唯一分离。

## 3　从原始矩阵复算论文

按 [Ahlmann-Eltze 等](https://www.nature.com/articles/s41592-025-02772-6) 图 1a 的 Norman 任务，依据[作者仓库固定版本](https://github.com/const-ae/linear_perturbation_prediction-Paper/tree/bfa6eeea2bd145a1af2ec0127a2e808cc38456a9)与公开评分表复算。原矩阵有 125 个双扰动组合。对照公开划分反推，排除 LYL1+IER5L 后，按名称排序并依次用种子 1 至 5 无放回抽 62 个训练组合及 31 个测试组合，余下 31 个验证。每次两组身份均完全匹配。原处理为何去掉该组合未独立确认。该步骤借助了公开划分身份，不使用误差选择基因或拟合系数。

| 记录 | 零变化平均 L2 | 加性平均 L2 | 加性胜数 |
|---|---:|---:|---:|
| test | 5.82830 | 2.79492 | 147 / 155 |
| val | 5.40467 | 2.73669 | 143 / 155 |

310 行共 122 种组合，最大绝对偏差分别为 3.60×10⁻¹¹ 和 6.52×10⁻⁸。单扰动信息确有预测价值。超过零变化不等于超过加性模型。[Miller 等](https://www.nature.com/articles/s41587-026-03307-w)仍为附表层级复核。

## 4　Arc 评分复现

[官方 cell-eval](https://github.com/ArcInstitute/cell-eval) 0.8.2，pdex 0.3.0，CPU。固定随机种子 20261217。每个训练操作均匀抽 16 个候选细胞。对照模型给各目标重复同 400 个对照，训练混合模型按操作等权有放回抽 400 个细胞。探索性 GO/KEGG 模型按各操作权重抽样，跨目标共享随机数。另加 400 个对照作参考，每次输入预测 20,400 行。H1 训练和验证中的对照可用，抽样实测参考与对照预测行分离，全量实测则含共享对照。没有使用验证受扰表达拟合。预测细胞重复、抽样种子和共享对照都会影响评分。

**2025 公开验证集**　实测全部 98,927 行。按全特征行深度和全样本中位数归一化，按 512 列分块调用 pdex，在每个操作的完整基因族上重做 BH 校正，交给官方 vcc 评分器。另取 13,104 行实测子集，每操作至多 256 行加 400 对照，和官方直接调用逐项核对。3 个模型 × 50 个操作 × 3 项，最大绝对差为零。此一致性检查只覆盖该子集与固定版本。

| 模型 | overlap_at_N ↑ | MAE ↓ | L1 判别 ↑ | 相对本地训练混合的截断均分 ↑ |
|---|---:|---:|---:|---:|
| 对照 | 0 | **0.031930** | 0.5184 | 0.008017 |
| 训练混合 | **0.001855** | 0.032717 | 0.5224 | 0 |
| GO/KEGG | 0.000658 | 0.032133 | **0.5256** | **0.008183** |

2025 常量预测的判别也偏离 0.5，不能用这点差值断定辨识能力。截断均分会丢掉差于基线的幅度。本地参考未复原赛事排行榜。

**独立的项目评分**　消除上述训练抽样后，在全部训练细胞按操作汇总。GO/KEGG 相对均值的 MSE 从 0.028878 降到 0.028674，但只有 23 胜、26 负、1 平。SMARCE1、SMARCB1、DOT1L 改善最多，USF2、PPP2R3C、SLIRP 损失最大。方向从 68.99% 升到 71.21%，Spearman 从 0.1526 升到 0.1633。去掉各目标自身后方向仍从 70.10% 升到 72.56%。七档三模型均为 97.86%，MAE 仍由零变化获胜。CENPB 权重回退为均匀。上述优势区间为描述性筛查，需在新操作上复核。

**2026 程序移用**　依[六项定义](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics-brief.md)，用 cell-eval2 0.22.0 的 vcc2026 预设在 H1 抽样集实跑。官方文档参考包使用 0.15.0。下表保留原始值和官方五次拆半参照，后者来自同一批细胞重分，无法充当独立生物重复。

| 项目 | 对照 | 训练混合 | GO/KEGG | 本地重复参考 |
|---|---:|---:|---:|---:|
| 方向保真收益 ↑ | 0 | 0.2855 | 0.1309 | 0.8485 |
| 方向覆盖 ↑ | 0.2215 | 0.3226 | 0.3406 | 0.9733 |
| LFC NMAE ↓ | 0.9339 | 0.8847 | 0.8805 | 0.3730 |
| 显著集 Jaccard ↑ | 0 | 0.0031 | 0.0015 | 0.4374 |
| 归一化表达误差 ↓ | 1.1112 | 1.2217 | 0.9986 | 0.0060 |
| 余弦判别 ↑ | 0.5000 | 0.5000 | 0.5241 | 0.9408 |

LFC NMAE 每模型仅 35 个操作有值，其余 15 个未达到最少 10 个特征的条件，保留缺失。拆半时官方程序提示各次差异表遗漏 160 至 226 个参考显著的操作与特征组合，方向评分可能向任一方向偏移。拆半参考的方向覆盖有效操作数为 45 至 48。

[官方参考计算](../../tools/analysis/phase2_reference.py)和[本地评价包](../../tools/analysis/phase2_bundle.py)都实跑了五次拆半。以 H1 对照预测为零点，用官方 build_real_bundle 和 score_metrics 校准后，from_replicate 均分为对照 0、训练混合 0.094252、GO/KEGG 0.094613。程序返回的规则差异列表为空。两种训练方法仅相差 0.000361，单次随机抽样不足以确认通路加权更好。此分数只适用于该 H1 样本及本地零点。

## 5　如何复算与查失败案例

在仓库根目录运行，主环境为 Python 3.12 和项目 notebook 依赖，另需 pandas、h5py、openpyxl、pytest。先按[第六章](../math/06-replicates.md)准备 replicate-study，按[第十四章](../math/14-study-screen.md)准备 study-screen，按[第十六章](../math/16-knowledge.md)准备 knowledge。保留下载快照，实时数据库若已变化应另作新一轮验证。Arc 用[独立环境](../math/phase2-environment.txt)。本轮新增目录约 29 GiB，另需全量归一化临时文件、环境及缓存空间。

~~~bash
set -e
export PYTHONPATH=src POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1
A=local-data/phase2
python -m venv "$A/.venv"
V="$A/.venv/bin/python"
"$V" -m pip install -r docs/math/phase2-environment.txt
"$V" tools/analysis/phase2_fetch.py
python tools/analysis/paper_support.py --fetch
python tools/analysis/build_paper_support.py
python tools/analysis/phase2_norman.py
python tools/analysis/phase2_studies.py cross
python tools/analysis/phase2_studies.py time
for split in Training Validation; do
  "$V" tools/analysis/phase2_arc.py "$split"
done
for model in control mean annotation; do
  for year in 2025 2026; do
    "$V" tools/analysis/phase2_arc.py "$year" --model "$model"
  done
done
for subset in --sample full; do
  flag=
  if [ "$subset" = --sample ]; then flag=--sample; fi
  "$V" tools/analysis/phase2_full.py $flag --prepare
  for model in mean annotation; do
    "$V" tools/analysis/phase2_full.py $flag --model "$model"
  done
done
"$V" tools/analysis/phase2_reference.py
"$V" tools/analysis/phase2_bundle.py
python tools/analysis/phase2_panel.py
python tools/analysis/phase2_db.py
python tools/analysis/build_phase2.py
"$V" tools/verify/check_phase2.py
python -m pytest -q tests/test_response_audit.py tests/test_phase2.py
~~~

[实数据验收脚本](../../tools/verify/check_phase2.py)检查两份预测哈希、逐项评分一致性、拆半参照、数据库数量与风险恒等式、Notebook 执行状态和本地链接。此脚本针对本次固定数据，普通单元测试不下载大文件。

本地入口为 local-data/phase2 下的 index.html、study.ipynb 和 audit.sqlite。前两者链接到原始矩阵、全量计数、预测、分项表和附表。已有冻结文件与重算不一致时中止。cross_frozen.tsv 与 time_frozen.tsv 的 SHA-256 分别为
~~~text
50a733bb9e6100e4173ae1401cd7cb8bf94f6add7ee070d7d176c4e1b8cebc67
4c1b81bea8b2a3c65c9b5f7a6033ffe58f152e69b8644c88f5fca2bd9e10dc23
~~~

[数据库生成器](../../tools/analysis/phase2_db.py)保存跨来源与留时长的 336,300 个基因案例、670 个基因边际距离案例和 312 个单位与模型及面板组合。comparisons 的 gain 统一为正值更好。failures 有 1,034 条负比较，包含不同基线、指标和面板的重复比较。arc_failures 保留挑战分项相对对照的失败，panel_failures 比较项目尺度的 MSE，paper_failures 记录附表失败。零、相等与未定义分别处理。以下 SQL 在同一评分协议内查询。

~~~sql
SELECT cell,time,model,metric,evaluated,mean_gain,wins,losses,undefined
FROM advantage WHERE study='GSE306664' AND panel='reactome'
AND baseline='pooled' AND model='typed' ORDER BY metric,cell;

SELECT perturbation,mse,baseline_mse FROM panel_failures
WHERE panel='all' AND model='annotation' AND baseline='pooled'
ORDER BY mse-baseline_mse DESC LIMIT 10;

SELECT metric,COUNT(*) AS requested,COUNT(value) AS available
FROM arc WHERE protocol='2026' AND model='annotation' GROUP BY metric;
~~~
