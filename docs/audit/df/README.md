# D 数据准入与 F 联合估计 · v1

[使用手册与 27 项输入输出](../../aivc-model.md) · [数学规范](../../math/aivc-spec.md) · [冻结协议](protocol.json) · [核验结果与文件指纹](release.json) · [横向基准评测](../benchmarks/README.md)

**D 和 F 已执行，生产性能门槛未通过。** 本轮只拟合一个 H1 条件计数模型。预测来自同一份冻结权重，校准和失败检查没有回写权重。以同一面板的两个参考行动为基准，MAE 均有退步。2026 的验证期 controls 已从公开镜像取回并核验（A/B/C）；controls-final 与真值仍缺，见 [vcc26 接入记录](../vcc26/README.md)。没有上传任何提交。

## D　实际约束与准入决定

先保存 `protocol.json`，再校验[公开 Arc 2025 数据](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md)的文件大小、CRC32C、细胞身份、基因顺序、操作集合、整数计数和深度。[D.json](D.json)记录原始引用及汇总指纹，[D-admission.json](D-admission.json)绑定训练行和投影。输入清单取自既有远端资料。用来源、细胞 ID、批次和对照身份排重，不把不同格式的衍生表作为独立样本。

| 块 | 来源与用途 | 细胞数 | 其中对照 | 深度中位数 |
|---|---|---:|---:|---:|
| 估计候选 | Training 的 Flex_1、Flex_2，共 32 批 | 142,721 | 24,749 | 52,705 |
| 同操作留出 | Training 的 Flex_3，共 16 批 | 78,552 | 13,427 | 55,961 |
| 新操作留出 | Validation 的 Flex_3，共 16 批 | 35,068 | 13,427 | 56,342.5 |

Training 和 Validation 的全部共同细胞恰为 38,176 个对照。两份留出表共享的 13,427 个对照只记一次，且与估计块无细胞重叠。两份留出仍来自同一研究，不能当作两个独立实验。曾经看过该挑战的历史结果，本轮结论属于回顾性检查。Test 只读公开操作名称，未用 Test 表达估参、筛选或评分。

[GO 与 KEGG](../../math/16-knowledge.md)按 HGNC 唯一映射生成 4,445 列，加入截距共 4,446 列。训练中 LAD1、SMAGP、TAZ 没有合格注释，排除 1,863 个细胞，实际估计样本为 **140,858**。SALL4、ZNF286A、ZNF426、ZNF562、ZNF714 共享一个注释行，NDUFB4、NDUFB6 共享另一个。加入对照后共 143 个不同设计行，数值秩 143。精确重复行通过不同实验计数累计提供信息，不人为拆成不同权重。

| 操作组 | 可估行 | 最小范数外推 | 注释缺失 |
|---|---:|---:|---:|
| Training | 147 | 0 | 3 |
| Validation | 1 | 48 | 1 |
| Test | 3 | 95 | 2 |

[逐操作支持表](support.tsv)保留残差与权重一范数。判定依据是训练行空间，未用响应或成绩筛选。对残差非零的查询，允许多个解释。为提交完整矩阵，预先指定最小范数的数值代表。没有注释的查询用合格训练干预自然参数的均值。这些选择不能补足证据缺口。若要求全部查询都得到点识别，本设计不满足。

**外部证据。** [GSE176038 D0 WTC](../detection/README.md) 的四个池作为独立研究，用冻结的 0.8 归属规则和同池 NTC。它提供的是检出对比。PIE 的对数差、GEARS 的归一化矩阵与其他研究的批均值均不能充当同一个原始 UMI 似然的独立记录。2026 是[未提供专属训练集的跨背景任务](https://arcinstitute.org/news/virtual-cell-challenge-2026)，未将 H1 标签替换成官方 D/E/F。

## F　拟合、校准与失败

[固定目标](../../math/aivc-spec.md)为给定实测深度的联合负对数似然。用随机梯度求有限步估计，1,024 步，末 256 步平均。未使用神经网络或额外评分头。训练检查点 `F.npz` 形状为 `[143,2,18080]`，SHA-256 为 `8c5d565421d795c331aabe848d1c047cdf3a2b5972bd04fea77a46158b6abd22`。平均每行尝试 11.62 次，最大 143 次。本次求解用时约 174 秒。[F.json](F.json)绑定求解器与采样器源码。330,880 个设计行与基因的组合计数为零，157,371 个组合每个细胞都检出，故不得宣称找到无约束有限极大似然解。

**校准口径。** 在留出块中每组按实际深度分布分层抽取 400 个深度生成预测，比较检出概率与原始计数组成。深度来自留出记录的条件诊断与固定 53,912 的竞赛提交分开。检出 MAE 按基因平均预测阳性率与实测阳性率的绝对差。组成 TV 取两个归一化计数和向量的一范数差的一半。Brier 用预测检出率 $p$ 和实测阳性率 $y$ 算 $p^2-2py+y$。先逐操作再等权平均，以下排除对照。

| 留出 | 操作数 | 检出 MAE ↓ | 组成 TV ↓ | Brier ↓ | 平均检出偏差 |
|---|---:|---:|---:|---:|---:|
| 同操作新批次 | 150 | 0.01968 | 0.02220 | 0.08242 | +0.00053 |
| 新操作新批次 | 50 | 0.02547 | 0.04521 | 0.08339 | +0.00145 |

[分箱可靠性](reliability.tsv)记录预测概率按十分位宽分箱的均值和观测率，最后一箱包含 1，held 分箱含一组对照。[逐操作表](calibration.tsv)保留未注释操作。这里只做诊断校准，未据此调整参数。

**跨研究。** [独立检验](external.tsv)有 16 个同时出现的非对照操作，3,199 个操作细胞，每项比较 16,991 个同名非靶基因。以 H1 预测的处理减对照检出率差直接预测 WTC 分池对比，MAE 为 0.03739，零变化为 0.01775。16 项都未胜过零变化。细胞背景、测量和分组均可能造成差异，不能归因于某个单一机制。

### 固定预算的 H1 评分复核

冻结后，在 50 个 Validation 操作的 Flex_3 面板上复核。三个行动都用每操作 400 行和共同的 400 行训练侧预测对照预算。零变化将训练对照随机拆成不相交的处理组与对照组。合并干预从训练侧非对照细胞无放回等概率抽样，不使用查询标签，使用与零变化相同的对照。两者均与校准块独立。真实 Flex_3 对照只在评测一侧使用。模型独立生成自己的对照。采用 cell-eval 0.8.2 的三项函数和 pdex 0.3.0，按各自文件中位深度归一化。秩和缓存用间隔抽列与原始实现核对。此处不是完整公开 Validation 榜单，不能换算比赛排名。

| 同一留出面板 | DES ↑ | PDS ↑ | MAE ↓ |
|---|---:|---:|---:|
| [F 冻结行动](F-scores.tsv) | 0.110813 | 0.5824 | 0.050325 |
| [零变化](zero-scores.tsv) | 0.000000 | 0.5128 | 0.040724 |
| [合并干预](pooled-scores.tsv) | 0.000036 | 0.5144 | 0.045069 |

F 对合并干预在三项分别有 36、26、22 个操作严格胜出。GNG12、SMARCB1、SUPV3L1 三项都严格优于两个基准。MAX 的 DES 为 0.38165，PDS 只有 0.02，MAE 达 0.11502。不能根据这些已知答案筛选部署操作。相对合并干预的 MAE 退步 0.00526，未达非劣门槛，故阻止生产晋级。没有用这一结果重启训练。

## 离线交付与重放

远端 `biocourse-glt:~/aivc_data/cytoweave-dev/20261221-p0/df/` 保留实际权重、设计、分块统计、预测矩阵及 VCC 包。本仓库只保留脚本与小型审计表。[产物清单](release.json)含摘要和字节数。对 [Validation](Validation.tsv) 的 51 组和 [Test](Test.tsv) 的 101 组逐行验证形状、正深度、非负整数、稀疏格式与基因轴，并从记录种子重放每组第一行。2025 两个包均已通过 `cell-eval prep`。2026 仅对自制清单与合成矩阵运行 `vcc-cli 0.3.0 prep`，D/E/F 各 120,000 行，绝非官方清单校验。模拟包名称保留 `FORMAT_ONLY`，不允许提交。

通常只需在远端工作目录运行以下只读检查。它们不重新估参。

```bash
cd ~/aivc_data/cytoweave-dev/20261221-p0/work
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=20 POLARS_MAX_THREADS=5
export D="$HOME/aivc_data/system_cell_aivc/local-data"
export WTC="$PWD/../bounds/transfer/wtc-0.8.npz"
export DF="$(realpath ../df)"
P=../refresh/env/bin/python
"$P" -m pytest -q tests/test_df_pipeline.py
(cd "$DF" && sha256sum -c Validation.sha256 Test.sha256)
```

下列为从头复现实验的命令，须使用空输出目录。`df_fit` 拒绝覆盖已有检查点。改动数据、特征、目标、求解或种子必须重新登记协议。按单次冻结估计执行，无指标驱动的搜索循环。

```bash
CLI="$DF/cli/bin/vcc"
export DF="$(mktemp -d "$PWD/../df-replay.XXXXXX")"
"$P" -m tools.analysis.df_design
"$P" -m tools.analysis.df_support
"$P" -m tools.analysis.df_fit
"$P" -m tools.analysis.df_calibrate
"$P" -m tools.analysis.df_export Validation Test
"$P" -m tools.analysis.df_score
for split in Validation Test; do
  ../refresh/env/bin/cell-eval prep -i "$DF/$split.h5ad" -g "$D/phase2/raw/gene_names.csv" -o "$DF/$split.vcc"
done
"$P" -m tools.analysis.df_format26 "$DF/abi26"
"$CLI" prep "$DF/abi26/FORMAT_ONLY.h5ad" -g "$DF/abi26/gene_names.csv" --perts "$DF/abi26/pert_counts.csv" --contexts D,E,F -o "$DF/abi26/FORMAT_ONLY.vcc" > "$DF/abi26/prep.log" 2>&1
"$P" -m tools.analysis.df_release
```

[官方 CLI](https://vcc-cli-wiki.virtualcellchallenge.org/)会使用传入的 CSV 验证目标集合。只有替换成官方授权的完整 bundle 并生成对应真实预测后，才能进行正式格式验收。真实官包与跨背景权重的适配尚未进行。
