# Cytoweave AIVC 模型使用手册 · D/F v1

[数据与校准报告](audit/df/README.md) · [冻结协议](audit/df/protocol.json) · [数学定义](math/aivc-spec.md) · [可识别性](math/aivc-identification.md) · [数值界](math/aivc-stage-m.md)

## 1　这个版本能做什么

给定一个 H1 基因干预名称，模型输出一批**预测细胞的原始计数**。对照、均值、检出、差异基因和检索分数都从这份联合预测或配套评测数据产生。它回答的是收获时入样群体的表达分布。它没有追踪某个细胞随时间的轨迹，也没有通过 RNA 推断未测的酶速率。

| 要做的事 | 入口 | 目前能得到什么 |
|---|---|---|
| 重放已登记的 H1 查询 | 第 2 节、[导出器](../tools/analysis/df_export.py) | 真实数据训练的固定参数，50 个验证操作与 100 个测试操作的 H5AD 和离线 VCC 包 |
| 了解预测依赖多少外推 | [逐操作支持表](audit/df/support.tsv) | 每个操作的可估性、注释数、残差与权重放大 |
| 检查跨背景比赛文件 | [格式检查](../tools/analysis/df_format26.py) | 已用合成清单验证三背景格式。2026 验证期 controls（A/B/C）已从公开镜像取回并核验；controls-final 与真值仍缺，H1 权重未在官方背景上训练或验证 |
| 处理其他实验问题 | 第 5 节 | 共享数学契约和已有专项工具。只有标明入口的任务可按其接口运行。没有统一的 27 任务预训练权重 |

**使用限制。** 该检查点可用于复算和研究。H1 留出批次的 MAE 未通过不退步要求，独立 WTC 的检出变化也未超过零变化基线。不要把能打包解读为性能达标。

## 2　先运行一个查询

在 `biocourse-glt` 的工程工作目录执行。大文件留在远端，工作目录与存放模型的 `df` 目录同级。下面只加载已冻结检查点。示例使用登记在测试名单的查询，不读取测试表达。

```bash
cd ~/aivc_data/cytoweave-dev/20261221-p0/work
export PYTHONPATH=src:. NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export DF="$(realpath ../df)"
../refresh/env/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np
from tools.analysis.df_export import checkpoint, params
from tools.analysis.df_kernel import generate

model = checkpoint(Path(os.environ['DF']))
arm = 'AASS'
row = np.flatnonzero(model['arms'] == arm).item()
natural = params(model, arm)
x, attempts = generate(natural, depth=53912, n=400, seed=21261225)
print(arm, model['status'][row], x.shape, x.sum(1).min(), attempts.max())
print(model['genes'][:3], x.mean(0)[:3], (x > 0).mean(0)[:3])
PY
```

`x[i,g]` 是第 $i$ 个模拟细胞在基因 $g$ 上的计数，列顺序严格由 `model['genes']` 决定。`x.mean(0)` 是原始均值，`(x>0).mean(0)` 是经验检出率。2025 评分用逐细胞归一化后的对数均值，不能直接使用前者。`attempts` 是生成每行所需的提议次数，不能用它筛选容易生成的细胞。种子用于重放，避免从多个随机结果挑选最好的一份。

查询必须在 `arms` 中且唯一。未登记名称须回到 D 核实同义词和固定特征映射，不能自行复用最相近基因。该版本登记了 300 个操作和 `non-targeting` 对照。

## 3　文件与张量

### 3.1　训练和留出输入

| 文件 | 必需字段、类型和形状 | 语义与检查 |
|---|---|---|
| `phase2/raw/adata_Training.h5ad`、`adata_Validation.h5ad` | `X[N,G]` 非负整数值，`obs.index` 细胞 ID，`obs.target_gene`、`obs.batch` 字符串，`var.index[G]` 基因符号 | 读入前校验发布文件大小和 CRC32C。非空深度。只按实验分块，禁止随机拆共享对照。Test 的 H5AD 不进入 D/F |
| `gene_names.csv` | 无表头，一行一个唯一符号 | 定义 $G=18080$ 的顺序。重排前必须核实同一轴 |
| `pert_counts_{Training,Validation,Test}.csv` | 至少有 `target_gene,n_cells` | 验证面板身份及实测行数。Test 仅用公开名称。预测预算另定 |
| HGNC、GO、KEGG | HGNC 表有 `status,symbol,ensembl_gene_id`，GO 有 `term,namespace` 和 `term,id`，KEGG 有 `path,id` | 仅使用唯一映射的已认可符号、GO 生物过程和人类通路。按列名排序，重复成员只计一次 |
| `wtc-0.8.npz` | `hits[J,G']`、`n[J]`、`op[J]`、`pool[J]`、`genes[G']` | 另一项研究的分池检出计数，按同池 NTC 校正，剔除自身靶点。只作外部诊断，不能代作原始 UMI |

`train.npz`、`held.npz`、`validation.npz` 各按操作顺序保存 `arms[A]`、`genes[G]`、`n[A]`、`counts[A,G]`、`hits[A,G]` 和 `depths[sum(n)]`。`counts` 是每组各基因的计数和，`hits` 是阳性细胞数，`depths` 逐组串联。第 $i$ 组切片由 `n` 的前缀和定位。两份留出表共享同一组对照，在校准总表只计一次。

### 3.2　参数文件 F.npz

| 数组 | 当前形状 | 含义 |
|---|---|---|
| `theta` | `143 × 2 × 18080` 浮点数 | 第二维 0 为中心化的表达自然参数 $\eta$，1 为检出倾斜 $\delta$ |
| `source`、`terms` | `143 × 4445` 二元矩阵、`4445` 个列名 | 去重后的训练特征，含对照。列名是当前查询目录中出现的注释，并非每个已知通路都对本面板有非零列 |
| `arms`、`status` | 各 `301` | 包含对照、训练、验证和测试操作。状态必须随预测保留 |
| `w` | `301 × 143` | 从可估设计行到查询自然参数的仿射权重，可为负，非细胞混合比例 |
| `genes` | `18080` | 预测矩阵列轴 |

`F.json` 记录文件指纹、求解器、采样器和 D 准入记录的指纹。加载器在读取预测参数前核对绑定关系。检查点是数值数组，应用 `np.load(..., allow_pickle=False)` 读取。不要按名称对基因再排序。

### 3.3　提交和诊断输出

| 场景 | 行列与标签 | 产物 |
|---|---|---|
| 2025 Validation | `20400 × 18080`，每个操作 400 行，加一组 400 行预测对照 | `Validation.h5ad`、`Validation.vcc`、`Validation.tsv`、`Validation.sha256` |
| 2025 Test | `40400 × 18080`，100 个操作和共享对照 | `Test.h5ad`、`Test.vcc`、`Test.tsv`、`Test.sha256`。只验证输出，未使用 Test 表达评分 |
| 2026 格式 | `360000 × 18533`，`obs.context` 为 A/B/C 或 D/E/F，`obs.target_gene` 为操作符号。每背景同一 300 项，每项恰好 400 行，无预测对照 | `abi26/FORMAT_ONLY.h5ad`、`FORMAT_ONLY.vcc` 是模拟文件，禁止上传。实际需官方 bundle 的基因表、操作表、清单和三个对照文件 |
| 校准 | 每操作一行，`panel,arm,status,cells,detection_mae,composition_tv,brier,mean_bias` | [校准表](audit/df/calibration.tsv)、[可靠性分箱](audit/df/reliability.tsv)、[外部研究](audit/df/external.tsv) |

H5AD 的 `X` 为 CSR 原始非负整数，`obs.index` 唯一，`var.index` 与基因清单对齐。2025 的 `.vcc` 由当届工具对原始 H5AD 打包，勿对已处理的包重复归一化。2026 每行计数和不超过 $10^6$，最多 400,000 行和 4,750,000,000 个存储条目。项目检查器额外拒绝零深度、显式存储的零和重复坐标。详见[官方 CLI 说明](https://vcc-cli-wiki.virtualcellchallenge.org/)。

## 4　从任务输入到预测的计算过程

### 4.1　哪些信息可共享

对每个操作，把 GO 生物过程和 KEGG 通路成员关系变成二元向量 $z$。固定背景只需 $[1,z]$。对照有独立的截距，操作身份不作为额外可训练列。某通路的成员关系只提供设计列，不提供方向、敲低效率或反应速率。不同操作若在此表示中完全相同，且没有额外可见条件，必须共享同一参数行。新背景理论设计还需要合法对照的读出 $x$ 与 $[1,z]$ 的张量积。当前只有 H1 的原始计数训练，无法用它单独识别跨背景交互。

D 先将训练组的注释去重。令矩阵 $Z$ 的行是不同的注释，包括对照。当前 $[1,Z]$ 满行秩，所以在这 143 行上估计参数与在设计空间上估计可辨部分等价。无需反复拟合一个有大量零方向的系数矩阵。若设计不满足这个秩条件，准入脚本停止。

### 4.2　一条联合概率律

给定一个状态及该细胞深度 $L$，令 $y_g$ 表示基因 $g$ 的计数。概率只支持 $\sum_g y_g=L$ 的非负整数向量。

$$
P(y\mid L,\eta,\delta)=
\frac{1}{Z_L(\eta,\delta)}
\prod_g \frac{\exp(\eta_gy_g+\delta_g\mathbf1_{y_g>0})}{y_g!}.
$$

$\eta$ 决定相对计数倾向，$\delta$ 调整出现正计数的倾向。两者通过 $Z_L$ 相互约束。把所有 $\eta$ 加同一个常数不改变概率，因此每行以零均值表示。$\delta$ 不具备单独测定技术掉落率的含义。设 $C_g$ 是组计数和，$H_g$ 是检出数，忽略与参数无关的项，组负对数似然为

$$
\mathcal L=\sum_{i=1}^n\log Z_{L_i}-\eta^\top C-\delta^\top H.
$$

每步每组等概率抽一个实测深度 $L_i$，从当前律抽一行 $Y$。组内单细胞平均损失的随机梯度为

$$
\left(Y-L_i\frac{C}{\sum_j L_j},\quad
\mathbf1_{Y>0}-H/n\right).
$$

对随机深度和计数取期望，第一项中的扣除量为 $C/n$，第二项的扣除量为 $H/n$。再按组细胞占比加权，得到整个训练集的平均梯度。此推导假设理想抽样成功，数值实现采用浮点计算。以 $\log(C_g+0.5)$ 中心化初始化 $\eta$，$\delta=0$。采用冻结的 Adam 步长 0.04，1,024 步，最后 256 步平均。0.5 仅用于起点。没有单独的差异表达分类器、排名参数或按验证成绩切换的模型。

**有限步解的含义。** 若某组某基因从未出现，降低其检出倾斜可以继续改善该组似然。若总是出现，反方向可能同样成立。此时无约束极大似然可以只在极限处达到。检查点记录可复算的有限步估计，不保证收敛到有限唯一极值。

### 4.3　新操作怎样获得输出

设 $m$ 是合格训练操作在不同设计行上的频率，控制行权重为零。以 $\bar z=m^\top Z$ 为中心，令 $B=Z-\mathbf1\bar z$。对有注释的查询取 $b=(z-\bar z)B^+$，$w=b+(1-\sum_i b_i)m^\top$，用 $w$ 同时作用于训练的 $\eta,\delta$。这是中心化后斜率最小范数的仿射延拓。相同训练特征必还原同一行。$w$ 绝对值和越大，读出误差放大的风险越高。

| 状态 | 数学结论 | 输出行为 |
|---|---|---|
| `in_span` | 残差 $\|z-wZ\|_2<10^{-9}$。在已声明线性条件律内，训练自然参数决定该查询 | 使用同一仿射公式，仍有估参和模型误差 |
| `extension` | 存在训练不可见的方向能改变目标，无法点识别 | 竞赛要求完整面板，因此输出上述最小范数代表值。保留残差，不把代表值当作被数据唯一支持的效应 |
| `unmapped` | 没有可用的唯一注释 | 对所有合格训练干预的自然参数等权平均。保留缺失标记，禁止充作无效干预证据 |

在自由参数类中，外推方向可任意放大。对未识别的单个基因，若允许该方向独立改变其自然参数，固定深度的期望原始计数的闭包可达 $[0,L]$，检出概率可达 $[0,1]$。这些是单坐标界，不保证各个端点同时可达。M 的科学识别结论仍然保留。输出一个代表值是针对必须给出矩阵的决策选择。

### 4.4　如何生成一整行并守恒

[数值采样器](../tools/analysis/df_kernel.py)使用 [M 的辅助变量构造](math/aivc-spec.md)。令 $\lambda_g=r e^{\eta_g}$，调整公共半径 $r$ 使辅助独立计数的期望总和为 $L$。每个变量零点的权重为 1，正整数 $k$ 的权重为 $e^{\delta_g}\lambda_g^k/k!$。在总量为 $L$ 的条件下，额外因子 $r^L$ 对所有结果相同。

为减少拒绝次数，保留一个坐标 $j$ 最后抽。先生成所有其余计数，剩余量 $k=L-\sum_{g\ne j}y_g$。若为负则重试，否则以 $P_j(k)/\max_l P_j(l)$ 接受。接受概率乘提议概率恰好正比于完整的独立联合质量，因此给出同一条件律。成功行总量严格等于 $L$。迭代不收敛、正截断概率累加失效或尝试超限都会停报，不补均值。M 的有理数抽签是另一个同律核对路径，其特定合成参数的误差证书不能直接移给训练后的浮点实现。

### 4.5　为什么得分不一定同步改善

MAE 关心逐细胞对数均值，PDS 关心处理减对照后的候选次序，DES 关心固定样本量下显著基因的截断命中。即使两份计数的均值相同，它们的零点及秩分布仍可能不同。三项必须在同一次生成上复算。2026 还要区分组总量取对数和逐细胞 CPM 检验，不能从 2025 分数推得。完整的掩码、并列、分母、方向与空集约定见[评分定义](math/45-challenge-bounds.md)。

## 5　27 类任务的输入、计算和输出

下表是**逻辑字段与张量形状**。仅第 2、3 节的文件可交给本次 F 导出器。其他行用于选择相应工具、整理资料及判断是否缺少观测，字段名用于说明含义，并非一个已经实现的通用文件解析器。已有真实案例、相关任务和未评分任务的区分见[证据清单](audit/challenge-matrix.tsv)。每一行的损失、基线和留出单位见[任务卡](audit/challenge-coverage.md)。

记 $N$ 为样本数，$G$ 为基因数，$A$ 为操作数，$K$ 为状态或类型数，$P$ 为其他特征数，$T$ 为时间点数，$S$ 为空间位置数。多模态的行数不一定相同。每个矩阵都须附行列 ID、单位、变换和缺失掩码。保留 `study, donor, batch, context, intervention, control_id, time, dose, split` 中适用的字段。缺失值不编码成生物学零。训练、校准、评价目的必须先于预处理确定。

| 任务 ID | 至少需要的输入 | 中间计算与必要条件 | 允许的输出 |
|---|---|---|---|
| arc25 | H1 原始计数 [N,G]、操作名、批次、通路成员 | 条件计数似然，留出新操作，推断自然参数再定深度抽样 | `X[400(A+1),G]`、每行操作名、支持状态，见第 3 节 |
| arc26 | 各背景合法对照 [N_c,G]、源操作组、目标清单 | 检查背景与操作交互的支持，三背景分别生成，合并为一个文件 | `X[3×400A,G]` 和背景、操作标签，当前只验证格式 |
| transfer | 源与目标的 `response[C,A,G]`、可见掩码、同尺度对照 | 校准批次与量纲，对目标缺格求可估投影或上下界 | 目标 `delta[A,G]`、支持和风险差；见[迁移](math/32-transfer.md) |
| benchmark | 各数据集的 `truth,pred,baseline,split,block` | 同切分逐块配对损失，保留缺项，再按预先声明的权重聚合 | 每数据集及总体风险差、区间与失败数 |
| dose | `points[N,2]` 剂量与时间、`value[N]`、单位、斜率上界、查询点 | 用距离与 Lipschitz 界相交，先核实已知点相容 | 每读出 `lower,upper` 或矛盾；[lipschitz_bounds](../src/cytoweave/task_geometry.py) |
| combination | `mean[4,G]` 对照、A、B、AB，同剂量时间 | 计算 AB−A−B+对照，缺臂时需额外相互作用界 | `interaction[G]`、符号及区间 |
| feedback | `time[T],input[T,P],readout[T,G]`、初值域、尺度 | 状态演化、仪器读出和时间差分，评估反馈机制等价性 | 轨迹带、增量符号与相容机制集合 |
| fate | `ancestor_id,descendant_id,time,state,alive,selected` | 校正存续分母和迁出，核对谱系，缺少配对时求可行耦合 | 每祖先组存续率与命运概率 [K] 或区间 |
| distribution | 处理及对照两组读出矩阵、抽样权重、时间 | 推前群体分布，保留相关结构。边缘不决定跨基因联合律 | 加权样本、概率表或距离界，不能据此声称获得同细胞轨迹 |
| spatial | `xy[S,2/3],expression[S,G],graph[S,S]`、组织窗口 | 指定局部和邻域暴露，核对干扰及边界截断 | `effect[S,G]`、局部与邻域对比或界 |
| grn | `expression[N,G]`、干预矩阵、候选边、背景 | 比较相容图和干预不变性，区分直接边与总效应 | `source,target,sign,rank,identified` 边表 |
| inverse | 状态矩阵 A、输入矩阵 B、读出矩阵 C、初态、目标、步数 | 构造有限步可达矩阵，求最小范数解或分离方向 | `inputs[T,P]` 或不可达见证、距离；[reachability](../src/cytoweave/task_geometry.py) |
| morphology | 孔和板 ID、单细胞图像特征 [N,P]、处理与复孔 | 聚合到孔，跨板检索，检查板号泄漏 | 孔向量、候选排序、平均精度 |
| batch_integration | `X[N,G],batch[N],condition[N]`、共享锚点 | 在可重叠条件估计批偏移，保留条件效应 | 表示 [N,P]、残余批差和保留的臂差 |
| cell_cell_communication | 发送和接收类型、配体受体表、邻接及读数 | 在固定邻域定义下比较活动和负对照，缺少干预时只给关联 | `sender,receiver,pair,score,rank` |
| cyto_batch_integration | 通道强度 [N,P]、面板、批次、珠子或参照样本 | 按标定锚点统一通道尺度，检测通道缺失 | 校准强度 [N,P] 与不确定性 |
| denoising | 原始计数 [N,G]、深度、噪声核或独立拆分 | 条件强度估计，用独立读数评估，区分技术和生物变异 | `intensity[N,G]` 和误差带 |
| dimensionality_reduction | 特征 [N,G]、预先指定的距离与邻域 | 投影后复算近邻和距离，坐标允许平移、旋转等价 | `embedding[N,2]`、保邻和距离误差 |
| foundation_models | 任务集合、来源清单、适配预算、各自留出 | 审计预训练重叠和可见信息，再分别计算任务风险 | `task,risk,baseline,coverage,cost` 报表 |
| ist_preprocessing | 组织图像、分子坐标 [N,2/3]、基因 ID、空间标定 | 实例分割、分子归属、背景剔除与计数聚合 | 实例掩码、分子归属概率、细胞计数矩阵 |
| label_projection | 参考特征、标签、目标特征、类别词表、拒答代价 | 比较类别后验风险与拒答风险，检查未知类别 | `prob[N,K],label[N],abstain[N]` |
| match_modalities | 两侧特征、允许匹配关系、同一批对象的代价矩阵 [N,N] | 最小代价匹配与次优排列比较。非一对一设计另建耦合 | 排列、总代价、次优差；[assignment_gap](../src/cytoweave/task_geometry.py) |
| perturbation_prediction | 化合物、剂量、细胞类型、对照与处理读出 | 固定化合物留出，估计同一尺度臂差，基因操作不能替代药物输入 | 每类细胞的 `delta[A,G]` 与方向 |
| predict_modality | 第一模态 [N,G]、第二模态 [M,P]、部分或完整配对键 | 有配对时建条件律；仅边缘时检查可能的耦合 | `prediction[N,P]` 或风险上下界；[coupling_bounds](../src/cytoweave/identification.py) |
| spatial_decomposition | 点位表达 [S,G]、参考谱 [K,G]、尺度和深度 | 非负且和为一的比例约束，检查谱矩阵秩与残差 | `fraction[S,K]` 或逐类型份额区间 |
| spatial_simulators | 坐标、图、窗口、边界条件、状态或组织模板 | 条件联合抽样，比较边缘与变异函数 | 多份 [S,G] 整图样本及空间相关诊断 |
| spatially_variable_genes | 点位表达 [S,G]、位置、切片和空间零模型 | 计算空间统计量，按所声明的零模型校正多重检验 | `gene,statistic,p,q,called,replicated` |

### 数据不足时如何读结果

- 有两个相容机制给出不同答案时，保留两者的预测范围以及能区分它们的新观测。模型返回的单个数值不能消除这一歧义。
- 若只有摘要，写明摘要来自哪些原始细胞。同一原始面板的均值、差异表和检出表不能当作三项独立研究。
- 若观测与模型硬约束冲突，先检查基因顺序、单位、深度、选择、配对和对照。不要补零或增加自由参数来掩盖错误。
- 只有两份结果使用相同面板、归一化、分母、预算和留出规则时才比较。历史成绩不能替代冻结模型在独立实验上的验证。

运行环境、数据指纹、重新构建方式和本轮失败记录见[阶段报告](audit/df/README.md)。
