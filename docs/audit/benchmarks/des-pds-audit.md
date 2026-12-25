# D/F 在 VCC 2025 Test 的失败形态审计

**主要缺口是给正确的操作分配正确的基因响应，而非没有生成扰动。** 对 100 个操作，正确配对的 DES 为 **0.143839**；保留每组显著调用及排序，只把每个真值和另外 99 个预测依次配对，9,900 个错误配对的均值已经是 **0.123930**。即正确标签的平均增量仅 **0.019908**。错配并非随机基因基线：它保留了共同响应、基因可检出性和真实集合大小。这个诊断不需重新生成任何细胞。

## 1. 分母不同，DES 和 PDS 会反向移动

来源：[逐项官方分数](vcc2025-f-test-detail.tsv)、[设计支持](../df/support.tsv)；远端相对 `~/aivc_data/cytoweave-dev/20261221-p0/` 的 `refresh/fast/test.parquet` 与 `bench/vcc2025-f-test/pred_de.csv`。下表均为操作等权均值。真实显著数 N 是结果分层，不能当作上线时已知的特征；预测显著数记作 M。

|真实 N 四分位（各 25 项）|平均 N|平均 M|固定 M 的 DES 上界|DES|PDS|MAE|
|---|---:|---:|---:|---:|---:|---:|
|6–145 分位点|61.04|2058.32|1.0000|0.0014|0.8196|0.0307|
|(145,2079.5]|894.44|3348.32|0.9921|0.0592|0.7016|0.0386|
|(2079.5,4707.25]|3532.36|3706.68|0.7554|0.2204|0.4820|0.0498|
|(4707.25,11445]|7566.56|3749.12|0.4956|0.2944|0.3512|0.0524|

24 项 DES 为零，但每项都调用了基因（M 范围 266–8549，中位 2555.5；N 范围 6–11445，中位 2079.5）。PCCB：N=6、M=1557、DES=0、PDS=0.99；APOE：28、7883、0、0.90。反向例 EP300：11445、5770、0.39965、0.05；NELFE：4388、6986、0.28692、0.01。TAF11（6119、8004、0.58261、1.00）和 MED23（4266、5546、0.47234、1.00）说明并非没有正确辨识。DES/PDS 逐项中位数 0.1173/0.6350，Spearman −0.3872。弱效应被排得近，不等于恢复了弱效应基因。

**DES 的上界不是已有成绩。** cell-eval 0.8.2 `DEComparison.compute_overlap` 双方过 FDR 0.05，预测按绝对 log2FC 排序，仅取前 N；分母 N 而非并集，不要求方向相同。按此式重建，100 项与分项表最大差为 0。仅 37 项 M<N，宏上界 `mean(min(M,N)/N)` 为 0.8108；其余 63 项即使不增加一个调用也有足够名额。若取消预测 FDR、仍按绝对 log2FC 取 N，DES **降为 0.1048**。78,520 个交集命中中仅 54,473 个同向（69.37%，按命中加权，非宏均）。真实靶基因 100/100 显著，预测 33/100 显著，仅 14 个进入交集。双方均去靶、重算 N 并补位，DES **0.143813**。靶基因不是主因。PDS 的实现 `cell_eval.metrics._anndata.discrimination_score` 则按每条查询去掉该靶，再同全部真实差分以 L1 排名。

## 2. 设计外推是限制，但外推残差并非失败预测器

|设计状态|个数|DES|PDS|MAE|平均 N|平均 M|
|---|---:|---:|---:|---:|---:|---:|
|extension|95|0.15061|0.58221|0.04363|3135.84|3354.32|
|in_span|3|0.01916|0.56000|0.03411|1109.00|781.00|
|unmapped|2|0.00926|0.93500|0.01983|64.00|279.00|

|与 DES / PDS 的 Spearman|全部 100 项|仅 extension 95 项|
|---|---:|---:|
|terms|+0.361 / −0.023|+0.312 / +0.018|
|residual|+0.074 / −0.024|+0.022 / −0.031|
|weight_l1|+0.230 / −0.133|+0.161 / −0.103|
|真实 N|+0.863 / −0.589|—|
|预测 M|+0.492 / +0.005|—|

4,446 个含截距设计列，训练秩 143；[支持求解](../../../tools/analysis/df_support.py)把未识别的方向设为最小范数解，并非从数据点识别。[冻结权重导出](../../../tools/analysis/df_export.py)的 `w[Test]` 四舍五入到 9 位后有 **93 种行**。3 个 in_span（ZFP62、ZNF32、ZNF664）实际复制同一训练设计行（SALL4 和四个 ZNF 共用）；DES 为 0.05748/0/0，PDS 0.15/0.64/0.89。2 个 unmapped（MFSD10、MORN2）共用训练自然参数均值，但分别为 DES 0.01852/0、PDS 0.99/0.88；生成种子不同。它们是反例，不是足以估计组间因果效应的样本。

直接取 `F.npz`：`(w @ theta.reshape(143,-1))` 重排为两通道，对照差分后逐通道取跨基因平均绝对值。147 个已映射训练操作的两通道中位数 0.3260/0.5917，98 个已映射 Test 操作为 0.3126/0.5849。冻结参数对比训练略小，但非普遍压向零；潜在自然参数没有 Test 实测真值，不能将这两个比例解释为估计偏差。[拟合](../../../tools/analysis/df_fit.py)末 256 步的平均与设计行平均应分开检验。

## 3. 比赛差距用正确的参照解释

100 个候选时 `PDS=1−(名次−1)/100`。D/F 的 0.5886 意味着平均真匹配在 **42.14 名**，均匀名次平均 50.5。公开前百中位 PDS 0.67695（33.305 名），公开总榜首 0.8720（13.8 名）；D/F 与中位相差约 **8.84 名**。DES 0.14384 对中位 0.25222，相差 **10.84 个百分点**，是逐操作真实显著基因的平均召回差，不代表全基因准确率差。

|同一 Test 的比较|DES|PDS|MAE|
|---|---:|---:|---:|
|D/F|0.143839|0.5886|0.042869|
|frontier|0.123270|0.5748|0.027020|
|H1 更新权重|0.004527|0.5258|0.031293|
|公开 Bin / linear model|0.171243|0.7074|0.119286|
|公开 Nobal / nkd-baseline-model|0.198605|0.6441|0.042983|
|公开 Harlan Stevens / 20_mean_test|0.308822|0.5177|0.024058|

对照[决赛表](../vcc/25_final.tsv)，名称不是实现证据；尤其不能将 `20_mean_test` 或队名 Mean Predictors 当成严格的常数预测器。D/F 比名为 linear model 的条目低 0.02740 DES、0.1188 PDS；Nobal 在几乎相同 MAE 下两项均高。相比 frontier，D/F 提升 0.02057/0.0138，代价是 MAE 多 0.01585。严格零变化/合并干预细胞基线另在[固定预算 Flex_3 Validation](../df/README.md)评分为 DES 0/0.000036、PDS 0.5128/0.5144，同面板 F 为 0.110813/0.5824；**不是 Test**。本 Test 是单基因未见操作，没有可直接移植的 Norman 组合加性对照；50 个操作的公开验证表也不混入。

## 4. 生成出来的扰动偏大，但细胞内组间的变异要分开看

在评分空间（真实 `norm.npy`；预测为固定行深度下的 `log1p(count)`），按每组基因均值减同侧对照，定义幅度 `A=mean_gene(abs(delta))`。真实与预测 A 的中位数为 0.01741、0.03475；逐项比的四分位数 **1.150 / 2.538 / 3.719**，78/100 的预测更大，但最小比仅 0.407。100 个操作间的 4,950 个两两平均基因 L1 距离，中位数真实 0.03449、预测 0.04604。**间距并不小，错在相对位置**：按官方 L1 的最近邻只覆盖 25 个不同的真实操作，仅 3 个真匹配排第一、17 个进前十。

|同一真实候选库、只改变预测差分|PDS|排第一|进前十|被排第一的不同真实操作|
|---|---:|---:|---:|---:|
|全部置零|0.5073|1|10|1|
|全部用冻结预测的等权质心|0.5120|2|10|2|
|原预测 × 0.5|0.5578|3|17|14|
|原预测|0.5886|3|17|25|
|原预测 × 2|0.6276|7|26|41|

原预测重放与官方 100 个 PDS 逐项最大差为 0。质心和全零均不使用 Test 响应。不同查询排除不同基因，所以常数不必正好得到 0.505。取消去靶后的原预测 PDS **0.5797**，并未提高。给每个预测乘以 **真实 A / 预测 A**，强制每一项幅度完全正确，PDS 仍仅 **0.5871**（这是用真值的诊断，不是可用预测）；两侧幅度 Pearson r=0.2532。×2 是排名敏感性诊断，不是新提交：不能从它推断细胞级 DES/MAE，也不能用这一 Test 选系数。尤其不能从它断言原模型的生物效应过弱。

将所有细胞的原始 UMI 求行和：预测深度恒为 **53,912**；真实五数概括 **19,982 / 43,016 / 54,125.5 / 67,940 / 346,239**，标准差 20,372.65。问题是深度分布缺失，不是中位数偏离很远（相差 0.39%）。对每个操作和对照计算归一化基因方差 `mean_gene(E[X²]−E[X]²)`：101 组的预测/真实比范围 **0.640–0.948**，中位 **0.836**，对照 **0.857**。这是**组内边际欠离散**，并非每个基因都欠离散，也不区分缺深度、批次异质性或计数核本身。不能把该比率解释成 DES 损失的百分数；功效还受 400 对 400 的预测样本与 38,176 个真实对照影响。

## 5. 优先实验（只在训练侧/独立验证定方案，当前 Test 不再调参）

1. **先做零成本基准及错配门槛。** 对已有 Validation 冻结预测重放相同的平均错配 DES、零/质心 PDS、正确匹配前十数，并按真实 N 分层。若总 DES 上升但正确减错配的增量不升，不能声称恢复了操作特异性。
2. **固定同一预测，拆出功效与排序。** 在可用验证真值按操作/对照反复各抽 400，与全量真值比较 DE 自我复现及冻结预测命中；保留符号、N、M 和 `min(N,M)/N`。若主要是功效，强效应组固定调用上界应随预算显著改变；弱组有充足预测调用但命中仍低则转查排序，不放宽比赛 FDR。
3. **冻结自然参数，配对重生成做深度消融。** 相同操作、种子和 400 行预算，固定 53,912 对训练侧经验深度；另按相近深度诊断组内方差。预期若缺深度分布是主因，方差比应向 1 靠近且 DES/PDS 与 MAE 不发生不可接受的交换；方差恢复而辨识不升则排除此修复为首要路径。
4. **比较简单线性映射与当前 GO/KEGG 外推。** 在训练内按相同注释行分组留出，以已有均值和最小范数解作对照，再比较带正则的线性读出。报告三个指标、正确减错配 DES 及去靶前十数；分开看共享注释与未见行，防止别名泄漏。仅在未见行也获益时才值得扩展设计。
5. **最后校准效应幅度。** 验证侧预先指定有/无全局缩放，并与逐操作强度预测对照；接受标准同时看 MAE、DES 和 PDS。现有 ×2 仅支持“L1 排名对尺度敏感”，不支持在生成器中盲目翻倍。

## 6. 重算入口

在远端上述根目录用 `refresh/env/bin/python`。以下只读，输出可直接逐操作与官方 detail 一对一对照，不生成中间文件。

```python
import pandas as pd, numpy as np
r = pd.read_parquet('refresh/fast/test.parquet').groupby('target')
p = pd.read_csv('bench/vcc2025-f-test/pred_de.csv').groupby('target')
b = pd.read_csv('bench/vcc2025-f-test/detail.tsv', sep='\t').set_index('perturbation')
s = pd.read_csv('df/support.tsv', sep='\t').query("panel=='Test'").set_index('arm')
b = b.join(s, validate='one_to_one'); S, Q = {}, {}
for a in b.index:
    t = r.get_group(a); u = p.get_group(a).set_index('feature')
    S[a] = set(t.loc[t.fdr < .05,'feature'])
    Q[a] = u[u.fdr < .05].log2_fold_change.abs().sort_values(ascending=False).index.tolist()
    n,m = len(S[a]),len(Q[a]); b.loc[a,['N','M','cap']] = [n,m,min(n,m)/n]
def score(a,j): return len(S[a].intersection(Q[j][:len(S[a])]))/len(S[a])
assert np.allclose([score(a,a) for a in b.index], b.overlap_at_N, atol=1e-12,rtol=0)
print(np.mean([score(a,j) for a in b.index for j in b.index if a!=j]))
print(b.to_string()); print(b.groupby(pd.qcut(b.N,4), observed=True).mean(numeric_only=True))
print(b.corr(method='spearman',numeric_only=True)); print(b.groupby('status').mean(numeric_only=True))
```

PDS/幅度/方差重算（接上段；只读运行）：

```python
import anndata as ad
from scipy.spatial.distance import pdist
y=np.load('refresh/fast/labels.npy'); x=np.load('refresh/fast/norm.npy',mmap_mode='r')
a=ad.read_h5ad('df/Test.h5ad'); z=a.X.astype('float32'); z.data=np.log1p(z.data)
arms=np.unique(y); k=np.flatnonzero(arms=='non-targeting').item(); effects=[]; variances=[]
for X,Y in [(x,y),(z,np.array(a.obs.target_gene))]:
    means=[]; vs=[]
    for arm in arms:
        t=X[np.flatnonzero(Y==arm)]; u=np.asarray(t.mean(0)).ravel()
        sq=t*t if isinstance(t,np.ndarray) else t.multiply(t)
        means.append(u); vs.append(np.maximum(0,np.asarray(sq.mean(0)).ravel()-u*u).mean())
    effects.append(np.delete(np.array(means)-means[k],k,0)); variances.append(np.array(vs))
R,P=effects; names=np.delete(arms,k); g=np.array(a.var_names)
print(np.quantile(variances[1]/variances[0],[0,.25,.5,.75,1]))
print(np.quantile(abs(P).mean(1)/abs(R).mean(1),[0,.25,.5,.75,1]))
print([np.median(pdist(e,'cityblock'))/len(g) for e in effects])
for pp in [P*0,np.tile(P.mean(0),(len(P),1)),P*.5,P,P*2]:
    ds=[]
    for i,v in enumerate(pp):
        dist=abs(R-v); dist[:,g==names[i]]=0; ds.append(dist.sum(1))
    ranks=np.argsort(np.argsort(ds,axis=1),axis=1).diagonal()+1
    print(1-(ranks.mean()-1)/100,(ranks==1).sum(),(ranks<=10).sum(),len(np.unique(np.argmin(ds,axis=1))))
```
