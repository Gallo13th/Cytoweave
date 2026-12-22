# 二十一、删除细胞配对后，还能判断模型胜负吗？

[任务定义](19-task.md) · [边界证明](20-identification.md) · [实测脚本](../../tools/analysis/paired_information.py) · [Notebook 生成器](../../tools/analysis/build_paired_information.py) · [测试](../../tests/test_identification.py)

## 21.1 任务

**科学问题。** 对同一批 PBMC，能否利用同细胞 RNA 读出预测抗体标签读出？如果评分方丢失了部分细胞对应关系，在剩余信息下还能否确认冻结的模型优于训练均值？

- 单位 $U$ 为一个条形码，目标分布 $\nu_*$ 对本次留出的 100 条记录等权。无外加操作，也无需要指定的时间边界。
- 输入 $V$ 为 PTPRC、SEMA4D 的两个 RNA 计数，输出 $Z=\log_2(1+Y_{\rm CD45RA})$。规定 $q(x)=\min(x,2)$，组号 $i=3q(V_1)+q(V_2)$。只使用此二基因面板，未估计文库深度效应。
- 预测为实数，损失为平方误差。常数基线 $b$ 取训练 $Z$ 均值。单基因规则按 $q(V_1)$ 分组求均值，双基因规则按 $i$ 求均值。训练空组退至 $b$。这些是演示所选的固定规则，未经独立研究预注册。
- 评分目标为同一验证集上的 $G=\mathrm{MSE}(b)-\mathrm{MSE}(f)$。不在遮蔽时重训。预测者不可见验证抗体。评分者在每一步看到的配对信息不同。

## 21.2 从原始记录构造观测

数据来自 [10x Genomics 1k PBMC with surface protein antibodies](https://www.10xgenomics.com/datasets/1-k-pbmcs-with-surface-protein-antibodies-v-3-chemistry-3-0-0)，CC BY 4.0。仓库已保存[基因计数子集](../../tests/fixtures/pbmc_1k_protein_v3_gex_subset/snapshot.json)与[抗体子集](../../tests/fixtures/pbmc_1k_protein_v3_adt_subset/snapshot.json)。原过滤矩阵有 713 个条形码，取源顺序前 200 个。脚本按快照核对压缩文件摘要、特征与条形码，再按键联结两侧。相同条形码在该配套文库中提供观测单位对应。RNA 计数和 CD45RA 标签数不直接标定为绝对蛋白丰度。

按照条形码 UTF-8 字节的 SHA-256 摘要升序，前 100 个作训练，后 100 个作验证。验证集内按同一顺序揭示前 $k$ 对，$k=0,\ldots,100$。给定组号与抗体取值直方图 $r,s$ 和已揭示联合计数 $K_k$，其余部分不保留顺序或其他关联键。观测写作

$$
O_k=(r,s,K_k),\qquad
\mathcal P_k=\{N\in\mathbb Z_+^{9\times J}:N\mathbf1=r,\ N^\top\mathbf1=s,\ N\ge K_k\}.
$$

这是对完整数据的人为信息删除，用于复核识别性。没有拟合自然缺失概率，也没有假设抗体与 RNA 独立。利用完整记录计算的真实增益只用于对照。若实验实际只保留两侧直方图，实际配对的增益通常未知。

## 21.3 从观测求模型胜负

按第二十章计算代价矩阵 $C$。目标为 $\langle C,N\rangle/100$。程序逐步求两端表，再按剩余读数的同序与逆序匹配独立核对。下表为 MSE 单位，正值表示优于训练均值。

| 验证集已知对数 | 单基因增益范围 | 双基因增益范围 |
|---:|---:|---:|
| 0 | [−0.9060, 0.9536] | [−3.3379, 2.5944] |
| 50 | [−0.2503, 0.5556] | [−1.2957, 1.3143] |
| 75 | [0.0065, 0.4065] | [−0.6697, 0.9649] |
| 90 | [0.1298, 0.2425] | [0.0208, 0.4143] |
| 100 | 0.1374 | 0.0496 |

完整验证 MSE 为训练均值 8.6716、单基因 8.5342、双基因 8.6220。三个预测在信息删除前后均未改变。固定顺序下，单基因和双基因的下界首次超过 $10^{-9}$ 分别在 75、87 对。另用固定种子 20261216 重排 200 次，首次通过的中位数为 84、97 对，范围为 53–99、82–99 对。这个阈值依赖样本、规则、损失及恢复顺序，不能直接用于规划新实验。对同一批数据重排不会增加独立生物学重复。

## 21.4 能否只保留汇总就准确评分？

若原始配对在采集时可用，令 $n_i$ 为第 $i$ 组人数，$s_i=\sum_{j:V_j\in i}Z_j$，$Q=\sum_j Z_j^2$，$n=\sum_i n_i$。展开得

$$
R(f)=\frac{Q-2\sum_i f_i s_i+\sum_i n_i f_i^2}{n},\quad
G(f;b)=\frac{2\sum_i(f_i-b)s_i+\sum_i n_i(b^2-f_i^2)}n.
$$

对所有固定组内常数预测，保存 $n_i,s_i,Q$ 足以重建每个 MSE。比较时甚至不需要 $Q$。更一般地，已知 $n_i$ 后，若只关心一组预先指定的修正向量 $f-b$，只需保留 $s$ 在这些向量张成空间中的投影。若只保留线性摘要 $Hs$，且允许 $s$ 在开集内变化，必要且充分条件为全部修正向量在 $H$ 的行空间中。证明直接应用[第一章](01-observation.md)的零空间判据。

这一步连接了任务和数据采集。若只存 RNA 与抗体各自的边缘，组内抗体总和一般无法恢复。若事先存了上述共同统计量，就算丢弃对应键也能准确复算这些分组预测的损失。更细的特征分区、绝对损失或条件分布预测可能需要更多统计量。汇总不保证隐私，发布仍需独立审查。

## 21.5 重放

仓库根目录运行，第一条只需核心依赖，第二条还需 Notebook 依赖、pandas 和 Beautiful Soup。文件来自仓库内的公开子集，运行无需联网。

~~~bash
PYTHONPATH=src python tools/analysis/paired_information.py
PYTHONPATH=src python tools/analysis/build_paired_information.py
~~~

本地 local-data/paired-information 下 index.html 和 study.ipynb 为入口。samples.tsv 含全部 200 项原始子集计数与预测，scores.tsv 只计验证列。bounds.tsv 汇总 202 个区间。witnesses.tsv 逐端记录非零联合计数，linked 为已知部分，total 为完整计数。order.tsv 的 trial=0 表示固定顺序。moments.tsv 与 second_moment.tsv 是直接复算 MSE 所需的共同统计量。

[第二十八章](28-decision.md)将配对区间用于判断相对基线的优势，并说明如何区分配对歧义与抽样误差。
