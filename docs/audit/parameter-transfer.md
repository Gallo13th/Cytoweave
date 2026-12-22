# 参数共享的三组实测

2026-12-18 · [观测与在线更新](../math/33-parameter-transfer.md) · [生物化学共享规则](../math/34-sharing.md) · [未见扰动与时序](../math/35-perturbation.md)

**范围**　这是回顾性模型核查。每一组只回答一个问题。细胞表达检验统计系数，初速检验两参数饱和曲线，抗坏血酸氧化检验跨温度的时序外推。三者没有可直接拼接的共同生成模型。未获得跨物种酶常数、细胞温度扰动或新分子作用方向的验证证据。

## 一　细胞背景间能否直接共享系数

[四背景来源和切分](transfer-results.md)保持不变。[脚本](../../tools/analysis/parameter_cells.py)每次指定一篇研究中的两个背景作为目标。另一篇研究中同名操作的可见响应均值作 $u_i$，缺失置零。同一目标研究内仅用各自的训练响应，不跨用目标测试行。每档检查任一目标训练操作与两组测试操作没有交集。比较

$$
\hat y_{ci}=\bar y_{c,T}+\alpha_c(u_i-\bar u_{c,T}).
$$

局部斜率为 $h_c/H_c$，其中 $h_c=\sum\langle u_i-\bar u_c,y_{ci}-\bar y_c\rangle$，$H_c=\sum\|u_i-\bar u_c\|^2$，求和只对训练操作。合并斜率通过顺序加入 $(\sqrt{H_c},h_c/\sqrt{H_c})$ 获得，先验均值零、精度 $10^{-6}$。此处精度仅作数值正则，不将基因当独立样本报告区间。半共享取两个斜率的中点，不用测试数据调权。表内为各 512 个目标训练操作后的平均 L2。

| 目标 | 局部斜率 | 共享斜率 | 目标均值 | 局部 | 半共享 | 共享 |
|---|---:|---:|---:|---:|---:|---:|
| HepG2 | 0.4153 | 0.4056 | 6.74679 | 6.36301 | 6.36288 | 6.36287 |
| Jurkat | 0.3934 | 0.4056 | 6.04311 | 5.75573 | 5.75649 | 5.75741 |
| K562 | 0.3337 | 0.4133 | 4.95252 | 4.67804 | 4.69070 | 4.71298 |
| RPE1 | 0.4929 | 0.4133 | 7.17177 | 6.75357 | 6.74968 | 6.75260 |

K562 在 32、128、512 三档下，共享相对局部分别使 L2 增加 1.13%、0.79%、0.75%。相同共享系数可以令另一背景略有改善。最低风险的共享尺度随目标改变。当前只有两项研究，不能据此估计一般跨研究方差。

## 二　两个状态能否共享饱和曲线

[R Puromycin 原始说明](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/Puromycin.html)与[数值表](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/Puromycin.csv)记录两次实验共 23 行。测量单位为 ppm 和 counts/min/min。每次同时留出两种状态的一个完整浓度档，共六折。曲线为 $V_g x/(K_g+x)$，在对数参数下做原尺度最小二乘。训练时同组同浓度先取均值，状态等权、组内浓度等权。测试先在各组各浓度对原始读数取均方误差，再等权平均开方。基线直接用各组训练读数均值。

| 假设 | 参数数 | 留出 RMSE |
|---|---:|---:|
| 分组训练均值 | 2 | 52.485 |
| 两者全共享 | 2 | 18.981 |
| 共享幅度 $V$ | 3 | 16.343 |
| 共享半饱和浓度 $K$ | 3 | 11.663 |
| 两者均分组 | 4 | 11.460 |

共享 $K$ 比共享 $V$ 损失少，仍未赢过分组拟合。不能据此宣布 $K$ 恒等或 $k_{\rm cat}$ 已识别。每种状态仅一次实验，实验批次与状态混杂。这里只检验同批实验中未见浓度的预测。

## 三　能否预报从未见过的温度

[原文第 293 页表 1](https://jurnal.ugm.ac.id/ijc/article/viewFile/21345/14050)为 Rahmawati 与 Bundjali，2012，Indonesian Journal of Chemistry 12(3)，291–296。[录入数值](../math/ascorbate.csv)共 10 条曲线，表头为分钟，读数为剩余百分比。只用表 1，未读取作者估计的速率作输入。

每次同时留出某温度下两种初始浓度的全部观测。给定初始百分比 100，在每个训练温度用全部正时点最小化 $\sum(\log f_{it}+k_Tt)^2$，得 $\hat k_T=-\sum t\log f_{it}/\sum t^2$。再按温度等权回归 $\log(\hat k_T/1\,{\rm min}^{-1})=a+b\,1000(1/333.15-1/T)$，数值温度用 K。用 $\exp(-\hat k_*t)$ 预测剩余比例。恒速基线取训练速率算术均值，最近温度在等距时平均两邻居的速率。对每个留出温度的十个正时点评分。

| 留出温度 | 类型 | 恒速 RMSE | 最近温度 RMSE | Arrhenius RMSE |
|---|---|---:|---:|---:|
| 40 °C | 外推 | 6.250 | 3.408 | 1.902 |
| 50 °C | 内插 | 2.158 | 1.123 | 1.456 |
| 60 °C | 内插 | 1.150 | 1.042 | 1.336 |
| 70 °C | 内插 | 3.945 | 2.614 | 2.623 |
| 80 °C | 外推 | 5.188 | 2.410 | 2.519 |
| 全部，百分点 | 50 个正时点 | 4.184 | 2.306 | 2.037 |

总体优势集中在 40 °C。其余四档都略差或明显差于最近温度。各时间点来自同一曲线，不能当作独立研究。该例仅验证化学时序，细胞的温度适应、状态切换、运输与读出偏差没有在此出现。

**增量校验另算。** 按温度升序加入五个对数速率，取演示先验 $m_0=(-7,0)$、$P_0=\operatorname{diag}(4,25)$ 和每块演示方差 0.04。第一档数据秩为 1，单独的温度斜率不可估，第二档后为 2。各步均与独立批量正规方程核对。此方差没有从独立重复估计，后验数值不参与上表评分。

## 四　复算入口

使用上一轮的 [PIE 数据与来源校验清单](../math/transfer-sources.tsv)。Python 3.12 加 NumPy、SciPy、pandas、h5py、matplotlib、nbformat、nbconvert 与 python3 内核。在仓库根目录按顺序运行下列命令。

    export PYTHONPATH=src
    python tools/analysis/parameter_examples.py --fetch
    python tools/analysis/parameter_cells.py
    python tools/analysis/build_parameter_examples.py
    python tools/verify/check_parameter_transfer.py
    python -m pytest -q tests/test_parameter_transfer.py

若只复算初速和温度，第一条 Python 命令独立可用。完整示例沿用上一轮四背景文件，验收脚本还读取上一轮 run_transfer.py atlas 生成的 atlas_cases.tsv 以逐行比对训练均值。[两组曲线脚本](../../tools/analysis/parameter_examples.py)核验 CSV 的 SHA-256。[Notebook 生成器](../../tools/analysis/build_parameter_examples.py)在 local-data/parameter-transfer 下生成 study.ipynb 和 index.html，含完整曲线表、选择规则、逐操作得分链接、修订撤回演示与未见分子的数学反例。

[求解器](../../src/cytoweave/parameter_transfer.py)输入行列坐标由调用方负责匹配。[单元测试](../../tests/test_parameter_transfer.py)覆盖相关误差、局部偏置、秩亏、修订撤回、独立批量解和解析曲线。跨研究同源酶先验估计、自动非线性重线性化与任意新分子的动力学推断尚无通用实现。
