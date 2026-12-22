# Boehm STAT5 双区室动力学复核

[模型说明](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/metadata.yaml) · [全部测量](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/measurements.tsv) · [拟合参数](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/parameters.tsv) · [公开模拟](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/simulations.tsv) · [SBML](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/model.xml) · [观测公式](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/observables.tsv)

在同一实验条件下，3 个读出各有 16 个时间点，覆盖 0 至 240 分钟。这里复算公开数据集附带的拟合模型。参数已经利用这组实验的信息，三条曲线不能当作独立预测。所有结果按原始测量行统计，没有将三个读出当成三个独立研究。

![全部 48 个观测点及重建曲线](boehm-replay.png)

橙色为实际读数，蓝线连接采样时刻的重建值，虚线为各读出自身的全样本均值。纵轴单位按[可视化表](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1/visualizations.tsv)取百分比。峰值时刻限于采样网格。

| 读出 | 模型 RMSE | 均值 RMSE | 固定首读数 RMSE | 相邻方向一致 | 观测峰 / 重建峰（分） |
|---|---:|---:|---:|---:|---:|
| pSTAT5A_rel | 3.852 | 28.718 | 67.363 | 13/15 | 15 / 20 |
| pSTAT5B_rel | 6.589 | 25.050 | 53.277 | 12/15 | 10 / 30 |
| rSTAT5A_rel | 3.152 | 8.181 | 26.026 | 11/15 | 10 / 30 |

**失败案例。** 10 分钟时，pSTAT5B 观测为 81.975%，重建为 66.288%，低估 15.687 个百分点。0 分钟两个磷酸化读数为 7.901% 和 4.597%，给定初始状态和观测式均预测 0。可在新研究上区分初始磷酸化、读出背景与早期动力学三种解释。现有结果不能单独确认其中一种。

## 模型与观测约束

[动力学实现](../../tools/verify/boehm_ode.py)按固定文件手工转写 8 个浓度状态和 9 条反应。胞质和核的体积分别为 1.4 和 0.45。取胞质单体 A、B，三种胞质二聚体 AA、AB、BB 以及三个对应核内状态。记单体 A 的初始占比为 r。由 initialAssignment 得初始浓度 A = 207.6r，B = 207.6(1−r)，二聚体均为零。不能直接用 species 元素中的占位初值。参数采用 PEtab nominalValue 的物理值，覆盖 XML 中的默认值。log10 是优化尺度。

设 \(D\) 为按状态排列的体积对角阵，\(S\) 为计量矩阵，\(v\) 为物质量通量。固定体积下有 \(D\dot x=Sv(x,t)\)。胞质二聚速率分别与 \(A^2,AB,B^2\) 成正比，此处中项表示两种单体的乘积。公共系数为 \(1.25\times10^{-7}k_\mathrm{phos}\exp(-k_\mathrm{deg}t)\)。二聚体入核、核内解离返回胞质分别乘来源区室体积。以 A 为例，记混合二聚体为 H，则
\[
1.4(A+2AA+H)+0.45(2nAA+nH)=1.4\cdot207.6r.
\]
B 有对称守恒式。核与胞质浓度不能直接相加。

设 \(c=\mathrm{specC17}\)，\(U=c(A+2AA)+H\)，\(V=(1-c)(B+2BB)+H\)。按表中顺序，三项观测均值为
\[
100\left(\frac{H+2c\,AA}{U},\quad
\frac{H+2(1-c)\,BB}{V},\quad\frac{U}{U+V}\right).
\]
这些量对所有浓度同时乘正常数保持不变。单次比例观测不能确定绝对丰度。进一步，在总初值可变、其余条件不变时，同时令 \(x\mapsto\lambda x\)、\(k_\mathrm{phos}\mapsto k_\mathrm{phos}/\lambda\)，所有双分子和线性通量均乘 \(\lambda\)，三条观测轨迹仍相同。这里固定的 207.6 提供了外部尺度约束。该对称性并不证明其他参数都可识别。

[评分](../../tools/verify/boehm_metrics.py)逐读出计算误差、相邻差分同号比例及使用公开标准差的正态负对数似然。两种积分方法 Radau、BDF 的最大读出差为 4.69×10⁻⁸ 个百分点。与公开模拟的最大绝对差为 2.03×10⁻⁶ 个百分点。均远小于早期残差。测试中的 10⁻⁵ 绝对容差为复算后建立的回归阈值，不参与科学显著性判断。

## 重放

[入口脚本](../../tools/verify/boehm_replay.py)固定版本 `49900951a5594a757ad5e651684c7f0a59272881` 与八份文件摘要。远端工作目录为 `biocourse-glt:~/aivc_data/cytoweave-dev/20261221-p0/work`。在[交换验证环境](exchange-preflight.md)中另安装 matplotlib 即可绘图。

```sh
export BOEHM_PETAB_V1="$(realpath ../exchange/petab-benchmark-problems-49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1)"
../exchange/py/bin/python -m tools.verify.boehm_replay "$BOEHM_PETAB_V1" --plot ../exchange/boehm.png > ../exchange/boehm.json
../exchange/py/bin/python -m pytest -q tests/test_boehm_*.py
```

原始数据留在远端。[来源许可](https://github.com/PEtab-dev/petab-benchmark-problems/blob/49900951a5594a757ad5e651684c7f0a59272881/LICENSE)为 BSD-3-Clause。图由本项目复算生成。此例只验证固定基准的重建，需要另行验证通用 SBML 适配器。
