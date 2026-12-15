# 通路的收支和反馈如何核对？

[脚本](../../src/cytoweave/pathway_reference.py) · [Notebook](../../notebooks/pathway_reference.ipynb) · [验收结果](../reports/pathway-reference.json)

H 和 O-3b 各自求解，共享一份验收报告。H 采用冻结的通路结构和合成动力学，O-3b 只用合成研究。两个示例都没有 NN。

## H · 先看连边，再看总量

按 Glc、G6P、F6P、F16BP 排列浓度向量 $x$，单位 mM。初值为 $(5,0.1,0.05,0)$，模拟 120 s。相邻反应共用同一个中间物种。此切片把 GPI 写成单向反应，ATP、ADP、AMP 和无机磷均为固定缓冲量。

$$
\dot x =
\begin{pmatrix}
-1&0&0\\1&-1&0\\0&1&-1\\0&0&1
\end{pmatrix}v(x)+j e_1-kx_4 e_4 .
$$

$e_i$ 为坐标基。$j=0.005$ mM/s，$k=0.05$ s$^{-1}$。物理通量以 mM/s 计，执行层按 1 mM 参考浓度换算成每秒的数值。记 $H(z;K,n)=z^n/(K^n+z^n)$，每个下标使用[动力学文件](../../tests/fixtures/stage_h_human_glycolysis/kinetic_overlay.json)中对应的 $K,n$。

$$
\begin{aligned}
v_1 &= k_{\rm HK} x_1 [ATP]\,(1-H_{\rm G6P}(x_2))\,H_{\rm Pi}([Pi]),\\
v_2 &= k_{\rm GPI} x_2,\\
v_3 &= k_{\rm PFK} x_3 [ATP]\,(1-H_{\rm ATP}([ATP]))\,H_{\rm AMP}([AMP]).
\end{aligned}
$$

内部矩阵每列之和为零。令 $S=\sum_i x_i$，移除两个端口后 $S(t)=S(0)$。开放时核对

$$
R(t)=S(t)-S(0)-\int_0^t (j-kx_4(s))\,ds .
$$

两种情况下最大绝对误差均须小于等于 $10^{-8}$ mM。对同一条轨迹用 0.8、0.4、0.2 s 间隔做梯形积分，检验的是积分采样误差。反转一条内部边仍能保持列和为零，因此还要逐列核对计量矩阵。守恒结论仅覆盖这四个池。

## O-3b · 从干预节点推到 ERK 稳态

记 $C(z)=\min(1,\max(0,z))$。探针取 $K=1$ μM、最大抑制和读出增益均为 1。给定剂量比 $r=d/K$，剩余比例 $f=1/(1+r)$。抑制 RAF 时 $(RAF,MEK)=(0.6f,0.6f+0.2)$，抑制 MEK 时为 $(0.6,0.8f)$。因此大剂量下前者仍有 0.2 的 MEK 驱动。

令 $a=MEK+0.05$，$c=0.1$，反馈增益 $0\le g\le10$。无量纲 ERK 活性 $y$ 满足

$$
y=C(a-gC(y+c)),\qquad \Delta=y(d)-y(0).
$$

右端连续且非增，左端严格递增，两者在 $[0,1]$ 有唯一交点。对 $0\le c\le1$，按 $y+c$ 是否达到 1 分段求解可得

$$
y=C\left(\max\left\{\frac{a-gc}{1+g},\,a-g\right\}\right).
$$

42 组探针覆盖两个节点、三档反馈和七档剂量比（含 0 和 $10^{12}$）。零剂量要求 $\Delta=0$，固定点残差上限为 $10^{-9}$，节点与解析解、两条路径的读出差异上限均为 $10^{-10}$。错误反馈符号和越界增益必须被拒绝。

另在同一合成合同下拟合 A、B 两臂。A 固定完全抑制，B 用锚点固定最大抑制。每臂在 192 条正剂量留出观测上比较两种实现的预测，容差 $10^{-10}$。这项比较只验证数值一致性，不能证明真实药效或可辨识性。

## 重放

在仓库根目录运行下方命令。安装 wheel 后可从任意目录运行，需将最后一个参数改成仓库夹具的绝对路径。验收失败将返回非零退出码。

~~~bash
PYTHONPATH=src python -m cytoweave.pathway_reference --fixtures tests/fixtures
~~~
