# 一、观测能决定哪些量？

[返回总纲](README.md) · [精确计算](../../src/cytoweave/estimability.py)

## 1.1 观测是一个概率变换

固定实验条件。$X\sim\mu$ 为采样前的状态，$R=1$ 表示被记录，$\pi(x)=\Pr(R=1\mid X=x)$。$H(B\mid x)$ 为已入样且状态为 $x$ 时读出落入集合 $B$ 的概率。全概率公式给出

$$
Q(B)=\Pr(Y\in B\mid R=1)
=\frac{\int H(B\mid x)\pi(x)\,\mu(dx)}{\int\pi(x)\,\mu(dx)} .
$$

分母必须为正。若观测还包含尝试总数和未检出数，应保留 $R$ 的信息，不能只比较条件分布 $Q$。仪器输出零、低于检出限和未采样是三种不同记录。已知左删失界 $L$ 时，一条删失记录的似然贡献为 $\Pr(Y\le L\mid x)$。未知缺失机制不能直接套用该式。

**反例。** 若只观察入样者，令 $h\ge1$ 为有界正函数，取 $\mu'=h\mu/\int h\,d\mu,\ \pi'=\pi/h$，则分子分母按同一比例变化，$Q$ 不变。无额外信息时，入样后某类细胞比例增加不能唯一归于原总体变化。

## 1.2 一个可以机械验证的定理

设参数 $\theta\in\mathbb R^n$ 无额外约束，已知观测均值 $z=A\theta$，目标为 $\ell^\top\theta$。则以下命题等价。

1. 所有给出相同 $z$ 的参数取值给出相同目标。
2. 对任意 $h\in\ker A$，有 $\ell^\top h=0$。
3. 存在 $w$ 使 $A^\top w=\ell$。

**证明。** 取两个解释之差即得 1 与 2 等价。有限维下 $(\ker A)^\perp=\operatorname{im}A^\top$，得 2 与 3 等价。若 3 成立，直接计算 $w^\top z$。若 3 不成立，存在零空间向量使内积非零，将其缩放到 $\ell^\top h=1$。于是 $\theta$ 和 $\theta+h$ 的观测均值相同，目标恰差 1。证毕。

若噪声的分布固定且以 $A\theta$ 作平移，上述判定也适用于整个观测律。若方差等其他信息依赖参数，均值层面的反例可能不再适用。若有非负性或区间限制，还须核实两个解释都在可行域内。

**计算。** 对增广矩阵 $[A^\top\mid\ell\mid I_n]$ 仅在左块选主元。出现行 $[0\mid c\mid v^\top]$ 且 $c\ne0$ 时，$h=v/c$ 就是反例。否则解出一组权重。下例用精确分数运算，不把含噪实测值当作设计系数。

~~~python
from cytoweave.estimability import certify
A = [[-1, 1, 0], [-1, 0, 1]]
assert certify(A, [0, -1, 1]).weights == (-1, 1)
assert certify(A, [0, 0, 1]).witness == (1, 1, 1)
~~~

若 $\hat z$ 无偏且协方差为 $\Sigma$，则 $\operatorname{Var}(w^\top\hat z)=w^\top\Sigma w$。当 $\Sigma$ 正定且有多组可用权重时，最小方差线性无偏权重解为

$$
\min_{A^\top w=\ell} w^\top\Sigma w,\qquad
w_*=\Sigma^{-1}A(A^\top\Sigma^{-1}A)^+\ell.
$$

这里 $+$ 表示 Moore–Penrose 逆。由驻点条件 $\Sigma w=A\lambda$ 代回约束即得。程序只求一组可验证的权重，未声称最优。权重很大时，精确可估仍可伴随很大方差。

## 1.3 计数、捕获和初态

设 $N$ 为真实分子数，给定 $N$ 独立捕获每个分子，捕获概率固定为 $q$，无背景计数。令 $Y\mid N\sim\mathrm{Binomial}(N,q)$。由条件期望和全方差公式，

$$
\mathbb E Y=q\mathbb E N,\qquad
\operatorname{Var}Y=q(1-q)\mathbb E N+q^2\operatorname{Var}N.
$$

若 $N\sim\mathrm{Poisson}(\lambda)$，概率生成函数满足
$G_Y(s)=G_N(1-q+qs)=\exp(q\lambda(s-1))$。
于是 $(q,\lambda)=(1/2,4)$ 与 $(1/4,8)$ 给出相同的完整计数律。即使总体分布已知也只能得到乘积。若外部独立校准限定 $0<q_-\le q\le q_+\le1$，则均值 $m=\mathbb E Y$ 给出的精确可行区间为 $[m/q_+,m/q_-]$。每个端点均可取到。这个区间描述结构不确定性，不是抽样置信区间。

[出生死亡示例](../design/reference-cell.md)中固定的初值、生成元和观测分布提供了额外信息。不能把上述 Poisson 反例直接外推到所有计数模型。若捕获率随状态改变，第一式也应改为 $\mathbb E[q(X)N]$。

## 1.4 连续强度和时点对比

仅在响应可乘且为正时，设 $I_t=a_tP_tq_t$。对取对数后的变化，设计行为 $(1,1,1)$。固定 $a$ 后仍只有 $\Delta\log P+\Delta\log q$，方向 $(1,-1)$ 不可见。若另有同对象、同时间、尺度匹配的总蛋白对比，增加观测行 $(1,0)$，才可相减估计占有比例的对数变化。比例本身还需一个绝对锚。真实 EV2 每个样本取最大正肽段，响应可乘这一简化并未被证实。

**共同偏移。** 给定按时点排列的对数中心 $m$ 和未知共同偏移 $c$，$z=m-c\mathbf1$。由 1.2，$\ell^\top m$ 对所有 $c$ 不变当且仅当 $\ell^\top\mathbf1=0$。更一般地，若未知偏移为 $B\gamma$，则须 $\ell^\top B=0$。当每个时点各有一个自由偏移，$B=I$，不再有非零的不变线性对比。这一限制直接决定[实测算例](04-egfr.md)的解释范围。
