# 附录 A/B 完整提取与精修

> 本文件按扫描页提取附录 A“常微分方程”和附录 B“随机微分方程”。原书公式、定理、证明、图和算法先行保留；数学校正与审计意见统一置于“精修注记／独立校验”，不冒充原文。式号沿用原书编号。

# 附录 A　常微分方程

<!-- printed_page: 158; scan_page: 166; pdf_index_0: 165; image: page-166.jpg -->

## §1.1　常微分方程模型

常微分方程是描述复杂系统动态演化过程的常用数学工具。以
\[
x=[x_1,\ldots,x_n]^{\mathsf T}
\]
表示所研究系统的状态，并设在很短时间 \(\Delta t\) 内系统状态的变化率只与当前状态有关，即
\[
x_i(t+\Delta t)-x_i(t)=f_i(x_1,\ldots,x_n)\Delta t.
\]
两边除以 \(\Delta t\)，再令 \(\Delta t\to0\)，得到常微分方程组
\[
\frac{dx_i}{dt}=f_i(x_1,\ldots,x_n),\qquad i=1,\ldots,n.
\tag{1.1}
\]

通常假设 \(f_i\) 为连续函数，后文不再特别指出。微分方程模型通常还假设系统状态随时间连续变化并取连续值；若描述系统状态的量只能取离散值，通常不能用这种微分方程描述。对于生物系统，通常以生物分子含量（一般是浓度）表示状态。此时状态量一般应大于零且有界，即原书所称的“有界性条件”：
\[
0\le x_i(t)\le\infty,\qquad \forall t\ge0,\quad 1\le i\le n.
\tag{1.2}
\]
有界性条件（1.2）通常也是检验模型方程正确性的基本条件之一；满足该条件的系统在下文称为有界系统。

原书给出下列充分条件：

1. 对任意 \(i\)，当 \(x\ge0\) 且 \(x_i=0\) 时，有 \(f_i(x)>0\)；
2. 存在 \(M_i>0\)（\(i=1,\ldots,n\)），使得对任意 \(i\)，当 \(x\ge0\) 且 \(x_i>M_i\) 时，有 \(f_i(x)<0\)。

若方程（1.1）的初值为 \(x(0)=x_0>0\)，原书断言其解满足有界性条件（1.2）。对于有界系统，原书进一步称方程（1.1）至少有一个正平衡点 \(x=x^*\)，即
\[
f_i(x^*)=0,\qquad i=1,\ldots,n.
\]
稳定平衡点通常对应生物系统中具有生物意义的状态。为研究平衡点的稳定性，在平衡点附近线性化。令
\[
y=x-x^*,
\]
则
\[
\frac{dy}{dt}=f(x^*+y)=Ay+o(y).
\]

<!-- printed_page: 159; scan_page: 167; pdf_index_0: 166; image: page-167.jpg -->

其中 \(o(y)\) 表示 \(y\) 的高阶小量，
\[
A=\left.\frac{\partial f}{\partial x}\right|_{x=x^*}
\]
是线性化系统的系数矩阵。原书称：如果矩阵 \(A\) 的所有特征值都具有负实部，则对应平衡点是稳定的。

考虑线性方程组
\[
\frac{dy}{dt}=Ay,\qquad y(0)=y_0.
\tag{1.3}
\]
若系数矩阵不依赖于时间 \(t\)，即为常系数线性方程组，则（1.3）的解为
\[
y(t)=e^{At}y_0,
\]
其中矩阵指数定义为
\[
e^{At}=\sum_{k=0}^{\infty}\frac1{k!}(At)^k.
\]

若 \(A=A(t)\) 依赖于时间，（1.3）的精确解一般不能显式表示。若已知方程组的 \(n\) 个线性无关解 \(y_i(t)\)（\(i=1,\ldots,n\)），通解可表示为这些基础解的线性组合：
\[
y(t)=c_1y_1(t)+\cdots+c_ny_n(t),
\]
其中 \(c_i\) 为常数。

若生物系统（1.1）存在周期解，沿周期解展开并取一阶近似，可得到系数矩阵为周期矩阵 \(A=A(t)\) 的线性方程组，即
\[
A(t+T)=A(t).
\]
对于基础解系矩阵
\[
Y(t)=(y_1(t),\ldots,y_n(t)),
\]
\(Y(t+T)\) 也是一组基础解系，因此存在常数矩阵 \(C\)，使得
\[
Y(t+T)=Y(t)C.
\]
原书随后称：“如果 \(C\) 的特征值都具有负实部”，则 \(Y(t)\to0\)（\(t\to\infty\)），因而原系统的周期解稳定。

引入矩阵 \(R\)，使
\[
C=e^{TR},\qquad R=T^{-1}\ln C.
\]
再取
\[
P(t)=Y(t)e^{-tR},
\]
则
\[
\begin{aligned}
P(t+T)
&=Y(t+T)e^{-(t+T)R}\\
&=Y(t)Ce^{-tR}e^{-TR}=P(t),
\end{aligned}
\]
故 \(P(t)\) 是周期矩阵。令 \(y=P(t)z\)，则
\[
\dot z=P^{-1}(t)\bigl(A(t)P(t)-\dot P(t)\bigr)z.
\]
由 \(P\) 的定义可得 \(\dot P=AP-PR\)，因此 \(z\) 满足常系数线性方程
\[
\dot z=Rz.
\tag{1.4}
\]
这把周期系数线性方程组变为常系数线性方程组，即 Floquet（弗洛凯）理论。原书同时指出，这种变换需要预先知道一组基础解矩阵，而这通常做不到，除非能够把方程解出来。

<a id="tr-070"></a>

【待核：TR-070；printed_page=159；scan_page=167；pdf_index_0=166；image=page-167.jpg；location=精修注记／独立校验：有界性、Hurwitz 判据与 Floquet 理论；reason=精修注记／独立校验：有界性、Hurwitz 判据与 Floquet 理论；status=PARTIAL】

### 精修注记／独立校验：有界性、Hurwitz 判据与 Floquet 理论

1. **式（1.2）只表达了非负性。** \(x_i\le\infty\) 没有给出任何有限上界，不能单独作为有界性的证明。非负不变性与有限有界性应分别验证；前一页关于 \(f_i\) 的两个条件才是原书给出的充分条件。
2. **“有界系统必有正平衡点”须结合原书前提理解。** 不能把它当作任意非负 ODE 的无条件结论；还需核对所用不变区域、向量场方向及不动点定理的全部假设。
3. **Hurwitz 判据的准确含义。** 对光滑自治非线性系统，平衡点处 Jacobian \(A\) 的所有特征值实部均小于零（即 \(A\) 为 Hurwitz 矩阵）是局部渐近稳定的充分条件，而不是必要条件。临界特征值需要另作非线性分析。例如 \(x'=-x^3\) 在原点渐近稳定，但 \(A=0\)。
4. **原书对 \(C\) 的“负实部”判据有误。** 对周期变分系统的零解，应检查 \(R\) 的特征值实部是否为负，或等价地检查单周期矩阵 \(C\) 的特征值模是否均小于 \(1\)。不能把 \(C\) 的特征值具有负实部作为通用稳定判据。
5. 取 \(R=T^{-1}\ln C\) 时要求 \(C\) 可逆，并须处理矩阵对数及其分支。可数值核验
   \[
   Y(t+T)-Y(t)C=0,\qquad P(t+T)-P(t)=0,\qquad \dot z-Rz=0.
   \]
6. 对自治非线性系统的非平凡周期轨道，切向扰动 \(\dot x(t)\) 给出一个平凡 Floquet 乘子 \(1\)。轨道稳定性应检查该乘子的简单性以及横截面上其余乘子，不能要求所有乘子的模都小于 \(1\)。

<!-- printed_page: 160; scan_page: 168; pdf_index_0: 167; image: page-168.jpg -->

## §1.2　二阶微分方程

在很多情况下，可以把系统简化为二阶微分方程组
\[
\frac{dx_1}{dt}=X_1(x_1,x_2),\qquad
\frac{dx_2}{dt}=X_2(x_1,x_2).
\tag{1.5}
\]
对二阶微分方程，常可利用定性理论研究系统的定性行为，而无需求解。例如，在平面上画出（1.5）的向量场，就可了解解的长时间行为。下面的庞加莱环域定理是判定非平凡周期解存在性的常用工具。

**庞加莱环域定理**　设 \(G\) 是由内外边界曲线 \(\Gamma_1\) 和 \(\Gamma_2\) 围成的环形区域。当 \(t\) 增加时，平面多项式系统
\[
\frac{dx_1}{dt}=X_1(x_1,x_2),\qquad
\frac{dx_2}{dt}=X_2(x_1,x_2)
\tag{1.6}
\]
的轨线在 \(\Gamma_1\) 和 \(\Gamma_2\) 上都是由外向内（或由内向外），且 \(G\) 内没有奇点，则 \(G\) 内至少存在一个外侧稳定（或不稳定）极限环和一个内侧稳定（或不稳定）极限环。如果 \(X_1,X_2\) 是解析函数，则至少存在一个稳定（或不稳定）极限环。

特别地，所研究的生物系统一般满足有界性条件。对充分大的正常数 \(M_1,M_2\)，向量场沿曲线
\[
\Gamma_2:(0,0)\to(M_1,0)\to(M_1,M_2)\to(0,M_2)\to(0,0)
\]
总是向内的。根据常微分方程的指标定理，该向量场在 \(\Gamma_2\) 内至少存在一个平衡点。如果能够证明系统（1.6）只有一个非退化平衡点，并且该平衡点不稳定，则指标定理保证该平衡点一定是焦点或结点，即平衡点附近向量场指向外。此时把该平衡点的小邻域边界定义为 \(\Gamma_1\)，向量场沿 \(\Gamma_1\) 总是向外。于是庞加莱环域定理保证非平凡周期解的存在性。该方法经常用于分析生物振荡的存在性。

为分析平衡点稳定性，在平衡点附近展开方程，并分析线性化矩阵的特征值。记
\[
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},
\]
则特征值为
\[
\lambda_{1,2}=\frac{-p\pm\sqrt{p^2-4q}}2,
\]
其中
\[
p=-\operatorname{tr}(A)=-(a+d),\qquad q=\det(A)=ad-bc.
\]
以下总假定 \(q\ne0\)，即平衡点是非退化的。

<!-- printed_page: 161; scan_page: 169; pdf_index_0: 168; image: page-169.jpg -->

原书认为，生物系统参数的高度不确定性使退化特殊情况一般不出现，因此只考虑非退化情形；同理也不讨论 \(p=0\)。

原书的分类文字如下：

- 当 \(p,q>0\) 时，平衡点稳定。若 \(p^2>4q\)，为稳定结点，状态偏离定态后指数趋向平衡态；若 \(p^2<4q\)，为稳定焦点，状态振荡趋向平衡态，原书把“振荡的频率”写为
  \[
  \omega=\frac{4\pi}{\sqrt{4q-p^2}}.
  \]
- 若 \(q<0\)，特征值是一对符号相反的实数，平衡点为鞍点，是不稳定的。
- 当 \(p<0,q>0\) 时，平衡点不稳定。原书在此处写成：可以是不稳定结点（\(p^2<4q\)）或者不稳定焦点（\(p^2>4q\)）。

**图 1.1　二阶系统平衡点的分类（书 161 页）**：横轴为 \(p\)，纵轴为 \(q\)，绘出抛物线 \(p^2=4q\)。图中 \(q<0\) 的下半平面标为“鞍点”；\(p<0,q>0\) 区域中，抛物线上方标为“不稳定焦点”，下方标为“不稳定结点”；\(p>0,q>0\) 区域中，抛物线上方标为“稳定焦点”，下方标为“稳定结点”。图示本身与特征值判别式分类一致。

原书还指出，对二阶有界系统，不稳定平衡点通常也蕴含生物现象：若不稳定平衡点为不稳定焦点或结点，则根据庞加莱环域定理，方程至少存在一个稳定的非常数周期解；若不稳定平衡点为鞍点，则根据向量场指标理论，至少还存在两个非鞍点平衡点（假定所有平衡点均非退化）。特别地，若这些平衡点都稳定，系统存在双稳态，这也是许多具有双稳态的基因调控网络的共同特点。

<a id="tr-071"></a>

【待核：TR-071；printed_page=161；scan_page=169；pdf_index_0=168；image=page-169.jpg；location=精修注记／独立校验：平面平衡点分类；reason=精修注记／独立校验：平面平衡点分类；status=OPEN】

### 精修注记／独立校验：平面平衡点分类

1. 特征值必须满足 \(\lambda_1+\lambda_2=-p\) 和 \(\lambda_1\lambda_2=q\)。先由 \(q\) 的符号区分鞍点，再由 \(p\) 的符号区分稳定性；\(q>0\) 时再用 \(p^2-4q\) 区分结点与焦点，等号情形另列。
2. **原书不稳定情形的两个判别式条件写反了。** 正确分类是：\(p<0,q>0,p^2>4q\) 为不稳定结点；\(p<0,q>0,p^2<4q\) 为不稳定焦点。图 1.1 的区域标注与此正确分类一致。
3. **原书把周期误称为频率。** 复特征值为
   \[
   \lambda_{1,2}=-\frac p2\pm i\,\frac{\sqrt{4q-p^2}}2,
   \]
   故角频率与线性周期分别是
   \[
   \omega_{\mathrm{ang}}=\frac{\sqrt{4q-p^2}}2,
   \qquad
   T=\frac{2\pi}{\omega_{\mathrm{ang}}}=\frac{4\pi}{\sqrt{4q-p^2}}.
   \]
   例如特征值 \(-1\pm2i\) 的角频率为 \(2\)，线性周期为 \(\pi\)。
4. 反例 \(A=\operatorname{diag}(1,-1)\) 虽有正判别式，但 \(q<0\)，应为鞍点而非结点。
5. 使用环域定理断言周期解前，必须验证边界轨线方向以及环域内无平衡点，不能仅凭数值轨迹猜测。

## §1.3　二阶常微分方程边值问题的数学基础

在建立生物体斑图模式形成的数学模型时，经常需要通过反应扩散方程描述分子空间浓度梯度的演化；研究静态条件下的浓度梯度时，则需要考虑相应边值问题解的存在性、唯一性及解的性质。本节介绍处理边值问题解存在性的常用方法——上下解方法；其他数学基础和更详细内容见文献[103]。

考虑二阶边值问题
\[
\begin{cases}
u''-f(u,x)=0,&0<x<1,\\
(au+bu')|_{x=0}=h_0,\\
(cu+du')|_{x=1}=h_1.
\end{cases}
\tag{1.7}
\]
上下解方法可证明解的存在性并估计解的范围。但上解、下解的定义会因边值条件提法不同而改变，容易造成混乱。原书先在统一框架下定义上下解，再介绍各种边界条件下的应用；这里只介绍一维情况，并指出结果可推广到高维。

首先令
\[
H_p=C^p([0,1],\mathbb R)
\]
表示定义在 \([0,1]\) 上的 \(p\) 阶可微函数集合。

<!-- printed_page: 162; scan_page: 170; pdf_index_0: 169; image: page-170.jpg -->

分别令 \(L:H_2\to H_0^k\) 和 \(f:H_2\to H_0^k\) 为从 \(H_2\) 映到 \(H_0^k\)（\(k\ge1\)）的线性和非线性算子。考虑定义在 \(H_2\) 上的方程
\[
Lu+f(u)=0.
\tag{1.8}
\]
下面建立（1.8）在 \(H_2\) 内存在解的条件。

**上解与下解的定义**　若 \(u_0\in H_2\) 满足
\[
Lu_0+f(u_0)\le0,
\tag{1.9}
\]
则称 \(u_0\) 为（1.8）的上解；若 \(v_0\in H_2\) 满足
\[
Lv_0+f(v_0)\ge0,
\tag{1.10}
\]
则称 \(v_0\) 为下解。这里，对 \(a,b\in H_0^k\)，\(a\le b\) 表示对任意 \(x\in[0,1]\)，关系 \(a(x)\le b(x)\) 对所有分量均成立。

**负算子的定义**　对算子 \(T:H_0^k\to H_0\)，如果对任意 \(\alpha\in H_0^k\)，只要 \(\alpha\ge0\)，就有 \(T\alpha\le0\)，则称 \(T\) 为负算子。

**定理 1**　考虑方程（1.8），如果满足：

1. 方程（1.8）存在上解 \(u_0\) 和下解 \(v_0\)，且 \(u_0>v_0\)；
2. 存在常数 \(\lambda_i>0\)（\(i=1,\ldots,k\)），使得对任意满足
   \[
   u_0\ge\varphi_1\ge\varphi_2\ge v_0
   \]
   的函数 \(\varphi_1,\varphi_2\in H_2\)，有
   \[
   f_i(\varphi_1)-f_i(\varphi_2)>-\lambda_i(\varphi_1-\varphi_2);
   \]
3. 定义算子 \(\Lambda:H_2\mapsto(H_2)^k\) 为
   \[
   \Lambda u=(\lambda_1u,\ldots,\lambda_ku),
   \]
   且逆算子 \((L-\Lambda)^{-1}\) 是负算子；

则方程（1.8）至少有一个解 \(u(x)\in H_2\)，并且 \(v_0\le u\le u_0\)。

**证明**　由条件所定义的 \(\Lambda\)，先把（1.8）改写为
\[
(L-\Lambda)u+g(u)=0,
\]
其中
\[
g(u)=f(u)+\Lambda u.
\]
原书称 \(g\) 是单调的，即对任意 \(u_0\ge\varphi_1\ge\varphi_2\ge v_0\)，都有 \(g(\varphi_1)>g(\varphi_2)\)，因为
\[
\begin{aligned}
g(\varphi_1)-g(\varphi_2)
&=f(\varphi_1)+\Lambda\varphi_1-f(\varphi_2)-\Lambda\varphi_2\\
&>-\Lambda(\varphi_1-\varphi_2)+\Lambda(\varphi_1-\varphi_2)=0.
\end{aligned}
\]
定义映 \(H_0\) 到 \(H_2\) 的算子 \(T:H_0\to H_2\)，使对任意 \(\alpha\in H_0\)，\(\beta=T\alpha\) 满足
\[
(L-\Lambda)\beta+g(\alpha)=0.
\]
即
\[
T\alpha=-(L-\Lambda)^{-1}g(\alpha).
\]
下面证明 \(T\) 的单调性。若 \(v_0\le\alpha_1\le\alpha_2\le u_0\)，则原书声称 \(T\alpha_1\le T\alpha_2\)，并有下页计算。

<a id="tr-072"></a>

【待核：TR-072；printed_page=162；scan_page=170；pdf_index_0=169；image=page-170.jpg；location=精修注记／独立校验：定理 1 的严格次序；reason=精修注记／独立校验：定理 1 的严格次序；status=PARTIAL】

### 精修注记／独立校验：定理 1 的严格次序

原书条件（2）允许 \(\varphi_1=\varphi_2\)，但严格不等式在此时会要求 \(0>0\)；证明中“对任意……都有 \(g(\varphi_1)>g(\varphi_2)\)”也存在同样问题。数学上应限定所比较的分量满足 \(\varphi_1>\varphi_2\)，或改用与定理所要求单调性相容的非严格形式
\[
f_i(\varphi_1)-f_i(\varphi_2)\ge-\lambda_i(\varphi_{1,i}-\varphi_{2,i}),
\]
并明确逐分量含义。不能在相等点要求严格不等式。

<!-- printed_page: 163; scan_page: 171; pdf_index_0: 170; image: page-171.jpg -->

续定理 1 的证明：
\[
\begin{aligned}
T\alpha_1-T\alpha_2
&=-(L-\Lambda)^{-1}g(\alpha_1)+(L-\Lambda)^{-1}g(\alpha_2)\\
&=(L-\Lambda)^{-1}\bigl(g(\alpha_2)-g(\alpha_1)\bigr)\\
&\le0.
\end{aligned}
\]
其次，如果 \(\alpha\) 是上解，则 \(\alpha\ge T\alpha\)。令 \(\beta=T\alpha\)，则
\[
(L-\Lambda)(\beta-\alpha)\ge0.
\]
因为 \((L-\Lambda)^{-1}\) 是负算子，得到 \(\beta-\alpha\le0\)，即 \(\alpha\ge T\alpha\)。类似地，如果 \(\alpha\) 是下解，则 \(\alpha\le T\alpha\)。

现在定义 \(H_2\) 中的函数序列 \(\{u_n\}\) 和 \(\{v_n\}\)，使
\[
(u_n,v_n)=(Tu_{n-1},Tv_{n-1}),\qquad n\ge1.
\]
根据上述讨论，这些函数满足
\[
u_0\ge u_1\ge\cdots\ge u_n\ge\cdots\ge v_m\ge\cdots\ge v_1\ge v_0.
\]
因此，\(\{u_n\}\) 和 \(\{v_n\}\) 都是单调有界序列。极限
\[
\widetilde u=\lim_n u_n
\]
在每一点 \(x\in[0,1]\) 均存在，并且 \(\widetilde u\in H_2\)，满足 \(u_0\ge\widetilde u\ge v_0\)。这个极限就是方程（1.8）的解。证明结束。

为了把定理 1 应用于边值问题（1.7），定义线性算子 \(L:H_2\to H_0^3\)。原书此处印作 \(L=(L_1,L_2,L_2)\)，随后依次定义
\[
L_1u=\frac{d^2}{dx^2}u,
\]
\[
L_2u=\left.\pm\left(a+b\frac d{dx}\right)u\right|_{x=0},
\]
\[
L_3u=\left.\pm\left(c+d\frac d{dx}\right)u\right|_{x=1},
\]
并定义泛函 \(f:H_2\to H_0^3\) 为
\[
f(u)=\bigl(-f(u(x),x),\ \pm h_0,\ \pm h_1\bigr),\qquad \forall u\in H_2.
\]
其中 \(L_2,L_3\) 的符号根据边界条件确定，以使定理条件满足。应用定理时，条件（1）和（2）相对容易满足，关键是定义合适的 \(L\)（选取合适正负号），使条件（3）满足。下面应用于四种特殊边界条件。

**（1）左端 Dirichlet、右端 Neumann 条件**
\[
u''-f(u,x)=0,\qquad u(0)=h_0,\quad u'(1)=h_1.
\tag{1.11}
\]
定义
\[
Lu=\left(\frac{d^2}{dx^2}u,\,-u(0),\,-u'(1)\right).
\]

<!-- printed_page: 164; scan_page: 172; pdf_index_0: 171; image: page-172.jpg -->

对任意
\[
\Lambda=\operatorname{diag}(\lambda,0,0),
\]
算子 \(T=(L-\Lambda)^{-1}\) 把 \(\alpha\) 映为满足
\[
(L-\Lambda)\beta=\alpha
\tag{1.12}
\]
的解 \(\beta=T\alpha\)。

验证 \(T\) 是负算子。方程（1.12）即
\[
\beta''-\lambda\beta=\alpha_1(x),\qquad
-\beta(0)=\alpha_2,\qquad -\beta'(1)=\alpha_3.
\]
只需证明：若 \(\alpha_i\ge0\)（\(i=1,2,3\)），则 \(\beta(x)\le0\) 对所有 \(x\in[0,1]\) 成立。原书证明为：先有 \(\beta(0)\le0,\beta'(1)\le0\)。若在某 \(0<x_1<1\) 处 \(\beta(x_1)=0\)，则有 \(\beta'(x_1)>0\)。又 \(\beta'(1)\le0\)，因此必存在 \(x_1<x_2<1\)，使 \(\beta\) 在 \(x_2\) 处取得最大值，即 \(\beta(x_2)>0,\beta'(x_2)=0,\beta''(x_2)<0\)。但这与
\[
\beta''(x_2)=\alpha(x_2)+\lambda\beta(x_2)>0
\]
矛盾。因此 \(\beta(x)\le0\) 对任意 \(0\le x\le1\) 成立。

**（2）两端 Neumann 条件**
\[
u''-f(u,x)=0,\qquad u'(0)=h_0,\quad u'(1)=h_1.
\tag{1.13}
\]
定义
\[
Lu=\left(\frac{d^2}{dx^2}u,\,u'(0),\,-u'(1)\right).
\]
对任意 \(\Lambda=\operatorname{diag}(\lambda,0,0)\)，算子 \(T=(L-\Lambda)^{-1}\) 把 \(\alpha\) 映为满足
\[
(L-\Lambda)\beta=\alpha
\tag{1.14}
\]
的解。该方程即
\[
\beta''-\lambda\beta=\alpha_1(x),\qquad
\beta'(0)=\alpha_2,\qquad \beta'(1)=-\alpha_3.
\]
若 \(\alpha_i\ge0\)，需证 \(\beta(x)\le0\)。原书写道：容易有 \(\beta'(0)>0\) 和 \(\beta'(1)<0\)，因此 \(\beta\) 在 \((0,1)\) 内有最大值。设其在 \(0<x_1<1\) 处取得最大值，则 \(\beta''(x_1)\le0\)。但
\[
\beta''(x_1)=\lambda\beta(x_1)+\alpha_1(x_1),
\]
因此必须有 \(\beta(x_1)<0\)。由此原书得到所有 \(0\le x\le1\) 上 \(\beta(x)\le0\)。

**（3）左端 Neumann、右端 Dirichlet 条件**
\[
u''-f(u,x)=0,\qquad u'(0)=h_0,\quad u(1)=h_1.
\tag{1.15}
\]
定义
\[
Lu=\left(\frac{d^2}{dx^2}u,\,u'(0),\,-u(1)\right).
\]

<!-- printed_page: 165; scan_page: 173; pdf_index_0: 172; image: page-173.jpg -->

对任意 \(\Lambda=\operatorname{diag}(\lambda,0,0)\)，算子 \(T=(L-\Lambda)^{-1}\) 把 \(\alpha\) 映为满足
\[
(L-\Lambda)\beta=\alpha
\tag{1.16}
\]
的解。方程（1.16）即
\[
\beta''-\lambda\beta=\alpha_1(x),\qquad
\beta'(0)=\alpha_2,\qquad \beta(1)=-\alpha_3.
\]
若 \(\alpha_i\ge0\)，需证 \(\beta(x)\le0\)。原书证明写为：首先 \(\beta(1)<0\)。若存在 \(0\le x_1\le1\) 使 \(\beta(x_1)=0\)，取 \(x_1\) 为满足条件的最小值。因为 \(\beta'(0)>0\)，所以 \(\beta'(x_1)>0\)。又因为 \(\beta(1)<0\)，\(\beta\) 在 \((x_1,1)\) 内有极大值。设其在 \(x_1\le x_2<1\) 处取得极大值，则 \(\beta''(x_2)\le0\) 且 \(\beta(x_2)\ge0\)。但这与
\[
\beta''(x_2)=\lambda\beta(x_2)+\alpha_1(x_2)
\]
矛盾。由此得到所有 \(0\le x\le1\) 上 \(\beta(x)\le0\)。

**（4）两端 Dirichlet 条件**
\[
u''-f(u,x)=0,\qquad u(0)=h_0,\quad u(1)=h_1.
\tag{1.17}
\]
定义
\[
Lu=\left(\frac{d^2}{dx^2}u,\,-u(0),\,-u(1)\right).
\]
对任意 \(\Lambda=\operatorname{diag}(\lambda,0,0)\)，算子 \(T=(L-\Lambda)^{-1}\) 把 \(\alpha\) 映为满足
\[
(L-\Lambda)\beta=\alpha
\tag{1.18}
\]
的解。方程（1.18）即
\[
\beta''-\lambda\beta=\alpha_1(x),\qquad
\beta(0)=-\alpha_2,\qquad \beta(1)=-\alpha_3.
\]
若 \(\alpha_i\ge0\)，需证 \(\beta(x)\le0\)。原书称证明过程与（3）类似，不再重复。

下面考虑解的唯一性。先把非齐次边界条件变为齐次边界条件。令
\[
w=u-(k_1+k_2x),
\]
其中 \(k_1,k_2\) 为满足
\[
ak_1+bk_2=h_0,\qquad c(k_1+k_2)+dk_2=h_1
\]
的常数，则边值问题（1.7）可变换为关于未知函数 \(w=w(x)\) 的齐次边值问题。

**定理 2**　考虑边值问题
\[
u''-f(u,x)=0,\qquad u(0)=u(1)=0.
\tag{1.19}
\]
如果函数 \(f\) 关于 \(u\) 是单调的，则方程（1.19）至多有一个解。

<a id="tr-073"></a>

【待核：TR-073；printed_page=165；scan_page=173；pdf_index_0=172；image=page-173.jpg；location=精修注记／独立校验：上下解算子及证明边界；reason=精修注记／独立校验：上下解算子及证明边界；status=PARTIAL】

### 精修注记／独立校验：上下解算子及证明边界

1. 书 163 页 \(L=(L_1,L_2,L_2)\) 与其后立即定义的 \(L_3\) 不一致；按上下文应为 \(L=(L_1,L_2,L_3)\)。这里保留原印法并标明这一排印疑点。
2. 四种边界的 \(L\) 和 \(f\) 必须配套使用，边界项符号服务于 \((L-\Lambda)^{-1}\) 的负性。不能把某一种 Dirichlet 边界的符号无条件复制到 Neumann 或混合边界。
3. 原书若干极值论证由 \(\alpha_i\ge0\) 直接写出了 \(\beta'(0)>0\)、\(\beta'(1)<0\) 或 \(\beta(1)<0\) 等严格不等式；仅由非严格假设通常只能先得到相应的 \(\ge\) 或 \(\le\)。严格号需要额外非退化条件，非严格负性结论应按相应的弱最大值原理重新核验。
4. 应用上下解结论时，内部残差与边界残差须在同一 \(L,f\) 定义下检查，并验证 \(v_0\le u_0\)、迭代单调性、上下夹逼及逆算子负性。数值解最终仍须代回原式 \(u''-f(u,x)=0\) 和原始边界，而不能只满足抽象迭代式。

<!-- printed_page: 166; scan_page: 174; pdf_index_0: 173; image: page-174.jpg -->

**定理 2 的证明**　否则，假设有两个解 \(u_1,u_2\)，且 \(u_1(x)\not\equiv u_2(x)\)。令
\[
\varphi(x)=u_1(x)-u_2(x),
\]
则
\[
\varphi''-q(x)\varphi=0,\qquad \varphi(0)=\varphi(1)=0,
\]
其中
\[
q(x)=\frac{f(u_1(x),x)-f(u_2(x),x)}{u_1(x)-u_2(x)}\ge0.
\]
由此得到
\[
\int_0^1\varphi\varphi''\,dx-\int_0^1q(x)\varphi^2(x)\,dx=0.
\]
通过分步积分和边界条件，得到
\[
0=-\int_0^1q(x)\varphi^2(x)\,dx-\int_0^1(\varphi')^2(x)\,dx.
\]
这样总有 \(\varphi(x)\equiv0\)，与假设矛盾。证明结束。

原书指出，同一唯一性结果对下列边界条件也成立：
\[
u(0)=u'(1)=0,
\qquad\text{或}\qquad u'(0)=u(1)=0,
\qquad\text{或}\qquad u'(0)=u'(1)=0.
\]

**定理 3**　考虑边值问题
\[
u''-q(x,u)+f(x)=0,\qquad u'(0)=u(1)=0.
\tag{1.20}
\]
如果 \(q(x,u)\) 关于 \(x,u\) 连续，并且对任意 \(x\in[0,1]\) 和 \(u\ge0\) 满足
\[
f(x)\ge0,\qquad q(x,u)\ge0,\qquad \frac{\partial q(x,u)}{\partial u}\ge0,
\]
则原书称方程（1.20）存在唯一解，并且解 \(u(x)\) 满足
\[
0\le u(x)\le\int_x^1\int_0^s f(t)\,dt\,ds,
\qquad 0\le x\le1.
\tag{1.21}
\]

**证明**　原书令
\[
\bar u(x)=0,
\qquad
\underline u(x)=\int_x^1\int_0^s f(t)\,dt\,ds,
\]
并称 \(\bar u(x)\) 和 \(\underline u(x)\) 分别是方程（1.20）的上解和下解。随后由上下解方法得到存在性，由定理 2 得到唯一性，并称不等式（1.21）自然成立。证明结束。

**定理 4**　考虑两个边值问题
\[
u_1''-q_1(x)u_1(x)+f(x)=0,
\qquad u_1'(0)=u_1(1)=0
\tag{1.22}
\]
和
\[
u_2''-q_2(x)u_2(x)+f(x)=0,
\qquad u_2'(0)=u_2(1)=0.
\tag{1.23}
\]

<a id="tr-074"></a>

【待核：TR-074；printed_page=166；scan_page=174；pdf_index_0=173；image=page-174.jpg；location=精修注记／独立校验：唯一性、上下解标签与积分界；reason=精修注记／独立校验：唯一性、上下解标签与积分界；status=PARTIAL】

### 精修注记／独立校验：唯一性、上下解标签与积分界

1. **唯一性所需单调方向。** 定理 2 的证明实际使用 \(q(x)\ge0\)，即 \(f\) 关于 \(u\) 单调不减，而非任意意义的“单调”。差商在 \(u_1(x)=u_2(x)\) 处需通过连续延拓或避免直接使用。更稳健的证明可直接对两解之差 \(w\) 分部积分；对混合齐次差边界有
   \[
   -\int_0^1|w'|^2\,dx
   =\int_0^1w\,[q(x,u_1)-q(x,u_2)]\,dx\ge0,
   \]
   因而 \(w\equiv0\)，无需在零点强行构造差商。齐次 Dirichlet 以外的唯一性只能使用原书列出的相容边界或另给证明。
2. **定理 3 的上下解名称与最终夹逼方向相反。** 令
   \[
   R[u]=u''-q(x,u)+f(x),\qquad
   U(x)=\int_x^1\int_0^s f(t)\,dt\,ds.
   \]
   则
   \[
   U'(0)=0,\qquad U(1)=0,\qquad U''=-f(x).
   \]
   零函数成为下解需要
   \[
   R[0]=f(x)-q(x,0)\ge0,
   \]
   而仅由 \(f\ge0,q\ge0,q_u\ge0\) 不能推出这一条件。若另加 \(q(x,0)=0\) 且 \(f\ge0\)，则 \(R[0]\ge0\)；在相关正区间 \(q\ge0\) 时，\(R[U]=-q(x,U)\le0\)。因此 \(0\) 与 \(U\) 分别按下解、上解进入证书，才与 \(0\le u\le U\) 一致。
3. 交叉审计材料曾以 \(q\equiv1,f\equiv0,u=(x^2-1)/2\) 作为反例，但该函数并不满足 \(u''-u=0\)，故这里不采用这一反例。需要保留的核心问题是：原书没有列出使零函数和 \(U\) 构成所声称上下解的完整残差条件。
4. 积分界只对应本节特定混合边界 \(u'(0)=u(1)=0\)，不能直接推广到其他边界；所有单调性与符号条件均须在整个相关区间成立。

<!-- printed_page: 167; scan_page: 175; pdf_index_0: 174; image: page-175.jpg -->

**定理 4 的结论**　如果 \(q_1(x)>q_2(x)\)，并且 \(u_1(x)>0\) 是方程（1.22）的解，\(u_2(x)\) 是（1.23）的解，则原书称对任意 \(x\in[0,1]\)，有
\[
u_1(x)<u_2(x).
\]

**证明**　令
\[
w(x)=u_2(x)-u_1(x),
\]
则 \(w\) 满足
\[
w''-q_2(x)w+(q_1(x)-q_2(x))u_1(x)=0,
\qquad w'(0)=w(1)=0.
\]
根据最大值原理（文献[86]的定理 4.1），原书称上述方程只有正解，因此 \(w(x)>0\)，即 \(u_1(x)<u_2(x)\)。证明结束。

<a id="tr-075"></a>

【待核：TR-075；printed_page=167；scan_page=175；pdf_index_0=174；image=page-175.jpg；location=精修注记／独立校验：比较定理；reason=精修注记／独立校验：比较定理；status=PARTIAL】

### 精修注记／独立校验：比较定理

比较结论必须保留逐点前提 \(q_1>q_2\) 和 \(u_1>0\)。严格不等式应理解为共同内点范围；在共同 Dirichlet 端点 \(x=1\)，两解均满足 \(u_1(1)=u_2(1)=0\)，故原书“对任意 \(x\in[0,1]\) 都有严格小于”在端点不能成立。端点相等不与内部严格比较矛盾。

# 附录 B　随机微分方程

<!-- printed_page: 168; scan_page: 176; pdf_index_0: 175; image: page-176.jpg -->

## §2.1　随机微分方程与随机积分

作为常微分方程的补充，随机微分方程通常可用于描述具有随机行为的动态演化过程。

**维纳过程的定义**　定义维纳过程 \(W_t\) 为满足下列条件的随机过程：

1. \(W_t\) 关于 \(t\) 连续；
2. \(W_t\) 是独立增量过程。如果 \(t_1<t_2<t_3<t_4\)，则
   \[
   \left\langle(W_{t_2}-W_{t_1})(W_{t_4}-W_{t_3})\right\rangle=0;
   \]
3. 对任意 \(t,\tau\ge0\)，\(W_{t+\tau}-W_t\) 服从均值为零的高斯分布，且
   \[
   \left\langle(W_{t+\tau}-W_t)^2\right\rangle=\tau.
   \]

通过维纳过程，一维随机微分方程通常表示为
\[
dx=f(x,t)dt+g(x,t)dW_t.
\tag{2.1}
\]
这里 \(dW_t=W_{t+dt}-W_t\)。根据维纳过程的性质，\(dW_t\) 服从均值为零的高斯分布，关于时间 \(t\) 独立，并且方差满足
\[
\left\langle(dW_t)^2\right\rangle=dt.
\]
因此可以近似认为 \(dW_t\) 是微元 \(dt\) 的 \(1/2\) 阶小量。

很多文献也把随机微分方程写成
\[
\frac{dx}{dt}=f(x,t)+g(x,t)\xi(t),
\tag{2.2}
\]
其中 \(\xi(t)\) 为白噪声。严格来说，这种表达不正确，因为随机微分方程的解一般是随机过程，对时间 \(t\) 不可微，左端的 \(dx/dt\) 没有意义。看到（2.2）时应按（2.1）理解。

方程（2.1）的解是指满足下列关系的随机过程 \(x(t)\)：
\[
x(t)=x(0)+\int_0^t f(x(s),s)\,ds+\int_0^t g(x(s),s)\,dW_s.
\tag{2.3}
\]
若写成差分形式，原书给出
\[
x(t)=x(0)
+\lim_{\Delta t\to0}\sum_{0<t_i'<t}f(x(t_i'),t_i')\Delta t_i
+\lim_{\Delta s\to0}\sum_{0<s_i'<t}g(x(s_i'),s_i')\Delta W_{s_i}.
\]

<!-- printed_page: 169; scan_page: 177; pdf_index_0: 176; image: page-177.jpg -->

其中
\[
\Delta t_i=t_{i+1}-t_i,
\qquad
\Delta W_{s_i}=W_{s_{i+1}}-W_{s_i},
\]
\(\{t_i\}\) 和 \(\{s_i\}\) 都是区间 \([0,t]\) 的剖分，并且
\[
t_i\le t_i'\le t_{i+1},
\qquad
s_i\le s_i'\le s_{i+1}.
\]
当 \(\Delta t_i\to0\) 时，第一个求和项收敛到黎曼积分 \(\int_0^t f(x(s),s)ds\)，与 \(t_i'\) 的选取无关；但第二个求和项的取值与 \(s_i'\) 的具体选取有关。

例如计算
\[
\int_0^t W_s\,dW_s.
\]
若在求和过程中选取 \(s_i'\) 为左端点 \(s_i\)，则
\[
\begin{aligned}
\left\langle\int_0^tW_s\,dW_s\right\rangle
&=\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
W_{s_i}(W_{s_{i+1}}-W_{s_i})\right\rangle\\
&=\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
\left[\frac12(W_{s_{i+1}}+W_{s_i})
-\frac12(W_{s_{i+1}}-W_{s_i})\right]
(W_{s_{i+1}}-W_{s_i})\right\rangle\\
&=\frac12\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
(W_{s_{i+1}}^2-W_{s_i}^2)\right\rangle
-\frac12\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
(W_{s_{i+1}}-W_{s_i})^2\right\rangle\\
&=\frac12\left(\langle W_t^2\rangle-\langle W_0^2\rangle\right)-\frac12t.
\end{aligned}
\]
如果选取 \(s_i'\)，使得
\[
W_{s_i'}=\frac{W_{s_{i+1}}+W_{s_i}}2,
\]
则
\[
\begin{aligned}
\left\langle\int_0^tW_s\,dW_s\right\rangle
&=\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
\frac12(W_{s_{i+1}}+W_{s_i})(W_{s_{i+1}}-W_{s_i})\right\rangle\\
&=\frac12\left\langle\lim_{\Delta s\to0}\sum_{i=0}^{n}
(W_{s_{i+1}}^2-W_{s_i}^2)\right\rangle\\
&=\frac12\left(\langle W_t^2\rangle-\langle W_0^2\rangle\right).
\end{aligned}
\]
两种方法得到了不同结果。

按照不同方式定义（2.3）中的随机积分，可得到不同意义下的解。处理实际问题时必须选取合适的随机积分定义。常用的两种定义是伊藤积分和斯特拉托诺维奇积分：伊藤积分取 \(s_i'\) 为左端点 \(s_i\)；斯特拉托诺维奇积分选取 \(s_i'\)，使
\[
g(x(s_i'),s_i')
=\frac12\left[g(x(s_i),s_i)+g(x(s_{i+1}),s_{i+1})\right].
\]
这两种积分可通过变换联系起来。例如，若（2.3）中的积分是斯特拉托诺维奇积分，则相应的解与下面的伊藤随机微分方程之解等价：
\[
dx=\left(f(x,t)+\frac12g_x'(x,t)g(x,t)\right)dt+g(x,t)dW_t,
\tag{2.4}
\]
其中随机积分按伊藤意义理解。因此，在数学上为方便起见，一般如果没有明确说明，都是指伊藤意义下的随机微分方程；阅读数学参考资料时需要注意这一点。对于具体问题，使

<!-- printed_page: 170; scan_page: 178; pdf_index_0: 177; image: page-178.jpg -->

用哪种积分更加合理仍值得注意，目前没有统一答案。一般情况下，原书建议：由热涨落引起的系统内部噪声使用伊藤积分；由外部因素引起的随机涨落通常使用斯特拉托诺维奇积分。

类似于一维随机微分方程，一般的高维随机微分方程具有形式
\[
dX_t^j=a^j(X_t,t)dt+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k,
\qquad j=1,\ldots,n.
\tag{2.5}
\]
其中 \(X=(X^1,\ldots,X^n)\)，\(W_t^k\) 表示第 \(k\) 个维纳过程在时刻 \(t\) 的值，这些维纳过程相互独立。

方程（2.5）的解也有伊藤积分和斯特拉托诺维奇积分之分。若采用斯特拉托诺维奇积分，其解等价于下面采用伊藤积分的随机微分方程之解：
\[
\begin{aligned}
dX_t^j={}&\left(a^j(X_t,t)
+\frac12\sum_{k=1}^m\sum_{l=1}^n
\frac{\partial b_k^j(X_t,t)}{\partial X_t^l}b_k^l(X_t,t)\right)dt\\
&+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k,
\qquad j=1,\ldots,n.
\end{aligned}
\tag{2.6}
\]
建立数学模型时，如何解释随机项的随机积分很重要，但目前没有统一规定。相关讨论见 van Kampen 的专著[96]。

## §2.2　伊藤公式

伊藤公式是研究随机微分方程的重要工具。如果随机过程 \(x(t)\) 满足（2.1），则由 \(V(x,t)\) 定义的随机过程满足
\[
dV=\left(\frac{\partial V}{\partial t}
+\frac{\partial V}{\partial x}f(x,t)
+\frac12\frac{\partial^2V}{\partial x^2}g(x,t)^2\right)dt
+\frac{\partial V}{\partial x}g(x,t)dW_t.
\tag{2.7}
\]

原书用 Taylor 展开简单验证。随机过程 \(x(t)\) 除依赖于时间 \(t\)，还依赖于过程 \(W_t\)，故可记为 \(x(t,W_t)\)。把 \(V(x,t)\) 展开：
\[
\begin{aligned}
dV(x,t)
={}&V(x(t+dt),t+dt)-V(x(t),t)\\
={}&\frac{\partial V}{\partial t}dt+\frac{\partial V}{\partial x}dx
+\frac12\frac{\partial^2V}{\partial x^2}(dx)^2+o(dt)\\
={}&\frac{\partial V}{\partial t}dt
+\frac{\partial V}{\partial x}\bigl(f(x,t)dt+g(x,t)dW_t\bigr)\\
&+\frac12\frac{\partial^2V}{\partial x^2}
\bigl(f(x,t)dt+g(x,t)dW_t\bigr)^2+o(dt)\\
={}&\frac{\partial V}{\partial t}dt
+\frac{\partial V}{\partial x}\bigl(f(x,t)dt+g(x,t)dW_t\bigr)
+\frac12\frac{\partial^2V}{\partial x^2}g(x,t)(dW_t)^2+o(dt)\\
={}&\left(\frac{\partial V}{\partial t}+\frac{\partial V}{\partial x}f(x,t)
+\frac12\frac{\partial^2V}{\partial x^2}g(x,t)^2\right)dt
+\frac{\partial V}{\partial x}g(x,t)dW_t+o(dt).
\end{aligned}
\]
最后一步是关键，用到关系 \(\langle(dW_t)^2\rangle=dt\)。

<a id="tr-076"></a>

【待核：TR-076；printed_page=170；scan_page=178；pdf_index_0=177；image=page-178.jpg；location=精修注记／独立校验：随机积分与一维伊藤公式；reason=精修注记／独立校验：随机积分与一维伊藤公式；status=PARTIAL】

### 精修注记／独立校验：随机积分与一维伊藤公式

1. \(dW\) 的缩放是 \(\sqrt{dt}\)，不是 \(dt\)；不同噪声维度相互独立。白噪声写法只能作为形式输入，数值实现以积分增量为准。
2. 每个 SDE 必须声明 Itô／Stratonovich 解释。左端点与中点例子可直接作为两种解释的单元测试；转换前后的漂移不能混用。
3. 使用（2.7）要求 \(V\) 具有所需时间、空间导数，\(f,g\) 满足相应可积性。Itô 修正项 \(\tfrac12V_{xx}g^2\) 不可遗漏。
4. 书 170 页倒数第二个展开式中，二阶项印作 \(g(x,t)(dW_t)^2\)，没有给 \(g\) 加平方；最后一行恢复为 \(g(x,t)^2\)。这里保留该中间排印疑点，正确的二次项应为 \(\tfrac12V_{xx}g^2(dW_t)^2\)。

<!-- printed_page: 171; scan_page: 179; pdf_index_0: 178; image: page-179.jpg -->

类似地，可推导高维随机微分方程的伊藤公式。令 \(X_t\) 为（2.5）的解，原书式（2.8）印为
\[
\begin{aligned}
dV(X_t,t)={}&\left[\frac{\partial V(X_t,t)}{\partial t}
+\sum_{j=1}^n\frac{\partial V(X_t,t)}{\partial X_t^j}a^j(X_t,t)\right.\\
&\quad\left.+\frac12\sum_{k=1}^m\left(
\sum_{i,j=1}^n b_k^i(X_t,t)
\frac{\partial^2V(X_t,t)}{\partial X_t^i\partial X_t^j}
b_k^j(X_t,t)\right)\right]dt\\
&+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k.
\end{aligned}
\tag{2.8}
\]

作为伊藤公式的应用，求解线性随机微分方程
\[
dx=a(t)x\,dt+b(t)x\,dW_t.
\tag{2.9}
\]
令 \(V(x)=\log x\)。由伊藤公式，
\[
\begin{aligned}
dV
&=\left(\frac1x a(t)x-\frac12\frac1{x^2}(b(t)x)^2\right)dt
+\frac1x b(t)x\,dW_t\\
&=\left(a(t)-\frac12b^2(t)\right)dt+b(t)dW_t.
\end{aligned}
\]
因此 \(V(t)=V(x(t))\) 由积分
\[
V=V(0)+\int_0^t\left(a(s)-\frac12b^2(s)\right)ds
+\int_0^tb(s)dW_s
\]
给出，从而（2.9）的解为
\[
x(t)=x(0)\exp\left(
\int_0^t\left(a(s)-\frac12b^2(s)\right)ds
+\int_0^tb(s)dW_s
\right).
\]

<a id="tr-077"></a>

【待核：TR-077；printed_page=171；scan_page=179；pdf_index_0=178；image=page-179.jpg；location=精修注记／独立校验：高维伊藤公式与线性例；reason=精修注记／独立校验：高维伊藤公式与线性例；status=PARTIAL】

### 精修注记／独立校验：高维伊藤公式与线性例

1. **原书式（2.8）的随机项缺少梯度因子。** 它只印了 \(\sum_k b_k^j dW_t^k\)，其中自由指标 \(j\) 与求和不完整。独立校验的完整常用形式为
   \[
   dV=\left[V_t+\sum_jV_{X^j}a^j
   +\frac12\sum_{i,j,k}b_k^iV_{X^iX^j}b_k^j\right]dt
   +\sum_{j=1}^n\sum_{k=1}^mV_{X^j}b_k^j\,dW_t^k.
   \]
   此式是校正形式，不冒充扫描件原式。矩阵写法中随机项为 \(\nabla V^{\mathsf T}B\,dW\)，二次变差率为 \(BB^{\mathsf T}dt\)。
2. 用 \(V(X)=X^j\) 应回归原 SDE 的第 \(j\) 个分量；用常数 \(V\) 时漂移和随机项必须同时为零。一维、高维的二阶项均须保留因子 \(\tfrac12\)。
3. 对数变换要求过程位于 \(x>0\) 的定义域。指数中的漂移是 \(a-\tfrac12b^2\)，不是 \(a\)；正初值下该显式公式保持正性。

## §2.3　福克尔—普朗克方程

考虑随机微分方程
\[
dX=f(X)dt+B(X)dW_t,
\tag{2.10}
\]
其中
\[
X\in\mathbb R^n,\qquad
f\in C(\mathbb R^n,\mathbb R^n),\qquad
B\in C(\mathbb R^n,\mathbb R^{n\times m}),\qquad
W_t=(W_t^1,\ldots,W_t^m)^{\mathsf T}.
\]
令 \(P(x,t)\) 表示概率密度函数。原书定义式写为
\[
P(x,t)dx\,dt
=\text{在时间区间 }(t,t+dt)\text{ 内，系统状态满足 }x<X<x+dx\text{ 的概率}.
\]
关于 \(P(x,t)\) 的演化方程就是福克尔—普朗克方程。下面推导其表达形式。

令 \(W(\Delta x,dt;x,t)\) 表示：若系统在 \(t\) 时刻的状态为 \(X(t)=x\)，则在 \(t+dt\) 时刻系统状态为 \(X(t+dt)=x+\Delta x\) 的概率。

<!-- printed_page: 172; scan_page: 180; pdf_index_0: 179; image: page-180.jpg -->

于是有转移关系
\[
\begin{aligned}
P(x,t+dt)-P(x,t)
={}&\int_{\Delta x\in\mathbb R^n}
P(x-\Delta x,t)W(\Delta x,dt;x-\Delta x,t)d\Delta x\\
&-\int_{\Delta x\in\mathbb R^n}
P(x,t)W(\Delta x,dt;x,t)d\Delta x.
\end{aligned}
\]
对被积函数作 Taylor 展开：
\[
\begin{aligned}
&P(x-\Delta x,t)W(\Delta x,dt;x-\Delta x,t)\\
&=P(x,t)W(\Delta x,dt;x,t)
-\frac{\partial}{\partial x}\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)\Delta x\\
&\quad+\frac12\Delta x\cdot\frac{\partial}{\partial x^2}
\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)\Delta x+\cdots.
\end{aligned}
\]
由此得到
\[
\begin{aligned}
&P(x,t+dt)-P(x,t)\\
&=-\int_{\Delta x\in\mathbb R^n}
\frac{\partial}{\partial x}\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)
\Delta x\,d\Delta x\\
&\quad+\int_{\Delta x\in\mathbb R^n}
\frac12\Delta x\cdot\frac{\partial}{\partial x^2}
\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)\Delta x\,d\Delta x+\cdots.
\end{aligned}
\tag{2.11}
\]

根据伊藤积分的含义，可把（2.10）改写为随机过程
\[
X_i(t+dt)=x_i+f_i(x)dt+\sum_{k=1}^mB_{ik}(x)\Delta W_t^k,
\]
\[
i=1,\ldots,n,\qquad \Delta W_t^k=W_{t+dt}^k-W_t^k,
\]
其中 \(x=X(t)\)，\(f_i,B_{ik}\) 分别是向量 \(f\) 和矩阵 \(B\) 的分量。令
\[
\Delta x_i=X_i(t+dt)-x_i
=f_i(x)dt+\sum_{k=1}^mB_{ik}(x)\Delta W_t^k.
\]
容易求得
\[
\left.\langle\Delta x_i\rangle\right|_{(x,t)}
=\left\langle f_i(x)dt+\sum_{k=1}^mB_{ik}(x)\Delta W_t^k\right\rangle
=f_i(x)dt
\]
以及
\[
\begin{aligned}
\left.\langle\Delta x_i\Delta x_j\rangle\right|_{(x,t)}
={}&\left\langle
\left(f_i(x)dt+\sum_{k=1}^mB_{ik}(x)\Delta W_t^k\right)
\left(f_j(x)dt+\sum_{k=1}^mB_{jk}(x)\Delta W_t^k\right)
\right\rangle\\
={}&\sum_{k=1}^m\sum_{l=1}^m
B_{ik}(x)B_{jl}(x)\langle\Delta W_t^k\Delta W_t^l\rangle\\
={}&\sum_{k=1}^mB_{ik}(x)B_{jk}(x)dt.
\end{aligned}
\]
这里忽略了关于 \(dt\) 的高阶小量。

<!-- printed_page: 173; scan_page: 181; pdf_index_0: 180; image: page-181.jpg -->

进一步，一阶项为
\[
\begin{aligned}
&\int_{\Delta x\in\mathbb R^n}\frac{\partial}{\partial x}
\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)\Delta x\,d\Delta x\\
&=\sum_{i=1}^n\frac{\partial}{\partial x_i}
\left[P(x,t)\int_{\Delta x\in\mathbb R^n}
\Delta x_iW(\Delta x,dt;x,t)d\Delta x\right]\\
&=\sum_{i=1}^n\frac{\partial}{\partial x_i}
\left(P(x,t)\left.\langle\Delta x_i\rangle\right|_{(x,t)}\right)\\
&=\sum_{i=1}^n\frac{\partial}{\partial x_i}\bigl(P(x,t)f_i(x)dt\bigr),
\end{aligned}
\]
二阶项为
\[
\begin{aligned}
&\int_{\Delta x\in\mathbb R^n}\frac12\Delta x\cdot
\frac{\partial}{\partial x^2}\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)
\Delta x\,d\Delta x\\
&=\frac12\int_{\Delta x\in\mathbb R^n}
\sum_{1\le i,j\le n}\frac{\partial^2}{\partial x_i\partial x_j}
\bigl(P(x,t)W(\Delta x,dt;x,t)\bigr)\Delta x_i\Delta x_j\,d\Delta x\\
&=\frac12\sum_{1\le i,j\le n}\frac{\partial^2}{\partial x_i\partial x_j}
\left[P(x,t)\int_{\Delta x\in\mathbb R^n}
\Delta x_i\Delta x_jW(\Delta x,dt;x,t)d\Delta x\right]\\
&=\frac12\sum_{1\le i,j\le n}\frac{\partial^2}{\partial x_i\partial x_j}
\left[P(x,t)\langle\Delta x_i\Delta x_j\rangle_{(x,t)}\right]\\
&=\frac12\sum_{1\le i,j\le n}\frac{\partial^2}{\partial x_i\partial x_j}
\left(P(x,t)\sum_{k=1}^mB_{ik}(x)B_{jk}(x)dt\right).
\end{aligned}
\]
代入（2.11），得到高维福克尔—普朗克方程
\[
\frac{\partial}{\partial t}P(x,t)
+\sum_{i=1}^n\frac{\partial}{\partial x_i}J_i(x,t)=0,
\tag{2.12}
\]
其中 \(J_i(x,t)\) 为概率流，定义为
\[
J_i(x,t)=f_i(x)P(x,t)
-\frac12\sum_{j=1}^n\frac{\partial}{\partial x_j}
\bigl(G_{ij}(x)P(x,t)\bigr),
\]
这里
\[
G_{ij}(x)=\sum_{k=1}^mB_{ik}(x)B_{jk}(x).
\]
求解（2.12）时只关心具有物理意义的解，即 \(P(x,t)\) 非负并满足归一化条件
\[
\int_{x\in\mathbb R^n}P(x,t)dx=1.
\tag{2.13}
\]
静态分布 \(P_{ss}(x)\) 由
\[
\sum_{i=1}^n\frac{\partial}{\partial x_i}J_i(x,t)=0
\tag{2.14}
\]
的解给出。

<!-- printed_page: 174; scan_page: 182; pdf_index_0: 181; image: page-182.jpg -->

其中 \(P_{ss}(x)\) 满足
\[
\int_{x\in\mathbb R^n}P_{ss}(x)dx=1,
\qquad P_{ss}(x)\ge0,\qquad \forall x\in\mathbb R^n.
\]
比较（2.10）和第 1 章描述生物化学系统的朗之万方程，可以看到，由化学朗之万方程得到的福克尔—普朗克方程，与 §1.5 中由化学主方程得到的福克尔—普朗克方程（1.47）一致。

推导福克尔—普朗克方程时，对概率密度函数近似到 Taylor 展开的第二项，也可以包含更高阶项。特别地，若包含所有项，就得到克雷默斯—穆瓦亚尔（Kramers–Moyal）展开。对于一维方程，其形式为[96]
\[
\frac{\partial P(x,t)}{\partial t}
=\sum_{\nu=1}^{\infty}\frac{(-1)^\nu}{\nu!}
\left(\frac{\partial}{\partial x}\right)^\nu(a_\nu(x)P),
\tag{2.15}
\]
其中
\[
a_\nu(x)=\langle(\Delta x)^\nu\rangle
:=\lim_{dt\to0}\frac1{dt}
\int_{\Delta x\in\mathbb R}(\Delta x)^\nu
W(\Delta x,dt;x,t)d\Delta x.
\]

<a id="tr-078"></a>

【待核：TR-078；printed_page=174；scan_page=182；pdf_index_0=181；image=page-182.jpg；location=精修注记／独立校验：FPE、概率流与 Kramers–Moyal 展开；reason=精修注记／独立校验：FPE、概率流与 Kramers–Moyal 展开；status=PARTIAL】

### 精修注记／独立校验：FPE、概率流与 Kramers–Moyal 展开

1. **扩散矩阵与二阶项。** 上述公式即
   \[
   G=BB^{\mathsf T},
   \]
   因而 \(G=G^{\mathsf T}\) 且 \(G\) 半正定。二阶项前有 \(\tfrac12\)，空间导数作用于整个 \(G_{ij}P\)，不能只作用于 \(P\)。
2. **概率守恒。** 连续方程采用 \(P_t+\nabla\cdot J=0\)。在无通量边界等适当条件下，总概率守恒；离散格式也应检验离散归一。必须同时检查 \(P\ge0\) 和 \(\int P=1\)，并明确边界是否存在概率流损失。
3. **静态不等于处处零流。** 静态条件只要求 \(\nabla\cdot J=0\)，不自动等价于每处 \(J=0\)。例如单位圆上的均匀密度配常数切向漂移，可有非零常数 \(J\) 而 \(\partial_xJ=0\)。
4. **随机积分解释须一致。** 若原始 SDE 是 Stratonovich 形式，接入这里的 Itô FPE 前必须先按（2.4）或（2.6）转换漂移，否则 FPE 漂移项会出错。
5. **Kramers–Moyal 展开与截断。** 式（2.15）的 \((-1)^\nu/\nu!\)、导数阶数和矩定义须一致。对适当正则的 Itô 扩散过程，二阶 FPE 是精确前向方程；对原始跳跃过程，二阶形式一般是 Kramers–Moyal 展开的截断近似。推导中交换极限、积分和微分需要相应正则条件。
6. 转移核 \(W(\Delta x,dt;x,t)\) 不要与 Wiener 过程 \(W_t\) 混淆。书 171 页把密度定义写成 \(P(x,t)dxdt\) 并配一个时间区间；固定时刻的常用概率密度解释通常写为 \(P(x,t)dx\)，这里保留原书表达并标明这一差异。

## §2.4　随机微分方程数值方法

### 2.4.1　1.0 阶差分格式

随机微分方程的数值计算方法与常微分方程类似，可以使用差分法。但因为 \(dW_t\) 只相当于 \((dt)^{1/2}\) 量阶的小量，要得到同样精度，随机部分需要更高阶处理。下面给出原书所称的一阶格式。

考虑随机微分方程组
\[
dX_t^j=a^j(X_t,t)dt+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k,
\qquad j=1,\ldots,n,
\tag{2.16}
\]
其中 \(X=(X^1,\ldots,X^n)\)，\(W_t^k\) 表示第 \(k\) 个维纳过程在时刻 \(t\) 的值。为从 \(X_t\) 求解 \(X_{t+\Delta t}\)，在 \(t\) 附近作 Taylor 展开。为得到关于 \(\Delta t\) 的一阶近似，需要展开到随机项的二阶：
\[
X_{t+\Delta t}^j=X_t^j
+\frac{\partial X_t^j}{\partial t}\Delta t
+\sum_{k=1}^m\frac{\partial X_t^j}{\partial W_t^k}\Delta W_t^k
+\frac12\sum_{k,l=1}^m
\frac{\partial^2X_t^j}{\partial W_t^k\partial W_t^l}
\Delta W_t^k\Delta W_t^l+o(\Delta t).
\]
原书随后写：因为 \(\Delta W_t^k\) 和 \(\Delta W_t^l\) 独立，有
\[
\Delta W_t^k\Delta W_t^l
=\delta_{k,l}(\Delta W_t^k)^2+o(\Delta t),
\]
因此近似到一阶，有
\[
X_{t+\Delta t}^j=X_t^j
+\frac{\partial X_t^j}{\partial t}\Delta t
+\sum_{k=1}^m\frac{\partial X_t^j}{\partial W_t^k}\Delta W_t^k
+\frac12\sum_{k=1}^m\frac{\partial^2X_t^j}{\partial(W_t^k)^2}
(\Delta W_t^k)^2.
\tag{2.17}
\]
为得到 \(\partial X_t^j/\partial t\) 和 \(\partial X_t^j/\partial W_t^k\)，考虑微分展开式
\[
X_{t+dt}^j=X_t^j+\frac{\partial X_t^j}{\partial t}dt
+\sum_{k=1}^m\frac{\partial X_t^j}{\partial W_t^k}dW_t^k
+\frac12\sum_{k,l=1}^m
\frac{\partial^2X_t^j}{\partial W_t^k\partial W_t^l}dW_t^kdW_t^l.
\]

<!-- printed_page: 175; scan_page: 183; pdf_index_0: 182; image: page-183.jpg -->

原书继续写：因为微分 \(dW_t^kdW_t^l\) 等价于 \(\delta_{k,l}dt\)，所以
\[
dX_t^j=X_{t+dt}^j-X_t^j
=\left[\frac{\partial X_t^j}{\partial t}
+\frac12\sum_{k=1}^m\frac{\partial^2X_t^j}{\partial(W_t^k)^2}\right]dt
+\sum_{k=1}^m\frac{\partial X_t^j}{\partial W_t^k}dW_t^k.
\]
与（2.16）比较，得到
\[
\frac{\partial X_t^j}{\partial t}
=a^j(X_t,t)-\frac12\sum_{k=1}^m\frac{\partial^2X_t^j}{\partial(W_t^k)^2},
\qquad
\frac{\partial X_t^j}{\partial W_t^k}=b_k^j(X_t,t),
\]
并且
\[
\frac{\partial^2X_t^j}{\partial(W_t^k)^2}
=\frac{\partial b_k^j(X_t,t)}{\partial W_t^k}
=\sum_{l=1}^n\frac{\partial b_k^j(X_t,t)}{\partial X_t^l}
\frac{\partial X_t^l}{\partial W_t^k}
=\sum_{l=1}^n\frac{\partial b_k^j(X_t,t)}{\partial X_t^l}b_k^l(X_t,t).
\]
代入（2.17），得到原书所称的 1.0 阶差分格式[58]：
\[
\begin{aligned}
X_{t_{i+1}}^j={}&X_{t_i}^j+a^j(X_{t_i},t_i)\Delta t
+\sum_{k=1}^m b_k^j(X_{t_i},t_i)\Delta W_{t_i}^k\\
&+\frac12\sum_{k=1}^m\sum_{l=1}^n
 b_k^l(X_{t_i},t_i)
 \frac{\partial b_k^j}{\partial X_t^l}(X_{t_i},t_i)
 \left((\Delta W_{t_i}^k)^2-\Delta t\right).
\end{aligned}
\tag{2.18}
\]
这里
\[
\Delta t=t_{i+1}-t_i,
\qquad
\Delta W_{t_i}^k=W_{t_{i+1}}^k-W_{t_i}^k.
\]

还可以用差分代替 \(\partial b_k^j/\partial X_t^l\)。定义
\[
Y_{t_i,k}=(Y_{t_i,k}^1,\ldots,Y_{t_i,k}^n),
\]
使
\[
Y_{t_i,k}^l=X_{t_i}^l+b_k^l(X_{t_i},t_i)
\left((\Delta W_{t_i}^k)^2-\Delta t\right).
\]
则近似到一阶，有
\[
b_k^j(Y_{t_i,k},t_i)-b_k^j(X_{t_i},t_i)
=\sum_{l=1}^n\frac{\partial b_k^j}{\partial X_t^l}(X_{t_i},t_i)
 b_k^l(X_{t_i},t_i)\left((\Delta W_{t_i}^k)^2-\Delta t\right).
\]
因此得到无导数算法：
\[
Y_{t_i,k}^l=X_{t_i}^l+b_k^l(X_{t_i},t_i)
\left((\Delta W_{t_i}^k)^2-\Delta t\right),
\tag{2.19}
\]
\[
\begin{aligned}
X_{t_{i+1}}^j={}&X_{t_i}^j+a^j(X_{t_i},t_i)\Delta t
+\sum_{k=1}^m b_k^j(X_{t_i},t_i)\Delta W_{t_i}^k\\
&+\frac12\sum_{k=1}^m
\left[b_k^j(Y_{t_i,k},t_i)-b_k^j(X_{t_i},t_i)\right].
\end{aligned}
\tag{2.20}
\]

<a id="tr-079"></a>

【待核：TR-079；printed_page=175；scan_page=183；pdf_index_0=182；image=page-183.jpg；location=式（2.18）—（2.20）多噪声格式；reason=式（2.18）—（2.20）多噪声格式；status=PARTIAL】

### 精修注记／独立校验：多噪声格式与收敛含义

1. **原书没有区分强、弱收敛阶。** “1.0 阶”只能作为原书称谓保留，不能自动扩张为强一阶或弱一阶结论。实现时必须另行声明噪声结构、积分解释和收敛检验类型。
2. **独立增量的交叉积不能在路径上随意略去。** 交叉项均值为零，不等于每条路径上的交叉迭代积分为零。最小反例为
   \[
   dX=dW_1,\qquad dY=X\,dW_2,\qquad X(0)=Y(0)=0.
   \]
   精确单步为
   \[
   Y_h=\int_0^hW_1(s)dW_2(s),
   \qquad \operatorname{Var}(Y_h)=\frac{h^2}{2},
   \]
   而只保留对角修正的步骤给出零。累积到固定 \(T\) 时，独立局部遗漏项的总方差为 \(Th/2\)，故此例 RMS 误差仅为 \(O(\sqrt h)\)。因此原推导不能解释为一般多噪声系统的强一阶 Milstein 格式。
3. 式（2.18）中的 \(\Delta W^k\) 必须是均值零、方差 \(\Delta t\) 的高斯增量。冻结系数时，\((\Delta W^k)^2-\Delta t\) 的均值为零；修正项的 \(\tfrac12\) 和减去的 \(\Delta t\) 均不可省略。
4. 当 \(b\) 与状态无关时，修正项为零，格式回归 Euler–Maruyama；无噪声时回归显式 Euler。导数形式与无导数形式应在相同步长、相同随机路径下比较小步长展开，辅助状态 \(Y_{t_i,k}\) 必须与同一个 \(\Delta W^k\) 和时间格点配套。
5. 状态非负性或概率保持不是该格式的自动性质，必须单独测试；一般多噪声强一阶性需要额外的迭代积分项。

### 2.4.2　玛尔萨利亚随机数发生器

上面的算法需要在每一步产生随机数
\[
\Delta W_{t_i}^k=W_{t_{i+1}}^k-W_{t_i}^k.
\]
因此，由上述算法得到的过程是随机过程。产生 \(\Delta W_{t_i}^k\) 时，不需要先产生维纳过程 \(W_t^k\) 再求差分，而可以直接通过随机数发生器产生这些增量。以下省略上标 \(k\)。原书把增量分布写成
\[
\Delta W_{t_i}\sim N(0,\sqrt{\Delta t}).
\]
在每一时刻 \(t\)，令 \(f_1,f_2\) 分别表示 \((0,\)

<!-- printed_page: 176; scan_page: 184; pdf_index_0: 183; image: page-184.jpg -->

\(1)\) 区间上独立均匀分布的随机数，即合读为 \(f_1,f_2\) 是 \((0,1)\) 上独立均匀随机数。原书给出
\[
s=\sqrt{-\log(f_1)}\cos(2\pi f_2),
\]
并称 \(s\) 满足标准正态分布 \(N(0,1)\)。因此只需令
\[
\Delta W_{t_i}=\sqrt{\Delta t}\,s
=\sqrt{\Delta t}\sqrt{-\log(f_1)}\cos(2\pi f_2).
\]

产生 \((0,1)\) 区间均匀分布的方法很多。这里介绍玛尔萨利亚（Marsaglia）随机数发生器[71]，或参见文献[59]第 408 页。

玛尔萨利亚随机数发生器是两个随机数发生器的组合，原书称其周期为 \(2^{144}\)。首先定义 \([0,1]\) 区间内实数的二元运算
\[
x\cdot y=
\begin{cases}
x-y,&x>y,\\
x-y+1,&x<y.
\end{cases}
\]
第一个随机数发生器产生数列 \(\{x_n\}\)，其中
\[
x_n=x_{n-r}\cdot x_{n-s}.
\]
这里 \(r,s\) 为给定正整数，通过调整 \(r,s\) 可调整序列周期。在玛尔萨利亚算法中取
\[
r=97,\qquad s=33.
\]
因此算法需要保存 97 个数值；给定初值 \(x_i\)（\(i=-96,\ldots,0\)），即可产生随机数序列。

然后定义另一个二元运算
\[
c\circ d=
\begin{cases}
c-d,&c\ge d,\\
c-d+\dfrac{16777213}{16777216},&c<d.
\end{cases}
\]
通过递推
\[
c_n=c_{n-1}\circ\frac{7654321}{16777216}
\]
产生第二个序列 \(\{c_n\}\)。产生两个序列后，由
\[
U_n=x_n\circ c_n
\]
把两个随机序列组合成新的随机数列 \(\{U_n\}\)。原书称 \(\{U_n\}\) 就是所要求的均匀分布随机数。算法共需 98 个随机数作为种子，这些种子可由普通（伪）随机数发生器产生。

**原书算法步骤**：

1. 由 `rand()` 产生随机数 \(x_i\)（\(i=-96,\ldots,0\)）和 \(c_0\)，令 \(n=1\)；
2. 令
   \[
   x_n=x_{n-97}\cdot x_{n-33},
   \qquad
   c_n=c_{n-1}\circ\frac{7654321}{16777216};
   \]
3. 令 \(U_n=x_n\circ c_n\)，并输出 \(U_n\)；
4. 令
   \[
   x_i=x_{i+1}\quad(i=-96,\ldots,0),
   \qquad c_0=c_1,
   \]
   再令 \(n=n+1\)，转到第（2）步。

原书最后称，所得序列 \(\{U_n\}\) 是区间 \([0,1]\) 内均匀分布的随机数。

<a id="tr-080"></a>

【待核：TR-080；printed_page=176；scan_page=184；pdf_index_0=183；image=page-184.jpg；location=精修注记／独立校验：Box–Muller、Brownian 增量与 Marsaglia 发生器；reason=精修注记／独立校验：Box–Muller、Brownian 增量与 Marsaglia 发生器；status=PARTIAL】

### 精修注记／独立校验：Box–Muller、Brownian 增量与 Marsaglia 发生器

1. **原书正态变换漏了因子 2。** 原式
   \[
   s_{\mathrm{book}}=\sqrt{-\ln f_1}\cos(2\pi f_2)
   \]
   的方差为 \(1/2\)，不是标准正态。因为
   \[
   \mathbb E[-\ln U]=1,
   \qquad
   \mathbb E[\cos^2(2\pi V)]=\frac12.
   \]
   常用 Box–Muller 校正形式为
   \[
   s_{\mathrm{checked}}=\sqrt{-2\ln f_1}\cos(2\pi f_2),
   \qquad
   \Delta W=\sqrt{\Delta t}\,s_{\mathrm{checked}}.
   \]
   校正式与原式必须分开保存。
2. 取 \(\Delta t=1/4\) 时，原书少因子 2 的版本给出增量方差 \(1/8\)，正确版本给出 \(1/4\)。只检查零均值无法发现该错误；大样本检验须同时检查正态数均值近 \(0\)、方差近 \(1\)，以及 \(\Delta W\) 均值近 \(0\)、方差近 \(\Delta t\)。
3. 原书 \(N(0,\sqrt{\Delta t})\) 的第二参数实际指标准差；若接口采用方差参数化，应写 \(N(0,\Delta t)\)。无论采用哪种记法，\(\Delta W\) 的方差必须是 \(\Delta t\)。
4. 为使对数有限，应取 \(0<f_1\le1\)（实际 Box–Muller 通常如此处理），避免 \(f_1=0\) 导致对数发散；\(f_2\) 为独立均匀数，\(\Delta t>0\)。
5. **第一种二元运算没有定义 \(x=y\) 的分支。** 实现时必须显式补充约定，不能产生未定义行为。两种运算 `\cdot` 与 `\circ` 不可混用。递推还需 97 个 \(x\) 初值和一个 \(c_0\)，合计 98 个种子值。
6. 应测试均匀输出范围、序列递推、固定种子可复现性及不同流的独立性。原书声称的周期 \(2^{144}\) 在此只作算法资料记录，不重新证明；周期长也不能替代统计质量测试，更不意味着适用于所有科学计算用途。
---

# 提取记录
### 结构化覆盖统计

```yaml
source_file: working/lei_full/appendix_ab.md
registry: transcription_issues.json
printed_page_range: "158-176"
scan_page_range: "166-184"
pdf_index_0_range: "165-183"
printed_page_count: 19
page_marker_count: 19
numbered_formula_count: 43
figure_count: 1
table_count: 0
exercise_count: 0
issue_count: 11
independent_visual_review: PARTIAL_1_OF_11
text_structure_status: VERIFIED
```

- **分配范围**：附录 A，书 158—167 页，对应 `page-166.jpg`—`page-175.jpg`；附录 B，书 168—176 页，对应 `page-176.jpg`—`page-184.jpg`。
- **实际覆盖**：上述 19 页均已逐页读取并转录，其中附录 A 10 页、附录 B 9 页；每个印刷页均有独立页码标记。
- **公式覆盖**：附录 A 式（1.1）—（1.23）、附录 B 式（2.1）—（2.20）均已保留，并提取未编号公式、定义、四个定理及证明、FPE 推导、数值格式推导和 Marsaglia 算法。
- **图表与习题**：图 1.1 的编号、标题、坐标轴、分界曲线和区域标注已记录；分配范围内无表格、无习题。
- **无法辨认位置**：无。原书中的数学或排印疑点均已在相应位置单列，未静默改写原式。
- **主要待核事项**：Floquet 稳定判据、平面不稳定结点／焦点条件与频率称谓、定理 1 的严格比较条件、定理 3 的上下解前提、定理 4 的端点严格不等式、高维 Itô 公式随机项、多噪声交叉项、Box–Muller 因子 2，以及 Marsaglia 第一种运算的等号分支。以上属于原书内容的后续数学复核事项，不是未读页或扫描辨识缺口。
