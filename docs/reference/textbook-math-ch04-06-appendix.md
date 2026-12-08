# 雷锦志《系统生物学：建模、分析、模拟》第 4—6 章及附录 A/B：AIVC 可组装约束整理

## 0. 读法与使用约定

- 本文只整理指定章节，公式以扫描页为准；“可派生接口”是面向 AIVC 的组件契约建议，不是原书代码。
- 页码标为“书页 / PDF 索引”。**1 基 PDF 页＝书页＋8；0 基 PDF 索引＝书页＋7；图像文件编号＝书页＋8**。例如书 98 页对应阅读器 PDF 第 106 页、0 基索引 105 和 `page-106.jpg`。为保留逐项转录记录，后文“/ PDF n”中的数字均指 **0 基 PDF 索引**；阅读器页码需加 1。
- 每个主题分为：位置、公式、符号与定义域、假设、可派生接口、必须验证的不变量。接口只规定输入、输出和可检查性质，不指定某种编程语言。
- **原书疑点**均显式标出。原文公式与“实现校验建议”分开陈述，不将修正静默冒充为原文。
- 原书未在附录 A 给出 Euler 或 Runge–Kutta 格式，本文不补写。附录 B 的“1.0 阶”是原书称谓；原书没有明确区分强、弱收敛阶，不能擅自扩张其结论。
- 浓度、细胞数、门控概率和概率密度的非负性，与某个数值格式是否自动保持非负，是两个不同问题；后者必须通过时间步、格式或投影策略另行验证。

> **记号说明（进入库 API 前必须映射）**：本文保留教材原符号。**第 1—3 章摘要与本文件的 `B`/`G` 约定相反**：本文件附录 B 用 `B` 表示噪声振幅、`G=BB^T` 表示二次变差，而第 1—3 章摘要用 `B` 表示二次变差/扩散矩阵；按[约束系统 §0.4](../design/constraint-system.md#04-实现权威记号与测度契约)，注册符号为噪声振幅 `G`、二次变差 `D_qv=GG^T`，两者都必须在映射后使用。本文的 `X`/`T` 在空间章节指坐标、在门控章节 `T` 指温度或周期，进入实现前必须分别映射为空间坐标与 `t_phys`；`S` 在个别例题中是干细胞数或轴突周长，不是计量矩阵。原式、修正与接口建议分列，不互相覆盖。

---

# 第 4 章 反应扩散方程与形态发生素

<a id="source-b-4-1"></a>

## 4.1 守恒律、通量与反应扩散方程

**位置**：4.1 节，书 98—100 页 / PDF 105—107 页。

**公式**：一维区间 `[x_a,x_b]` 的积分守恒律与局部形式为

\[
\frac{d}{dt}\int_{x_a}^{x_b}c(x,t)\,dx
=J(x_a,t)-J(x_b,t)+\int_{x_a}^{x_b}f(x,t,c)\,dx,
\qquad
\frac{\partial c}{\partial t}+\frac{\partial J}{\partial x}=f.
\]

扩散、对流及二者联合分别为

\[
J=-D c_x,\qquad c_t-\partial_x(Dc_x)=f;
\]
\[
J=vc,\qquad c_t+(vc)_x=f;
\]
\[
J=vc-Dc_x,\qquad c_t+\partial_x(vc-Dc_x)=f.
\]

高维形式为

\[
c_t+\nabla\cdot J=f,\qquad J=-D\nabla c,
\qquad c_t-\nabla\cdot(D\nabla c)=f.
\]

当 `D` 为常标量（或单位阵的常倍数）时，扩散项才可简写为 `D\Delta c`；`\nabla\cdot(D\nabla c)` 本身也适用于矩阵扩散张量。

**符号与定义域**：`c` 为浓度或密度；`J` 为通量；`D\ge0` 为标量扩散系数或对称半正定扩散张量；`v` 为对流速度；`f` 为单位体积净产生率，产生为正、消耗为负。

**假设**：介质连续，可用连续场描述；通量方向与坐标正方向一致；反应项不另藏入通量；积分守恒式中的边界流入符号由左端减右端体现。

**可派生接口**：

- `flux(c, grad_c, params) -> J`：分别实现扩散、对流、联合通量。
- `reaction_source(x, t, c, params) -> f`。
- `conservation_rhs(c, flux_field, source) -> dc_dt`：统一返回散度形式。
- `integrated_budget(c, J, f, region) -> (dM_dt, boundary_flux, source_integral)`。

**必须验证的不变量**：

1. 无源、封闭边界时总量守恒；任意子区间的收支与边界通量一致。
2. `D=0,v=0,f=0` 时 `c_t=0`；常数场的纯扩散通量为零。
3. 离散散度与离散通量必须望远镜相消，不能分别采用互不兼容的差分约定。
4. 量纲一致：`D` 为长度²/时间，`v` 为长度/时间；高维矩阵扩散不得误写成标量拉普拉斯。回归例 \(D=\operatorname{diag}(2,1),c=x^2-y^2\) 时 \(\nabla\cdot(D\nabla c)=2\) 而 \(\Delta c=0\)。

<a id="source-b-4-2"></a>

## 4.2 边界条件与一维半离散例

**位置**：4.1 节，书 100—102 页 / PDF 107—109 页，式（4.14）附近。

**公式**：三类边界条件为

\[
c(x_a,t)=g(t) \quad \text{（Dirichlet）},
\]
\[
-Dc_x(x_a,t)=g(t) \quad \text{（Neumann）},
\]
\[
-Dc_x(x_a,t)=g(t)-\alpha c(x_a,t) \quad \text{（Robin）}.
\]

原书数值例写为

\[
c_t=D c_{xx}-f(c),\qquad 0<x<1,
\]
\[
c(x,0)=0,\qquad c(1,t)=0,
\]

源端扫描件印为

\[
\frac{\partial c}{\partial t}(0,t)=-f(c(0,t))+v.
\]

**这是时间导数，不是空间导数。** 半离散形式相应为

\[
\dot c_0=-f(c_0)+v,
\]
\[
\dot c_i=\frac{D}{\Delta x^2}(c_{i+1}-2c_i+c_{i-1})-f(c_i),
\qquad c_n=0.
\]

**符号与定义域**：网格 `x_i=i\Delta x`，`i=0,\ldots,n`，`\Delta x=1/n`；`c_i(t)\approx c(x_i,t)`；源端 `v` 是原式中的外加输入项。`\alpha` 的量纲须与 Robin 式匹配。

**假设**：二阶中心差分逼近内部扩散；右端 Dirichlet 节点直接固定；源端是动态节点而非固定浓度节点。原书只说显式格式条件稳定、时间步应小，**未给出具体 CFL 数**。

**可派生接口**：

- `boundary_operator(kind, params) -> boundary_residual`。
- `reaction_diffusion_semidiscrete(c, D, dx, source_params) -> dc_dt`。
- `source_node_rhs(c0, f, v) -> dc0_dt`。
- `explicit_step(c, dt, rhs) -> c_next`，由调用方提供稳定性时间步控制。

**必须验证的不变量**：

1. 右端始终满足 `c_n=0`，初始条件与各节点初值一致。
2. 源端不得被误装成 Neumann 条件 `-Dc_x(0,t)=...`；若拟改边界类型，必须另建模型版本。
3. 网格加密时检验空间收敛；显式积分另检验稳定时间步，不能声称原书给了固定 CFL 常数。
4. 若 `f` 与 `v` 的物理含义要求非负，应检查离散解是否出现非物理负值。

## 4.3 形态发生素公共设定与模型 A

**位置**：4.2—4.3 节，书 103—108 页 / PDF 110—115 页。

**公式**：空间为 `0\le X\le X_{\max}`，例中取 `X_{\max}=100\,\mu m`。`L,R,LR` 分别表示配体、游离受体和复合物，且

\[
R_{\rm tot}=R+LR=\text{常数},\qquad R=R_{\rm tot}-LR.
\]

模型 A 为

\[
L_T=D L_{XX}-k_{\rm on}L(R_{\rm tot}-LR)+k_{\rm off}LR,
\]
\[
LR_T=k_{\rm on}L(R_{\rm tot}-LR)-k_{\rm off}LR.
\]

源端满足

\[
L_T=-k_{\rm on}L(R_{\rm tot}-LR)+k_{\rm off}LR+v,
\]

远端 `L(X_{\max},T)=0`；通常初值为 `L=LR=0`。

**符号与定义域**：`D\ge0`；结合、解离速率分别为 `k_{\rm on},k_{\rm off}`；`v\ge0` 为源端产生；`0\le LR\le R_{\rm tot}`，`L\ge0`。大写 `X,T` 是该模型的空间、时间坐标。

**假设**：配体扩散而复合物不扩散；受体总量固定；没有复合物降解；远端清除配体；结合服从质量作用律。

**可派生接口**：

- `model_a_rhs(t, state, grid, params) -> (dL_dt,dLR_dt)`。
- `receptor_free(LR, R_tot) -> R`，并检查定义域。
- `source_boundary_model_a(state, v, params) -> derivative`。
- `long_time_gradient(state) -> gradient_metrics`，只作诊断，不预设存在有意义梯度。

**必须验证的不变量**：

1. 每个空间点均有 `R+LR=R_{\rm tot}`，`0\le LR\le R_{\rm tot}`。
2. 无降解时总配体—复合物收支只能由源输入、扩散边界和远端清除改变。
3. 原书结论是长期受体趋于饱和，不能维持可区分位置的稳定信号梯度；不得把“任意时刻单调”冒充为该模型的稳态性质。

## 4.4 模型 B：复合物降解、稳态边值问题与无量纲化

**位置**：4.4 节，书 108—111 页 / PDF 115—118 页。

**公式**：模型 B 将模型 A 的复合物方程改为

\[
LR_T=k_{\rm on}L(R_{\rm tot}-LR)-k_{\rm off}LR-k_{\rm deg}LR.
\]

稳态满足

\[
D L_{XX}-k_{\rm deg}LR=0,
\qquad
LR=R_{\rm tot}\frac{L}{L+k_m},
\qquad
k_m=\frac{k_{\rm off}+k_{\rm deg}}{k_{\rm on}},
\]

以及

\[
LR(0)=\frac{v}{k_{\rm deg}},\qquad L(X_{\max})=0.
\]

引入

\[
a=L/k_m,\qquad b=LR/R_{\rm tot},\qquad x=X/X_{\max},
\]
\[
\psi=\frac{k_{\rm deg}X_{\max}^2}{D}\frac{R_{\rm tot}}{k_m},
\qquad
\beta=\frac{v}{R_{\rm tot}k_{\rm deg}},
\]

得到

\[
a''-\psi\frac{a}{1+a}=0,
\qquad
a(0)=\frac{\beta}{1-\beta},\qquad a(1)=0,
\qquad b=\frac{a}{1+a}.
\]

**符号与定义域**：`a\ge0`，`0\le b<1`，`x\in[0,1]`，`\psi\ge0`；正常有限源端稳态要求 `\beta<1`。`\beta=1` 时源端关系要求 `b(0)=1`，上述 `a(0)` 表达式不再有限。

**假设**：复合物降解提供持续汇；稳态结合关系可消去游离受体；区域尺度和边界条件固定；无量纲化不改变边界位置。

**可派生接口**：

- `model_b_rhs(...)`、`model_b_steady_residual(a, psi) -> residual`。
- `nondimensionalize_model_b(params) -> (psi,beta)`。
- `occupancy(a) -> a/(1+a)` 与 `ligand_from_occupancy(b) -> b/(1-b)`。
- `solve_model_b_bvp(psi,beta) -> (a,b)`，输入域必须拒绝无定义的 `\beta\ge1` 分支或另行处理极限。

**必须验证的不变量**：

1. `a(0)=\beta/(1-\beta)`、`a(1)=0`，且 `b(0)=\beta`。
2. `k_m` 必须含 `k_{\rm off}+k_{\rm deg}`，不能误用模型 A 的解离平衡常数。
3. `\psi,\beta` 必须无量纲；`a,b,x` 均无量纲。
4. 回到有量纲变量后满足原稳态方程、源端降解平衡和远端清除条件。

<a id="source-b-4-5"></a>

## 4.5 模型 B：积分、近似解、上下解与突变模拟

**位置**：4.4 节，书 111—114 页 / PDF 118—121 页。

**公式**：定义

\[
F(a)=a-\ln(1+a),
\]

则单调下降解的一阶积分按原书写为

\[
a'=-\sqrt{a'(0)^2+2\psi\big(F(a)-F(a_0)\big)},
\qquad a_0=\frac{\beta}{1-\beta}.
\]

高产率 `\beta\approx1` 时，原书给出

\[
a\approx\frac{\beta}{1-\beta}(1-x)-\frac12\psi x(1-x),
\qquad
b\approx\frac{\beta(1-x)}{1-\beta x},
\]

并指出大片区域接近饱和。低产率 `\beta\ll1` 时，

\[
a\approx\beta\frac{\sinh(\sqrt\psi(1-x))}{\sinh\sqrt\psi},
\qquad b=\frac{a}{1+a}\approx a.
\]

上下解为

\[
\underline a=\frac{\beta}{1-\beta}
\frac{\sinh(\sqrt\psi(1-x))}{\sinh\sqrt\psi},
\qquad
\bar a=\frac{\beta}{1-\beta}(1-x),
\qquad
\underline a\le a\le\bar a.
\]

突变模拟以 `f(X)k_{\rm deg}` 替代均匀降解率，突变区 `f=0.1`，其余区域 `f=1`；可出现“阴影区”，模型 B 对产率鲁棒性不足。

**原书疑点**：书 112 页出现一行 `b(x)/b(1)=\sinh(\sqrt\psi(1-x))`，但边界给出 `b(1)=0`，该式无法成立，疑似排版或推导错误；不得纳入接口。

**符号与定义域**：根号内表达式必须非负；`a_0` 同前；`f(X)>0` 为空间相关降解倍率。高产率、低产率式均为近似，不是全参数域恒等式。

**假设**：求积分时取 `a'\le0` 分支；上下解依赖本节边值结构；突变只改变降解率，其他参数保持书中设定。

**可派生接口**：

- `first_integral_slope(a, slope0, psi, a0) -> a_prime`。
- `model_b_asymptotic(psi,beta,regime) -> approximation`，`regime` 必须显式为高或低产率。
- `model_b_bounds(psi,beta,x) -> (lower,upper)`。
- `spatial_degradation(x, wild_type=1, mutant=0.1) -> f(x)`。
- `gradient_score(a_or_b) -> scalar`，仅用于软评价。

**必须验证的不变量**：

1. 所有精确或近似候选解均须代回 ODE 和两端边界，不能仅凭图形相似验收。
2. 数值解应落在上下解之间；`b=a/(1+a)` 将上下界单调映射到占有率的相应上下界。
3. 不使用上述含 `b(1)=0` 的可疑比值式。
4. “阴影区”、产率敏感性和梯度长度是该模型/参数下的结论，只能作特定系统约束或软指标。

<a id="source-b-4-6"></a>

## 4.6 模型 C：配体不扩散、复合物扩散

**位置**：4.5 节，书 114—116 页 / PDF 121—123 页。

**公式**：

\[
L_T=-k_{\rm on}L(R_{\rm tot}-LR)+k_{\rm off}LR,
\]
\[
LR_T=D LR_{XX}+k_{\rm on}L(R_{\rm tot}-LR)-k_{\rm off}LR-k_{\rm deg}LR.
\]

源端为相应的两个时间 ODE，其中 `L` 方程增加 `+v`；远端 `LR(X_{\max},T)=0`。稳态可化为

\[
D LR_{XX}-k_{\rm deg}LR=0,
\qquad LR(0)=v/k_{\rm deg},
\qquad LR(X_{\max})=0.
\]

原书式（4.45）扫描件印为

\[
LR=\frac{v}{k_{\rm deg}}
\frac{\sinh\!\left(\sqrt{k_{\rm deg}/D}(X_{\max}-X)\right)}
{\sinh\!\sqrt{k_{\rm deg}/D}}.
\]

**原书疑点**：上式分母按扫描件缺少 `X_{\max}`，量纲不一致。满足上述两端边界的常规形式应在分母写成 `\sinh(\sqrt{k_{\rm deg}/D}\,X_{\max})`。这是实现校验建议，不得声称为原书原式。

**符号与定义域**：`L\ge0`，`0\le LR\le R_{\rm tot}`，`D>0`，`k_{\rm deg}>0`；`X\in[0,X_{\max}]`。指数衰减长度由 `\sqrt{D/k_{\rm deg}}` 给出。

**假设**：配体不空间扩散，复合物可扩散并降解；源端持续产生；稳态反应关系与空间二阶方程同时成立。

**可派生接口**：

- `model_c_rhs(...)`。
- `model_c_steady_ode(LR, params) -> residual`。
- `model_c_book_eq_4_45(X, params) -> LR_book`，仅用于追溯原文。
- `model_c_boundary_checked_solution(X, params) -> LR_checked`，单独标明采用量纲一致的分母。

**必须验证的不变量**：

1. 任一实现解必须同时通过 `LR(0)=v/k_{\rm deg}` 和 `LR(X_{\max})=0`。
2. 验证 `LR_XX=(k_{\rm deg}/D)LR`、参数单位和正性。
3. 受体总量约束仍逐点成立；不能因为交换了扩散对象而沿用模型 B 的配体边值问题。校正式还须通过 \(k=\sqrt{k_{\rm deg}/D}\to0\) 的直线极限，以及 \(k=1,X_{\max}=2,v/k_{\rm deg}=1\) 的非单位区间端点测试；不得用末端零值作归一化分母。

---

# 第 5 章 造血系统模型与周期性白细胞减少症

<a id="source-b-5-1"></a>

## 5.1 年龄结构模型到时滞微分方程

**位置**：5.1 节，书 120—123 页 / PDF 127—130 页。

**公式**：增殖细胞年龄结构满足

\[
P_t+P_a=-\gamma P,
\qquad P(t,0)=\beta N,
\qquad P(0,a)=g(a),
\]

其中

\[
N'=2P(t,\tau)-(\beta+\kappa)N,
\qquad P(t)=\int_0^\tau P(t,a)\,da.
\]

沿特征线，对边界流入 \(h(t)=P(t,0)=\beta N(t)\) 与初值 \(g\) 有完整两支
\[
P(t,a)=
\begin{cases}
e^{-\gamma a}h(t-a),&t\ge a,\\
e^{-\gamma t}g(a-t),&t<a.
\end{cases}
\]
两支在 \(t=a\) 相接需要相容条件 \(h(0)=g(0)\)。并且
\[
P'=\beta N-\gamma P-P(t,\tau).
\]

以及

\[
P(t,\tau)=
\begin{cases}
g(\tau-t)e^{-\gamma t},&0<t\le\tau,\\
\beta N(t-\tau)e^{-\gamma\tau},&t>\tau.
\end{cases}
\]

因此 `t>\tau` 时

\[
P'=-\gamma P+\beta N-e^{-\gamma\tau}\beta N_\tau,
\qquad
N'=-(\beta+\kappa)N+2e^{-\gamma\tau}\beta N_\tau,
\]

其中 `N_\tau(t)=N(t-\tau)`；早段需相应替换为 `g(\tau-t)e^{-\gamma t}`。初值关系为

\[
P(0)=\int_0^\tau g(a)\,da,
\qquad g(0)=\beta N(0).
\]
仅当 \(\beta>0\) 时可写 \(N(0)=g(0)/\beta\)；若 \(\beta=0\)，相容条件只要求 \(g(0)=0\)，不能据此恢复 \(N(0)\)。

**符号与定义域**：`P(t,a)` 为年龄密度，`P(t)` 为增殖细胞总数，`N(t)` 为非增殖/成熟细胞数；`\tau>0` 为增殖时滞；`\gamma\ge0` 为增殖期死亡率；`\kappa\ge0` 为 `N` 的清除率；`\beta\ge0` 为进入增殖的速率。历史函数 `g` 必须定义在相应年龄区间。

**假设**：固定成熟时间、指数生存、离开增殖期时产生两个 `N` 细胞；连续细胞数近似；早段由初始年龄分布而非延迟反馈决定。

**可派生接口**：

- `age_to_dde_history(g, beta, gamma, tau) -> history`。
- `exiting_cohort(t, g, history_N, params) -> P_at_tau`，显式切换早/晚段。
- `hematopoiesis_dde_rhs(t, state, history, params) -> (dP_dt,dN_dt)`。
- `initial_state_from_g(g,beta) -> (P0,N0)`。

**必须验证的不变量**：

1. 早晚两段在 `t=\tau` 的历史解释一致，不能重复或遗漏一个成熟 cohort。
2. 非负历史和参数下，细胞数保持非负；无死亡、无清除且有闭合循环时，倍殖因子必须为 2。
3. 延迟项含生存因子 `e^{-\gamma\tau}`；早段是 `e^{-\gamma t}`，二者不可混用。
4. `P(0)` 是年龄密度积分，边界与初值满足 `g(0)=\beta N(0)`；`\beta=0` 时返回不可由该关系确定 `N(0)`，不得除零或伪造唯一初值。

<a id="source-b-5-2"></a>

## 5.2 配体—受体反馈、平衡关系与参数先验

**位置**：5.1 节，书 123—128 页 / PDF 130—135 页。

**公式**：由

\[
R+nL\rightleftharpoons L_nR,
\qquad [R][L]^n=K[L_nR],
\qquad [R]+[L_nR]=mN,
\]

得到

\[
[L_nR]=\frac{mN[L]^n}{K+[L]^n}.
\]

配体满足

\[
\frac{d[L]}{dt}=\lambda-\sigma N[L],
\]

稳态 `[L]=\lambda/(\sigma N)`，从而得到书中反馈

\[
\beta(N)=\beta_0\frac{\theta^n}{N^n+\theta^n},
\qquad
\theta=\frac{\lambda}{\sigma\sqrt[n]{K}}.
\]

在 DDE 中把即时项 `\beta N` 换为 `\beta(N)N`，延迟项换为 `\beta(N_\tau)N_\tau`。平衡关系为

\[
\kappa=\beta(2e^{-\gamma\tau}-1),
\qquad
P_*=N_*\frac{\beta}{\gamma}(1-e^{-\gamma\tau}).
\]

正平衡首先要求 `\gamma\tau<\ln2`，即 `\mu_1=2e^{-\gamma\tau}>1`；这只是必要条件，还须与 `\beta_0,\kappa` 联立检查下节严格不等式。测量比例可写为

\[
f_P=\frac{P}{P+N},\qquad f_N=1-f_P.
\]

书中给出的小鼠参数范围约为：`\gamma=0.069`—`0.228\,d^{-1}`，`\beta=0.020`—`0.053\,d^{-1}`，`\tau=1.41`—`4.25\,d`，`\kappa=0.010`—`0.024\,d^{-1}`。

**符号与定义域**：`n>0` 为协同指数；`K>0` 为结合常数；`m,\lambda,\sigma>0`；`\theta>0` 与 `N` 同量纲；`\beta_0>0`。求 `P_*` 公式中的 `\gamma` 若为零须单独取极限，不能直接除零。

**假设**：配体—受体结合处于准稳态；配体稳态由产生和与 `N` 成正比的消耗决定；反馈仅通过 `\beta(N)` 改变进入增殖的速率；Hill 形式与指数 `n` 是模型选择。

**可派生接口**：

- `beta_feedback(N, beta0, theta, n) -> rate`。
- `theta_from_binding(lambda_, sigma, K, n) -> theta`。
- `equilibrium_from_feedback(N_star, params) -> (P_star,residuals)`。
- `estimate_params_from_ratios(fP,fN,observations) -> estimates`，把比例作为观测量而非硬编码常数。
- `soft_parameter_prior(params, ranges) -> score`。

**必须验证的不变量**：

1. `\beta(N)` 随 `N>0` 单调不增，`0<\beta(N)\le\beta_0`，且 `\theta` 与 `N` 单位一致。
2. 正平衡必须同时满足 `\gamma\tau<\ln2` 和 `\kappa<\beta_0(2e^{-\gamma\tau}-1)`；仅有前者不充分。平衡代回即时项和延迟项后残差均为零。
3. `f_P+f_N=1`，二者在 `[0,1]`；仅在 `P+N>0` 时定义。
4. 小鼠参数范围只作软统计先验，不得作为其他物种或个体的硬约束。

<a id="source-b-5-3"></a>

## 5.3 无量纲单时滞方程与稳定区域

**位置**：5.2 节，书 129—131 页 / PDF 136—138 页。

**公式**：时间以 `\tau` 缩放，延迟变为 1，并定义

\[
b_1=\tau\beta_0,
\qquad \mu_1=2e^{-\gamma\tau},
\qquad \delta=\tau\kappa.
\]

原书写 `q=Q/\theta`，但此处 `Q` 未定义；从语境看是在缩放 `N`。**实现前须确认是否应为 `q=N/\theta`，不得无说明地替换原符号。** 方程为

\[
q'=-\frac{b_1}{1+q^n}q+
\mu_1\frac{b_1}{1+q_1^n}q_1-\delta q,
\qquad q_1(t)=q(t-1).
\]

正平衡满足

\[
\delta q_*=\frac{b_1(\mu_1-1)q_*}{1+q_*^n},
\qquad
\delta<b_1(\mu_1-1).
\]

当 \(b_1,n,\delta>0\) 时，该严格不等式是存在唯一 \(q_*>0\) 的充要条件，等价于 `\kappa<\beta_0(2e^{-\gamma\tau}-1)`；只有 `\mu_1>1` 不充分。`\delta=0` 时须另列分支，不能使用除以 `\delta` 的公式。书中取 `n=4`，故

\[
q_*=\left(\frac{b_1(\mu_1-1)}{\delta}-1\right)^{1/4}.
\]

线性化为 `x'=ax+bx_1`，其中

\[
a=-\frac{\delta}{b_1(\mu_1-1)^2}
[-3b_1(\mu_1-1)+4\delta]-\delta,
\]
\[
b=\frac{\delta\mu_1}{b_1(\mu_1-1)^2}
[-3b_1(\mu_1-1)+4\delta].
\]

特征方程和纯虚根条件为

\[
a+be^{-\lambda}-\lambda=0,
\qquad
a+b\cos\omega=0,
\qquad
\omega+b\sin\omega=0.
\]

书中稳定区域原式含 `-a\sec\omega`，该写法在 `a=0` 的首个纯虚边界上不可直接计算。由特征式实虚两部联立，首个非零频边界的可计算参数化为

\[
a=\omega\cot\omega,\qquad b=-\frac{\omega}{\sin\omega},
\qquad 0<\omega<\pi.
\]

特别地，`a=0` 时 `\omega=\pi/2,b=-\pi/2`，可直接代回 `i\omega=be^{-i\omega}` 验证。另有零根边界 `a+b=0`，它不是非零频 Hopf 边界。稳定区域实现应使用这些联立条件并核原页，不得用 `-a\sec\omega` 计算上述可去奇点。

**符号与定义域**：`q\ge0`，无量纲延迟为 1；`\mu_1>0`，`b_1>0`，`\delta\ge0`；上述平衡公式使用 `n=4`。`\lambda` 是特征根，`\omega>0` 是纯虚根频率。

**假设**：单一固定时滞、自治反馈；在正平衡附近线性化；稳定区域适用于标量方程 `x'=ax+bx(t-1)`，不能直接当作双时滞系统结论。

**可派生接口**：

- `nondimensionalize_dde(params) -> (b1,mu1,delta)`，并记录 `q` 的原书符号疑点。
- `positive_equilibrium_q(b1,mu1,delta,n=4) -> q_star`。
- `linearization_coefficients(params) -> (a,b)`。
- `dde_characteristic(lambda_,a,b) -> complex_residual`。
- `scalar_delay_stability_margin(a,b) -> margin`，可用数值根检验书中区域。

**必须验证的不变量**：

1. 无量纲化后延迟恰为 1，`b_1,\delta` 无量纲；正平衡条件与有量纲条件一致。回归例 \(b_1=1,\mu_1=1.5,\delta=1\) 不存在正根；`\delta=0` 单独处理。
2. 线性化系数必须在同一平衡、同一 `n=4` 设定下计算；特征方程残差为零。
3. 纯虚根必须同时满足实部、虚部两式；只满足其一不能判分岔。首个边界使用 \(a=\omega\cot\omega,b=-\omega/\sin\omega\)，并单独记录零根边界 \(a+b=0\)，不得把零根当作非零频 Hopf。
4. 参数增加或降低造成的失稳窗口属于此模型结论，不是普适生物定律。

<a id="source-b-5-4"></a>

## 5.4 周期性白细胞减少症双时滞模型

**位置**：5.3 节，书 132—137 页 / PDF 139—144 页。

**公式**：

\[
N'=-\alpha N+A F(N_{\tau_N})S_{\tau_N},
\]
\[
S'=-F(N)S-K(S)S+2e^{-\gamma_S\tau_S}K(S_{\tau_S})S_{\tau_S},
\]

其中

\[
F(N)=f_0\frac{\theta_1^n}{\theta_1^n+N^n},
\qquad
K(S)=k_0\frac{\theta_2^s}{\theta_2^s+S^s}.
\]

正平衡条件为

\[
f_0<k_0(2e^{-\gamma_S\tau_S}-1).
\]

平衡交点关系为

\[
S=\frac{\alpha N}{AF(N)},
\qquad N=rK(S)S,
\qquad r=\frac{A}{\alpha}(2e^{-\gamma_S\tau_S}-1).
\]

线性化系数为

\[
A_1=-\alpha,\qquad A_2=AF'(N_*)S_*,\qquad A_3=AF(N_*),
\]
\[
B_1=-F'(N_*)S_*,
\]
\[
B_2=-[F(N_*)+K'(S_*)S_*+K(S_*)],
\]
\[
B_3=2e^{-\gamma_S\tau_S}[K'(S_*)S_*+K(S_*)].
\]

特征方程为

\[
(A_1+A_2e^{-\lambda\tau_N}-\lambda)
(B_2+B_3e^{-\lambda\tau_S}-\lambda)
-A_3B_1e^{-\lambda\tau_N}=0.
\]

**符号与定义域**：`N` 为成熟白细胞数，`S` 为干细胞数，均非负；`A` 为放大因子；`\tau_N,\tau_S>0`；`\gamma_S\ge0` 为周期内凋亡率；`\alpha>0`；`F,K` 为非负反馈速率；`n,s>0`。求交点式在 `A=0` 或 `\alpha=0` 时须另作退化分析。

**假设**：成熟与干细胞周期各由一个固定时滞表示；干细胞返回含因子 `2e^{-\gamma_S\tau_S}`；反馈为 Hill 型；平衡附近可线性化。

**可派生接口**：

- `cn_rhs(t, state, history_N, history_S, params) -> derivatives`。
- `cn_equilibrium_residuals(N,S,params) -> residuals`。
- `cn_linearization(N_star,S_star,params) -> (A1,A2,A3,B1,B2,B3)`。
- `cn_characteristic(lambda_,delays,coefficients) -> complex_residual`。
- `cn_stability_scan(params) -> roots/margins`。

**必须验证的不变量**：

1. 非负历史与非负参数下检查状态非负性；两个延迟不得互换。
2. 正平衡条件还隐含右侧 `2e^{-\gamma_S\tau_S}-1` 必须为正。
3. `A=0` 时特征方程化为 `\lambda=A_1` 与单时滞因子，可复用前述标量稳定区域作单元测试。
4. 对 `A>0` 的稳定/失稳结论主要依赖连续外推和数值模拟；应标明证据等级，不把数值扫描冒充解析定理。

<a id="source-b-5-5"></a>

## 5.5 G–CSF 干预的模型结论与原书内部不一致

**位置**：5.3 节，书 137—138 页 / PDF 144—145 页，图 5.6。

**公式/参数变化**：正文称 G–CSF 可增加 `A`、增加 `\theta_1` 从而提高 `F`、降低 `\gamma_S`、缩短 `\tau_S` 与 `\tau_N`。图 5.6 的模拟参数却为

\[
A:10\to20,\qquad
\theta_1:0.26\to0.80\ (\times10^8\ \text{cells/kg}),
\]
\[
\gamma_S:0.07\to0.05\,d^{-1},\qquad
\tau_N:3.5\to3.0\,d,
\qquad
\tau_S:2.8\to3.6\,d.
\]

**原书内部不一致**：图中 `\tau_S` 是增加而不是正文所称的缩短。文档和实现必须保留这一冲突，不可选择其一后声称与全书一致。

**符号与定义域**：各符号同 5.4；参数变化只对应书中干预模拟，不构成治疗剂量或临床建议。

**假设**：G–CSF 的作用被映射为模型参数改变；其他模型结构不变；图示动力学结果只对该参数组负责。

**可派生接口**：

- `gcsf_parameter_map(base_params, intervention) -> params`，要求记录每项变化方向和来源。
- `compare_intervention(baseline,treated) -> metrics`，输出振幅、最小值和周期。
- `source_consistency_check(intervention) -> warnings`，至少报告 `\tau_S` 冲突。

**必须验证的不变量**：

1. 基线与干预模拟除声明参数外保持一致，使用相同历史和数值容差。
2. 书中定性结果是白细胞振幅和最小值增加、周期缩短；**不保证消除振荡**。
3. 必须显示 `\tau_S` 文字—图示冲突；干预方向只属该疾病与模型，不能泛化为硬生物规律。

---

# 第 6 章 霍奇金—赫胥黎方程及相关模型

<a id="source-b-6-1"></a>

## 6.1 Nernst 电位与 GHK 公式

**位置**：6.1 节，书 141—143 页 / PDF 148—150 页。

**公式**：

\[
\Delta G=RT\ln\frac{[ion]_{\rm in}}{[ion]_{\rm out}}+\Delta V Fz,
\qquad \Delta V=V_{\rm in}-V_{\rm out}.
\]

平衡时

\[
V_m=\frac{RT}{zF}\ln\frac{[ion]_{\rm out}}{[ion]_{\rm in}}
=\frac{61.5}{z}\log_{10}\frac{[ion]_{\rm out}}{[ion]_{\rm in}}\ {\rm mV}
\quad(37^\circ C),
\]

其中 `R=8.315`，`F=9.648\times10^4`，使用相应 SI 单位。原书式（6.4）的 GHK 形式按扫描件写为

\[
V_m=\frac{RT}{F}\ln
\frac{P_K[K^+]_{\rm out}+P_{Na}[Na^+]_{\rm out}+P_{Cl}[Cl^-]_{\rm out}}
{P_K[K^+]_{\rm in}+P_{Na}[Na^+]_{\rm in}+P_{Cl}[Cl^-]_{\rm in}}.
\]

**原书疑点**：上式将 `[Cl^-]_{\rm out}` 放在分子、`[Cl^-]_{\rm in}` 放在分母，与常见阴离子反向写法不同。应核对离子价和电位符号约定，不得静默“修正”后仍标作原书式。

**符号与定义域**：`z` 为离子价（含符号）；`T>0` 为绝对温度；浓度为正；`P_i\ge0` 为膜通透系数；`V_m` 按内减外定义。`61.5/z` 的数值仅对应书中温度与单位。

**假设**：稀溶液、平衡或恒定场近似；离子活度以浓度近似；GHK 中各离子通透系数是模型参数。

**可派生接口**：

- `nernst_potential(conc_in, conc_out, z, T) -> voltage`。
- `ghk_book_eq_6_4(concentrations, permeabilities, T) -> voltage`，保留原书方向并给出警告。
- `ghk_checked_convention(...)`，若采用其他形式，必须记录符号约定和版本。

**必须验证的不变量**：

1. 单一离子、适当极限下应回归 Nernst 关系；`z` 的符号和内外差定义一致。
2. 所有浓度为正、温度采用 K，电压单位明确；自然对数与常用对数不得混用。
3. 对氯离子进行独立符号测试：在“内减外”约定下仅保留一个负单位电荷项，外/内浓度比为 2 时，单项平衡结果应为 \(-\log2\)（乘 \(RT/F\)）；阴离子的内外位置必须与正项相反，不能用两侧相等的输入作唯一测试。不同 GHK 版本不能共用无元数据的接口结果。

## 6.2 膜等效电路与电流平衡

**位置**：6.2 节，书 143—145 页 / PDF 150—152 页。

**公式**：

\[
I_i=g_i(V-V_i),
\qquad I_{\rm ion}=\sum_i g_i(V-V_i),
\qquad I_{\rm cap}=C\frac{dV}{dt},
\]
\[
I_m=I_{\rm ion}+I_{\rm cap}+I_{\rm leak},
\]
\[
C\frac{dV}{dt}=-\sum_i g_i(V-V_i)+I_m-I_{\rm leak}.
\]

**符号与定义域**：`V` 为膜电位；`V_i` 为离子平衡电位；`g_i\ge0` 为电导；`C>0` 为膜电容；`I_m` 为外加/跨膜总电流，须随接口明确方向。单位面积模型中电容、电导和电流均采用相应面密度单位。

**假设**：膜是并联电容与电导的等效电路；电流引起的离子浓度变化很小，因此 `V_i` 近似常数；线性欧姆电导是近似。

**可派生接口**：

- `ionic_current(V, reversal, conductance) -> I_ion`。
- `membrane_rhs(V, channels, leak, I_ext, C) -> dV_dt`。
- `current_budget(...) -> (capacitive, ionic, leak, external)`。

**必须验证的不变量**：

1. 各离子在 `V=V_i` 时对应电流为零；电导非负。
2. 电流方向与 `C dV/dt` 符号一致；预算各项相加无重复泄漏项。
3. 无外加电流且门控固定时，固定点由电导加权的离子电流平衡决定。
4. 本章不同段落的 `I_m` 语境可能不同，组件必须携带电流方向元数据。

<a id="source-b-6-3"></a>

## 6.3 两态门控与电压依赖速率

**位置**：6.3 节，书 145—147 页 / PDF 152—154 页。

**公式**：

\[
N_O'=k^+N_C-k^-N_O,
\qquad N_0=N_O+N_C,
\qquad f_O=N_O/N_0,
\]
\[
f_O'=-\frac{f_O-f_\infty}{\tau},
\qquad f_\infty=\frac{k^+}{k^++k^-},
\qquad \tau=\frac1{k^++k^-}.
\]

电压依赖速率为

\[
k^+(V)=k_0^+e^{-\alpha V},
\qquad k^-(V)=k_0^-e^{-\beta V}.
\]

定义

\[
S_0=\frac1{\beta-\alpha},
\qquad V_0=\frac{\ln(k_0^-/k_0^+)}{\beta-\alpha},
\]

则

\[
f_\infty=\frac12\left[1+\tanh\frac{V-V_0}{2S_0}\right],
\]
\[
\tau(V)=\frac{e^{V(\alpha+\beta)/2}}
{2\sqrt{k_0^+k_0^-}\cosh((V-V_0)/(2S_0))}.
\]

固定电压下

\[
f_O(t)=f_O(0)e^{-t/\tau}+f_\infty(V)(1-e^{-t/\tau}).
\]

`P` 个独立相同门同时开放的概率为 `f_O^P`，电导为 `g=\bar g f_O^P`。

**符号与定义域**：`k^+,k^-\ge0`，`f_O\in[0,1]`；仅当 `k^++k^->0` 时 `f_\infty` 与 `\tau>0` 的上述公式有定义。`P` 为正整数；`\bar g\ge0`。`S_0>0` 为激活门，`S_0<0` 为失活门；`\beta=\alpha` 时上述 `S_0,V_0` 表达式须另行处理。双零率时 `f_O(t)=f_O(0)`，时间常数式无定义。

**假设**：开放/关闭两态马尔可夫动力学；门总数恒定；固定电压时速率恒定；多个门独立且相同。

**可派生接口**：

- `two_state_rates(V, params) -> (k_plus,k_minus)`。
- `gating_inf_tau(V, params) -> (f_inf,tau)`。
- `fixed_voltage_gate_solution(f0,t,V,params) -> f`。
- `independent_gate_conductance(f,P,g_bar) -> g`。

**必须验证的不变量**：

1. `N_O+N_C=N_0`；`f_O,f_\infty\in[0,1]`，`\tau>0`，`g\ge0`。
2. 固定电压且速率非负、和为正时，解为 \(f_O(t)=a/(a+b)+(f_O(0)-a/(a+b))e^{-(a+b)t}\)，是初值与定点的凸组合；双零率时保持初值并返回 `tau=undefined`，不得除零。
3. `f_\infty,\tau` 的 tanh/cosh 形式应与原始指数速率在普通电压点数值一致。
4. 独立门幂次只在该假设成立时有效，不能泛化到耦合通道。

## 6.4 Morris–Lecar 模型

**位置**：6.4 节，书 147—148 页 / PDF 154—155 页。

**公式**：

\[
C V'=-g_{\rm Ca}m_\infty(V)(V-V_{\rm Ca})
-g_Kw(V-V_K)-g_{\rm leak}(V-V_{\rm leak})+I_m,
\]
\[
w'=\phi\frac{w_\infty-w}{\tau},
\]
\[
m_\infty=.5[1+\tanh((V-v_1)/v_2)],
\qquad
w_\infty=.5[1+\tanh((V-v_3)/v_4)],
\]
\[
\tau(V)=1/\cosh((V-v_3)/(2v_4)).
\]

**符号与定义域**：`V` 为膜电位；`w\in[0,1]` 为钾通道门控；`C>0`，各电导非负；`\phi>0`；`v_1,\ldots,v_4` 为拟合电压参数，相关分母参数非零。

**假设**：钙门用瞬时稳态 `m_\infty(V)` 近似，钾门 `w` 是慢变量；仅含钙、钾和泄漏通道；参数决定兴奋与振荡行为。

**可派生接口**：

- `ml_inf_tau(V, params) -> (m_inf,w_inf,tau)`。
- `ml_rhs(t, state, I_ext, params) -> (dV_dt,dw_dt)`。
- `ml_nullclines(V_or_w, params) -> curves`，用于相平面分析。

**必须验证的不变量**：

1. `m_\infty,w_\infty\in(0,1)`，`\tau>0`，状态 `w` 应保持在 `[0,1]`。
2. 电流方向和反转电位与膜模型一致。
3. 振荡阈值、类型和周期只能绑定到具体参数组，不得作为通用硬约束。

<a id="source-b-6-5"></a>

## 6.5 Hodgkin–Huxley 方程、速率与数值极限

**位置**：6.4 节，书 148—153 页 / PDF 155—160 页，式（6.57）—（6.62）。

**公式**：电导为

\[
g_{\rm Na}=\bar g_{\rm Na}m^3h,
\qquad g_K=\bar g_Kn^4.
\]

对 `y=m,h,n`，

\[
y'=-\frac{y-y_\infty}{\tau_y},
\qquad y_\infty=\frac{\alpha_y}{\alpha_y+\beta_y},
\qquad \tau_y=\frac1{\alpha_y+\beta_y},
\]
\[
\alpha_y=\frac{y_\infty}{\tau_y},
\qquad \beta_y=\frac{1-y_\infty}{\tau_y}.
\]

本书采用真实膜电位 `V=V_{\rm in}-V_{\rm out}`，静息约 `-60\,mV`，不同于 HH 原始文献的电压偏移约定：

\[
\alpha_m=\frac{0.1(V+35)}{1-e^{-(V+35)/10}},
\qquad \beta_m=4e^{-(V+60)/18},
\]
\[
\alpha_h=0.07e^{-(V+60)/20},
\qquad \beta_h=\frac1{e^{-(V+30)/10}+1},
\]
\[
\alpha_n=\frac{0.01(V+50)}{1-e^{-(V+50)/10}},
\qquad \beta_n=0.125e^{-(V+60)/80}.
\]

完整膜方程为

\[
C V'=-\bar g_{\rm Na}m^3h(V-V_{\rm Na})
-\bar g_Kn^4(V-V_K)
-\bar g_{\rm leak}(V-V_{\rm leak})+I_m,
\]

门控右端整体乘温度因子 `\Phi(T)`。书中枪乌贼巨轴突参数为

\[
V_{\rm Na}=55\,mV,\quad V_K=-72\,mV,\quad V_{\rm leak}=-49.387\,mV,
\]
\[
\bar g_{\rm Na}=120,\quad \bar g_K=36,\quad \bar g_{\rm leak}=0.3
\quad(mS/cm^2),
\]
\[
C=1\,\mu F/cm^2,\qquad \Phi(T)=3^{(T-6.3)/10},
\]

其中 `T` 以摄氏度计。

**符号与定义域**：`m,h,n\in[0,1]`；`\bar g_i\ge0`；速率按本书单位制输入 `V/mV`；`V=-35\,mV` 和 `V=-50\,mV` 分别使 `\alpha_m,\alpha_n` 出现 `0/0`，必须用连续极限。极限为 `\alpha_m(-35)=1`、`\alpha_n(-50)=0.1`（按书中速率单位）。

**假设**：钠、钾通道门控独立；`m^3h,n^4` 为经验门控结构；欧姆电导近似；参数来自特定实验对象和条件。原书小结明确提醒：该方程是唯象近似，对某些神经细胞不一定正确，通道独立和欧姆定律假设均需逐项检查。

**可派生接口**：

- `hh_rates(V) -> {alpha_y,beta_y}`，内部使用稳定极限或 `expm1`。
- `hh_inf_tau(V,T) -> {y_inf,tau_y}`，明确 `\Phi(T)` 是乘在门控导数还是时间尺度上。
- `hh_conductances(m,h,n,g_bars) -> (gNa,gK)`。
- `hh_rhs(t,state,I_ext,T,params) -> derivatives`。
- `hh_voltage_convention() -> metadata`，禁止与原始 HH 偏移电压混用。

**必须验证的不变量**：

1. `m,h,n\in[0,1]`，电导非负；固定 `V,T` 时各门趋于对应 `y_\infty`。
2. 在 `V=-35,-50\,mV` 及其小邻域无 NaN/Inf，左右极限连续；以 \(z/(1-e^{-z})=1+z/2+O(z^2)\) 验证极限 1、0.1，不得把 `0/0` 改为 0。
3. `y_\infty=(\alpha_y)/(\alpha_y+\beta_y)`、`\tau_y=1/(\alpha_y+\beta_y)` 与门控方程一致。
4. 温度只按原式进入门控速率；电压单位、静息电位和电流符号一致。
5. 上述枪乌贼参数与 `m^3h,n^4` 是特定模型设定，不是所有细胞的普适约束。

<a id="source-b-6-6"></a>

## 6.6 电缆方程与空间 HH 耦合

**位置**：6.5.1 节，书 153—155 页 / PDF 160—162 页，式（6.63）—（6.74）。

**公式**：轴突轴向电流 `I`、单位面积跨膜电流 `I_m`（正表示向外）满足

\[
I(x_a,t)-I(x_b,t)=\int_{x_a}^{x_b}S I_m\,dx,
\qquad -\frac{\partial I}{\partial x}=S I_m.
\]

于是

\[
-\frac{\partial I}{\partial x}
=S\left(C\frac{\partial V}{\partial t}+I_{\rm ion}+I_{\rm leak}\right).
\]

由欧姆定律

\[
I=-\frac{A}{R_c}\frac{\partial\phi_i}{\partial x},
\]

得到

\[
\frac{\partial}{\partial x}\left(\frac{A}{R_c}\frac{\partial\phi_i}{\partial x}\right)
=S\left(C\frac{\partial V}{\partial t}+I_{\rm ion}+I_{\rm leak}\right).
\]

若细胞外电位 `\phi_e` 为常数，`V=\phi_i-\phi_e`，则 `\phi_i` 可换成 `V`。圆柱长管中 `A/S=d/4`，故

\[
C\frac{\partial V}{\partial t}
=\frac d4\frac{\partial}{\partial x}\left(\frac1{R_c}\frac{\partial V}{\partial x}\right)
-I_{\rm ion}-I_{\rm leak}.
\]

结合 HH 后，原书式（6.71）写为

\[
C\frac{dV}{dt}=\frac d4\frac{\partial}{\partial x}
\left(\frac1{R_c}\frac{\partial V}{\partial x}\right)
-\bar g_{\rm Na}m^3h(V-V_{\rm Na})
-\bar g_Kn^4(V-V_K)
-\bar g_{\rm leak}(V-V_{\rm leak})+I_m,
\]

并配 `dm/dt=-(m-m_\infty)/\tau_m` 等三个门控方程。空间模型实现时应与前式的局部时间导数含义统一。

**符号与定义域**：`S` 为轴突周长，`A` 为横截面积，`d` 为直径，`R_c` 为细胞内电阻参数；`x` 为轴向坐标；`V=V(x,t)`；各电导、电容和电流使用一致的总量或面密度单位。

**假设**：长轴突近似为一维电缆；细胞外环境良导电且外电位恒定；圆柱几何；局部膜动力学采用 HH；跨膜正电流方向已声明。

**可派生接口**：

- `axial_current(A,Rc,grad_phi_i) -> I`。
- `cable_rhs(V, gate_state, geometry, membrane_params, I_ext) -> rhs`。
- `cable_charge_budget(V,I,region) -> residuals`。
- `space_time_discretization(...)`，须同时给出空间边界条件和初始门控场。

**必须验证的不变量**：

1. 电荷守恒的积分式、局部式和离散散度一致；空间常数 `R_c,A,d` 的量纲相容。
2. 无空间梯度时回归到局部 HH 膜方程；无膜电流时满足相应轴向电流守恒。
3. `m,h,n\in[0,1]` 在每个空间点成立；数值边界不外泄虚假电荷。
4. 式（6.71）的 `dV/dt` 与偏微分语境需在实现中明确解释，不能遗漏空间依赖。

<a id="source-b-6-7"></a>

## 6.7 电耦合神经网络动力学

**位置**：6.5.2 节，书 155—156 页 / PDF 162—163 页，式（6.75）—（6.78）。

**公式**：第 `i` 个神经元满足

\[
C\frac{dV_i}{dt}=-\bar g_{\rm Na}m_i^3h_i(V_i-V_{\rm Na})
-\bar g_Kn_i^4(V_i-V_K)
-\bar g_{\rm leak}(V_i-V_{\rm leak})+I_m
+D\sum_j\epsilon_{i,j}(V_j-V_i),
\]
\[
\frac{dm_i}{dt}=-\frac{m_i-m_{\infty,i}(V_i)}{\tau_{m,i}(V_i)},
\]
\[
\frac{dh_i}{dt}=-\frac{h_i-h_{\infty,i}(V_i)}{\tau_{h,i}(V_i)},
\qquad
\frac{dn_i}{dt}=-\frac{n_i-n_{\infty,i}(V_i)}{\tau_{n,i}(V_i)}.
\]

**符号与定义域**：`V_i` 为第 `i` 个神经元膜电位；`m_i,h_i,n_i\in[0,1]`；`\epsilon_{i,j}=0` 或 1，分别表示无连接和有连接；`D` 为耦合强度，采用与方程一致的单位。

**假设**：单神经元均为 HH 型；只展示电耦合；连接由固定邻接矩阵描述；不同神经元可有不同门控函数或参数。

**可派生接口**：

- `electrical_coupling(V, adjacency, D) -> current_vector`。
- `hh_network_rhs(t, state, adjacency, neuron_params) -> derivatives`。
- `network_invariants(state,adjacency) -> report`。

**必须验证的不变量**：

1. 邻接矩阵仅取约定值，自连接是否允许必须明确；`D` 的符号和单位一致。
2. 若 `\epsilon_{ij}=\epsilon_{ji}` 且为无向对称耦合，则 `\sum_iD\sum_j\epsilon_{ij}(V_j-V_i)=0`；有向网络不得套用此性质。
3. 断开全部连接时，每个节点回归独立 HH 方程。
4. 网络同步、振荡或传播现象依赖连接和参数，不是通用硬约束。

---

# 附录 A 常微分方程

<a id="source-b-a-1"></a>

## A.1 ODE 模型、有界性、线性化与 Floquet 变换

**位置**：附录 A 1.1，书 158—160 页 / PDF 165—167 页。

**公式**：

\[
\frac{dx_i}{dt}=f_i(x_1,\ldots,x_n),
\qquad i=1,\ldots,n.
\]

原书式（1.2）印作

\[
0\le x_i(t)\le\infty,
\]

并称其为有界性条件。**该写法本身只表达非负，没有给出有限上界。** 原书随后给出的充分条件是：当 `x\ge0` 且 `x_i=0` 时 `f_i(x)>0`；并存在 `M_i>0`，当 `x\ge0` 且 `x_i>M_i` 时 `f_i(x)<0`。

平衡点满足 `f_i(x^*)=0`。令 `y=x-x^*`，则

\[
\frac{dy}{dt}=f(x^*+y)=Ay+o(y),
\qquad A=\left.\frac{\partial f}{\partial x}\right|_{x=x^*}.
\]

常系数系统 `y'=Ay` 的解为

\[
y(t)=e^{At}y_0,
\qquad e^{At}=\sum_{k=0}^{\infty}\frac1{k!}(At)^k.
\]

周期系数系统中，若基础解矩阵 `Y(t)` 满足 `Y(t+T)=Y(t)C`，令

\[
C=e^{TR},\qquad R=T^{-1}\ln C,\qquad P(t)=Y(t)e^{-tR},
\]

则 `P(t+T)=P(t)`，且 `y=P(t)z` 给出

\[
\dot z=Rz.
\]

**原书疑点**：书 159 页称“如果 `C` 的特征值都具有负实部”则周期解稳定。标准判据应针对 `R` 的特征值实部，或等价地检查单周期矩阵 `C` 的特征值模是否小于 1；不能把 `C` 的负实部条件原样用作通用判据。

**符号与定义域**：`x\in\mathbb R^n`，生物状态通常要求非负；`A` 为 Jacobian；`T>0` 为周期；`Y,C,P,R` 为适当维数矩阵，取 `C` 的对数需可逆并处理矩阵对数分支。

**假设**：`f` 连续且为线性化所需可微；常系数或周期系数结构分别成立；基础解矩阵已知时才可直接实施上述 Floquet 变换。

**可派生接口**：

- `ode_rhs(t,x,params) -> dx_dt`。
- `positive_invariance_report(x,f)` 与 `boundedness_certificate(f,M)`。
- `equilibrium_and_jacobian(f,x_star) -> (residual,A)`。
- `linear_system_solution(A,y0,t) -> y`。
- `floquet_matrices(Y,T) -> (C,R,P)` 与 `periodic_stability(C)`。

**必须验证的不变量**：

1. 非负性、有限有界性分别检验，不能用 `x_i\le\infty` 代替有限界证明。
2. 平衡残差为零；对光滑非线性系统，Jacobian 为 Hurwitz 是局部渐近稳定的充分而非必要条件，临界特征值需另作非线性分析。反例 \(x'=-x^3\) 在原点渐近稳定但 Jacobian 为 0。
3. `Y(t+T)=Y(t)C`、`P(t+T)=P(t)` 与 `z'=Rz` 的矩阵残差可数值检查。
4. 对周期线性系统的零解，指数稳定要求单周期映射谱半径小于 1，或等价地 `Re eig(R)<0`。对自治非线性系统的非平凡周期轨道，切向解 `\dot x(t)` 给出平凡乘子 1；应检查其简单性及横截面其余乘子，不能要求所有乘子都小于 1。保留原书表述疑点。
5. 原书关于有界系统必有正平衡的表述应结合其定理前提使用，不能当作任意非负 ODE 的无条件结论。

<a id="source-b-a-2"></a>

## A.2 平面系统、庞加莱环域与平衡点分类

**位置**：附录 A 1.2，书 160—161 页 / PDF 167—168 页。

**公式**：

\[
\frac{dx_1}{dt}=X_1(x_1,x_2),
\qquad \frac{dx_2}{dt}=X_2(x_1,x_2).
\]

若平衡点 Jacobian 为

\[
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},
\qquad p=-\operatorname{tr}A=-(a+d),
\qquad q=\det A=ad-bc,
\]

则

\[
\lambda_{1,2}=\frac{-p\pm\sqrt{p^2-4q}}2.
\]

书中讨论 `q\ne0` 的非退化平衡点。正确分类为：`p,q>0` 稳定；`p^2>4q` 为结点，`p^2<4q` 为焦点；`q<0` 为鞍点；`p<0,q>0` 不稳定。复根时振荡角频率为 `\sqrt{4q-p^2}/2`，周期为 `4\pi/\sqrt{4q-p^2}`。

**原书疑点**：书 161 页把不稳定情形的 `p^2<4q` 与结点、`p^2>4q` 与焦点对应，和判别式含义相反；同页称 `\omega=4\pi/\sqrt{4q-p^2}` 为“频率”，该量实际是周期。实现应按特征值重新核验。

**符号与定义域**：`(x_1,x_2)\in\mathbb R^2`；`a,b,c,d` 为实数；`p,q` 无量纲化后的稳定性系数；庞加莱环域 `G` 由内外边界 `\Gamma_1,\Gamma_2` 围成。

**假设**：向量场满足定性理论所需光滑性；环域内无奇点，边界轨线方向满足书中由外向内（或由内向外的相应不稳定版本）条件；解析性等附加条件按原定理使用。

**可派生接口**：

- `planar_equilibrium_classification(A) -> class`。
- `focus_frequency_period(A) -> (angular_frequency,period)`。
- `annulus_direction_certificate(vector_field,Gamma1,Gamma2) -> report`。
- `limit_cycle_existence_check(...)`，仅在环域前提通过时给出结论。

**必须验证的不变量**：

1. 特征值必须满足和为 `-p`、积为 `q`；先判 `q>0`，再以 `p^2-4q` 区分结点/焦点，等号另列退化结点情形。反例 \(A=\operatorname{diag}(1,-1)\) 虽有正判别式，但 `q<0`，是鞍点而非结点。复根 \(-1\pm2i\) 的角频率为 2、线性周期为 \(\pi\)。
2. 稳定与不稳定由 `p` 的符号区分，鞍点由 `q<0` 判定。
3. 周期与角频率不可混名；原书两处疑点必须进入测试。
4. 用环域定理断言周期解前，必须验证边界方向和域内无平衡点，不能仅凭数值轨迹猜测。

<a id="source-b-a-3"></a>

## A.3 二阶边值问题与上下解存在性框架

**位置**：附录 A 1.3，书 161—165 页 / PDF 168—172 页，式（1.7）—（1.18）。

**公式**：一般边值问题为

\[
u''-f(u,x)=0,\qquad 0<x<1,
\]
\[
(au+bu')|_{x=0}=h_0,
\qquad (cu+du')|_{x=1}=h_1.
\]

抽象形式为 `Lu+f(u)=0`。原书定义：若

\[
Lu_0+f(u_0)\le0,
\]

则 `u_0` 为上解；若

\[
Lv_0+f(v_0)\ge0,
\]

则 `v_0` 为下解。若 `u_0>v_0`，存在 `\lambda_i>0`，使对 `u_0\ge\varphi_1\ge\varphi_2\ge v_0` 有

\[
f_i(\varphi_1)-f_i(\varphi_2)>-\lambda_i(\varphi_1-\varphi_2).
\]

**前提校正**：若比较允许 `\varphi_1=\varphi_2`，上式会要求 `0>0`，故必须限定 `\varphi_1>\varphi_2`，或把非严格次序版本写为 `\ge-\lambda_i(\varphi_1-\varphi_2)` 并另行核对定理所需严格性。

并令 `\Lambda=\operatorname{diag}(\lambda_i)`，若 `(L-\Lambda)^{-1}` 为负算子，则至少存在一个解满足 `v_0\le u\le u_0`。

书中四种特殊边界对应的线性算子为

\[
\begin{array}{c|c}
\text{边界}&Lu\\ \hline
u(0)=h_0,\ u'(1)=h_1 &(d^2/dx^2,\,-u(0),\,-u'(1))\\
u'(0)=h_0,\ u'(1)=h_1 &(d^2/dx^2,\,u'(0),\,-u'(1))\\
u'(0)=h_0,\ u(1)=h_1 &(d^2/dx^2,\,u'(0),\,-u(1))\\
u(0)=h_0,\ u(1)=h_1 &(d^2/dx^2,\,-u(0),\,-u(1))
\end{array}
\]

相应构造使用 `\Lambda=\operatorname{diag}(\lambda,0,0)`；边界项符号服务于负算子条件。

**符号与定义域**：`u\in H_2`，具体为 `[0,1]` 上所需光滑函数空间；不等式逐点、逐分量理解；`\lambda>0`；负算子指 `\alpha\ge0\Rightarrow T\alpha\le0`。

**假设**：`L` 为线性算子、`f` 为非线性算子；上下解有序；单调位移条件和逆算子负性成立。不同边界条件下“上/下解”的边界不等式方向会随 `L` 的符号选择改变。

**可派生接口**：

- `bvp_residual(u,f,boundary) -> residual`。
- `upper_lower_certificate(L,f,u_upper,v_lower) -> report`。
- `shifted_inverse_operator(L,lambda,boundary) -> (L-Lambda)^{-1}`。
- `monotone_iteration(T,u0,v0,tol) -> sequence/brackets`。

**必须验证的不变量**：

1. 上解、下解的内部残差和边界残差均按同一 `L,f` 定义检查，且 `v_0\le u_0`。
2. 迭代保持上下夹逼和单调性；算子负性用测试函数或最大值原理验证；移位单调条件显式排除相等点或采用相容的非严格形式，不得要求 `0>0`。
3. 不把某一组 Dirichlet 边界符号无条件复制到 Neumann 或混合边界。
4. 数值解必须回到原式 `u''-f(u,x)=0` 和原始边界，而非只满足抽象迭代式。

<a id="source-b-a-4"></a>

## A.4 唯一性与比较定理

**位置**：附录 A 1.3，书 165—167 页 / PDF 172—174 页，式（1.19）—（1.23）。

**公式**：对

\[
u''-f(u,x)=0,\qquad u(0)=u(1)=0,
\]

若 `f` 关于 `u` 单调不减（原书简称“单调”，其证明实际使用下式 `q(x)\ge0`），则至多一个解。证明中令两解之差为 `\varphi`，有

\[
\varphi''-q(x)\varphi=0,
\qquad
q(x)=\frac{f(u_1(x),x)-f(u_2(x),x)}{u_1(x)-u_2(x)}\ge0.
\]

书中还给出

\[
u''-q(x,u)+f(x)=0,\qquad u'(0)=u(1)=0,
\]

在 `f(x)\ge0`、`q(x,u)\ge0`、`q_u(x,u)\ge0` 等条件下存在唯一解，并给出

\[
0\le u(x)\le \int_x^1\int_0^s f(t)\,dt\,ds.
\]

比较定理针对

\[
u_1''-q_1(x)u_1+f(x)=0,\qquad u_1'(0)=u_1(1)=0,
\]
\[
u_2''-q_2(x)u_2+f(x)=0,\qquad u_2'(0)=u_2(1)=0,
\]

若 `q_1(x)>q_2(x)` 且 `u_1(x)>0`，则 `u_1(x)<u_2(x)`。

**原书疑点与前提校正**：书 166 页证明中把 `\bar u=0` 称为上解、把积分表达式称为下解，但最终不等式却是 `0\le u\le` 积分表达式，名称与夹逼方向相反。对 \(R[u]=u''-q(x,u)+f(x)\) 及 \(u'(0)=u(1)=0\)，零函数成为下解必须有 \(R[0]=f(x)-q(x,0)\ge0\)；仅 \(q,f,q_u\ge0\) 不够。反例 \(q\equiv1,f\equiv0\) 的解 \(u=(x^2-1)/2\) 为负。若另加 \(q(x,0)=0,f\ge0\)，并令
\[
U(x)=\int_x^1\int_0^s f(t)\,dt\,ds,
\]
则 \(R[0]\ge0\)，且在相关正区间 \(q\ge0\) 时 \(R[U]=-q(x,U)\le0\)，两者分别按下解、上解进入证书。

**符号与定义域**：`x\in[0,1]`；`q,q_1,q_2` 及 `f` 连续；`u,u_1,u_2` 足够光滑；所有单调性和符号条件需在整个相关区间成立。

**假设**：唯一性依赖单调性和齐次边界；比较依赖严格系数次序与 `u_1>0`；积分上界对应特定混合边界 `u'(0)=u(1)=0`。

**可派生接口**：

- `uniqueness_certificate(f_monotonicity,boundary) -> result`。
- `solution_bound(f,x) -> (lower=0,upper=integral)`。
- `comparison_certificate(q1,q2,u1,u2,f) -> inequality_report`。

**必须验证的不变量**：

1. 唯一性可直接对两解之差 \(w\) 分部积分：在混合齐次差边界下，\(-\int|w'|^2=\int w[q(x,u_1)-q(x,u_2)]\ge0\)，从而 \(w\equiv0\)，无需在零点强行构造差商。
2. 积分上界满足 `U'(0)=0,U(1)=0,U''=-f(x)`；`0` 与 `U` 的上下解名称须由残差重新判定。
3. 比较结论要求逐点 `q_1>q_2`、`u_1>0`，不得省略前提；严格小于不包含共同 Dirichlet 端点，端点相等不与内部严格比较矛盾。
4. 齐次 Dirichlet 以外的唯一性结论只能使用原书列出的相容边界或另给证明。

---

# 附录 B 随机微分方程

## B.1 Wiener 过程、SDE 积分形式与随机积分解释

**位置**：附录 B 2.1，书 168—170 页 / PDF 175—177 页。

**公式**：Wiener 过程 `W_t` 连续、具有独立增量，且对 `t,\tau\ge0`，`W_{t+\tau}-W_t` 是均值为零的高斯变量，

\[
\left\langle(W_{t+\tau}-W_t)^2\right\rangle=\tau,
\qquad
\left\langle(dW_t)^2\right\rangle=dt.
\]

一维 SDE 及其积分形式为

\[
dx=f(x,t)dt+g(x,t)dW_t,
\]
\[
x(t)=x(0)+\int_0^t f(x(s),s)ds+\int_0^t g(x(s),s)dW_s.
\]

原书强调形式写法 `dx/dt=f+g\xi(t)` 不严格，因为样本路径一般不可对时间求导，应按积分形式理解。

对 `\int_0^tW_s\,dW_s`，左端点（Itô）解释为

\[
\left\langle\int_0^tW_s\,dW_s\right\rangle
=\frac12(\langle W_t^2\rangle-\langle W_0^2\rangle)-\frac12t,
\]

中点对称化（Stratonovich）解释为

\[
\left\langle\int_0^tW_s\,dW_s\right\rangle
=\frac12(\langle W_t^2\rangle-\langle W_0^2\rangle).
\]

若原式采用 Stratonovich 积分，等价的 Itô 一维 SDE 为

\[
dx=\left(f+\frac12g_x'g\right)dt+g\,dW_t.
\]

高维系统写为

\[
dX_t^j=a^j(X_t,t)dt+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k,
\qquad j=1,\ldots,n.
\]

原书式（2.6）给出的 Stratonovich→Itô 漂移修正为

\[
a^j+\frac12\sum_{k=1}^m\sum_{l=1}^n
\frac{\partial b_k^j(X_t,t)}{\partial X_t^l}b_k^l(X_t,t).
\]

**符号与定义域**：`x` 或 `X\in\mathbb R^n`；`W^k` 为相互独立的 Wiener 过程；`a^j` 为漂移，`b_k^j` 为扩散系数；`\Delta W_t^k=W_{t+\Delta t}^k-W_t^k`。随机积分必须在模型元数据中声明解释。

**假设**：连续路径、独立高斯增量；系数具有使积分和变换成立的光滑性/可积性；原书一般建议内部热涨落常用 Itô、外部因素随机涨落常用 Stratonovich，但也说明没有统一答案。

**可派生接口**：

- `wiener_increment(dt,rng) -> dW`，要求均值为 0、方差为 `dt`。
- `sde_integral_rhs(x,t,drift,diffusion,convention)`。
- `stratonovich_to_ito_1d(f,g,g_x) -> drift_ito`。
- `stratonovich_to_ito_nd(a,b,jacobian_b) -> drift_ito`。

**必须验证的不变量**：

1. `dW` 的缩放为 `\sqrt{dt}`，不是 `dt`；不同噪声维度独立。
2. 每个 SDE 组件都携带 Itô/Stratonovich 标签；转换前后路径意义一致，不能混用漂移。
3. 用 `\int W\,dW` 的均值作两种解释的单元测试。
4. 白噪声写法只能作为形式输入，数值实现以积分增量为准。

<a id="source-b-b-2"></a>

## B.2 伊藤公式与线性随机微分方程

**位置**：附录 B 2.2，书 170—171 页 / PDF 177—178 页，式（2.7）—（2.9）。

**公式**：一维 Itô 公式为

\[
dV=\left(\frac{\partial V}{\partial t}
+\frac{\partial V}{\partial x}f
+\frac12\frac{\partial^2V}{\partial x^2}g^2\right)dt
+\frac{\partial V}{\partial x}g\,dW_t.
\]

原书高维式（2.8）的漂移部分写为

\[
\frac{\partial V}{\partial t}
+\sum_{j=1}^n\frac{\partial V}{\partial X^j}a^j
+\frac12\sum_{k=1}^m\sum_{i,j=1}^n
b_k^i\frac{\partial^2V}{\partial X^i\partial X^j}b_k^j,
\]

但其随机项扫描件只印为

\[
+\sum_{k=1}^m b_k^j(X_t,t)\,dW_t^k.
\]

**原书疑点**：高维式（2.8）的随机项缺少 `\partial V/\partial X^j`，且自由指标 `j` 与求和不完整。实现校验用的常用完整形式为

\[
dV=\left[V_t+\sum_jV_{X^j}a^j
+\frac12\sum_{i,j,k}b_k^iV_{X^iX^j}b_k^j\right]dt
+\sum_{j=1}^n\sum_{k=1}^mV_{X^j}b_k^j\,dW_t^k,
\]

此处明确标作修正校验形式，不冒充原书原式。

对

\[
dx=a(t)x\,dt+b(t)x\,dW_t,
\]

令 `V=\log x`，原书得到

\[
dV=\left(a(t)-\frac12b^2(t)\right)dt+b(t)dW_t,
\]
\[
x(t)=x(0)\exp\left(
\int_0^t[a(s)-\tfrac12b^2(s)]ds+\int_0^tb(s)dW_s
\right).
\]

**符号与定义域**：`V(x,t)` 至少具有所需二阶空间导数；`f,g` 或 `a^j,b_k^j` 满足相应可微性；对数变换要求过程保持在 `x>0` 的定义域。

**假设**：采用 Itô 积分；使用 `(dW_t)^2=dt` 的随机微分规则并忽略高阶项；高维 Wiener 过程相互独立。

**可派生接口**：

- `ito_transform_1d(V,derivatives,f,g) -> (drift,diffusion)`。
- `ito_transform_nd(V,gradV,hessianV,a,B) -> (drift,diffusion_vector)`。
- `geometric_brownian_solution(x0,a,b,t,W_integral) -> x`。

**必须验证的不变量**：

1. 一维公式中的 `\tfrac12V_{xx}g^2` 和高维公式中的 `\tfrac12BB^T` 二阶项不可遗漏。
2. 高维随机项必须是 `grad(V)^TB\,dW`；用 `V(X)=X^j` 可回归原 SDE 的第 `j` 个分量，用常函数 \(V\) 时漂移和随机项必须同时为零。二次变差率为 \(BB^Tdt\)。
3. 线性例的指数漂移为 `a-\tfrac12b^2`，不是 `a`；正初值下公式保持正性。
4. 对原书式（2.8）必须保留缺失梯度因子的警示。

<a id="source-b-b-3"></a>

## B.3 Fokker–Planck 方程、概率流与 Kramers–Moyal 展开

**位置**：附录 B 2.3，书 171—174 页 / PDF 178—181 页，式（2.10）—（2.15）。

**公式**：对

\[
dX=f(X)dt+B(X)dW_t,
\qquad X\in\mathbb R^n,\quad B(X)\in\mathbb R^{n\times m},
\]

高维 Fokker–Planck 方程写为

\[
\frac{\partial P(x,t)}{\partial t}
+\sum_{i=1}^n\frac{\partial J_i(x,t)}{\partial x_i}=0,
\]
\[
J_i=f_iP-\frac12\sum_{j=1}^n
\frac{\partial}{\partial x_j}\left(G_{ij}(x)P\right),
\qquad
G_{ij}=\sum_{k=1}^mB_{ik}B_{jk}.
\]

即矩阵形式 `G=BB^T`。物理概率密度满足

\[
P(x,t)\ge0,
\qquad \int_{\mathbb R^n}P(x,t)dx=1.
\]

静态分布满足

\[
\sum_{i=1}^n\frac{\partial J_i}{\partial x_i}=0,
\qquad \int P_{ss}(x)dx=1,\qquad P_{ss}\ge0.
\]

一维、全阶 Kramers–Moyal 展开为

\[
\frac{\partial P(x,t)}{\partial t}
=\sum_{\nu=1}^{\infty}\frac{(-1)^\nu}{\nu!}
\left(\frac{\partial}{\partial x}\right)^\nu(a_\nu(x)P),
\]
\[
a_\nu(x)=\langle(\Delta x)^\nu\rangle
:=\lim_{dt\to0}\frac1{dt}
\int_{\Delta x\in\mathbb R}(\Delta x)^\nu
W(\Delta x,dt;x,t)d\Delta x.
\]

**符号与定义域**：`P` 为概率密度而非概率；`J` 为概率流；`f` 为漂移；`G` 为扩散矩阵，必须对称半正定。`W(\Delta x,dt;x,t)` 是原书推导中的转移概率核，不与 Wiener 过程 `W_t` 混淆。

**假设**：SDE 采用 Itô 解释；Taylor/Kramers–Moyal 展开可交换所需极限与微分。对上述扩散过程，在适当正则条件下二阶 FPE 是精确前向方程；对原始跳跃过程，二阶形式一般是 Kramers–Moyal 截断近似。边界处不得有未声明的概率流损失。

**可派生接口**：

- `diffusion_matrix(B) -> B @ B.T`。
- `probability_flux(P,grad_P,f,B) -> J`。
- `fpe_rhs(P,drift,diffusion) -> dP_dt`。
- `stationary_fpe_residual(P_ss,f,B) -> divergence_J`。
- `probability_report(P,J,boundary) -> (mass,negativity,boundary_flux)`。

**必须验证的不变量**：

1. `G=BB^T`，故 `G=G^T` 且半正定；二阶项前有 `\tfrac12`，导数作用于整个 `G_{ij}P`。
2. 连续方程采用 `P_t+\nabla\cdot J=0`；无通量边界时总概率守恒，离散格式亦需满足离散归一。
3. `P\ge0`、`\int P=1`；平稳条件只要求散度为零，**不自动等价于每处 `J=0`**。单位圆上的均匀密度与常漂移可给出非零常数 \(J\) 而 \(\partial_xJ=0\)，不能用零流误判平稳。
4. 将 Stratonovich SDE 接入此前先转成 Itô 漂移，否则 FPE 漂移项会错。
5. Kramers–Moyal 的 `(-1)^\nu/\nu!`、导数阶数和矩定义必须一致。

<a id="source-b-b-4"></a>

## B.4 原书 1.0 阶差分格式与无导数形式

**位置**：附录 B 2.4.1，书 174—175 页 / PDF 181—182 页，式（2.16）—（2.20）。

**公式**：对

\[
dX_t^j=a^j(X_t,t)dt+\sum_{k=1}^m b_k^j(X_t,t)dW_t^k,
\]

原书给出的 1.0 阶格式为

\[
\begin{aligned}
X_{i+1}^j={}&X_i^j+a^j(X_{t_i},t_i)\Delta t
+\sum_{k=1}^m b_k^j(X_{t_i},t_i)\Delta W_{t_i}^k\\
&+\frac12\sum_{k=1}^m\sum_{l=1}^n
 b_k^l(X_{t_i},t_i)
 \frac{\partial b_k^j}{\partial X^l}(X_{t_i},t_i)
 \left((\Delta W_{t_i}^k)^2-\Delta t\right).
\end{aligned}
\]

其中 `\Delta t=t_{i+1}-t_i`，`\Delta W_{t_i}^k=W_{t_{i+1}}^k-W_{t_i}^k`。无导数形式先定义

\[
Y_{i,k}^l=X_i^l+b_k^l(X_{t_i},t_i)
\left((\Delta W_{t_i}^k)^2-\Delta t\right),
\]

再计算

\[
X_{i+1}^j=X_i^j+a^j\Delta t+\sum_{k=1}^m b_k^j\Delta W_{t_i}^k
+\frac12\sum_{k=1}^m
\left[b_k^j(Y_{i,k},t_i)-b_k^j(X_{t_i},t_i)\right].
\]

**原书推导警示**：推导中把独立增量的交叉积 `\Delta W^k\Delta W^l` 作为高阶小量略去，并只保留同一 `k` 的平方项。独立 Brownian 交叉项均值为零不代表路径上可略。最小反例为 \(dX=dW_1,dY=X\,dW_2\)、零初值：精确单步 \(Y_h=\int_0^hW_1(s)dW_2(s)\) 的方差为 \(h^2/2\)，只保留对角修正的步骤给出零；累积到固定 \(T\) 的独立局部遗漏项总方差为 \(Th/2\)，故此例 RMS 误差仅为 \(O(\sqrt h)\)。该处理不能解释为一般多噪声系统的强一阶 Milstein 格式；原书也未声明强阶或弱阶。实现必须按噪声结构和收敛定义重新验证。

**符号与定义域**：网格指标 `i`，状态分量 `j,l=1,\ldots,n`，噪声分量 `k=1,\ldots,m`；`\Delta W^k` 为均值零、方差 `\Delta t` 的高斯增量；`b_k^j` 对状态可微（无导数形式仍需足够光滑）。

**假设**：单步 Taylor 展开至原书所称一阶；保留对角噪声修正；辅助状态 `Y_{i,k}` 与同一 `dW`、同一时间格点配套。

**可派生接口**：

- `book_order_1_step(x,t,dt,dW,a,b,db_dx) -> x_next`。
- `book_derivative_free_step(x,t,dt,dW,a,b) -> x_next`。
- `euler_maruyama_limit(...)`，用于常扩散时回归测试。
- `convergence_test(stepper,convention,noise_structure) -> strong_or_weak_report`，报告必须写明检验类型。

**必须验证的不变量**：

1. `\Delta W` 方差为 `\Delta t`；修正项中的 `((\Delta W^k)^2-\Delta t)` 在冻结系数下均值为零。
2. `b` 与状态无关时修正为零，格式回归 Euler–Maruyama；无噪声时回归显式 Euler。
3. 导数形式与无导数形式在相同随机路径、相同步长下应有一致的小步长展开。
4. 不得省略 `\tfrac12`，也不得把 `(dW)^2-dt` 写成 `(dW)^2`；一般多噪声强一阶性需额外迭代积分项，不能由本式自动保证。
5. 路径非负性或概率保持不是该格式自动性质，必须单独测试。

<a id="source-b-b-5"></a>

## B.5 正态随机数与 Marsaglia 随机数发生器

**位置**：附录 B 2.4.2，书 175—176 页 / PDF 182—183 页。

**公式**：原书令 `f_1,f_2` 为 `(0,1)` 上独立均匀随机数，并写

\[
s=\sqrt{-\log f_1}\cos(2\pi f_2),
\qquad
\Delta W_{t_i}=\sqrt{\Delta t}\,s.
\]

**原书错误警示**：上述 `s` 的方差为 `1/2`，不是书中所称标准正态 `N(0,1)`。常用 Box–Muller 形式应为

\[
s_{\rm checked}=\sqrt{-2\ln f_1}\cos(2\pi f_2),
\qquad
\Delta W=\sqrt{\Delta t}\,s_{\rm checked}.
\]

这是实现修正形式；原书公式必须保留疑点。由 \(E[-\ln U]=1\) 与 \(E[\cos^2(2\pi V)]=1/2\) 可直接验证少因子 2 的版本方差为 1/2。取 \(\Delta t=1/4\) 时，错误版本增量方差为 1/8，正确版本为 1/4；只检查零均值无法发现。原书把增量分布写成 `N(0,\sqrt{\Delta t})`，第二参数实际指标准差；若接口采用方差参数化，应写 `N(0,\Delta t)`。

原书 Marsaglia 发生器由两个序列组合，声称周期为 `2^{144}`。第一种二元运算为

\[
x\cdot y=
\begin{cases}
x-y,&x>y,\\
x-y+1,&x<y,
\end{cases}
\]

并取

\[
x_n=x_{n-r}\cdot x_{n-s},\qquad r=97,\ s=33.
\]

第一种运算未定义 `x=y` 的分支。第二种运算为

\[
c\circ d=
\begin{cases}
c-d,&c\ge d,\\
c-d+16777213/16777216,&c<d,
\end{cases}
\]
\[
c_n=c_{n-1}\circ(7654321/16777216),
\qquad U_n=x_n\circ c_n.
\]

算法需要 97 个 `x` 初值和一个 `c_0`，合计 98 个种子值，再按原书步骤递推并输出 `U_n`。

**符号与定义域**：`f_1\in(0,1]` 才能使对数有限，实际 Box–Muller 通常取 `0<f_1\le1`；`f_2` 为独立均匀数；`\Delta t>0`。两种二元运算不可混用；第一种等号分支须显式补充约定。

**假设**：均匀发生器独立、可复现；正态变换使用连续均匀近似；原书周期陈述作为算法资料记录，不在此重新证明。

**可派生接口**：

- `box_muller_book(f1,f2) -> s_book`，只用于复现原文并附错误警告。
- `box_muller_checked(f1,f2) -> standard_normal`。
- `brownian_increment(dt,normal_rng) -> dW`。
- `marsaglia_uniform(seed_state) -> (U,next_state)`，显式处理第一种运算的等号情形。

**必须验证的不变量**：

1. 大样本正态数均值近 0、方差近 1；`\Delta W` 均值近 0、方差近 `\Delta t`。
2. 原书少因子 2 的公式必须被统计测试识别，不能通过只检查均值而误判合格。
3. 均匀输出范围、序列递推、固定种子可复现性和不同流独立性须测试。
4. 避免 `f_1=0` 导致对数发散；第一种运算的 `x=y` 不得产生未定义行为。
5. 周期 `2^{144}` 不替代统计质量测试，也不意味着适用于所有科学计算用途。

---

# AIVC 约束分层总表

## I. 硬结构约束：组件装配和验收必须满足

1. **守恒与符号**：反应扩散满足积分收支和散度形式；电缆模型满足电荷守恒；FPE 满足连续方程。通量、电流、内外电位和源汇符号必须显式声明。
2. **状态定义域**：浓度、细胞数非负；`0\le LR\le R_{\rm tot}` 且 `R+LR=R_{\rm tot}`；`f_O,m,h,n,w\in[0,1]`；电导非负；`P(x,t)\ge0`。
3. **初值、历史与边界**：年龄结构 DDE 的早/晚段、延迟生存因子和倍殖因子不可缺；PDE 的初边值条件必须与原模型一致；HH 电缆网络必须逐点维持门控定义域。
4. **平衡与线性化**：平衡代回右端为零；Jacobian、DDE 特征方程、纯虚根实虚部和 Floquet 矩阵关系必须通过残差检查。
5. **随机结构**：Itô/Stratonovich 解释必须携带在组件元数据中；Itô 修正含 `\tfrac12`；高维随机项为 `grad(V)^TB\,dW`；FPE 使用 `G=BB^T` 并保持概率归一。
6. **数值恒等式**：`dW` 的方差为 `dt`；HH 奇异速率使用连续极限；离散通量望远镜相消；无空间梯度、断网、常扩散、无噪声等退化情形必须回归相应简单模型。
7. **单位与维数**：所有无量纲参数确实无量纲；电压、温度、浓度、时间和面密度单位一致；模型 C 式（4.45）、GHK 氯离子方向等疑点未通过边界/量纲测试前不得投入生产。
8. **条件性数学结论**：上下解、唯一性、比较和环域定理只有在前提全部验证后才能作为硬结论；不能把定理标签代替前提检查。

## II. 软统计约束：只作先验、拟合目标或评分

1. 小鼠造血参数范围、枪乌贼 HH 参数、实验正常值及个体测量误差。
2. 梯度衰减长度、空间上下界贴合度、信号区分度、模型 B 的产率鲁棒性和“阴影区”程度。
3. 振荡周期、振幅、最小值、稳定裕度、分岔距离、干预前后变化幅度。
4. 拟合优度、参数可辨识性、预测区间覆盖、轨迹与实验分布的一致性。
5. 数值误差、收敛容差、网格/时间步收敛速率和 Monte Carlo 置信区间；这些是计算质量指标，不是生物硬结构。
6. 随机数均值、方差和独立性可用统计容差验收，但 Brownian 方差随 `dt` 的缩放属于硬结构。

## III. 仅属特定生物系统或特定模型选择的约束

1. Dpp/形态发生素模型 A、B、C 的扩散对象、受体总量、降解方式、源端和远端边界，以及“是否形成有生物意义梯度”的结论。
2. 造血模型中的固定成熟时滞、二倍返回、Hill 反馈、指数 `n,s`、单/双时滞结构和特定正平衡条件。
3. 周期性白细胞减少症的 G–CSF 参数映射及干预方向；特别是 `\tau_S` 的文字—图示冲突不得泛化或隐藏。
4. Morris–Lecar 的钙瞬时门、钾慢门和通道组合；其振荡阈值只绑定参数组。
5. HH 的 `m^3h,n^4`、独立通道、指数速率、温度因子及枪乌贼实验参数；不能作为所有神经细胞的普适方程。
6. 电缆的一维圆柱近似、恒定细胞外电位、具体空间边界；神经网络的 0/1 邻接和线性电耦合方式。
7. Itô/Stratonovich 的物理选择、FPE 二阶截断、附录 B 的具体差分格式及 Marsaglia 发生器均为模型/算法选择；一旦选定，其数学不变量按硬结构验证，但选择本身不是普适生物定律。

## 实现前必须显式处理的原书疑点清单

1. 模型 B 书 112 页含 `b(1)=0` 的比值式不可用。
2. 模型 C 式（4.45）分母疑缺 `X_{\max}`，须做边界与量纲复核。
3. 第 5 章 `q=Q/\theta` 中 `Q` 未定义，须确认是否意指 `N/\theta`。
4. G–CSF 正文称缩短 `\tau_S`，图 5.6 却由 2.8 增至 3.6 天。
5. GHK 式（6.4）氯离子内外方向与常见形式不同，须核对符号约定。
6. 附录 A 式（1.2）的 `x_i\le\infty` 不表示有限有界；Floquet 段对 `C` 使用“负实部”判据疑有误。
7. 附录 A 书 161 页不稳定结点/焦点的判别式条件疑对调，且把周期称为频率。
8. 附录 A 书 166 页上下解标签与最终夹逼方向相反，须按残差重新判定。
9. 附录 B 高维伊藤公式（2.8）随机项疑漏梯度因子及相应求和。
10. 附录 B 1.0 阶格式未声明强/弱阶，且多噪声交叉项处理需限定适用范围。
11. 附录 B 正态随机数公式疑漏因子 2；Marsaglia 第一种二元运算未定义 `x=y` 分支。
