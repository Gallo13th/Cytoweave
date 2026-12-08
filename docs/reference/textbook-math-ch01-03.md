# 雷锦志《系统生物学：建模、分析、模拟》第 1—3 章数学骨架

> 用途：为 AIVC 可组装约束系统提供可追溯的模型结构、近似边界、函数接口和验证规则。
>
> 依据：所给扫描页。下文“原式”指教材公式；“接口”和“AIVC 规则”是由原式派生的实现建议，不冒充教材原有软件设计。

> **记号说明（进入库 API 前必须映射）**：本文保留教材原符号以便逐式核对，因此同一字母可能与[约束系统 §0.4](../design/constraint-system.md#04-实现权威记号与测度契约)的全局注册符号冲突。本文的 `B`（二次变差/扩散矩阵）对应注册符号 `D_qv`，噪声振幅按上下文对应 `G`；`X` 若指空间坐标必须映射为空间坐标分量，`T` 若指时间必须映射为 `t_phys`；`S_i` 是物种标签而非计量矩阵 `S`；`σ` 在本文多数位置表示协方差，注册符号应为 `Σ`。任何公式进入实现前必须先做此映射，不得直接把教材符号当作库符号。本文与[数学基础审计](../audit/foundations.md)的修正条目一一对应；原式、修正与接口建议分列，不互相覆盖。

## 0. 页码、记号与统一数据模型

### 0.1 页码核对规则

扫描文件序号与印刷书页存在固定偏移，不能照搬“`page-008.jpg` 为书第 1 页”的假设：

- `page-008.jpg` 是目录第 4 页；`page-009.jpg` 才是书第 1 页。
- **1 基 PDF 页＝书页＋8；0 基 PDF 索引＝书页＋7；实际图像文件序号＝书页＋8**。例如书第 1 页＝阅读器 PDF 第 9 页＝0 基索引 8＝`page-009.jpg`。
- 第 1 章书 1—25／0 基 PDF 索引 8—32，对应 `page-009.jpg`—`page-033.jpg`。
- 第 2 章书 27—43／0 基 PDF 索引 34—50，对应 `page-035.jpg`—`page-051.jpg`。
- 第 3 章书 44—97／0 基 PDF 索引 51—104，对应 `page-052.jpg`—`page-105.jpg`。

以下均以印刷书页为准。为保留逐项转录记录，后文“／PDF n”中的数字均指 **0 基 PDF 索引**；在阅读器中打开时需加 1。

### 0.2 统一数据模型

- 物种数 \(N\)，反应通道数 \(M\)。离散状态 \(X=(X_1,\ldots,X_N)^T\in\mathbb N_0^N\)；有界启动子等变量另给有限定义域。
- 反应 \(R_j\) 的反应物计量数为 \(m_{ji}\)，产物计量数为 \(n_{ji}\)，状态改变向量为
  \[
  v_j=(v_{j1},\ldots,v_{jN})^T,\qquad v_{ji}=n_{ji}-m_{ji}.
  \]
  矩阵 \(S=(v_1,\ldots,v_M)\) 的维数是 \(N\times M\)，即 `state_delta = S[:, j]`。
- 倾向函数 \(a_j(x)\ge0\) 的单位为时间\(^{-1}\)。浓度模型中的速率、平衡常数和噪声强度必须另行记录量纲，不能把分子计数参数直接当浓度参数。
- 所有模拟器、矩方程和连续近似都应共享同一份 `(species, reactions, S, propensity, units, bounds, conservation)`；转换层必须返回 `assumptions / diagnostics`，不能只返回数值。

---

## 1. 第 1 章：随机化学动力学的基本模型

<a id="source-a-1-1"></a>

### 1.1 状态、倾向函数与状态改变向量

- **原书章节与页码**：§1.1，书 1—3／PDF 8—10，式 (1.1)—(1.3)。
- **忠实公式**：在状态 \(x\) 下，反应 \(R_j\) 在 \([t,t+h)\) 内发生一次的概率为 \(a_j(x)h+o(h)\)，\(a_j\) 是概率变化率而不是有限步长概率；发生后 \(x\mapsto x+v_j\)。教材将无穷小写法记为 \(a_j(x)dt\)。质量作用形式为
  \[
  a_j(x)=c_jh_j(x),\qquad
  a_j(x)\propto\prod_{k=1}^N{x_k\choose m_{jk}},\qquad
  {x_k\choose m_{jk}}=\frac{x_k!}{m_{jk}!(x_k-m_{jk})!}.
  \]
  当 \(x_k\gg m_{jk}\) 时可用幂律近似，但固定整数 \(m_{jk}\ge1\) 时有
  \[
  {x_k\choose m_{jk}}=\frac{x_k^{m_{jk}}}{m_{jk}!}+O(x_k^{m_{jk}-1}).
  \]
  为避免常数混淆，接口把幂律常数另记为
  \[
  \widetilde c_j=\frac{c_j}{\prod_k m_{jk}!},\qquad
  a_j(x)\approx\widetilde c_j\prod_{k=1}^N x_k^{m_{jk}}.
  \]
  若沿用教材的同一个 \(c_j\) 符号，必须显式声明它已在近似式中重新定义，不能把精确组合率的常数原值直接搬入幂律。
- **符号、单位与定义域**：\(x_k\in\mathbb N_0\)；\(m_{jk}\in\mathbb N_0\)；组合数在 \(x_k<m_{jk}\) 时取零。\(a_j\) 单位为时间\(^{-1}\)，\(c_j,\widetilde c_j\) 的量纲分别由所在速率式确定。体积 \(\Omega\) 固定；由计数换成浓度时速率常数必须同步换算。
- **成立假设**：恒温、固定体积、充分混合；反应瞬时完成；等待时间内环境状态决定倾向函数。大数幂律只是组合形式的近似。
- **可派生接口**：
  ```text
  propensity(state, reaction, params, volume, time) -> rate >= 0
  apply_reaction(state, reaction_id, S) -> new_state | infeasible
  reaction_schema(reactants, products, rate_law, units) -> (m, n, v)
  ```
- **必须验证的不变量**：倾向非负；底物不足时倾向为零；\(X+v_j\) 不越出定义域；计量守恒由 \(S\) 逐通道检查；计数与浓度转换后总速率及单位一致。固定回归例：\(c=1,m=2,x=100\) 时精确组合率为 4950，幂律首项为 \(100^2/2!=5000\)，不得写成 10000。

<a id="source-a-1-2"></a>

### 1.2 化学主方程（CME）与生成矩阵

- **原书章节与页码**：§1.2.1—1.2.2，书 3—6／PDF 10—13，式 (1.5) 及有限状态矩阵表达。
- **忠实公式**：
  \[
  \frac{\partial P(x,t)}{\partial t}
  =\sum_{j=1}^M\{a_j(x-v_j)P(x-v_j,t)-a_j(x)P(x,t)\}.
  \]
  不在状态空间内的源状态概率定义为零。有限状态空间、采用**列概率向量**约定时，
  \[
  \dot p=\mathcal Lp,\qquad p(t)=e^{\mathcal L(t-t_0)}p(t_0),
  \]
  其中 \(\mathcal L_{x,y}\)（\(x\ne y\)）收集所有 \(y\to x\) 的速率，
  \[
  \mathcal L_{y,y}=-\sum_{x\ne y}\mathcal L_{x,y}
  =-\sum_{j:v_j\ne0}a_j(y).
  \]
  零增量事件在流入与流出中相消，不能只把其强度加到对角损失项。
- **符号、单位与定义域**：\(P(x,t)\ge0\) 是概率而非密度；\(\sum_xP(x,t)=1\) 适用于完整概率律。\(\mathcal L\) 每元素单位为时间\(^{-1}\)。封闭有限链每列和为零；截取开放子块可以有净流出，必须列出截断集合、外流/吸收记账和舍弃概率，不能把子块重归一后仍称原过程。
- **成立假设**：马尔可夫跳跃过程；同一无穷小区间内多反应同时发生的高阶概率忽略。有限矩阵指数要求有限状态空间；稳态唯一性还需要不可约等条件，不能推广成“任意系统都有唯一稳态”。
- **可派生接口**：
  ```text
  cme_rhs(states, state_index, propensity, S) -> probability_rate
  cme_generator(states, reactions) -> (L, orientation="column_probability")
  cme_evolve(L, p0, t) -> p(t)
  stationary_distribution(L, irreducibility_check=True) -> p | nonunique
  ```
- **必须验证的不变量**：封闭有限链在列概率约定下每列和为零，非对角元非负，对角元非正；完整概率律非负且归一；不可达状态保持零；矩阵指数与逐通道 CME 右端一致。最小回归例为 \(0\to1\) 速率 2、\(1\to0\) 速率 1：初值全在 0 时 \(p_1(t)=2(1-e^{-3t})/3\)，添加任意自事件不改变该解。若改用行向量，必须整体转置并显式记录方向。

<a id="source-a-1-3"></a>

### 1.3 随机模拟算法（SSA）

- **原书章节与页码**：§1.2.3，书 6—8／PDF 13—15。
- **忠实公式**：令 \(a_0(x)=\sum_ja_j(x)\)，则
  \[
  P_0(\tau,x)=e^{-a_0\tau},\qquad
  P(\tau,\mu;x)=a_\mu e^{-a_0\tau}.
  \]
  对独立均匀随机数 \(r_1,r_2\in(0,1]\)，
  \[
  \tau=\frac1{a_0}\ln\frac1{r_1},\qquad
  \sum_{\nu<\mu}a_\nu<r_2a_0\le\sum_{\nu\le\mu}a_\nu,
  \]
  再更新 \(t\leftarrow t+\tau,\ X\leftarrow X+v_\mu\)。
- **符号、单位与定义域**：\(\tau\ge0\) 为时间；\(\mu\in\{1,\ldots,M\}\)；\(P(\tau,\mu;x)\) 对 \(\tau\) 是联合密度，对 \(\mu\) 是离散概率权重。在不含未来输入或计划事件的齐次模型中，\(a_0=0\) 才是吸收／无反应状态，不是数值异常。
- **成立假设**：当前状态到下一事件之间倾向不变；各通道构成同一连续时间马尔可夫过程。时变率必须改用存活函数 \(\exp[-\int_t^{t+h}a_0(x,s)ds]\) 或相应算法；瞬时 \(a_0=0\) 不等于永远吸收。
- **可派生接口**：
  ```text
  ssa_step(state, t, rng) -> (new_state, dt, reaction_id | absorbed)
  ssa_run(initial_state, t_end, rng, max_steps) -> trajectory + stop_reason
  ```
- **必须验证的不变量**：在适用域内等待时间分布为指数分布，通道选择概率为 \(a_\mu/a_0\)；仅在无未来激活时 \(a_0=0\) 才停止而非除以零，含时系统瞬时零强度继续检查未来存活概率；状态中不出现负计数或非法启动子值；同一反应表下 CME 与大量 SSA 样本的矩在统计误差内一致。

<a id="source-a-1-4"></a>

### 1.4 精确均值方程与 ODE 闭合

- **原书章节与页码**：§1.3.1，书 8—10／PDF 15—17，式 (1.16) 及速率方程。
- **忠实公式**：CME 给出的精确均值方程是
  \[
  \frac{d\langle X_i\rangle}{dt}
  =\sum_jv_{ji}\langle a_j(X)\rangle .
  \]
  只有线性倾向，或另加闭合近似 \(\langle a_j(X)\rangle\approx a_j(\langle X\rangle)\)，才得到
  \[
  \dot x_i=\sum_jv_{ji}a_j(x).
  \]
  若 \(z_i=\langle X_i\rangle/\Omega\)，则浓度倾向写作 \(\tilde a_j(z)=a_j(\Omega z)/\Omega\)。
- **符号、单位与定义域**：\(x_i\) 在闭合 ODE 中表示连续化均值，不再保证为整数；\(z_i\) 为浓度；\(\tilde a_j\) 单位为浓度／时间。
- **成立假设**：线性系统可精确闭合；非线性系统的速率方程是矩闭合近似。大分子数可改善近似，但不能把“非线性 ODE”称为“精确均值方程”。
- **可派生接口**：
  ```text
  exact_mean_rhs(moment_model) -> E[a_j] expression
  closed_ode_rhs(x, S, propensity) -> S @ a(x)
  counts_to_concentration_propensity(a, volume) -> a_tilde
  closure_audit(reactions) -> exact_linear | approximation_required
  ```
- **必须验证的不变量**：漂移为 \(Sa\)；守恒量 \(c^TS=0\) 推出 \(c^T\dot x=0\)；线性倾向时闭合式与精确均值式完全相等；非线性时接口必须带 `closure="mean_field"` 标记；浓度和计数速率换算一致。

<a id="source-a-1-5"></a>

### 1.5 协方差方程与涨落—耗散关系

- **原书章节与页码**：§1.3.2，书 10—13／PDF 17—20。
- **忠实公式**：定义
  \[
  A_i(x)=\sum_jv_{ji}a_j(x),\qquad
  B_{ik}(x)=\sum_jv_{ji}v_{jk}a_j(x),
  \]
  则
  \[
  \frac{d\sigma_{ik}}{dt}
  =\langle A_i(X)(X_k-\langle X_k\rangle)\rangle
  +\langle A_k(X)(X_i-\langle X_i\rangle)\rangle
  +\langle B_{ik}(X)\rangle .
  \]
  近稳定平衡点线性化，记原书漂移 Jacobian 为 \(A\)（接口中记 \(J\)）：
  \[
  \dot\sigma=A\sigma+\sigma A^T+B,
  \qquad A\sigma+\sigma A^T+B=0\quad\text{（平衡）}.
  \]
- **符号、单位与定义域**：\(\sigma_{ik}=\operatorname{Cov}(X_i,X_k)\)，单位分别为计数平方；\(A_i\) 为计数／时间，\(B_{ik}\) 为计数平方／时间，\(A_{ik}\) 为时间\(^{-1}\)。连续浓度版本须按相应尺度换算。
- **成立假设**：上述一阶、二阶矩恒等式在矩存在时精确，不要求小波动。若漂移与 \(B\) 均为仿射，则均值和协方差方程精确闭合；非线性漂移使用均值代入时才需要闭合近似。平衡 Lyapunov 方程还需适当稳定性。教材关于非零涨落的表述只适用于仍有活跃涨落通道、非退化等情形，不能覆盖吸收态或零扩散情形。\(B\) 是二次变差率，不是噪声振幅；存在守恒方向时须在固定守恒类的切空间检查 Hurwitz 性，全空间 Lyapunov 残差为零不保证协方差唯一。
- **可派生接口**：
  ```text
  drift(state) -> S @ a
  diffusion(state) -> S @ diag(a) @ S.T
  covariance_rhs(mean, covariance, moment_closure) -> dSigma
  stationary_covariance(J, B) -> Sigma satisfying J Sigma + Sigma J.T + B = 0
  ```
- **必须验证的不变量**：\(B=B^T\succeq0\)，\(\sigma=\sigma^T\succeq0\)；Lyapunov 残差接近零；线性系统下 CME／SSA 的一、二阶矩与方程一致；不能只检查方差对角线而忽略非半正定协方差。

<a id="source-a-1-6"></a>

### 1.6 化学朗之万方程（CLE）

- **原书章节与页码**：§1.4.1—1.4.2，书 13—18／PDF 20—25，式 (1.36)。
- **忠实公式**：两个跳跃条件是：（i）区间内 \(a_j(X(t'))\approx a_j(x)\)，各通道计数近似独立 Poisson，均值和方差均为 \(a_j(x)\tau\)；（ii）\(a_j(x)\tau\gg1\)，可用正态近似。得到伊藤形式
  \[
  dX_i=\sum_jv_{ji}a_j(X)dt+
  \sum_jv_{ji}\sqrt{a_j(X)}dW_j .
  \]
- **符号、单位与定义域**：\(W_j\) 为相互独立的标准 Wiener 过程，\(dW_j\) 的量纲为时间\(^{1/2}\)；\(X_i\) 在此为连续实数近似。白噪声写法 \(dX/dt\) 不严格，应按积分形式理解。
- **成立假设**：同时满足“倾向近似不变”和“每通道事件发生很多次”。两条件可能冲突，必须检查时间步和大分子数；内源噪声按伊藤解释。
- **可派生接口**：
  ```text
  cle_drift_diffusion(x) -> (mu=S @ a, G=S @ diag(sqrt(a)))
  cle_step(x, dt, rng, boundary_policy) -> x_next + diagnostics
  cle_leap_conditions(x, dt) -> (frozen_propensity_ok, large_counts_ok)
  ```
- **必须验证的不变量**：漂移和扩散与 \(A,B\) 一致；Poisson 到大数正态的近似的均值、方差一致；缩小步长时结果稳定。线性计量守恒仍由 \(S\) 保持，但 CLE **不保证整数性或非负性**；越界必须报告，不能暗中截断后仍称原 CLE。

<a id="source-a-1-7"></a>

### 1.7 τ 跳跃

- **原书章节与页码**：§1.4.3，书 18—19／PDF 25—26，式 (1.43)—(1.45)。
- **忠实公式**：
  \[
  X_i(t+\tau)=x_i+\sum_jv_{ji}K_j,
  \qquad K_j\sim\operatorname{Pois}(a_j(x)\tau).
  \]
  教材以 \(\lambda=\sum_jK_jv_j\) 表示总改变，并用期望改变 \(\bar\lambda=\tau\sum_ja_jv_j\) 构造跳跃检查：
  \[
  |a_j(x+\bar\lambda)-a_j(x)|\le\epsilon a_0(x).
  \]
- **符号、单位与定义域**：\(K_j\in\mathbb N_0\)；\(\tau>0\) 为时间；\(\epsilon>0\) 无量纲。\(a_0=0\) 时不等式本身仍可形式代入，但不能据此选择正步长或判断未来激活。
- **成立假设**：步内倾向近似不变，且按通道独立抽取 Poisson 计数。该算法是近似；期望增量检查只是一项诊断，不能证明该步安全。冻结倾向误差、合法后继状态和近似抽样误差必须分别记录；即使期望位移为零，有限方差跳跃仍可能越界。
- **可派生接口**：
  ```text
  tau_leap_condition(x, tau, epsilon) -> accepted + per_channel_change
  tau_leap_step(x, tau, rng) -> new_state | retry_smaller_tau
  choose_tau(x, epsilon, feasibility_bounds) -> tau
  ```
- **必须验证的不变量**：\(a_0=0\) 单独处理；抽样计数非负整数；合法后继检查独立于期望增量诊断，若产生负分子数或非法状态，缩小步长／改用 SSA，不接受该跳跃；冻结倾向与近似误差分别报告；所有严格计量守恒保持。对称游走 \(x=1\) 且两方向强度相同可作为反例：期望位移为零并不排除越过下界。

<a id="source-a-1-8"></a>

### 1.8 Fokker–Planck 方程（FPE）

- **原书章节与页码**：§1.5，书 19—20／PDF 26—27。
- **忠实公式**：
  \[
  \frac{\partial P}{\partial t}
  =-\sum_i\frac{\partial}{\partial x_i}(A_iP)
  +\frac12\sum_{i,k}\frac{\partial^2}{\partial x_i\partial x_k}(B_{ik}P).
  \]
- **符号、单位与定义域**：\(P(x,t)\) 是连续概率密度；\(A\) 是漂移向量，\(B\) 是扩散矩阵；定义域和边界条件必须随模型给出。
- **成立假设**：把离散状态连续化，并在 \(v_{ji}\) 的展开中截断高阶项；不是对任意小分子系统的精确替换。
- **可派生接口**：
  ```text
  fpe_rhs(P_grid, A, B, grid, boundary_condition) -> dP_dt
  fpe_stationary(A, B, grid, boundary_condition) -> P + residual
  compare_cle_fpe_moments(A, B) -> identities
  ```
- **必须验证的不变量**：概率密度非负、积分归一；指定无通量边界时边界概率通量为零；FPE 与 CLE 的漂移及扩散系数一致；截断误差和边界泄漏被量化。

<a id="source-a-1-9"></a>

### 1.9 外源白噪声与有色噪声

- **原书章节与页码**：§1.6，书 20—24／PDF 27—31，式 (1.54)、(1.56)、(1.59)。
- **忠实公式**：弱扰动 \(c_k(t)=\bar c_k+\sigma_k\eta_k(t)\)，对倾向作线性展开并忽略高阶项及 \(\eta_kdW_j\) 交叉项，得到
  \[
  dX_i=\sum_jv_{ji}a_j(X)dt+\sum_jv_{ji}\sqrt{a_j(X)}dW_j
  +\sum_k\sigma_kb_{ki}(X)dN_k,
  \]
  \[
  b_{ki}=\left.\sum_jv_{ji}\frac{\partial a_j}{\partial c_k}\right|_{\bar c}.
  \]
  内源 \(W_j\) 用伊藤，外源 \(N_k\) 按原书采用斯特拉托诺维奇。转伊藤后漂移增加
  \[
  \frac12\sum_k\sigma_k^2d_{ki},\qquad
  d_{ki}=\sum_\ell b_{k\ell}\frac{\partial b_{ki}}{\partial X_\ell}.
  \]
  有色噪声模型为
  \[
  d\eta=-\frac\eta\tau dt+\sqrt{\frac2\tau}dW.
  \]
  仅在单位方差平稳初始化下，
  \[
  \langle\eta(t)\eta(t')\rangle=e^{-|t-t'|/\tau}.
  \]
  若从 \(\eta(0)=0\) 出发，则 \(\operatorname{Var}\eta(t)=1-e^{-2t/\tau}\)，不能在 \(t=0\) 使用平稳协方差式。
- **符号、单位与定义域**：\(N_k,W\) 为标准 Brownian 过程；\(\tau>0\) 是相关时间；\(\sigma_k\) 的量纲由 \(c_k\) 和噪声归一化共同决定，不能一律标成速率。白噪声相关中的 \(\delta(t)\) 是狄拉克分布；书 22 将其印成离散 1／0，本文按狄拉克 \(\delta\) 理解并保留此疑义记录。
- **成立假设**：外源扰动弱；倾向可线性展开；混合噪声转换必须匹配随机积分解释。OU 的指数协方差结论要求平稳初始化，非平稳初值须使用相应时变均值和方差；OU 与白噪声闭式不能混用。
- **可派生接口**：
  ```text
  extrinsic_sensitivity(propensity, rate_name, state) -> b[k, i]
  stratonovich_to_ito(b, sigma) -> drift_correction
  ou_step(eta, correlation_time, dt, rng) -> eta_next
  noise_model(metadata) -> {intrinsic="Ito", extrinsic="Stratonovich"|"Ito", color}
  ```
- **必须验证的不变量**：零外源噪声严格退回 CLE；乘法噪声转伊藤时漂移修正不漏项；OU 平稳方差为 1、相关函数为指数；噪声时间相关和强度单位明确；不能把弱噪声展开用于强噪声而不重新验证。

---

## 2. 第 2 章：基因表达与内外源涨落

<a id="source-a-2-1"></a>

### 2.1 启动子—mRNA—蛋白质六通道模型

- **原书章节与页码**：§2.2.1—2.2.2，书 29—31／PDF 36—38，式 (2.1) 及均值、平衡式。
- **忠实公式**：状态 \(X=(X_1,X_2,X_3)\) 依次为激活启动子、mRNA、蛋白质。六组 \((a_j,v_j)\) 为
  \[
  \begin{aligned}
  &\lambda_1^+(n-X_1),(1,0,0);&&\lambda_1^-X_1,(-1,0,0);\\
  &\lambda_2X_1,(0,1,0);&&\delta_2X_2,(0,-1,0);\\
  &\lambda_3X_2,(0,0,1);&&\delta_3X_3,(0,0,-1).
  \end{aligned}
  \]
  因倾向均为线性，均值方程精确闭合：
  \[
  \dot{\langle X_1\rangle}=\lambda_1^+(n-\langle X_1\rangle)-\lambda_1^-\langle X_1\rangle,
  \]
  \[
  \dot{\langle X_2\rangle}=\lambda_2\langle X_1\rangle-\delta_2\langle X_2\rangle,\qquad
  \dot{\langle X_3\rangle}=\lambda_3\langle X_2\rangle-\delta_3\langle X_3\rangle.
  \]
  平衡时
  \[
  \langle X_1\rangle=g_1n,\quad \langle X_2\rangle=g_2\langle X_1\rangle,\quad
  \langle X_3\rangle=g_3\langle X_2\rangle,
  \]
  \[
  g_1=\frac{\lambda_1^+}{\lambda_1^++\lambda_1^-},\qquad
  g_2=\frac{\lambda_2}{\delta_2},\qquad g_3=\frac{\lambda_3}{\delta_3}.
  \]
- **符号、单位与定义域**：\(X_1\in\{0,\ldots,n\}\)，\(X_2,X_3\in\mathbb N_0\)；教材参数 \(\lambda_1^\pm,\lambda_2,\lambda_3,\delta_2,\delta_3\) 均为秒\(^{-1}\)，\(n\) 为启动子总数。
- **成立假设**：固定启动子拷贝数；转录与激活启动子数成正比，翻译与 mRNA 数成正比，降解为一阶过程；充分混合。
- **可派生接口**：
  ```text
  gene_expression_reactions(n, rates) -> six (propensity, state_delta) pairs
  gene_mean_rhs(mean, n, rates) -> exact mean derivative
  gene_equilibrium(n, rates) -> (mean, gains)
  ```
- **必须验证的不变量**：\(0\le X_1\le n\)，mRNA／蛋白质非负；六通道与 CME 一一对应；均值的线性闭合无近似项；平衡残差为零；\(g_1\in[0,1]\)，所有速率为正时 \(g_2,g_3>0\)。

<a id="source-a-2-2"></a>

### 2.2 平衡协方差、相对方差与转录爆发

- **原书章节与页码**：§2.2.3，书 31—33／PDF 38—40，式 (2.6)—(2.10)。
- **忠实公式**：平衡协方差满足 \(A\sigma+\sigma A^T+B=0\)，其中
  \[
  A=\begin{pmatrix}-\delta_1&0&0\\\lambda_2&-\delta_2&0\\0&\lambda_3&-\delta_3\end{pmatrix},
  \quad
  B=\operatorname{diag}(2\lambda_1^-\langle X_1\rangle,2\delta_2\langle X_2\rangle,2\delta_3\langle X_3\rangle),
  \]
  \(\delta_1=\lambda_1^++\lambda_1^-\)，\(\tau_i=1/\delta_i\)。定义
  \[
  \eta_{ij}=\frac{\sigma_{ij}}{\langle X_i\rangle\langle X_j\rangle},
  \qquad \eta_i^2=\eta_{ii}.
  \]
  原书给出
  \[
  \eta_1^2=\frac{1-g_1}{\langle X_1\rangle},\qquad
  \eta_2^2=\frac1{\langle X_2\rangle}
  +\frac{\tau_1}{\tau_1+\tau_2}\frac{1-g_1}{\langle X_1\rangle},
  \]
  \[
  \begin{aligned}
  \eta_3^2={}&\frac1{\langle X_3\rangle}
  +\frac{\tau_2}{\tau_3+\tau_2}\left(\frac1{\langle X_2\rangle}
  +\frac{\tau_1}{\tau_1+\tau_2}\frac{1-g_1}{\langle X_1\rangle}\right)\\
  &+\frac{1-g_1}{\langle X_1\rangle}
  \frac{\tau_1}{\tau_1+\tau_2}\frac{\tau_2}{\tau_2+\tau_3}
  \frac{\tau_1\tau_3/\tau_2}{\tau_1+\tau_3}.
  \end{aligned}
  \]
  快启动子极限为
  \[
  \eta_3^2\approx\frac1{\langle X_3\rangle}
  +\frac{\tau_2}{\tau_3+\tau_2}\frac1{\langle X_2\rangle}.
  \]
- **符号、单位与定义域**：\(\eta_i^2\) 为无量纲相对方差；\(\tau_i\) 为时间；\(g_1\) 无量纲且 \(0\le g_1\le1\)。零均值时相对方差无定义，应返回缺失而非除以零。
- **成立假设**：上述线性六通道系统处于平衡；协方差由局部线性模型精确给出。慢启动子 \(\tau_1\gg\tau_2,\tau_3\) 对应转录爆发；快启动子式是极限近似。
- **可派生接口**：
  ```text
  gene_stationary_covariance(n, rates) -> Sigma
  relative_covariance(mean, Sigma) -> eta with zero_mean_mask
  promoter_regime(tau) -> {"slow", "fast", "intermediate"} + tolerance
  ```
- **必须验证的不变量**：\(\sigma\succeq0\)，\(\eta_i^2\ge0\)；\(B\) 与 \(A\sigma+\sigma A^T\) 相互抵消；启动子来源项随 \(g_1\to1\) 消失；快启动子式与完整式在相应极限一致；不能把“方差总体随分子数降低”解释为每个参数方向都严格单调。

<a id="source-a-2-3"></a>

### 2.3 内外源噪声共同模型与弱噪声修正

- **原书章节与页码**：§2.3.1—2.3.3，书 35—39／PDF 42—46；适用边界见 §2.4，书 42／PDF 49。
- **忠实公式**：对速率作弱外源扰动
  \[
  \lambda_i(t)=\lambda_i+f_{\lambda_i}\eta_{\lambda_i}(t),\qquad
  \delta_i(t)=\delta_i+f_{\delta_i}\eta_{\delta_i}(t).
  \]
  内源 CLE 是在六通道漂移上逐一加入 \(v_j\sqrt{a_j(X)}dW_j\)。外源项按教材的斯特拉托诺维奇解释；统一转为伊藤后，式 (2.25)—(2.27) 给出
  \[
  \lambda_{1,\mathrm{obs}}^\pm=\lambda_1^\pm-\tfrac12f_{\lambda_1^\pm}^2,
  \qquad
  \delta_{i,\mathrm{obs}}=\delta_i-\tfrac12f_{\delta_i}^2.
  \]
  转录、翻译产生速率本身不作此漂移修正；降解与启动子切换速率作修正。教材弱噪声条件为
  \[
  f_c<\sqrt{2c},
  \]
  并定义 \(F_c=f_c^2/c\)、\(\zeta_c=f_c^2/c_{\rm obs}\)、\(k_i=[1-\tfrac12\zeta_{\delta_i}]^{-1}\)。
- **符号、单位与定义域**：\(c\) 代表相应速率参数；\(f_c\) 的量纲取决于白噪声归一化，须与 \(c\) 一同记录。这里的 \(F_c\) 是本章对参数噪声定义的“Fano 因子”，**不是**通常分子计数的“方差／均值”。
- **成立假设**：弱外源白噪声；倾向对速率线性展开；忽略高阶项和内外源交叉项。由 \(c_{\rm obs}=c-f_c^2/2\) 可知有效均值率为正只需 \(f_c^2<2c\)；但 \(k=[1-f_c^2/(2c_{\rm obs})]^{-1}\) 有限且为正还需 \(f_c^2<c\)。当 \(c>0\) 且 \(c\le f_c^2<2c\) 时不得直接输出该有限二阶修正公式。真实上游噪声常为有色噪声，§2.4 明确限制这些闭式结果的直接适用范围。\(n=1\) 时 CLE 大数推导条件并不满足，用其均值和二阶矩须特别谨慎。
- **可派生接口**：
  ```text
  weak_external_rates(c, f_c) -> (c_obs, weak_noise_ok)
  gene_cle_with_extrinsic(state, rates, noise, convention) -> drift, diffusion
  ito_drift_correction_from_rate_noise(...) -> corrected drift
  ```
- **必须验证的不变量**：\(f_c=0\) 时退回无外源模型；分别检查 \(c_{\rm obs}>0\) 与 \(k\) 的有限正性条件，不能只检查前者；伊藤／斯特拉托诺维奇转换一致；总协方差半正定。外源噪声可经上游分子和速率相关性产生间接涨落，不能强制把总方差拆成两个独立加项。

---

## 3. 第 3 章：基因调控网络的结构与动力学

<a id="source-a-3-1"></a>

### 3.1 快慢尺度分离与拟平衡

- **原书章节与页码**：§3.1.1，书 45—49／PDF 52—56。
- **忠实公式**：离子通道比例满足
  \[
  x_C+x_O+x_I=1.
  \]
  快过程 \(C\leftrightarrow O\) 拟平衡给出 \(x_C=K_1x_O\)。定义慢组合 \(y=x_C+x_O\)，则
  \[
  x_O=\frac{y}{1+K_1},\qquad x_C=\frac{K_1y}{1+K_1},
  \]
  再由完整方程求慢变量 \(\dot y=-V_2\)。教材以无量纲小参数 \(\epsilon=k_2^-/k_1^-\) 分离快、慢时间尺度。
- **符号、单位与定义域**：\(x_C,x_O,x_I\in[0,1]\) 为比例；\(K_1,\epsilon\) 无量纲；\(V_2\) 是慢失活净流，单位由比例对时间的方程决定。
- **成立假设**：快开关相对慢失活足够快，快流近似为零；近似必须同完整模型或实验比较。
- **可派生接口**：
  ```text
  reduce_fast_slow(state, rates, conservation) -> slow_rhs, algebraic_map
  fast_slow_error(full_rhs, reduced_rhs, epsilon) -> diagnostics
  ```
- **必须验证的不变量**：比例和为 1 且各比例位于 \([0,1]\)；代数映射满足快流约束；慢组合不能漏掉快变量内部交换。**不能因拟平衡就把原方程的 \(dx_C/dt\) 或 \(dx_O/dt\) 单独置零。**

<a id="source-a-3-2"></a>

### 3.2 米氏函数、Hill 函数与带本底调控

- **原书章节与页码**：§3.1.2，书 50—53／PDF 57—60，式 (3.22)、(3.24)、(3.28)—(3.29)。
- **忠实公式**：米氏产物速率
  \[
  v=\frac{CE_{\rm total}[S]}{K+[S]},\qquad
  C=\frac{k_2k_3}{k_2+k_3},\qquad
  K=\frac{k_1^-+k_2}{k_1^+(1+k_2/k_3)}.
  \]
  Hill 形式
  \[
  v=\frac{CE_{\rm total}[S]^n}{K^n+[S]^n},
  \]
  \(n=1\) 退化为米氏式。抑制形式包括 \(CK/(K+X)\) 与 \(CK^n/(K^n+X^n)\)。带本底转录：
  \[
  v=k_3\left[\rho+(1-\rho)\frac{X^n}{K^n+X^n}\right],
  \qquad \rho=k_2/k_3<1\quad\text{（激活）},
  \]
  \[
  v=k_2\left[\rho+(1-\rho)\frac{K^n}{K^n+X^n}\right],
  \qquad \rho=k_3/k_2<1\quad\text{（抑制）}.
  \]
- **符号、单位与定义域**：\([S],X,K,E_{\rm total}\) 为浓度，\(K\) 与 \(X\) 同单位；\(n,\rho\) 无量纲；\(C,k_2,k_3\) 为时间\(^{-1}\)；\(v\) 为浓度／时间。通常 \(X\ge0,n>0,K>0,0\le\rho<1\)。
- **成立假设**：复合物拟平衡、酶总量守恒；Hill 函数是有效近似，不反推出真实协同机制只有全有／全无中间态。
- **可派生接口**：
  ```text
  michaelis_menten(S, E_total, rates) -> rate
  hill_activate(X, K, n, basal, induced) -> rate
  hill_repress(X, K, n, basal, induced) -> rate
  regulation_invariants(rate_function, K, n) -> endpoint, monotonicity, half_saturation
  ```
- **必须验证的不变量**：速率非负；激活单调不减、抑制单调不增；端点和半饱和值正确；米氏式满足 \(v(K)=v_{\max}/2\)；启动子比例满足 \([D]+[D^*]=1\)；分母始终为正。

<a id="source-a-3-3"></a>

### 3.3 非均匀采样的洛姆周期图

- **原书章节与页码**：§3.1.3，书 53—55／PDF 60—62，多重检验修正式 (3.33)。
- **忠实公式**：教材用洛姆周期图处理非均匀采样，并给出多重检验关系
  \[
  z=-\ln[1-(1-p)^{1/M}].
  \]
- **符号、单位与定义域**：\(p\in(0,1]\) 为**全扫描假警概率**，\(M\ge1\) 为独立检验频率数，\(z\ge0\) 为周期图峰高统计量；时间和角频率单位互为倒数。在指定归一化、单频零假设满足 \(P(Z>z)=e^{-z}\) 且频点独立时，
  \[
  p=P(\max_iZ_i>z)=1-(1-e^{-z})^M,
  \]
  反解才得到上式。\(p=0\) 对应无限阈值，不作为有限数值输入。
- **成立假设**：周期图噪声模型、归一化及独立／有效独立频率数假设成立；频点相关或归一化改变时不保证此式，非均匀采样的混叠和窗函数仍需检查。
- **可派生接口**：
  ```text
  lomb_scargle(times, values, frequencies) -> power, period
  lomb_false_alarm(p, M) -> z
  rhythm_evidence(series) -> peak + significance + sampling_diagnostics
  ```
- **必须验证的不变量**：\(0<p\le1\)、\(M\ge1\)、\(z\ge0\)，输入明确标为全扫描概率；频点扫描和多重检验不能省略。回归例 \(z=\ln10,M=2\) 时单频尾概率为 0.1、全局为 0.19，代入 \(p=0.19\) 应返回 \(\ln10\)。周期峰只是软统计证据，**不等于已证明极限环或某一分子反馈机制**。

<a id="source-a-3-4"></a>

### 3.4 正反馈、协作性与双稳态

- **原书章节与页码**：§3.2，书 55—60／PDF 62—67，式 (3.34)—(3.38)。
- **忠实公式**：取 \(x_0=1\) 的无量纲写法，
  \[
  \frac R{R_T}=\frac1{1+(x/x_0)^n},\qquad
  \tau_x\dot x=\beta y-x,\qquad
  \tau_y\dot y=\frac{\alpha}{1+R/R_0}-y.
  \]
  平衡点满足 \(x=\beta y\) 及
  \[
  y=\alpha\frac{1+(\beta y)^n}{\rho+(\beta y)^n},
  \qquad \rho=1+R_T/R_0>1.
  \]
  \(n=2\) 时化为
  \[
  y^3-\alpha y^2+\frac{\rho}{\beta^2}y-\frac{\alpha}{\beta^2}=0.
  \]
  鞍结边界由重根得到
  \[
  \rho=(1+2\theta)(1+2/\theta),\qquad
  \alpha\beta=\frac{(2+\theta)^{3/2}}{\theta^{1/2}},\qquad\theta>0.
  \]
  原书在共同时间尺度下写 \(\lambda_{1,2}=-1\pm\sqrt{a\beta}\)，故 \(a\beta<1\) 稳定、\(a\beta>1\) 不稳定；其中 \(a=\partial_x[\alpha(1+x^n)/(\rho+x^n)]|_{x^*}\)。
- **符号、单位与定义域**：\(x,y\) 可取无量纲表达量；\(\tau_x,\tau_y>0\) 为时间；\(\alpha,\beta,\rho,n\) 为相应无量纲参数；只接受 \(x^*,y^*\ge0\) 的物理根。
- **成立假设**：有效 Hill 调控及二变量模型成立；\(n=1\) 不可能产生该模型双稳态，双稳还要求合适的 \(\alpha,\beta,\rho\)。共同时间尺度的特征值公式不能直接用于未缩放的原始 \(\tau_x,\tau_y\) 方程。
- **可派生接口**：
  ```text
  positive_feedback_equilibria(alpha, beta, rho, n) -> nonnegative real roots
  jacobian(x_eq, y_eq, tau_x, tau_y, params) -> J
  saddle_node_boundary(theta) -> (rho, alpha_beta)
  bifurcation_scan(parameter_grid) -> roots + stability + hysteresis
  ```
- **必须验证的不变量**：平衡方程残差接近零；根为实且非负；稳定性由含实际时间尺度的 Jacobian 计算。三根情形通常高／低稳定、中间不稳定，但实现仍须计算特征值；正反馈或 \(n>1\) 单独都不是双稳的充分条件。

<a id="source-a-3-5"></a>

### 3.5 外源噪声诱导的乳糖操纵子状态切换

- **原书章节与页码**：§3.3.1，书 60—62／PDF 67—69，式 (3.40)—(3.41)。
- **忠实公式**：对参数 \(\alpha\) 作替换
  \[
  \alpha\to\alpha\eta(t),\qquad
  \eta(t)=\frac{e^{\sigma\xi(t)}}{\langle e^{\sigma\xi(t)}\rangle},
  \]
  其中 \(\xi(t)\) 为标准白噪声，\(\sigma>0\)；弱扰动时 \(\eta(t)\approx1+\sigma\xi(t)\)，即 \(\alpha\to\alpha(1+\sigma\xi(t))\)。模型写为
  \[
  \tau_x\frac{dx}{dt}=\beta y-x,\qquad
  \tau_y\frac{dy}{dt}
  =\alpha\eta(t)\frac{1+(x/x_0)^n}{\rho+(x/x_0)^n}-y.
  \]
- **符号、单位与定义域**：\(\sigma\) 为无量纲扰动强度；其余符号同 §3.4。**限用校正**：点值白噪声不是有限方差随机变量，不能把上式逐点指数化后直接声称 \(\eta(t)>0\) 且均值为 1。若明确改用有限方差高斯变量 \(Z\sim N(0,v)\)，则可定义 \(\eta=e^{\sigma Z-\sigma^2v/2}\)，此时才有严格均值 1；这是另一个噪声定义。教材的 \(t=10\)、初始高／低状态和具体参数是数值实验设置，不是通用阈值。
- **成立假设**：双稳参数区、参数接近临界值、系统响应足够快，且外源噪声足够强。采用白噪声时只保留弱扰动形式或另给严格随机积分解释；采用上述对数正态乘子时必须声明有限方差高斯变量。教材指出强噪声与“稳定状态仍清晰可辨”之间存在张力，单向和双向切换并不对称。
- **可派生接口**：
  ```text
  lognormal_multiplier(rng, sigma, normalization) -> eta
  simulate_noisy_switch(initial_state, params, noise, t_end) -> trajectory
  ensemble_switch_stats(trajectories, state_classifier) -> switch probability, direction, time
  ```
- **必须验证的不变量**：乘子非负且长期均值约为 1；\(\sigma=0\) 退回确定性双稳模型；状态分类阈值、首达时间和驻留时间定义固定；噪声实现和随机种子可复现。教材未在此处给出通用 Kramers 率公式，不得自行补成双势阱普适定律。

<a id="source-a-3-6"></a>

### 3.6 λ 阻抑物：拟平衡约化、双稳及外源扰动

- **原书章节与页码**：§3.3.2，书 62—68／PDF 69—75，式 (3.42)—(3.54)。
- **忠实公式**：快结合／解离拟平衡及 DNA 总量守恒给出
  \[
  Y=K_1X^2,\quad U=K_1K_2DX^2,\quad
  V=\sigma_1K_1K_2DX^2,\quad
  Z=\sigma_2(K_1K_2)^2DX^4,
  \]
  \[
  D_T=D+U+V+Z
  =D[1+(1+\sigma_1)K_1K_2X^2+\sigma_2K_1^2K_2^2X^4].
  \]
  约化 ODE 式 (3.47) 为
  \[
  \frac{dX}{dT}
  =\frac{nk_tK_1K_2D_TX^2}
  {1+(1+\sigma_1)K_1K_2X^2+\sigma_2K_1^2K_2^2X^4}-k_dX+r.
  \]
  以 \(x=X\sqrt{K_1K_2}\)、\(t=k_dT\) 无量纲化后，式 (3.49) 为
  \[
  \frac{dx}{dt}=\frac{\alpha x^2}{1+(1+\sigma_1)x^2+\sigma_2x^4}-x+\gamma.
  \]
  平衡点满足式 (3.52)
  \[
  \alpha x^2+(\gamma-x)[1+(1+\sigma_1)x^2+\sigma_2x^4]=0.
  \]
  本底表达受扰时，式 (3.53) 仅将 \(\gamma\) 换成 \(\gamma\eta(t)\)。
- **符号、单位与定义域**：\(X,Y,D,U,V,Z,D_T\) 为浓度；\(K_1,K_2\) 的单位为浓度\(^{-1}\)；\(k_t,k_d\) 为时间\(^{-1}\)，\(r\) 为浓度／时间；\(\sigma_1,\sigma_2,x,t,\alpha,\gamma\) 无量纲；所有浓度非负。
- **成立假设**：二聚化和启动子结合远比转录、翻译及降解快；OR2 结合激活，OR3 结合抑制；平均每个激活启动子产生 \(n\) 个蛋白质。具体双稳区间依赖参数，不能照搬图例数值。
- **可派生接口**：
  ```text
  lambda_repressor_reduce(X, params) -> algebraic_species + reduced_rhs
  lambda_repressor_equilibria(alpha, gamma, sigma1, sigma2) -> positive roots
  lambda_repressor_with_noise(param_to_perturb, eta) -> stochastic_rhs
  ```
- **必须验证的不变量**：DNA 各形态之和为 \(D_T\)；分母严格为正；平衡根非负且代回残差为零；无量纲化前后轨道可相互换算；扰动降解率时不能沿用把 \(k_d\) 当固定时间尺度的旧无量纲式。
- **扫描疑义**：书 64 在式 (3.45)—(3.46) 后有一行以 \(D\) 开头却写成 \(K_1K_2X^2/\cdots\)，与前后守恒式不一致；本文以已核对的式 (3.47)、(3.49) 为准，不把该行作为硬约束。式 (3.50) 根号下标及式 (3.54) 末项也有排印疑义，接口应由明确的有量纲方程重新推导，不能盲抄。

<a id="source-a-3-7"></a>

### 3.7 内部噪声诱导的双基因互抑切换

- **原书章节与页码**：§3.3.3，书 68—71／PDF 75—78，式 (3.55)—(3.57)、表 3.1。
- **忠实公式**：状态为 \((N_A,N_B,r_A,r_B)\)。表 3.1 的八通道为
  \[
  \begin{array}{c|c|c}
  j&a_j&v_j=(\Delta N_A,\Delta N_B,\Delta r_A,\Delta r_B)\\\hline
  1&\alpha_0N_A(1-r_A)&(-1,0,1,0)\\
  2&\alpha_1r_A&(1,0,-1,0)\\
  3&\alpha_0N_B(1-r_B)&(0,-1,0,1)\\
  4&\alpha_1r_B&(0,1,0,-1)\\
  5&g_A(1-r_A)&(1,0,0,0)\\
  6&d_AN_A&(-1,0,0,0)\\
  7&g_B(1-r_B)&(0,1,0,0)\\
  8&d_BN_B&(0,-1,0,0)
  \end{array}
  \]
  **状态表语义警示（暂缓作为互抑参考实现）**：把坐标重排为 \((N_A,r_A)\mid(N_B,r_B)\) 后，表中每行只改变一个块，且其强度也只读取同一个块。因此按表得到的生成元为 \(H_1\otimes I+I\otimes H_2\)，乘积初始律始终保持乘积，不能据此声称两个块交叉依赖。表头、索引和“互抑”叙述之间须核对来源；在核清前不得猜测替换规则。
  对称 ODE 模型的平衡点为
  \[
  [A]=[B]=\frac{\sqrt{1+4kg/d}-1}{2k},
  \qquad k=\alpha_0/\alpha_1,
  \]
  其中 \(g_A=g_B=g,d_A=d_B=d\)。边际分布为
  \[
  P(N_A,N_B)=\sum_{r_A,r_B}P(N_A,N_B,r_A,r_B).
  \]
- **符号、单位与定义域**：\(N_A,N_B\in\mathbb N_0\)，\(r_A,r_B\in\{0,1\}\)；\(g_A,g_B\) 为计数／时间，\(d_A,d_B,\alpha_1\) 为时间\(^{-1}\)，\(\alpha_0\) 的计数模型单位为计数\(^{-1}\)时间\(^{-1}\)。浓度 ODE 中相应量是平均浓度／占位比例。
- **成立假设**：每个基因单拷贝；两种蛋白与 DNA 的结合率、解离率相同；忽略 mRNA 细节；确定性近似只有一个稳定平衡点，离散随机模型用 SSA。上述是模型叙述的假设，但当前转录状态表并未实现跨块依赖，故“强结合时出现三峰及切换”不能由该表直接复现或作为其回归结论，更不是所有参数的普适定理。
- **可派生接口**：
  ```text
  toggle_reactions(gA, gB, dA, dB, alpha0, alpha1) -> eight channels
  toggle_marginal(joint_probability) -> P_NA_NB
  detect_noise_induced_switch(trajectory, classifier) -> events + confidence
  compare_ode_ssa(ode_mean, ssa_ensemble) -> discrepancy
  ```
- **必须验证的不变量**：\(r_X\) 只能为 0／1，蛋白计数非负；结合与解离通道的 \(v_j\) 和符号严格一致；边际分布非负归一；增加块可分离性和乘积律保持测试，未通过跨块依赖证据核对前暂停使用该表验证互抑切换。ODE 与 SSA 不一致时不得用 ODE 均值替代随机稳态；多峰性、切换率和驻留时间须由样本统计及误差条支持。

<a id="source-a-3-8"></a>

### 3.8 阿特金森振子：约化与平面稳定性

- **原书章节与页码**：§3.4.1，书 72—76／PDF 79—83，式 (3.58)—(3.65)。
- **忠实公式**：磷酸化拟平衡给出
  \[
  [NRI-P]=k_{eq}[NRI],\qquad k_{eq}=\frac{k_1}{k_{-1}+\delta_5}.
  \]
  经无量纲化并进一步对快转录过程拟平衡，教材得到二阶系统式 (3.65)：
  \[
  \frac{dx_2}{dt}=\lambda_1\left(1+\alpha_1\frac{x_4^{n_1}}{1+x_4^{n_1}}\right)-x_2,
  \]
  \[
  \frac{dx_4}{dt}=\beta_4\left[\lambda_3\left(1+\alpha_2\frac{(x_4/a)^{n_2}}{1+(x_4/a)^{n_2}}\right)
  \frac1{1+x_2^{n_3}}-x_4\right].
  \]
- **符号、单位与定义域**：\(x_2,x_4\) 为无量纲蛋白质尺度；\(\lambda_1,\lambda_3,\alpha_1,\alpha_2,a,\beta_4,n_i\) 为无量纲参数；状态非负。原五变量模型中 \(\lambda_i,\delta_i,k_1,k_{-1}\) 为时间\(^{-1}\)，调控输入为浓度。
- **成立假设**：先假设磷酸化快，再假设 mRNA 转录快；教材平面分析取 \(n_3=1\)。唯一不稳定平衡点、正解有界等条件共同用于论证非平凡周期解，不能把一个正 trace 当成任意系统的充分条件。
- **可派生接口**：
  ```text
  atkinson_reduced_rhs(x2, x4, params) -> (dx2, dx4)
  nullclines_and_equilibria(params) -> curves + nonnegative roots
  planar_stability(rhs, equilibrium) -> trace, determinant, eigenvalues
  validate_atkinson_reduction(full_model, reduced_model) -> error + regime
  ```
- **必须验证的不变量**：非负解保持非负、有界性得到数值／理论检查；平衡点同时位于两条零斜率线；平面渐近稳定要求 \(\operatorname{tr}J<0\) 且 \(\det J>0\)，失稳判定需结合二者；周期解存在性结论不得直接外推到未约化高维模型。

<a id="source-a-3-9"></a>

### 3.9 随机激励振子

- **原书章节与页码**：§3.4.2，书 76—82／PDF 83—89，式 (3.66)—(3.72)。
- **忠实公式**：对快启动子、快 mRNA 和快激活蛋白作拟平衡，教材将系统约化为 \(R,C\) 两慢变量。定义
  \[
  \rho(R)=\frac{\beta_A}{\delta_{M_A}(\gamma_CR+\delta_A)},\qquad K_d=\theta_A/\gamma_A,
  \]
  \[
  \widetilde A(R)=\frac12[\alpha'_A\rho(R)-K_d]
  +\frac12\sqrt{[\alpha'_A\rho(R)-K_d]^2+4\alpha_A\rho(R)K_d}.
  \]
  式 (3.70) 为
  \[
  \frac{dR}{dt}=\frac{\beta_R}{\delta_{M_R}}
  \frac{\alpha_R\theta_R+\alpha'_R\gamma_R\widetilde A(R)}
  {\theta_R+\gamma_R\widetilde A(R)}
  -\gamma_C\widetilde A(R)R+\delta_AC-\delta_RR,
  \]
  \[
  \frac{dC}{dt}=\gamma_C\widetilde A(R)R-\delta_AC.
  \]
  平衡点满足
  \[
  C^*=\frac{\gamma_C}{\delta_A}\widetilde A(R^*)R^*
  \]
  及原书式 (3.71) 的 \(R^*\) 固定点方程。
- **符号、单位与定义域**：\(A,R,C\) 为浓度（教材把体积归一化后也可解释为平均分子数）；\(\delta,\theta\) 为时间\(^{-1}\)，\(\gamma\) 为浓度\(^{-1}\)时间\(^{-1}\)，\(\beta\) 为时间\(^{-1}\)，转录速率 \(\alpha\) 与 mRNA 降解率组合后给出浓度尺度。
- **成立假设**：启动子结合／解离、转录和激活蛋白动力学足够快；确定性稳定平衡接近临界时，离散内源噪声可反复激发大幅回返轨道。该现象不是确定性模型中自动存在的极限环。
- **可派生接口**：
  ```text
  stochastic_excitable_reduce(params) -> A_tilde(R), R_rhs, C_rhs
  excitable_equilibrium(params) -> (R_star, C_star)
  compare_full_reduced_excitable(full, reduced) -> trajectory error
  stochastic_excitation_stats(ensemble) -> interspike interval, amplitude, regularity
  ```
- **必须验证的不变量**：\(D_A+D'_A=1\)、\(D_R+D'_R=1\)；所有浓度非负；\(\widetilde A(R)\) 取物理正根；完整模型与约化模型在声称的快慢区比较；随机激励的规则程度由脉冲间隔和振幅分布衡量，不能把单次样本轨道的峰当作硬周期约束。

<a id="source-a-3-10"></a>

### 3.10 离散／分布时滞与负反馈 Hopf 条件

- **原书章节与页码**：§3.4.3，书 82—85／PDF 89—92，式 (3.73)—(3.84)。
- **忠实公式**：基本模型为
  \[
  \frac{dX}{dt}=\frac{a}{1+(Z/K)^p}-bX.
  \]
  离散时滞 \(Z(t)=X(t-\tau)\)；分布时滞为
  \[
  Z(t)=\int_{-\infty}^{t}X(s)G_c^n(t-s)ds,
  \qquad G_c^n(s)=\frac{c^{n+1}}{n!}s^ne^{-cs}.
  \]
  它等价于 \(n+1\) 个节点的线性链
  \[
  \dot Z_0=c(X-Z_0),\qquad \dot Z_j=c(Z_{j-1}-Z_j),\quad j=1,\ldots,n,
  \]
  并以 \(Z_n\) 替代 \(Z\)。核均值为 \((n+1)/c\)，峰值位置才是 \(n/c\)（\(n>0\)）。链初值必须由同一个过去历史的卷积确定；例如常历史 \(h\equiv1\) 时所有链节点初值均为 1，不能擅设为 0。无量纲离散时滞式 (3.79)：
  \[
  \dot x=\frac1{1+x_\tau^p}-\delta x,\qquad x_\tau=x(t-\tau).
  \]
  唯一平衡点满足 \(\delta x^*[(x^*)^p+1]=1\)。线性化给出
  \[
  \dot y=-\phi y(t-\tau)-\delta y(t),\qquad
  \phi=\frac{p(x^*)^{p-1}}{[1+(x^*)^p]^2}>0,
  \]
  特征方程为
  \[
  \lambda+\delta=-\phi e^{-\lambda\tau}.
  \]
  代入 \(\lambda=i\omega\) 得实虚部
  \[
  \delta=-\phi\cos(\omega\tau),\qquad
  \omega=\phi\sin(\omega\tau).
  \]
  有限非零频率要求 \(\phi>\delta>0\)，此时
  \[
  \omega=\sqrt{\phi^2-\delta^2},\qquad
  \tau_{crit}=\frac{\cos^{-1}(-\delta/\phi)}{\omega},
  \]
  临界附近线性周期估计为 \(2\pi/\omega\)。等号情形不能代入含 \(\sqrt{\phi^2-\delta^2}\) 分母的临界延迟公式。
- **符号、单位与定义域**：\(X,Z,K\) 为浓度；\(a\) 为浓度／时间，\(b,c\) 为时间\(^{-1}\)，\(\tau\) 为时间；\(p>0\) 无量纲。无量纲化后 \(x,\delta,\phi,\tau,\omega\) 均按同一时间尺度处理。
- **成立假设**：负反馈 Hill 形式；离散时滞或指定 Gamma／Erlang 核；稳定性分析是平衡点局部线性分析。无时滞时 \(\delta+\phi>0\) 稳定；时滞增大后必须解超越特征方程。临界周期估计不能外推为远离分岔点的准确周期。
- **可派生接口**：
  ```text
  delay_rhs(history, params) -> derivative
  distributed_delay_to_chain(n, c) -> linear ODE chain
  delay_characteristic(lambda, delta, phi, tau) -> lambda + delta + phi*exp(-lambda*tau)
  hopf_delay(delta, phi) -> (omega, tau_crit) | no_finite_crossing
  ```
- **必须验证的不变量**：核 \(G_c^n\) 非负且积分为 1，链长为 \(n+1\)、均值为 \((n+1)/c\)，峰值位置为 \(n/c\)；链初值与历史卷积一致；时滞模型必须提供历史函数；不能只检查无时滞 ODE 的 Jacobian；稳定／失稳要看特征根穿轴及最小临界时滞分支，严格条件 \(\phi>\delta>0\) 不满足时返回无该有限非零频率分支。
- **排印警告**：书 85 在 \(\omega^2=\phi^2-\delta^2\) 后的两处大小关系文字与后续公式相反。本文按公式和正实 \(\omega\) 的必要条件采用 \(\phi>\delta\)；原扫描疑义保留，不作为静默改写。

### 3.11 节律振荡的二维时滞模型

- **原书章节与页码**：§3.4.4 前半，书 85—90／PDF 92—97，式 (3.85)—(3.91)。
- **忠实公式**：
  \[
  \frac{dM}{dt}=\frac{r_M}{1+(P/K)^n}-q_MM,\qquad
  \frac{dP}{dt}=r_PM_\tau^m-q_PP,\qquad M_\tau(t)=M(t-\tau).
  \]
  无量纲化为
  \[
  x'=\frac1{1+y^n}-x,\qquad y'=rx_{\tau_c}^m-\delta y,
  \]
  \[
  r=\frac1K\frac{r_P}{q_M}\left(\frac{r_M}{q_M}\right)^m,
  \qquad \delta=q_P/q_M,\qquad \tau_c=q_M\tau.
  \]
  平衡点满足 \(x^*=1/[1+(y^*)^n]\)、\(y^*=(r/\delta)(x^*)^m\)。令
  \[
  a=\frac{n(y^*)^{n-1}}{[1+(y^*)^n]^2},\qquad
  b=mr(x^*)^{m-1},
  \]
  则特征方程为
  \[
  (1+\lambda)(\delta+\lambda)+ab e^{-\tau_c\lambda}=0.
  \]
  纯虚根 \(\lambda=i\omega\) 的条件为
  \[
  ab\cos(\tau_c\omega)=\omega^2-\delta,\qquad
  ab\sin(\tau_c\omega)=(1+\delta)\omega,
  \]
  从而
  \[
  (ab)^2=\omega^4+(1+\delta^2)\omega^2+\delta^2,
  \qquad
  (\omega^2-\delta)\tan(\tau_c\omega)=(1+\delta)\omega.
  \]
- **符号、单位与定义域**：\(M,P,K\) 为浓度；\(q_M,q_P\) 为时间\(^{-1}\)；\(r_M,r_P\) 的量纲分别使两个产生项成为浓度／时间；\(m,n\) 无量纲；\(x,y,r,\delta,\tau_c\) 无量纲。
- **成立假设**：蛋白加工和运输被压缩为固定时滞；激活蛋白对 mRNA 的负反馈快、无额外时滞；mRNA 与蛋白一阶降解。原书指出无时滞或小延时平衡点稳定；最小 \(\tau_c\) 纯虚根分支才对应首次稳定性分界。
- **可派生接口**：
  ```text
  circadian_delay_rhs(history_M, P, params) -> (dM, dP)
  circadian_equilibrium(params) -> positive (x_star, y_star)
  circadian_characteristic(lambda, delta, a, b, tau_c) -> complex residual
  hopf_branches(delta, a_b_grid) -> omega, tau_c branches + first crossing
  ```
- **必须验证的不变量**：状态和历史非负；平衡点唯一性及残差被检查；\(ab>0\)；纯虚根条件的实部、虚部同时成立，不能只用正切消元，因为余弦为零的分支会被漏掉；不能因有无穷多条 \((ab,\tau_c)\) 曲线就全部判作 Hopf 分界；周期与振幅离开临界区后须数值验证。

<a id="source-a-3-12"></a>

### 3.12 PER／TIM 二聚化与水解模型

- **原书章节与页码**：§3.4.4 后半，书 90—95／PDF 97—102，式 (3.92)—(3.106)。
- **忠实公式**：单体／二聚体共同竞争 DBT 的水解速率为
  \[
  \frac{k_{p1}P_1}{J_p+P_1+rP_2},\qquad
  \frac{k_{p2}P_2}{J_p+P_1+rP_2}.
  \]
  二聚化拟平衡 \(P_2=K_{eq}P_1^2\)，总蛋白 \(P_T=P_1+2P_2\)。写 \(P_1=qP_T\)，则
  \[
  q=\frac2{1+\sqrt{1+8K_{eq}P_T}},\qquad
  P_2=\frac12(1-q)P_T.
  \]
  约化模型式 (3.104)—(3.105)：
  \[
  \frac{dM}{dt}=\frac{v_m}{1+[P_T(1-q)/(2P_{crit})]^2}-k_mM,
  \]
  \[
  \frac{dP_T}{dt}=v_pM-
  \frac{k_{p2}(\alpha qP_T+P_T)}{J_p+qP_T+(r/2)(1-q)P_T}-k_{p3}P_T,
  \]
  其中 \(\alpha=(k_{p1}-k_{p2})/k_{p2}\)。定义 \(f(P_T)\) 为转录产生项，\(g(P_T)\) 为总蛋白损失项。对抽象系统 \(u'=f(v)-ku,\ v'=bu-g(v)\) 直接求导，平衡点处应为
  \[
  J=\begin{pmatrix}-k&f'(P^*)\\b&-g'(P^*)\end{pmatrix},\qquad
  \operatorname{tr}J=-k-g',\qquad \det J=kg'-bf'.
  \]
  对应上式取 \(k=k_m,b=v_p\)。原摘要的 \(-f'\) 符号有误；此处是独立求导校正，若作为教材勘误仍须核原页。原书式 (3.106) 的 \(g'(P^*)<-k_m\) 只对应正迹失稳条件。
- **符号、单位与定义域**：\(M,P_1,P_2,P_T,P_{crit},J_p\) 为浓度；\(K_{eq}\) 为浓度\(^{-1}\)；\(k_m,k_{p3}\) 为时间\(^{-1}\)；\(k_{p1},k_{p2}\) 为浓度／时间；\(q,r,\alpha\) 无量纲；所有浓度非负。
- **成立假设**：PER／TIM 被合并为同一时钟蛋白；核内外快速平衡；二聚化快；单体远快于二聚体降解，即 \(k_{p1}\gg k_{p2}\)，对应 \(\alpha\gg1\)。教材图例中的参数范围和约 24 小时周期是数值结果，不是普适约束。
- **可派生接口**：
  ```text
  dimer_partition(P_T, K_eq) -> (q, P1, P2)
  per_tim_reduced_rhs(M, P_T, params) -> (dM, dPT)
  per_tim_equilibrium_and_jacobian(params) -> root + J + trace + determinant
  per_tim_bifurcation(params) -> periodic branch + amplitude + period
  ```
- **必须验证的不变量**：\(P_T=P_1+2P_2\)，\(0<q\le1\)，水解项共享同一分母且分母为正；Jacobian 上右导数为 \(+f'\)，并满足 \(\operatorname{tr}J=-k_m-g'\)、\(\det J=k_mg'-v_pf'\)。回归例 \(k=b=1,f'=-2,g'=1\) 的特征多项式为 \(\lambda^2+2\lambda+3\)。正迹能排除渐近稳定但不证明周期轨道；纯虚共轭根还需正行列式，非退化 Hopf 还须检验横截性和非线性非退化条件。

---

## 4. AIVC 约束分层

### 4.1 硬结构约束

以下规则来自模型定义、概率论或方程恒等式，应在组装和运行时强制检查：

1. **单一反应语义**：每个通道必须同时给出 `propensity`、`state_delta`、单位、适用状态域；漂移统一为 \(Sa\)，扩散统一为 \(S\operatorname{diag}(a)S^T\)。
2. **状态可行性**：计数非负，启动子占位不越界，DNA／启动子／酶等守恒量逐事件保持；底物不足时倾向必须为零。
3. **CME 方向与归一**：明确行／列概率约定；封闭有限链在列约定下生成矩阵列和为零、非对角非负，完整概率律非负归一；截断开放子块另记外流且不得重归一冒充原过程。
4. **SSA 精确事件规则**：适用域内采用指数等待时间、按倾向比例选通道；只有无未来激活时 \(a_0=0\) 才停止，含时率使用存活函数；不可用负时间或非法状态补救数值错误。
5. **近似层不可混同**：精确均值 \(\sum_jv_j\langle a_j\rangle\) 与闭合 ODE \(\sum_jv_ja_j(\langle X\rangle)\) 分开；CLE、τ 跳跃、FPE、拟平衡、弱噪声展开都带适用条件和诊断。
6. **矩与协方差一致性**：\(B\) 和协方差均对称半正定；平衡协方差满足 Lyapunov 残差；不能只验证方差对角线。
7. **随机积分约定**：内源 CLE 为伊藤；外源若采用斯特拉托诺维奇，转伊藤时乘法噪声漂移修正必须存在且经单元测试。
8. **拟平衡使用慢组合**：快流代数关系与守恒量共同消元，不能把参与快交换的单个变量导数机械置零。
9. **调控函数结构**：Hill／米氏函数的分母、端点、单调性、半饱和及单位必须通过测试；禁止负浓度进入非整数幂。
10. **平衡点与稳定性**：只接受定义域内实根；ODE 用实际 Jacobian；时滞系统用含 \(e^{-\lambda\tau}\) 的特征函数和历史，不以无时滞 Jacobian 代替。
11. **无量纲化可逆**：所有尺度、时间单位和被扰动参数显式记录；扰动一个被用于时间／浓度归一化的参数时必须重新无量纲化。
12. **跨层验证**：至少以一组共享反应表比较 CME／SSA、矩方程、ODE／CLE／FPE 的相应量；不一致时报告近似失效，不静默选择较好看的结果。

### 4.2 软统计约束

以下用于拟合、评分、模型比较或后验检查，不应伪装成逐样本硬约束：

1. 平衡均值、相对方差 \(\eta_i^2\)、协方差、相关时间、谱峰和快／慢启动子极限。
2. 转录爆发强度、状态高／低分类、切换方向、切换概率、驻留时间与首达时间分布。
3. 噪声诱导振荡的脉冲间隔、振幅、规则性，以及完整模型与约化模型的周期／振幅偏差。
4. 洛姆周期图峰及多重检验显著性；显著周期峰只是证据，不唯一识别动力学机制。
5. 参数区图、双稳区、Hopf 区和约 24 小时周期等教材数值现象，只能作为对应参数和模型下的回归目标。
6. 统计比较必须给出样本量、随机种子策略、置信区间或误差条；不能以单条 SSA／噪声轨道宣称稳定分布或普适单调性。

### 4.3 不能由教材直接推出的内容

1. **任意系统的参数可辨识性、最佳参数值或实验单位数值**；教材图例参数不能直接变成新系统先验。
2. **任意内源＋外源噪声下的普适加性方差分解**；非线性和速率—状态相关性会产生间接项。
3. **强外源噪声、有色噪声或非高斯噪声下的通用闭式均值／协方差**；本章闭式主要受弱白噪声假设限制。
4. **CLE／FPE 自动保持整数、非负计数和全部边界守恒**；这些是离散模型性质，连续近似可能破坏。
5. **正反馈必然双稳、负反馈必然振荡、双稳加噪声必然双向连贯切换**；都还需要协作性、参数、时滞／中间过程及噪声条件。
6. **仅凭时间序列周期峰即可确认极限环、随机激励或某一生物机制**；实验误差下不同机制可难区分。
7. **通用 Kramers 逃逸率、最可能切换路径或驻留时间闭式**；§3.3 的教材内容主要是具体模型与数值模拟，未给出可直接普适化的公式。
8. **任意多峰分布都等价于确定性多稳态**；§3.3.3 已展示随机模型与 ODE 可定性不同。
9. **教材未给出的通用 AIVC 模块组合规则、软件架构、边界修复算法、参数估计流程或统计检验实现细节**；这些只能标为后加设计并另行验证。
10. **把教材个别排印疑义当作可靠硬约束**；疑义处必须由定义、守恒、量纲和独立推导复核，并保留来源记录。

## 5. 转录疑义与使用边界清单

- 页码偏移按 §0.1；不得使用错误的文件页—书页映射制作引用。
- 书 22 白噪声相关中的 \(\delta(t)\) 按狄拉克分布理解，扫描中的离散 1／0 写法不作为实现定义。
- 书 64 λ 阻抑物约化中一行 \(D\) 的表达与前后守恒不一致；书 65 式 (3.50) 根号下标、书 67 式 (3.54) 末项亦需对照原版或独立推导，本文不把这些疑义符号单独列为硬约束。
- 书 85 在 \(\omega^2=\phi^2-\delta^2\) 后的大小关系文字疑似反印；实现采用数学一致的 \(\phi>\delta>0\)，并用 \(\lambda+\delta=-\phi e^{-\lambda\tau}\) 回代验证。
- 平面系统的 trace 条件须与 determinant、唯一平衡点、有界性等条件一起使用；教材针对具体模型的周期解结论不能泛化为任意高维网络的充要条件。
- 第 2 章 \(F_c=f_c^2/c\) 是参数噪声定义，不能与计数 Fano 因子 \(\operatorname{Var}(N)/\langle N\rangle\) 混用。
