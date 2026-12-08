# AIVC 可组装约束系统：数学形式化与函数设计

> 版本：设计规范 v1.0（library-authoritative；由数学基础、全书推导和转录审计修订）  
> 状态：实现规范；所有未实现内容必须显式标记为 `NOT_IMPLEMENTED`，不得将设计签名当作已实现 API。  
> 方法优先级：雷锦志《系统生物学：建模、分析、模拟》的数学对象与公式优先，函数设计其次。  
> 目标：把基因、蛋白、反应、调控、空间、群体、观测和干预组装为可编译、可模拟、可检验的约束系统，而不是把 AIVC 简化为“状态＋扰动→下一状态”的黑盒映射。
> 配套规范：[函数设计规则](function-design-rules.md)（命名/契约/边界/错误/副作用）与[数据结构规范](data-structure-spec.md)（类型/不变量/生命周期/序列化）。本轮形式化审计的修订与残余风险见[形式化审计报告（2026-12）](../audit/formalization-audit-2026-12.md)。

---

## 0. 核心设计决定

### 0.1 四个不可妥协的决定

1. **反应过程优先于右端项。** 对可表示为生化反应的系统，唯一事实是状态改变向量与倾向函数；ODE、CLE、CME、FPE 均由同一核心派生，禁止分别手写并混加。
2. **约束有类型，组合是偏运算。** “任意组装”指声明式、模块化组装，不指忽略单位、定义域和数学兼容性的任意拼接。接口不匹配时编译必须失败。
3. **硬约束不写成大权重损失。** 守恒、概率归一、非负性、边界条件等能通过结构保持的参数化、状态域或编译器保证的，直接由结构保证；只有不能精确保证的约束才进入软残差。会改变动力学的裁剪或重归一化必须登记为近似。
4. **观测、干预与动力学分离。** 表达计数不是物理状态本身，扰动标签也不是状态转移；二者分别通过观测算子和干预算子进入模型。

### 0.2 统一编译链

```text
实体/变量/反应/调控/空间/群体模块
                ↓ compose + 类型检查
           ModelSpec（声明层）
                ↓ bind + apply intervention
           ProblemSpec（具体问题）
                ↓ compile + 近似记录
 ODE / DDE / DAE / SDE / SSA / CME / FPE / PDE 后端
                ↓ simulate / residual / log_prob
        Trajectory / Ensemble / Density / Field / Likelihood
                ↓
   守恒、跨尺度、可识别性、后验预测与定性行为检验
```

### 0.3 非目标

首版不追求“一个求解器吞下全部生物系统”，不直接把万维基因空间离散化为 CME/FPE 网格，也不默认所有调控都可由快照数据唯一识别。框架首先保证语义忠实、可组合、可拒绝错误模型，再逐步扩展近似与数值后端。

### 0.4 实现权威记号与测度契约

以下记号在库 API 与本仓库全部设计文档中具有唯一语义；章节材料、教材摘要与外部数据表在使用同名符号前，必须先按下表映射。记号冲突不是排版问题：同一条公式在不同文档中被读成不同过程，就会得到不同的可检验结论。

### 0.4.1 全局注册符号

| 记号 | 唯一语义 | 测度/单位 | 禁止用法 |
|---|---|---|---|
| `X` | 离散计数状态 | 计数测度；支持域 `Z_{>=0}` | 不得表示空间坐标、连续浓度或随机变量值 |
| `x` | 连续状态/浓度 | Lebesgue 测度 | 不得表示计数 |
| `C` | 浓度别名（`C = x`，仅数据/观测文档使用，且必须声明其与状态分量的观测算子） | 浓度单位 | 不得与约束集合 `\mathcal C` 或守恒矩阵 `C` 在同一节混用 |
| `p_k(t)` | 离散概率质量 | 计数测度，`Σ_k p_k = 1` | 不得表示密度或参数 |
| `p(x,t)` | 连续概率密度 | Lebesgue 测度，`∫p dx = 1` | 不得表示数密度 |
| `n(x,t)` | 未归一化数密度，`N(t) = ∫n dx` | Lebesgue 测度 | 不得冒充概率密度，除非 `∫n = 1` 已声明 |
| `ρ(x,t)` | 归一化密度 `ρ = n/N`，仅 `N > 0` | Lebesgue 测度 | 不得在 `N = 0` 或 `N` 未定义时使用 |
| `Y` | 观测值 | 观测单位 | 不得当作真实状态 |
| `Z` | 辅助/代数变量或潜表示（按上下文声明） | — | 不得与观测 `Y` 混用 |
| `S` | 物种×通道计量矩阵 | 无量纲整数 | 不得表示物种标签（物种标签用 `E_i`） |
| `G` | SDE 噪声振幅，形状 `[state, noise]` | `sqrt(state^2/time)` | 不得表示扩散矩阵或二次变差 |
| `D_qv = GG^T` | 单位时间二次变差矩阵 | `state^2/time` | 不得用 `B` 表示，也不得与 `K_sp` 混名 |
| `Σ` | 状态协方差 | `state^2` | 不得用 `σ` 表示；`σ` 仅作对数噪声尺度 |
| `K_sp` | 空间扩散张量 | `length^2/time` | 不得用 `D` 表示 |
| `V_m`、`E_rev` | 膜电位、反转电位 | mV | 不得用单个 `V` 表示体积 |
| `Ω` | 系统体积/尺度参数 | 体积 | 不得表示空间区域 |
| `\mathcal D` | 空间区域 | `length^dim` | 不得表示时延/历史 |
| `t_phys`、`t_nd` | 有量纲、无量纲时间 | s / 1 | 正文 `t` 默认 `t_phys`；无量纲化必须声明 |
| `\mathcal C` | 约束集合 | — | 不得与浓度别名 `C` 混淆 |
| `\mathcal O` | 观测模型 | — | — |
| `\mathcal I` | 干预集合 | — | — |
| `\mathcal H` | 时延、历史与事件结构 | — | 不得表示空间区域 |
| `\mathcal B` | 空间边界/初边值结构（不含区域本身） | — | 不得表示出生率 |
| `\mathcal A` | 代数与守恒关系 | — | 组装计划另记 `\mathcal A_{asm}` |

### 0.4.2 局部记号：允许复用，但必须声明

教材原式必须保留原符号，不能为统一记号而改写来源。因此下表符号允许在不同章节承担不同语义，但同一节内只允许一种，且首次使用时必须写明“本节 `K` 指分裂核”之类的约定：

| 记号 | 允许的局部语义（所在章节） |
|---|---|
| `n` | Hill 指数（§2.1，推荐 `h`）；化学计量产物系数 `n_{ji}`（§1.3）；Erlang 链指数（§10）——不得与数密度 `n(x,t)` 同节混用 |
| `m` | 化学计量反应物系数 `m_{ji}`、总反应级数 `m_j`（§1.3–§1.4C）；门控概率 `m_α`（§1.2）；mRNA 必须写 `X_m`/`x_m`，不得写 `m`/`M` |
| `M` | 通道数（§5.3、§8，推荐 `M_c`）；mRNA 计数不得使用 `M` |
| `N` | 状态分量数（§5.3，推荐 `N_x`）；总群体量 `N(t)`（§1.4E）；类型计数 `N_k`（数据边界文档） |
| `K` | Hill/米氏常数（§2.1，推荐 `K_H`）；分裂核（§2.4，推荐 `\mathcal K`）；τ 跳跃计数（§10，推荐 `K^{(τ)}_j`）；噪声轴长（§5.3，推荐 `K_w`） |
| `b` | 漂移向量（§1.4D/§1.5）；母细胞出生率（§2.4，推荐 `λ_b`）；后端标识（§3.5，写 `backend`） |
| `s` | 局部净增殖/死亡源（§1.4E/§2.4）；求解器（§3.5，写 `solver`） |
| `g` | 代数约束残差（§2.5，推荐 `r_{alg}`）；边界右端（§2.3，推荐 `g_{bc}`）；年龄结构初值分布 `g(a)`（§2.2，须声明）；增殖源（仅数据边界文档，必须映射到 `s`） |
| `c` | 速率常数（§1.3）；浓度（仅教材摘要，必须映射到 `x`）；细胞索引（观测文档，写 `cell`） |
| `f` | 源汇/右端（§1.4D，按上下文）；随机数或密度（教材摘要，按上下文） |
| `A` | 漂移 Jacobian `A(t)`（§1.6）；组装计划（§3.1，推荐 `\mathcal A_{asm}`）；放大因子（教材摘要，推荐 `A_{amp}`） |
| `J` | 通量（§2.3，`J = -K_sp ∇u`）；目标函数（§3.3，推荐 `\mathcal J`） |
| `a` | 年龄（§2.2 年龄结构）或单时滞线性化系数（§2.2），必须在同节声明；Hill 指数不得用 `a` |
| `r` | 时滞个数（§2.2，`\tau_1,\ldots,\tau_r`）或空间坐标（数据边界文档）；不得与捕获率 `q` 混用 |

数据边界与 Stage 文档另有一张“本地别名→注册符号”映射表，见[数据边界 §0](data-boundaries.md#data-notation-map)。

### 0.4.3 公式状态标签

所有展示公式必须可判定来源状态；标签写在公式所在段落末尾或公式 ID 之后：

- `SOURCE_VERBATIM`：教材/外部来源原式，保留原符号与前提，不得直接进入实现；
- `AUDITED_CORRECTION`：经数学审计修正的公式，必须同时给出原式编号与修正理由；
- `ENGINEERING_FORM`：本规范为实现定义的公式，必须给出定义域与验收方式。

公式 ID 使用 `(source_section, local_id, variant)`。本文 §1–§7 中未特别标注来源的展示公式默认为 `ENGINEERING_FORM`；§10.4 对照表中来自教材的公式按教材章节标 `SOURCE_VERBATIM` 或 `AUDITED_CORRECTION`，并与[数学基础审计](../audit/foundations.md)的修正条目对应。未标注不等于“已核原页”。



## 1. 实体、状态与反应核心

### 1.1 实体不是状态，调控不是动力学

必须区分以下对象：

| 对象 | 含义 | 是否直接进入状态 |
|---|---|---|
| `Entity` | 基因、转录本、蛋白、代谢物、细胞类型、空间区域等命名实体 | 否 |
| `Variable` | 某实体的可计算量，如分子数、浓度、门控概率、群体数量 | 是 |
| `ReactionChannel` | 一次事件造成的状态改变及其发生强度 | 间接，通过生成元进入 |
| `Regulation` | 对速率、参数或输入的函数依赖 | 只有映射到通道/参数后才产生动力学 |
| `Observation` | 从物理状态到实验读数的随机映射 | 否 |
| `Intervention` | 对模型结构、参数、初态或外源输入的修改 | 否 |
| `Constraint` | 对状态、通量、方程、观测或统计性质的要求 | 否 |

因此，“基因 A 调控基因 B”不是完整模型。至少还需说明：调控作用于哪个反应通道、自变量是蛋白浓度还是 mRNA 数、函数形式、参数、时间延迟与作用条件。

### 1.2 状态空间

一个开放模型写为

\[
\mathcal M=(\mathcal X,\mathcal Z,\Theta,\mathcal U,\mathcal C,
\mathcal R,\mathcal A,\mathcal H,\mathcal B,\mathcal O,\mathcal I,\mathcal K),
\]

其中：

- \(\mathcal X\)：动态状态，可包含离散分子数 \(X\)、连续浓度 \(x\)、门控变量、群体变量及空间场；
- \(\mathcal Z\)：由代数方程决定的辅助变量；
- \(\Theta\)：参数及其单位、定义域、先验和可识别性信息；
- \(\mathcal U\)：外源输入及其时间过程；若为随机环境，必须作为显式随机过程/扩展状态声明；
- \(\mathcal C\)：实验或细胞上下文，不自动等同于动态状态；
- \(\mathcal R\)：反应/跳变通道；
- \(\mathcal A\)：代数与守恒关系；
- \(\mathcal H\)：时延、历史与事件结构；
- \(\mathcal B\)：空间边界与初边值结构（空间区域本身记 \(\mathcal D\)）；
- \(\mathcal O\)：观测模型；
- \(\mathcal I\)：干预集合；
- \(\mathcal K\)：约束集合。

状态定义域必须显式声明，例如

\[
X_i\in\mathbb Z_{\ge0},\qquad x_i\in\mathbb R_{\ge0},\qquad
0\le m_\alpha\le1,\qquad \sum_k p_k(t)=1 .
\]

分子数与浓度不是仅换单位：前者是离散跳变状态，后者通常依赖体积 \(\Omega\) 的连续极限。任何跨层转换都必须携带体积与近似记录。

<a id="design-reaction-core"></a>

### 1.3 反应系统的主表示

设物种/变量为 \(S_1,\ldots,S_N\)，反应通道为 \(R_1,\ldots,R_M\)。第 \(j\) 个通道写为

\[
R_j:\sum_i m_{ji}S_i\rightarrow\sum_i n_{ji}S_i,
\]

状态改变向量与计量矩阵为

\[
\nu_j=(n_{j1}-m_{j1},\ldots,n_{jN}-m_{jN})^\top,
\qquad S=[\nu_1,\ldots,\nu_M]\in\mathbb Z^{N\times M}.
\]

倾向函数满足

\[
a_j(X,\theta,u,t)\ge0,
\]

其含义是：给定 \(X(t)=X\)，反应 \(j\) 在 \([t,t+dt)\) 内发生一次的概率为 \(a_jdt+o(dt)\)。

对充分混合、瞬时完成的质量作用反应，

\[
a_j(X)=c_jh_j(X),\qquad
h_j(X)=\prod_i\binom{X_i}{m_{ji}},
\]

其中 \(m_{ji},n_{ji}\in\mathbb Z_{\ge0}\)、\(c_j\ge0\)，\(c_j\) 是精确组合率的反应常数，\(h_j\) 是反应物组合数。
组合数按组合多项式定义；其连续延拓只在 \(X\ge m-1\) 上保持非负，不能把非负性无条件外推到任意实数。大分子数下 \(\binom{X_i}{m}=X_i^m/m!+O(X_i^{m-1})\)，故幂律近似应写为
\[
a_j(X)\approx\widetilde c_j\prod_iX_i^{m_{ji}},\qquad
\widetilde c_j=\frac{c_j}{\prod_i m_{ji}!}.
\]
若教材或外部模块在两层沿用同一常数名，接口必须记录其重新定义；不得把精确组合率的常数值原样搬到幂律。

对无完成时延、无历史依赖、且倾向只依赖当前状态的跳跃过程，随机积分表示

\[
X(t)=X(0)+\sum_j\nu_jY_j\!\left(\int_0^ta_j(X(s^-),s)\,ds\right),
\]

其中 \(Y_j\) 为独立单位速率泊松过程。这个表示是 SSA、CME 以及后续近似的共同来源。若存在完成时延、历史依赖或非局部事件，必须改用 §1.5 的历史/事件生成元，不能套用该表示。

### 1.4 由同一核心派生的尺度层级

<a id="design-cme"></a>

#### A. 化学主方程（CME）

\[
\partial_tp_X(t)=
\sum_{j=1}^M\left[
 a_j(X-\nu_j)p_{X-\nu_j}(t)-a_j(X)p_X(t)
\right],
\]

只在对所有前驱状态有定义的适当状态空间上使用，并处理边界外流。等价地，对任意测试函数 \(\phi\)，生成元为

\[
(\mathcal L\phi)(X)=
\sum_ja_j(X)\left[\phi(X+\nu_j)-\phi(X)\right].
\]

`jump_generator_apply` 是比“返回一条 ODE 右端”更通用的反应核心接口；其他扩展状态使用各自的历史、非局部或空间协议。

<a id="design-ssa"></a>

#### B. 吉莱斯皮随机模拟（SSA）

对**事件间倾向恒定、无待完成时延事件**的马尔可夫反应系统，在状态 \(X\) 处，

\[
a_0=\sum_ja_j,\qquad
\tau\sim\operatorname{Exp}(a_0),\qquad
\Pr(J=j\mid\tau)=a_j/a_0,
\]

随后 \(X\leftarrow X+\nu_J\)。若 \(a_0=0\) 且未来输入也不会激活反应，过程才停止。该算法在此适用域内是精确事件模拟，不是对 ODE 随意加噪。

若倾向通过 \(u(t)\) 显含时间，则需用含时强度积分或专门算法；完成时延还需事件队列/延迟 SSA。通用 `ssa` 后端遇到这些情况必须拒绝或切换到显式后端，不能继续套用上述指数等待公式。

<a id="design-cle"></a>

#### C. 化学朗之万方程（CLE）

在大分子数且单步改变相对较小时，

\[
dX=S a(X)\,dt+
S\operatorname{diag}\!\left(\sqrt{a(X)}\right)dW(t).
\]

若 \(x=X/\Omega\)，且 \(a_j(\Omega x)\approx\Omega f_j(x)\)，则

\[
dx=S f(x)\,dt+
\frac1{\sqrt\Omega}S\operatorname{diag}(\sqrt{f(x)})\,dW(t).
\]

扩散矩阵不是独立自由参数，而是

\[
D_x(x)=\frac1\Omega S\operatorname{diag}(f(x))S^\top.
\]

缩放条件必须落实到参数，而不是跨层复用同一个数值。对总反应级数为 \(m_j=\sum_im_{ji}\) 的质量作用通道，通常需要

\[
c_j(\Omega)\propto\Omega^{1-m_j},
\]

才能使 \(a_j(\Omega x)\) 保持 \(\Omega f_j(x)\) 的尺度。零级、一级、二级反应分别对应 \(\Omega,1,\Omega^{-1}\) 的速率常数缩放。所有这类变换都由 `scale_rate_law` 和 `ApproximationRecord.rate_parameter_map` 显式记录。

<a id="design-ode"></a>

#### D. 确定性速率方程（ODE）

\[
\frac{dx}{dt}=Sf(x),\qquad
\frac{dX}{dt}\approx S a(X).
\]

它来自噪声消失的平均场极限。一般非线性系统中，均值方程未必封闭，即通常

\[
\frac{d\mathbb E[X]}{dt}
=S\,\mathbb E[a(X)]
\ne S a(\mathbb E[X]).
\]

因此 ODE 是极限/近似，不应被宣称为任意随机系统的精确均值方程。上述均值关系还要求 \(\mathbb E|a_j(X)|<\infty\)、测试函数位于生成元定义域，并已声明 \(X\) 的连续延拓；离散 \(X\) 本身没有逐路径导数 \(dX/dt\)，第二式只表示浓度层的近似极限。

<a id="design-fpe"></a>

#### E. 福克尔–普朗克方程（FPE）

对一般 Itô 过程 \(dx=b\,dt+G\,dW\)，\(D_{qv}=GG^\top\)，先定义保守部分

\[
\mathcal F n=-\nabla\!\cdot(bn)
+\frac12\sum_{i,k}\partial_i\partial_k(D_{ik}n).
\]

可能不归一的细胞数密度 \(n\) 满足

\[
\partial_tn=\mathcal F n+sn+\mathcal Qn,
\qquad N=\int n\,dx .
\]

其中 \(s\) 表示局部净增殖/死亡源，\(\mathcal Q\) 可表示分裂重分配、状态切换或非局部转移；没有这些过程时必须省略。若保守部分无净流出（即 \(\int\mathcal F\rho\,dx=0\)），则

\[
\dot N=\int(sn+\mathcal Qn)\,dx .
\]

对归一化状态概率密度 \(\rho=n/N\)，在相应条件下

\[
\partial_t\rho=\mathcal F\rho+s\rho+\mathcal Q\rho
-\rho\int(s\rho+\mathcal Q\rho)\,dx .
\]

末项表示生长/选择对归一化分布的反馈，不能遗漏。该闭式要求 \(N>0\)，且源项对 \(n\) 为线性、\(s\) 不依赖 \(n\) 或 \(N\)，\(\mathcal F,\mathcal Q\) 可直接作用于 \(\rho\)。对源项非线性依赖 \(n\) 的局部逻辑斯蒂（如 \(s=r(1-n/K)\)）或非线性分裂，不能使用上式；但若 \(s=s(t)\) 只依赖总量 \(N\)（全局逻辑斯蒂），则 \(s\rho-\rho\int s\rho\equiv0\)，归一化闭式仍成立，必须保留一般关系

\[
\partial_t\rho=\frac{\partial_tn}{N}-\rho\frac{\dot N}{N},
\]

并代入原始含 \(n\) 的源项。系统类型必须区分 `NumberDensity`、`ProbabilityDensity` 和 `NormalizedSnapshotDensity`；最后一类还需声明存活、抽样和观察选择条件。

<a id="design-generators"></a>

### 1.5 异质模块的统一：生成分量的加性组合

对不能全部还原为反应通道的混合系统，使用生成元作为共同语义，而不是强行把 PDE、DDE 或 NN 转成伪反应：

\[
\mathcal L=\mathcal L_{\mathrm{jump}}
+\mathcal L_{\mathrm{flow}}+\mathcal L_{\mathrm{diff}}
+\mathcal L_{\mathrm{delay/event}}
+\mathcal L_{\mathrm{population}}+\mathcal L_{\mathrm{spatial}}.
\]

其中

\[
\mathcal L_{\mathrm{jump}}\phi
=\sum_ja_j[\phi(x+\nu_j)-\phi(x)],\qquad
\mathcal L_{\mathrm{flow}}\phi=b\cdot\nabla\phi,\qquad
\mathcal L_{\mathrm{diff}}\phi=\frac12D:\nabla^2\phi .
\]

只有各分量先提升到**同一个马尔可夫扩展状态**后，上述加法才有定义。物理状态密度或路径律由相应伴随算子演化；观测分布还必须再经过观测核与抽样设计，不能由物理伴随方程代替。

组合器真正合并的是这些**有来源的生成元贡献**。例如同一反应已包含在 `jump` 中，就不得再把其派生 ODE 漂移作为独立 `flow` 加入。对时延、待完成事件和非局部分裂，分别使用历史段、事件内存和非局部测试函数协议，不能退化为局部 `phi(x)`。连续原生模块还需声明噪声关系：独立噪声拼接噪声通道并相加 \(D_{qv}=GG^\top\)，共享噪声保留交叉协方差，禁止直接把两个 \(G\) 矩阵相加。

<a id="design-cross-scale"></a>

### 1.6 跨层一致性的必要接口

同一反应核心派生出的模型必须携带 `ApproximationRecord`，至少记录：原模型、目标层、体积缩放、随机变量映射、删去的生成元项、边界/截断处理、随机耦合、误差范数、适用条件和容差。跨层极限还要求密度依赖倾向、连续非负延拓、有限时间区间、非爆炸/稳定性、\(x_\Omega(0)\to x_0\)、\(\sqrt\Omega(x_\Omega(0)-x_0)\Rightarrow Z_0\) 及声明的收敛度量；单条轨迹不得作为逐点收敛证据。最低验证包括：

\[
x_\Omega=X_\Omega/\Omega,\qquad
\mathbb E[x_\Omega(t)]\longrightarrow x^{(\mathrm{ODE})}(t),
\qquad
\Omega\,\operatorname{Cov}(x_\Omega(t))\longrightarrow\Sigma(t),
\]

其中 \(\Sigma\) 是有限且可由相应涨落方程预测的协方差极限；\(D_x\) 为 §1.4C 的连续层扩散矩阵，协方差方程只能代入 \(D_x^{\ast}\)，不得把带 \(1/\Omega\) 的 \(D_x\) 直接代入。若系统存在线性守恒方向，\(A(t)\) 在该方向有零特征值，全空间 Lyapunov 解不唯一，必须在守恒切空间上求解并附加 \(C\Sigma=0\)；同时要求 \(A(t)\) 有界以保证解的存在唯一与涨落不发散。在线性噪声近似、参考轨迹的 Jacobian 为 \(A(t)\) 时，

\[
\dot\Sigma=A\Sigma+\Sigma A^\top+D_x^{\ast},
\qquad D_x^{\ast}=S\operatorname{diag}(f(x^{(\mathrm{ODE})}))S^\top
=\Omega\,D_x(x^{(\mathrm{ODE})}) .
\]

实际检验应比较随 \(\Omega\) 增大的均值偏差、涨落收缩和归一化协方差，而不是要求单条随机轨迹逐点逼近 ODE。比较须使用相同初始浓度 \(X_\Omega(0)/\Omega\to x_0\)、相容的初始协方差极限 \(\Sigma(0)\)、按体积映射后的参数、相同时间区间和预先声明的统计容差。

### 1.7 实现级数学门禁

CLE/FPE 编译必须声明连续延拓和密度依赖缩放：
\[
 a(\Omega x,t)=\Omega f(x,t)+o(\Omega),
\]
其中延拓在所用域上非负且足够光滑；跨尺度还须声明有限时间区间、非爆炸/稳定性、`x_Ω(0)→x_0`、`√Ω(x_Ω(0)-x_0)⇒Z_0`（有限协方差）以及收敛度量。`cross_scale_check` 必须报告均值偏差、协方差缩放、置信区间、统计/弱度量和近似记录；单条轨迹不得作为逐点收敛证据。

生成元函数的测试函数域必须显式声明：跳跃生成元要求可测且有界或声明增长条件，并只访问合法后继；流生成元要求一阶可微，扩散生成元要求二阶可微且 `D_qv=GGᵀ` 半正定。非局部生成元对测试函数返回标量率；状态漂移是独立接口。历史生成元只有在历史被提升进扩展状态后才是局部 Markov 生成元。密度与生成元必须满足伴随配对（含边界项）。

`stratonovich_to_ito` 接受带解释标签的 `b_S: R^N→R^N`、`G:R^N→R^{N×K}` 和带坐标轴的导数张量，返回
\[
 b^I_i=b^S_i+\frac12\sum_{j,k}G_{jk}\partial_jG_{ik},
\]
并检查正则性、噪声轴和时间/坐标依赖；禁止传入无轴语义的黑盒 Jacobian。若实现采用算子分裂（如 Strang 格式 \(\mathcal S(\Delta t)=\mathcal E_{\mathrm{flow}}(\Delta t/2)\mathcal E_{\mathrm{jump}}(\Delta t)\mathcal E_{\mathrm{flow}}(\Delta t/2)+O(\Delta t^3)\)），必须作为 `ENGINEERING_FORM` 单独声明，并报告分裂误差与步长收敛阶；不得把“生成元可加”直接当作数值分裂精度声明。


<a id="design-regulation"></a>

## 2. 调控、时延、空间与群体

### 2.1 调控函数与 UDE

米氏/希尔型调控只作为已知骨架进入对应通道。例如正调控可写为

\[
H_+(x;K,n,V)=V\frac{x^n}{K^n+x^n},
\]

负调控可写为

\[
H_-(x;K,n,V)=V\frac{K^n}{K^n+x^n}.
\]

参数需满足 \(K>0,V\ge0,n>0\)，并明确 \(x\) 是分子数还是浓度。未知部分采用

\[
f=f_{\mathrm{known}}+\mathcal P_{\mathrm{allowed}}\,r_\theta,
\]

其中 \(r_\theta\) 是 NN 残差，\(\mathcal P_{\mathrm{allowed}}\) 实现拓扑掩码、守恒投影、零边界通量或符号限制。不能只靠损失希望残差“不要破坏”已知结构。

<a id="design-dde"></a>

### 2.2 时延系统

\[
\dot x(t)=f\big(x(t),x(t-\tau_1),\ldots,x(t-\tau_r),\theta,u(t)\big),
\qquad x(s)=\phi(s),\ s\in[-\tau_{\max},0].
\]

因此 DDE 的初值不是单个向量，而是历史函数 \(\phi\)。

单时滞线性化约定：若 \(\dot x(t)=a\,x(t)+b\,x(t-\tau)\)，特征方程为 \(\lambda=a+be^{-\lambda\tau}\)；首个非零纯虚边界为 \(a=\omega\cot(\omega\tau)\)、\(b=-\omega/\sin(\omega\tau)\)，\(0<\omega\tau<\pi\)。若采用 \(\dot x=-Ax-Bx(t-\tau)\)，则对应 \(A=-\omega\cot(\omega\tau)\)、\(B=\omega/\sin(\omega\tau)\)，两种符号约定不得混用。

年龄结构约化为 DDE 时，特征线解分两支：\(t\ge a\) 得 \(e^{-\gamma a}h(t-a)\)，\(t<a\) 得 \(e^{-\gamma t}g(a-t)\)，并在 \(t=a\) 处要求 \(h(0)=g(0)\)。若边界系数 \(\beta=0\)，不能由 \(g(0)/\beta\) 反推 \(N(0)\)。事件、时延变化和不连续历史必须由求解器能力声明显式处理。

<a id="design-spatial"></a>

### 2.3 空间反应–扩散系统

在空间区域 \(\mathcal D\) 上，使用空间扩散张量 \(K_{sp}\)：

\[
\partial_tu=\nabla\!\cdot(K_{sp}\nabla u)+R(u,\theta,t),
\qquad u(\cdot,0)=u_0,
\]

仅当 `K_sp` 为标量常系数时才简写为 `K_sp Δu`。随机过程中的 `D_qv=GGᵀ` 与空间 `K_sp` 永不混名。

局部边界可写为 \(\mathcal B(u,\partial_\nu u)=g\)，支持 Dirichlet、Neumann 和 Robin；周期边界必须另用成对边界的迹与通量匹配表达，不能硬塞入单点局部算子。空间残差必须包含边界通量；仅在内部满足 PDE 不足以保证质量守恒。物质通量约定为 \(J=-K_{sp}\nabla u\)；在一维区间 \([0,L]\) 上积分收支为 \(M'=J(0)-J(L)+\int_0^L f\,dx\)，其中 \(M=\int_0^L u\,dx\)。若改用 \(J=+K_{sp}\nabla u\)，端点符号必须同步翻转，不得在同一报告中混用两种约定。FPE 使用概率流边界，零概率流不总等价于 \(\partial_\nu\rho=0\)，因此 `boundary_residual` 需区分物质通量、概率流和周期配对类型。

<a id="design-population"></a>

### 2.4 群体与分裂

群体数量的基本结构是

\[
\dot N=\text{出生/增殖}-\text{死亡}
+\text{迁入}-\text{迁出}+\text{分化净通量}.
\]

在密度层面，分裂通常不是简单的 \(+s\rho\)：母细胞消失、子细胞状态重分配需要非局部算子。只有净局部源近似成立时才可写成 \(s\rho\)；该写法默认把 \(s\) 当作局部净源，不包含母细胞损失与子细胞重分配。

非局部生成元的子源按**父节点**加权：记积分权重为 \(w\)、母细胞出生率为 \(b\)、密度为 \(n\)、分裂核为 \(K\)，则子源为 \((w\,b\,n)\,K\)，其加权质量等于 \(\sum_i w_i b_i n_i\,(K w)_i\)。把权重乘在子节点上会破坏非均匀网格上的离散加权伴随恒等式 \(\langle\phi,Ln\rangle_w=\langle L^*\phi,n\rangle_w\)，该恒等式是分裂算子的验收条件。若要求加权质量等于母细胞质量，必须另行声明 \(\sum_j K_{ij}w_j=1\)（对子节点测度归一）；行随机核在非均匀网格上会漏质量，虽然伴随恒等式仍可能成立。

<a id="design-algebraic"></a>

### 2.5 代数、准稳态与通量约束

快速变量可用代数约束表示为 DAE：

\[
\dot x=f(x,z),\qquad 0=g(x,z).
\]

半显式 index-1 的可解性前提是 \(\det(\partial g/\partial z)\ne0\)（沿实现分支）。若该 Jacobian 奇异，可能出现隐藏约束或高指标，必须在编译期拒绝或显式降阶，不得按 index-1 直接求解。

代数求解必须沿**连续分支**延拓：每一步以上一步解（及其线性预测器）为初值，不得每步从同一初始 \(z_0\) 重启；否则多根约束会在时间步之间静默跳根。当预测器起点与上一步解起点收敛到不同根时，分支不可判别，必须以 `E-STATE-001` 或 `NOT_TESTABLE` 终止，而不是静默切换。

代谢稳态通量满足

\[
Sv=0,\qquad v_{\min}\le v\le v_{\max}.
\]

它是稳态假设下的通量约束，不是所有动态分子数轨迹都必须满足的普适守恒律。线性守恒量 \(C x=\text{const}\) 的充分结构条件是 \(CS=0\)，并需初值与边界通量相容。

---

## 3. 可组装模型与约束代数

<a id="design-composition"></a>

### 3.1 模块是带端口的开放系统

每个 `ModelBlock` 包含：块 ID、内部变量、公开端口、反应/漂移/扩散/代数/边界贡献、约束和来源。端口声明方向、语义、命名轴、单位与所有者；每项贡献声明源 ID、类型和适用状态空间。派生贡献必须引用 `ApproximationRecord`，同一来源的原生项与派生项不得重复进入；共享噪声必须登记共同噪声轴及交叉协方差。组合写为

\[
\mathcal M_1\oplus_{\pi}\mathcal M_2,
\]

其中 \(\pi\) 显式连接端口。只有满足以下条件时组合才有定义：

1. 端口变量、单位、形状和离散/连续语义一致，或存在显式转换器；
2. 同一动态变量有且仅有一个所有者；多个块可以贡献其变化率，但不能获得第二个所有权；
3. 共享反应不会被重复添加，派生项与原生项不会重复计数；
4. 组合后的状态改变矩阵、倾向函数和边界条件定义域相容，状态轴与通道轴顺序固定；
5. 所需的时间、空间、历史、体积和上下文均已提供；
6. 共享噪声按相同噪声轴对齐，独立噪声才拼接通道，禁止直接把两个噪声矩阵相加。

反应贡献可加，约束集可并；但“同名即合并”“所有残差直接求和”均不允许。

> Stage E 扩展规范（E0–E3 `IMPLEMENTED`）：[单位化、可插拔通路整合规范](stage-e-pathway-integration.md#stage-e-core)。该扩展规定细胞情境选择、端口闭合、通路解耦与组装报告，不改变本节既有组合规则；已实现模块校验、组装解耦（含同一模块的多实例化与实例级命名空间）、Reactome 固定快照适配和三模态联合观测，完整实例链见[实施切片](stage-e-pathway-integration.md#stage-e-roadmap)。

### 3.2 约束的三分法

| 类型 | 数学处理 | 例子 |
|---|---|---|
| `HARD` | 结构保持的参数化、状态域或编译器保证 | 概率归一、线性守恒、非负计数、固定计量关系 |
| `SOFT` | 带量纲归一和权重的残差进入目标函数 | 方程残差、未精确实现的边界条件 |
| `TEST` | 不参与训练，只用于验证和证伪 | 分岔点、振荡周期、跨层极限、留出扰动 |

`HARD` 不能被优化器静默降级为 `SOFT`，且必须提供结构证书或受支持的精确构造；没有构造保证时不能仅凭标签宣称硬约束。无法执行硬约束时，编译器必须报错或要求用户选择显式近似。结构保持的参数化不改变动力学；数值截断、裁剪、重归一化或一般投影可能改变过程，只能作为带 `ApproximationRecord` 的新问题语义，并报告越界率或质量平衡误差，不能冒充原模型的硬保证。`SOFT` 必须给出正尺度、单位、预声明权重、采样索引和归约；`TEST` 必须预注册阈值或统计判据且不进入训练。检查硬保证的数值误差与保证本身分开。数据似然由独立的数据目标进入，不在 `SOFT` 平方残差中重复计算。

### 3.3 统一约束接口

约束 \(k\) 不立即压缩成标量损失，而返回保留结构的残差块：

\[
\operatorname{Eval}(c_k;\mathcal P)=
(r_k,\mathcal I_k,\mathcal M_k),
\]

其中 \(r_k\) 是向量/场残差，\(\mathcal I_k\) 是命名轴、位置、时间、变量和单位等索引，\(\mathcal M_k\) 包含掩码、尺度和诊断元数据。只有有效 `SOFT` 块进入平方残差，目标函数写为

\[
\mathcal L=\sum_{k\in\mathrm{SOFT}} w_k\left\|N_k r_k\right\|^2_{2,\mathrm{mask}}
-\log p(Y\mid\mathcal P)+\sum_r\lambda_r\mathcal L_r ,
\]

其中 \(w_k>0\)，\(N_k\) 是显式的尺度归一；对数似然而非任意 \(\mathcal L_{\mathrm{data}}\) 只进入一次，正则项逐项具名。`HARD` 失败使候选无效，`TEST` 不贡献梯度；所需项缺失或全被遮蔽不得当成零。

<a id="design-constraints"></a>

### 3.4 约束作用域与阶段

每条约束必须声明：

- `scope`：涉及哪些变量、反应、空间点和时间区间；
- `stage`：`COMPILE / TRAJECTORY / DISTRIBUTION / POSTERIOR / QUALITATIVE`；
- `requires`：所需后端能力，如二阶导数、密度、历史或空间网格；
- `semantics`：等式、不等式、分布似然、统计距离或定性条件；
- `tolerance`：数值与统计容差；
- `provenance`：来自教材公式、先验知识、数据假设还是工程近似；
- `hardness`：`HARD / SOFT / TEST`，无默认值，构造后固定，不从权重反推。

上述字段全部必填。`SOFT` 还须给出正权重、尺度、单位、采样索引与归约；`TEST` 还须给出预注册阈值、统计判据和受影响断言。

<a id="design-problem"></a>

### 3.5 “若干约束合并成模拟前置”的精确定义

`ModelSpec` 只描述可复用结构；真正可模拟的唯一问题对象是

\[
\mathcal P=(\mathcal M,\theta,\iota_0,T,\mathcal B,u,c,
\mathcal E_{\mathrm{schedule}},\mathcal A_{\mathrm{approx}},\mathcal G_{\mathrm{out}}),
\]

分别对应模型、已赋值参数、联合初值、时间区间、边界、外源输入、上下文、计划事件、显式近似和输出网格。初值必须有且仅有一个匹配后端的判别标签：`StateInitial(x0)`、`DAEInitial(x0,z0)`、`HistoryInitial(phi,event_memory0)`、`DensityInitial(values,support,measure)`、`FieldInitial(values,grid)`；混合系统用 `JointInitial` 按互不冲突的块 ID 组合，不允许用单个 `x0` 代替这些不同语义。历史覆盖 \([t_0-\tau_{\max},t_0]\)，密度测度区分离散概率、连续概率密度和数密度，所有实际值有限。

DAE 初值还须满足 \(g(x_0,z_0)=0\) 及必要的隐藏约束和指标条件；CME/FPE 初值须与支持域、测度、截断边界和质量损失容差相容；PDE 初场须与几何和完整边界相容；DDE 除历史外还须提供输入覆盖和完成时延所需的事件内存。`ProblemSpec` 只持有一个 `ModelSpec` 的不可变引用，缺任何一类问题专属初值都不得由另一标签代替。

初值、参数绑定和输入只存在于 `ProblemSpec`，`ModelSpec` 中不再保存可执行的 `value/initial` 字段。结构/速率通道干预属于 `ModelSpec`；运行期只允许问题中预先声明的 `ScheduledEvent`，不得在 `simulate` 时再次施加任意结构干预。时间区间满足 \(t_0<t_1\)，输出网格严格递增且位于闭区间；事件时间也在闭区间内，同一时刻不交换的事件必须显式唯一排序。初值定义在 \(t_0\) 事件之前，同刻输出取事件之后，日志保留左右极限；不得跨不连续点插值。缺覆盖、循环零时间事件或不支持同时事件时必须拒绝或终止并定位，不能跳过事件继续。

编译前就具体后端和求解器执行

\[
\operatorname{Ready}(\mathcal P,backend,solver)=
\operatorname{SchemaOK}\land\operatorname{UnitsOK}\land
\operatorname{DomainOK}\land\operatorname{InitialBoundaryOK}\land
\operatorname{CapabilityOK}(backend,solver)\land\operatorname{HardConstraintsOK}.
\]

任何一项失败都返回带变量/通道/约束定位的 `ValidationReport`，不生成“勉强可跑”的模拟。软约束和数据缺失不必阻止前向模拟，但必须阻止相应的参数识别或科学结论声明；因此 `simulate_ready`、`fit_ready` 和 `identify_ready` 是三个不同的检查级别。

### 3.5.1 规范编译生命周期与非法状态转移

库实现必须遵循以下唯一状态机：

```text
compose/validate ModelSpec
  → apply stage=structure directives → validate ModelSpec
  → bind_problem → ProblemSpec
  → apply stage=override directives → validate ProblemSpec
  → validate_claims (claim-gated builds)
  → compile → CompiledProblem
  → simulate only precompiled events
```

禁止的转移：已绑定 `ProblemSpec` 后再施加 `stage=structure`；将任意 `InterventionDirective` 传给 `simulate`；编译后修改模型、问题、后端能力或事件计划；用数据绑定操作修改 `ModelSpec` 结构。

所有规格和编译产物携带 `model_digest`、`problem_digest`、`parent_digest`。结构干预使旧 `ProblemSpec`、`CompiledProblem` 缓存失效；问题覆盖只使旧问题和编译缓存失效，不改变模型摘要。事件定义左极限状态、显式整数 `order`、右极限状态和事件日志；同一时刻按 `order` 执行，`t0` 初值为事件前状态，同刻输出为事件后状态，禁止跨不连续点插值。

`compile` 的能力检查和 `validate_claims` 必须在生成产物前完成。若断言依赖近似后端，必须由 `approximation_policy`（`forbid / allow_with_record / allow_and_block_claims`）明确授权；否则拒绝编译或阻断相应断言。


## 4. 观测与干预

### 4.1 观测不是恒等映射

第 \(q\) 个观测模态定义为

\[
Y_q\sim p_q\!\left(Y_q\mid
\mathcal H_q[\mathcal M](T_q,\Xi_q),\eta_q\right),
\]

其中 \(\mathcal H_q\) 是观测泛函，\(T_q\) 是真实采样时间，\(\Xi_q\) 包含细胞、批次、空间位置和实验上下文。

对 UMI 计数，捕获/thinning 可表示为

\[
Y_g\mid X_g,\beta_g\sim\operatorname{Binomial}(X_g,\beta_g),
\]

在相应近似下得到泊松或负二项观测。负二项色散既可来自真实表达随机性，也可包含额外过度离散；不能把全部残差都解释为内蕴噪声。

单细胞快照是分布的破坏性抽样，不是同一细胞的连续轨迹。没有真实时间、谱系或额外假设时，不能仅凭细胞排序把伪时序当作物理时间。

### 4.2 干预算子

干预按作用对象分为三类，不能共用一个无类型的“修改模型”接口：

\[
\operatorname{do}_M(\iota_M):\mathcal M\mapsto\mathcal M',\qquad
\operatorname{do}_P(\iota_P):\mathcal P\mapsto\mathcal P',\qquad
\iota_E\in\mathcal E_{\mathrm{schedule}} .
\]

- **结构干预** \(\iota_M\)：`zero_channel(a_j=0)`、`scale_rate(a_j\mapsto\alpha a_j)`、替换速率 DAG、增删通道；在编译前生成新 `ModelSpec`。
- **问题覆盖** \(\iota_P\)：`set_param`、`set_initial`、`set_input`；只生成新 `ProblemSpec`，不改写可复用模型结构。
- **计划事件** \(\iota_E\)：在预定时间施加状态、输入或参数事件；作为问题的一部分编译，不在 `simulate` 临时传入。

“敲低基因”不能自动解释成“删除所有与该基因有关的反应”。默认语义应限定到其转录/产生通道，并要求靶点映射；若目标是蛋白活性、降解或下游结合反应，必须使用不同干预。

同一类型的组合干预为算子复合；跨类型则按“结构修改→问题覆盖→编译计划事件”的固定阶段执行。作用于不相交靶点时可要求交换律；同一参数被重复修改时必须声明优先级或报冲突，不能静默覆盖。

### 4.3 观测绑定与数据绑定分离

`bind_observation(model, kernel_or_observation_spec) -> ModelSpec` 只注册无数据的观测内核（或解析完整 `ObservationSpec` 后取得同一内核）；`attach_observation_data(problem, observation_spec) -> DataBinding/ProblemSpec` 才绑定数据集、样本设计和似然。数据绑定不得修改模型结构，且必须验证数据的状态语义、轴、单位、观测算子、模型摘要和似然与问题一致。Binomial thinning 仅接受整数潜状态与 `q∈(0,1]`；`q=0` 视为未测量捕获，不得用于绝对分子数反演；连续状态必须先经过显式观测映射。`target_only` 干预不能编译机制。


以下使用 Python 风格签名描述语义，不限定最终实现语言。本节是**建议契约**，不是已实现 API 的声明。

## 5. 规格、接口与持久化

### 5.1 公共序列化前提与声明对象

所有规格均不可变（含嵌套字段）；操作成功返回新对象，失败不留下半成品。`Id` 是非空、区分大小写的 UTF-8 NFC 字符串，引用采用 `(kind,id)`，组合后的同一类型内唯一。数组总是携带命名轴及顺序，每轴长度必须与坐标一致，标量形状写 `[]`；不接受隐式转置、按名字猜测合并或广播。数值量须有可解析单位，无量纲写 `1`，未知不等于无量纲；显式单位转换不改变离散/连续语义。

```python
EntitySpec(
    id, kind, name=None, compartment=None, metadata={}, provenance=[]
)

VariableSpec(
    id, entity_id, role, owner, axes, shape, unit, domain,
    coordinates=None
)

ParameterSpec(
    id, unit, domain, trainable=False, bounds=None, prior=None,
    context_dependence=None
)

ReactionSpec(
    id, reactants, products, rate_dag,
    compartment=None, reversible_group=None,
    delay=None, evidence=None, provenance=[]
)

RegulationSpec(
    id, source_variable, target_channel, target_node,
    function, sign=None, delay=None, evidence=None
)

UnknownTermSpec(
    id, function, inputs, outputs, operator_version,
    topology_mask=None, projection=None, value_transform=None,
    regularization=None, hard_constraint_certificate=None
)

ModelBlock(
    id, ports, variables, contributions, constraints, provenance
)

ModelSpec(
    blocks, port_bindings, entities, variables, parameters, channels,
    observations, interventions, constraints, provenance,
    state_order, channel_order
)

ApproximationRecord(
    id, source_model, source_level, target_level,
    assumptions, dropped_terms, validity_domain, tolerance,
    scaling=None, rate_parameter_map=None, units=None, volume=None,
    truncation_boundary=None, error_budget=None
)

ObservationKernel(
    id, state_refs, observed_axes, observed_unit, support,
    operator_ref, likelihood_ref, design_requirements
)

ObservationSpec(
    spec_version, observation_id, modality, dataset_ref, entity_map,
    observed_variables, state, coordinates, design, observation_operator,
    likelihood, intended_claims, identifiability, validation
)

InterventionSpec(
    spec_version, intervention_id, kind, targets, mechanism, exposure,
    efficacy, context, combination, intended_claims, nonidentifiable_claims
)

InterventionDirective(
    stage, spec_ref, resolved_targets, operator, value=None, unit=None,
    time=None, order=None
)

ConstraintSpec(
    id, kind, scope, stage, requires, semantics,
    tolerance, provenance, hardness
)

ProblemSpec(
    model, parameter_bindings, initial, time_span, boundary,
    inputs, context, scheduled_events, approximations, output_grid
)
```

`reactants/products` 是变量 ID 到非负整数的稀疏映射，决定 \(\nu_j\)；唯一速率表达式 DAG 含有类型和单位节点、依赖 ID 及唯一输出且必须无环。倾向标量单位为 `1/time`，有限非负，任何会跳出合法计数域的事件强度必须为零。`RegulationSpec.target_node` 将调控函数接入 DAG 的确定位置一次；未接入的信息只能作为证据。派生矩阵不是可独立编辑的输入。

**观测具有两个身份。** `ObservationKernel` 是无数据也可抽样的模拟内核；可拟合数据必须另有完整 `ObservationSpec`，并引用或解析出同一内核。`bind_observation` 接受两者的判别联合，不能把内核冒充数据。旧字段 `id → observation_id`、`state_variables → state.variables` 只是输入适配，不生成第二份数据；`state.dynamic_layers` 仍必填，两种拼写同时出现时只在规范化值相等时接受。`dataset_ref=None` 只能构造内核，不能通过数据就绪检查。

**干预记录与执行指令不同。** `InterventionSpec.kind` 是观测设计类别，不决定执行阶段。`InterventionDirective.stage=structure/override/event` 才决定作用阶段，并含记录引用、已解析目标 ID、允许的算子、值及单位；事件还含时间和顺序。`target_only` 只能作为条件标签，未知组合顺序不能按有序指令执行，观测值绝不是可写靶点。

### 5.2 组装、绑定与编译生命周期

```python
compose(blocks, port_bindings=[], renames={}, on_conflict="error") -> ModelSpec
add_constraint(model, constraint) -> ModelSpec
bind_observation(model, kernel_or_observation_spec) -> ModelSpec
apply_structural_intervention(model, directive) -> ModelSpec

bind_problem(
    model, parameter_bindings, initial, time_span, boundary, inputs,
    context, scheduled_events, approximations, output_grid
) -> ProblemSpec
apply_problem_override(problem, override_directive) -> ProblemSpec

validate_model(model, strict=True) -> ValidationReport
validate_problem(problem, strict=True) -> ValidationReport
validate_compilation(problem, backend, solver) -> ValidationReport
validate_claims(model, observations, interventions, intended_claims) -> ClaimGateReport

compile(problem, backend, solver, precision="float64") -> CompiledProblem
```

`compose` 先显式改名、解析端口，再验证单位、轴、域、所有权及贡献来源；重复 ID 和冲突默认拒绝。`apply_structural_intervention` 只改已映射声明节点，返回含父摘要及变更集的新版本，已有问题仍指向旧版本。`bind_problem` 逐项绑定全部必需参数并检查单位、域、初/边值、物理时间及输入覆盖；`apply_problem_override` 只替换指定字段后重验，无优先级的同靶点冲突拒绝。

`strict=False` 只影响可选提示，绝不绕过硬错误。后级验证包含或重验前级报告所针对的摘要。`validate_claims` 逐条给出是否允许进入检验、限制和证据缺口；允许检验不等于断言已经通过。`compile` 必须通过模拟就绪检查，产物固定问题引用、后端/求解器/算子能力与版本、精度、容差、事件计划、网格和近似清单；不能自动换成不同语义的求解器。求解器只读绑定值，参数事件只更新运行副本。

<a id="design-api-math"></a>

### 5.3 核心数学函数与张量契约

记 \(N,M,K\) 分别为固定顺序的状态分量数、通道数和噪声轴长，均取自规格而非数据形状。模型级函数中的 `theta,t,context,u` 是显式局部求值环境；`compiled` 方法只读已绑定值及当前计划事件效果，若另传不同值必须报错。参数扫描或拟合应派生新问题；连续轨迹不得通过计数倾向的整数求值代替已声明的连续速率律。

```python
state_change_matrix(model) -> int[N, M]              # rows=species, cols=channels
propensities(model, x, theta, t, context, u=None) -> real[M]
propensity_jacobian(model, x, theta, t, ...) -> real[M, N]
drift_jacobian(compiled, x, t, ...) -> real[N, N]
scale_rate_law(rate_dag, omega, parameter_map) -> RateDAG

jump_generator_apply(model, phi, x, theta, t, ...) -> scalar
flow_generator_apply(model, phi, x, theta, t, ...) -> scalar
diffusion_generator_apply(model, phi, x, theta, t, ...) -> scalar
history_generator_apply(model, phi, history, event_memory, ...) -> scalar
nonlocal_generator_apply(model, phi, state, kernel, ...) -> state_rate
nonlocal_adjoint_apply(model, distribution, kernel, ...) -> signed_measure_rate

drift(compiled, x, t, *, history=None, theta=None, context=None, u=None) -> real[N]
noise_matrix(compiled, x, t, *, theta=None, context=None, u=None) -> real[N, K]
diffusion(compiled, x, t, *, theta=None, context=None, u=None) -> real[N, N]
stratonovich_to_ito(drift, G, jacobian_G) -> drift_ito
brownian_increment(dt, rng) -> scalar_dW
algebraic_residual(compiled, x, z, theta, t, ...) -> algebraic_axes
field_evolution(compiled, field, grid, boundary, theta, t, ...) -> field_rate
boundary_residual(compiled, field, t, ...) -> boundary_axes
```

`propensity_jacobian` 只对已声明可微的连续输入或延拓求偏导，不能把离散差分冒称导数；`drift_jacobian` 仅用于连续漂移且不得替代倾向导数；`scale_rate_law` 要求 \(\Omega>0\)、量纲与参数映射明确，并先登记近似记录才允许跨层编译。局部跳变、连续流和扩散生成元分别要求合法离散后继、梯度和 Hessian；零强度跳项先跳过，不对非法后继调用测试函数，常数测试函数的保守部分应为零。

非局部核必须声明积分测度与质量约定，以离散加权配对的伴随等式验收，不默认含源核保质量。\(D_{qv}=GG^\top\) 是单位时间协方差，不含 FPE 的 \(1/2\)；共用噪声必须保留交叉项。Stratonovich 转换只接受已声明解释及可微噪声系数，输出标为 Itô，禁止重复转换。`brownian_increment` 要求 `dt>=0`、均值为 0、方差为 `dt`；向量版还须声明 \(K\) 和子流。边界函数须随网格声明弱/强形式、面积、法向和符号，区分物质通量、概率流及周期配对，缺边界不能冒充零通量。

<a id="design-simulation"></a>

### 5.4 模拟、观测、约束与推断

```python
simulate(compiled, rng=None, ensemble_size=None, sensitivities=False) -> SimulationResult
observe(kernel, simulation, observation_context, rng) -> ObservationSample
log_prob(kernel, observed_data, simulation) -> LogProb

evaluate_constraints(compiled, result, data=None) -> ConstraintReport
objective(constraint_report, likelihood=None, regularizers=None) -> ObjectiveReport
fit(problem, data, parameters, inference_spec) -> FitResult
```

`CompiledProblem` 唯一持有初值、时间区间、求解器、计划事件和输出网格；`simulate` 不接收临时初值、参数或干预。随机任务必须显式记录 RNG 算法、版本、种子/子流；集合大小为正整数，按成员 ID 分流且不随并行调度改变。灵敏度需要能力声明和参数轴。结果标记 `trajectory/ensemble/density/field`，含产物摘要、时间与状态轴、单位、有效域、事件日志和诊断；密度另含支撑/网格、积分权重和语义。

参数绑定若带单位（`{value, unit}`），必须先换算到**声明参数单位**再用于边界判定、执行与报告；量纲兼容不等于数值尺度相同（`60 1/min` 与声明 `1/s` 等价于 `1`）。计划事件按唯一事件索引在（时间，顺序）上**消费一次**，用精确比较而非相对容差匹配绝对时刻，时间原点平移前后每个事件 ID 恰执行一次并保持左右极限。

`observe` 使用独立观测随机流；`log_prob` 校验数据规范、模拟摘要、轴、单位和掩码，并标明条件或边际似然，不推进动力学。`LogProb` 含贡献 ID、独立观测组索引、有效样本数、逐组值和总和；有相关性时使用联合组，不擅自拆成独立项。`LogProb` 还绑定其证据（数据 SHA、观测设计摘要、问题摘要、模拟摘要与校准摘要）；复用缓存似然必须同时提供其潜变量证据并逐项核对，缺项或不一致一律拒绝重用。`ConstraintReport` 分块输出 `constraint_id,axes,unit,values,mask,scale,status,scope`；重复贡献 ID 拒绝。`fit` 先通过模拟、观测和拟合就绪检查，`parameters` 只能是已声明可训练 ID 子集，固定项不更新；返回候选绑定/样本、目标分解、收敛诊断、可识别组合及禁用断言，不改输入。能拟合不等于能唯一识别。

<a id="design-qualitative"></a>

### 5.5 定性分析与验证

```python
equilibria(compiled, parameter_slice, initial_guesses) -> EquilibriumSet
jacobian_at(compiled, equilibrium, parameters) -> Matrix
stability(compiled, equilibrium, parameters) -> StabilityReport
bifurcation_scan(compiled, parameter_axis, continuation_spec) -> BifurcationResult
cross_scale_check(reaction_model, omega_grid, test_spec) -> ConsistencyReport
identifiability_report(problem, data_spec, method="rank") -> IdentifiabilityReport
posterior_predictive_check(fit_result, checks) -> ValidationReport
```

`history_generator_apply`、`validate_claims / ClaimGateReport`、`identifiability_report` 与交换信封 `encode/decode` 当前**未实现**（`NOT_IMPLEMENTED`），不得当作可调用 API；`cross_scale_check` 与 `fit` 内的局部可识别性诊断是已实现的近似入口。以下函数限用于支持的自治确定性问题或显式静止参数切片，输出根与残差、状态 Jacobian、谱与分类、分支与参数轴及收敛记录。初猜未找到的解不能反证唯一性；非双曲点或不支持的时延谱返回未决而非“稳定”。跨尺度报告包含统计误差与预注册容差；局部秩不能证明全局唯一；未收敛或无数据不能写通过。所有报告绑定数据和规格摘要。

### 5.6 持久化、缓存与随机重放

交换配置 v1 采用顶层信封 `{schema_version:"1.0.0",kind,payload}`。持久化 `ModelSpec/ProblemSpec`、边界记录及结果清单；`CompiledProblem` 只存编译配方与能力指纹，不反序列化本机代码。外部文件/数据使用 `{uri,sha256,media_type}`，读取时校验内容字节 SHA-256；算子、历史和输入使用注册 ID、版本、实现摘要及有类型参数或纯数据 DAG，不接受源代码、闭包、pickle 或加载时执行表达式。

信封按 RFC 8785 规范 JSON 编码为 UTF-8 后计算 SHA-256，摘要存于外部清单而不自我哈希。预先拒绝重复键、非 NFC 字符串和非有限数；整数字面量限安全整数范围，大张量用外部引用并固定 dtype、字节序、形状、命名轴、坐标和内存次序。键排序不排序数组，集合字段在规范化前按 ID 排序。数学零概率的对数值用具标签 `neg_infinity` 表达，不能序列化为 JSON `-Infinity`，也不能代替非法观测报错。

必填且不适用用 `{status:"not_applicable",reason}`，适用但未知用 `{status:"unknown",reason}` 并执行门禁；`null` 不能通过必填校验。缺测数组使用独立布尔掩码和缺测原因，不把零或 NaN 当缺测。未知主版本/算子拒绝，迁移生成新信封并保留原摘要和迁移器版本；未识别字段不得静默删除后再算摘要。

编译缓存键覆盖问题摘要、后端/求解器/算子指纹、精度、容差和数值设置。随机重放还记录 RNG 算法/版本/种子/子流、集合大小、平台及依赖版本。重放保证相同语义与预注册数值容差，不承诺跨硬件逐位相等。最低验收为 `decode(encode(spec))` 保持轴、单位、引用、事件顺序及规范摘要；更换绑定值改变问题/编译键而不改变模型摘要。

### 5.7 实现阻塞契约：能力、错误与结果

后端能力必须机器可读，不使用“可选扩展/困难”等模糊值：

```python
BackendCapability(
    backend_id, version, state_kinds, supports_history,
    supports_events, supports_time_dependent_rates, supports_density,
    supports_spatial_field, supports_algebraic_init, supports_exact_jump,
    supports_ito, supports_stratonovich, boundary_types,
    supports_sensitivity, max_dim, approximation_policy
)
```

每项能力取 `native/derived/unsupported`。后端 ID 分离为 `ODE,DDE,DAE,SDE,SSA,CME,FPE,RD_PDE,POP_DDE,hybrid`；编译器按需求向量逐项检查，`FPE` 与 `RD_PDE` 不合并。

函数返回语义必须分离：`state_change_matrix -> int[N,M]`（行=物种、列=通道）；`propensities -> real[M]`；`propensity_jacobian -> real[M,N]`；`drift_jacobian -> real[N,N]`。`noise_matrix -> G[N,K]`，`diffusion -> D_qv[N,N]`，并强制验证 `D_qv=GGᵀ`。`brownian_increment(dt,rng,K)` 返回带噪声轴的向量，记录 RNG 子流和 `Var=dt I_K`。

错误目录必须版本化：`ErrorCatalog(version,codes[])`。错误码的**唯一权威目录**是[数据边界 §5.2](data-boundaries.md#52-硬错误码最小集合)；本节只列实现层必须发射的码，任何新增码必须先在该目录登记触发条件、拒绝内容与 `blocking_scope`：`E-CAP-001,E-EVENT-001,E-REF-001,E-NUM-001,E-CLAIM-001,E-NOTATION-001,E-UNIT-001,E-APPROX-001,E-STATE-001,E-SERIAL-001`；聚合键为 `(code,path,object_ref,claim_id)`，按阶段、路径、代码稳定排序。验证器对用户契约错误不抛异常，始终返回 `Result[T,ValidationReport]`；调用方需要异常时显式调用 `report.raise_on_error()` 或抛出 `ContractError(report)`，不通过隐藏参数改变默认语义。`REJECTED` 不得生成 `CompiledProblem`；运行期部分结果必须是 `IncompleteResult`，不能伪装成 `SimulationResult`。


验证函数始终返回报告；构造、编译、模拟等值返回函数失败时统一抛出 `ContractError(report)`，不支持异常的绑定使用等价错误分支。诊断为

```python
Diagnostic(
    code, severity, stage, path, object_ref, expected, actual,
    blocking_scope, claim_ids, remedy
)
```

其中 `path` 使用 JSON Pointer，`actual` 只含最小必要摘要，`blocking_scope` 为 `schema/model/problem/compile/run/fit/claim` 之一。针对个别断言时不得阻断无关正演。多错误按阶段、路径、代码稳定排序；有阻断错误不得发“可用”产物。运行失败只能附带标有终止时间的诊断前缀，不得被下游当成成功完整轨迹。

编译决策仅使用 `COMPILED/COMPILED_WITH_WARNINGS/REJECTED`；检验项状态使用 `PASS/FAIL/NOT_TESTABLE/NUMERICALLY_UNRESOLVED`。有前提且达到容差才是 `PASS`；数值可信但不满足判据是 `FAIL`；缺必要证据是 `NOT_TESTABLE`。每项记录预定阈值、单位/尺度、离散精度、适用范围和受影响断言。警告可保留候选并限制结论，不能转化成成功证据。


---

## 6. 标准约束库的首批函数

| 函数 | 数学对象 | 默认处理 |
|---|---|---|
| `mass_action_channels` | \(a_j=c_jh_j\) | 构造合法计数通道，不从名称推断其他约束硬度 |
| `linear_conservation(C)` | \(CS=0,\ Cx=Cx_0\) | 同时检查跳变、连续贡献、边界和事件；通过后才有硬保证 |
| `positivity` | \(x\ge0,\ a_j\ge0\) | 分别验证计数域和连续演化，不混淆二者 |
| `probability_normalization` | \(\sum_k p_k=1\) 或 \(\int\rho=1\) | 仅归一化概率密度；群体质量另用源项平衡 |
| `ode_residual` | \(\dot x-b(x)=0\) | 软残差或求解器内部 |
| `cme_residual` | CME 流入减流出 | 软残差/精确后端 |
| `fpe_number_density_residual` | \(\partial_tn=\mathcal Fn+sn+\mathcal Qn\) | 未归一化数密度残差 |
| `fpe_probability_residual` | 保守方程或显式去除净增长率的归一化方程 | 概率密度残差；需声明抽样条件 |
| `algebraic_balance` | \(g(x,z)=0\) | DAE 硬耦合或软残差 |
| `steady_flux_balance` | \(Sv=0\) | 仅在稳态声明后启用 |
| `boundary_flux` | 边界条件及总通量平衡 | 硬边界或软残差 |
| `history_consistency` | \(x(s)=\phi(s)\) | 硬初值 |
| `count_likelihood` | 泊松/负二项/thinning | 路由至 `log_prob`，不进入 `SOFT` 或裸 MSE |
| `moment_statistics` | 均值、协方差、Fano、双峰等 | 测试或统计损失 |
| `qualitative_fingerprint` | 稳定性、分岔、周期、阈值 | 默认测试 |
| `cross_scale_limit` | CME/CLE/ODE 一致性 | 强制验证套件 |

以上名称是构造器或评估器，不是硬度推断器。**硬度判定三原则**：(1) `linear_conservation(C)` 只有在所有跳变、连续漂移、扩散、源项、边界通量、计划事件和干预映射均保持 `C` 时才可标 `HARD`；`CS=0` 是仅含反应项系统的充要结构条件（\(\frac{d}{dt}Cx=CSf\)），但结构置零通道（`zero_channel`，\(a_j\equiv0\)）必须在判定前从 `S` 中剪除相应列，否则会误报不守恒；(2) `positivity` 只有在不变域证书或求解器保证存在时才可标 `HARD`；(3) `probability_normalization` 还需支持域、测度、边界与质量平衡证书。`ode_residual/cme_residual/fpe_number_density_residual/fpe_probability_residual` 只接受匹配的演化和测度；`algebraic_balance/steady_flux_balance/boundary_flux/history_consistency` 分别要求代数块、稳态假设、空间边界和历史。`moment_statistics/qualitative_fingerprint/cross_scale_limit` 返回带抽样或数值误差及适用前提的统计/测试记录。约束构造后的 `hardness` 固定，不从权重或函数名称反推。

---

## 7. 一个最小组装例：自抑制基因表达

定义 mRNA 分子数 \(X_m\) 与蛋白分子数 \(X_p\)（均按 §0.4 的计数符号；本节不用 \(M\)，它与通道数冲突；也不用 \(P\)，它是概率符号），四个反应通道：

\[
\begin{aligned}
R_1&:\varnothing\to X_m, &a_1&=k_mH_-(X_p;K^{(X)},h),\\
R_2&:X_m\to\varnothing, &a_2&=\gamma_mX_m,\\
R_3&:\varnothing\to X_p, &a_3&=k_pX_m,\\
R_4&:X_p\to\varnothing, &a_4&=\gamma_pX_p.
\end{aligned}
\]

声明层只定义这四个通道。编译器自动得到

\[
S=\begin{bmatrix}1&-1&0&0\\0&0&1&-1\end{bmatrix},
\]

以及浓度层 ODE 骨架

\[
\dot x_m=k_m^{(x)}H_-(x_p;K^{(x)},h)-\gamma_mx_m,\qquad
\dot x_p=k_p^{(x)}x_m-\gamma_px_p,\qquad x_m=X_m/\Omega,\ x_p=X_p/\Omega .
\]

跨层参数不能原样照抄。若计数层使用 \(k_m^{(X)},K^{(X)}\)，本例要求

\[
k_m^{(x)}=k_m^{(X)}/\Omega,\qquad
K^{(x)}=K^{(X)}/\Omega,\qquad
k_p^{(x)}=k_p^{(X)},
\]

并有 \(H_-(\Omega x_p;\Omega K^{(x)},h)=H_-(x_p;K^{(x)},h)\)（\(h\) 为 Hill 指数，见 §0.4.2 的局部记号约定）。编译器据此派生对应的 CLE/CME，而不是复用未映射的参数值。加入 UMI 观测只改变 \(\mathcal O\)，加入敲低只将 \(a_1\) 改为 \(\alpha a_1\)（\(0\le\alpha<1\)），二者都不改写反应核心。

这个例子应成为首个纵向测试：声明一次，分别编译 ODE、SSA、CLE；验证 SSA 的离散计数非负、均值/方差和 CLE 随体积增加的收敛。普通 CLE 不保证整数或严格非负，若采用边界反射、截断或变换，必须登记为新的近似并报告越界率，不能静默裁剪。干预后观测似然仍使用同一物理状态。

---

## 8. 后端能力与失败策略

后端必须显式声明能力，而不是“尽力运行”。当前已实现并注册的后端只有 `ODE / DDE / DAE / RD_PDE / SSA / CLE`；`CME / FPE / SDE（通用）/ POP_DDE / hybrid` 为 `NOT_IMPLEMENTED`，编译请求会以 `E-CAP-001` 拒绝。下表的“是/可派生”描述设计能力矩阵，不等于当前代码已支持；`FPE` 与 `RD_PDE` 按 §5.7 分列，不合并：

| 能力 | ODE | DDE | DAE | SDE/CLE | SSA | CME | FPE/PDE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 离散计数 | 否 | 否 | 否 | 通常否 | 是 | 是 | 否 |
| 历史函数 | 可选扩展 | 是 | 可选扩展 | 可选 | 专门后端 | 困难 | 否 |
| 代数一致初值 | 不适用 | 不适用 | 必需 | 否 | 不适用 | 不适用 | 半离散后必需 |
| 密度残差 | 否 | 否 | 否 | 可派生 | 可采样估计 | 是 | 是 |
| 空间场 | 否 | 否 | 半离散后 | 可扩展 | 可扩展 | 困难 | 是 |
| 精确反应随机性 | 否 | 否 | 否 | 否，近似 | 适用域内精确 | 是 | 否 |

以下情况默认硬失败：把伪时序冒充真实时间；无体积却要求计数↔浓度跨层；对无空间区域的模型施加边界残差；要求从单次快照唯一恢复 drift、diffusion 与增殖；把 \(Sv=0\) 强加到非稳态；组合干预修改同一参数但未声明冲突规则。连续原生漂移不得提供“精确 CME”；截断 CME 若有外流，必须有显式外流/吸收记账与误差预算，不能重归一冒充原概率守恒；无域保持保证的 CLE 越界时只能终止或执行另有记录的近似。

---

## 9. 实施顺序与验收门槛

### 阶段 A：数学内核

实现不可变规格、单位/定义域、反应矩阵、倾向函数、生成元、ODE/SSA/CLE 派生、干预与观测分离。验收是自抑制基因例与质量作用组合数测试。

### 阶段 B：约束与推断

实现残差块、硬/软/测试分流、计数观测似然、参数与灵敏度接口、守恒和跨尺度报告。验收为模拟数据回拟合与后验预测检验。

### 阶段 C：时延、代数与定性分析

实现 DDE/DAE、平衡点、Jacobian、稳定性和分岔扫描。验收为教材级双稳态、振荡和造血模型的定性复现。

### 阶段 D：空间、群体与降维

实现反应–扩散、边界通量、带源/分裂算子、流形或图上的降维接口。高维 FPE 只允许以有记录的近似进入，不能宣称直接求出万维精确密度。

### 阶段 E：单位化、可插拔通路与联合观测

实现[单位化、可插拔通路整合规范](stage-e-pathway-integration.md#stage-e-core)：E0 校验模块、端口、情境和约束声明；E1 完成通路组装、解耦、边界闭合与证书重验；E2 将固定 release 和字节摘要的 Reactome 快照适配为模块，并把结构证据与动力学覆盖分离；E3 在同一潜在系统上聚合转录组、蛋白组和代谢组的独立观测、校准、统计残差与条件似然。验收覆盖确定性重放、单所有者、开放端口拒绝、冲突阻断、守恒重验、单位与时间门禁及似然单次进入；组装或联合观测本身不开启 `simulate / fit / identify`，真实组学接入仍受第 10 节约束。

### 全系统拒绝条件

出现下列任一情况即不得视为完成：同一反应在不同后端公式不一致；硬约束只能靠损失近似成立；扰动直接修改输出表达谱；观测噪声与内蕴噪声混为一个自由扩散项；不可识别参数仍给出唯一点断言。

### 9.1 最低性质测试矩阵

| 测试 | 预期结果 | 防止的错误 |
|---|---|---|
| \(2A\to B\)，分别取 \(X_A=0,1,2\) | 倾向为 \(0,0,c\)，组合数而非 \(X_A^2\) | 离散质量作用写错 |
| 出生–死亡过程 \(a_+=k,a_-=\gamma X\) | 稳态为均值 \(k/\gamma\) 的泊松分布 | CME、SSA 或观测语义错误 |
| 任意有限 CME 测试系统 | 概率和保持为 1，边界无非法前驱 | 主方程索引/边界错误 |
| 同一反应核心编译 ODE/CLE | drift 一致，扩散由 \(S,a\) 自动派生 | 各后端重复或独立手写 |
| 增大 \(\Omega\) 的 CLE 集合 | 归一化涨落收缩，协方差尺度正确 | 把噪声强度当成自由常数 |
| 无通量反应–扩散且 \(R=0\) | 总质量不变 | 漏掉边界通量 |
| DDE 缺少历史 \(\phi\) | 编译失败 | 把时延初值误作单个向量 |
| `zero_channel(a_1)` | 仅目标通道改变，其余规格逐项相同 | 敲低语义过宽 |
| 二项捕获 thinning | 条件均值和方差符合捕获模型 | 把 UMI 计数当作真实分子数 |
| 带净生长的非归一化群体密度 | 总质量按源项变化，不强制归一 | 把群体密度与概率密度混淆 |
| 含时倾向或完成时延进入齐次 SSA | 拒绝并请求含时/延迟后端 | 错用指数等待公式 |
| 省略 `ConstraintSpec.hardness` 或等级冲突 | 编译失败 | 硬约束静默降级为测试 |
| 净生长下比较 \(n\) 与 \(\rho=n/N\) | 两者残差分别成立，归一化式含净源扣除项 | 生长选择项遗漏 |
| 编译后再次向 `simulate` 传初值或结构干预 | 类型错误 | 多源真相与重复干预 |
| 非恒等观测核 | 先演化物理律，再施加观测核与抽样设计 | 把 FPE 当作观测噪声模型 |
| 零增量 CME 事件与两态链 | 自事件流入流出相消；两态链回归精确解 | 对角损失重复扣除或截断后误归一 |
| Lomb 扫描 \(z=\ln10,M=2\) | 全扫描假警概率 0.19 反解回 \(\ln10\) | 把单频显著性误作全局输入 |
| PER／TIM 抽象 Jacobian | 上右项为 \(+f'\)，迹与行列式符号正确 | 翻错反馈符号并误判鞍点 |
| 标量时滞首个非零频边界 | \(a=\omega\cot\omega,b=-\omega/\sin\omega\)，零根另列 | 在可去奇点除零或漏掉分支 |
| 多噪声 \(dX=dW_1,dY=X\,dW_2\) | 不用对角格式宣称一般强一阶，报告遗漏方差 | 把零均值交叉项当成路径可略 |
| Box–Muller，\(\Delta t=1/4\) | 正确标准正态变换给出增量方差 1/4 | 少因子 2 但仅凭零均值误判通过 |

---

## 10. 教材公式与 AIVC 数据边界的对照结论

### 10.1 当前证据边界

当前目录只有研究总述和教材，没有真实表达矩阵、空间坐标、样本清单或干预元数据。因此本节规定的是**接入与断言门槛**，不是对某个数据集已经完成的质量审计。完整的字段、分模态边界卡、错误码和运行记录见配套文档《AIVC 数据边界约束》。

### 10.2 数据模态到约束的统一映射

| 数据/表示 | 可连接的动力学对象 | 允许的约束或检验 | 默认禁止的断言 |
|---|---|---|---|
| 单时刻 scRNA 快照 | 某时刻分布切片、CME/CLE 的观测样本 |  thinning 计数似然、均值—方差、协方差、分布形状；稳态假设下的相应残差 | 唯一恢复非平衡 drift/diffusion/growth、真实轨迹或绝对速率 |
| 多时刻横截面快照 | 含源或不含源 FPE/SDE | 时间切片似然、FPE 残差、时间留出、候选源项 | 把不同细胞自动配成轨迹；在混杂或缺少假设时声称唯一分解 |
| 扰动与组合扰动 | 参数、通道、输入或初态的算子修改 | 干预后重新积分、留出扰动与组合预测 | 靶点未映射时做机制外推；把剂量直接当速率缩放 |
| 蛋白/代谢 | 同一分子系统的其他物种、计量与通量层 | 跨物种观测、稳态 \(Sv=0\)、通量界、条件性物料守恒 | mRNA 唯一决定蛋白；静态浓度唯一决定通量；非稳态强套 \(Sv=0\) |
| 空间转录组 | 反应–扩散场及细胞/spot 混合观测 | PDE 与边界残差、空间阻断留出、网格收敛 | 空间相关即扩散/通讯；无几何或边界时识别唯一扩散系数 |
| 群体计数/谱系 | 带出生、死亡、分化、事件的群体方程 | 总量平衡、事件时间、谱系与单细胞分布联合检验 | 仅比例识别绝对增长；净增长唯一拆成出生与死亡 |
| 代谢标记 RNA | 标记、合成、转化、降解及联合观测 | 标记时间留出、合成/降解可识别组合、联合计数似然 | 把标记时长当伪时序；未经校准把标记计数当绝对新分子数 |
| 基础模型表示 | 表示/坐标层，经 decoder 与切空间映射耦合 | 切空间投影、坐标协变、解码后的物理与原始观测检验 | 潜维直接当分子；注意力直接当反应；潜空间误差替代物理残差 |

### 10.3 观测与干预的编译门槛

`ObservationSpec` 必须至少解析出：观测支持域与单位、实体映射、真实时间/伪时序角色、空间支持域、batch/context、观测算子、似然、预期断言和不可识别项。`InterventionSpec` 必须解析出：靶点、受影响通道或参数、算子、剂量与暴露、效率、上下文、对照、组合顺序及证据。

干预机制分为 `target_only / channel_mapped / parameter_mapped / structure_mapped`。只有 `target_only` 时允许做条件响应建模，不允许编译通道置零或机制外推。观测或干预不能满足机制断言时，可以只拒绝该断言，不必拒绝所有描述性分析。

验证状态统一为 `PASS / FAIL / NOT_TESTABLE / NUMERICALLY_UNRESOLVED`。不可检验不能写成通过，数值未收敛不能写成生物学拟合失败；每次失败必须同时给出需要撤回的 `intended_claims`。

<a id="design-provenance"></a>

<a id="design-source-map"></a>

### 10.4 参考教材公式到模块库的逐项对照

下表页码均为**印刷书页**。教材公式的整理与成立假设见 [教材数学骨架：第 1—3 章](../reference/textbook-math-ch01-03.md)与 [第 4—6 章及附录](../reference/textbook-math-ch04-06-appendix.md)。书中个别排印疑义已按 `TR-NNN` 编号单列，未静默改写成原书结论。受版权限制，逐页转录原文和疑点登记表只保留在本地研究记录中，不随本仓库分发；下表仅引用疑点编号与页码，不复述原书正文。

| 来源 | 数学骨架 | 首批模块/函数 | 约束地位 |
|---|---|---|---|
| 第 1 章，书 1—24 | \(S,a_j\)、CME、SSA、精确均值与闭合、协方差、CLE、τ 跳跃、FPE、外源噪声 | `propensities`、`state_change_matrix`、`cme_residual`、`jump_generator_apply`、`cle_leap_conditions`、`scale_rate_law`、`stratonovich_to_ito` | 通用反应语义与近似条件；具体速率参数不是通用先验 |
| 第 2 章，书 29—42 | 启动子—mRNA—蛋白六通道、线性均值闭合、Lyapunov 协方差、爆发与弱外源噪声 | `gene_expression_reactions`、`gene_mean_rhs`、`gene_stationary_covariance`、`relative_covariance` | 六通道是条件性模板；线性闭合、平衡与弱噪声前提必须校验 |
| 第 3 章，书 45—95 | 快慢尺度/拟平衡、米氏与 Hill、正反馈双稳、随机切换、负反馈时滞、Hopf 与周期证据 | `reduce_fast_slow`、`michaelis_menten`、`hill_activate/repress`、`positive_feedback_equilibria`、`delay_characteristic`、`hopf_delay` | 函数定义域与守恒是硬结构；双稳、周期、切换率是参数相关检验 |
| 第 4 章，书 98—116 | 积分收支、扩散/对流通量、初边值、形态发生素 A/B/C、无量纲化与上下解 | `flux`、`integrated_budget`、`boundary_operator`、`model_a/b/c_rhs`、`nondimensionalize_model_b` | 收支与边界为结构约束；A/B/C 的扩散对象和源汇是特定模型选择 |
| 第 5 章，书 120—138 | 年龄结构到 DDE、生存因子、Hill 反馈、正平衡、单/双时滞特征方程、G–CSF 参数映射 | `age_to_dde_history`、`hematopoiesis_dde_rhs`、`dde_characteristic`、`gcsf_parameter_map` | 历史、时滞和平衡残差必检；治疗映射仅属具体疾病模型 |
| 第 6 章，书 141—156 | Nernst/GHK、膜电流、两态门控、Morris–Lecar、HH、电缆与电耦合网络 | `membrane_rhs`、`gating_inf_tau`、`hh_rates`、`cable_rhs`、`electrical_coupling` | 门控域、电流/电荷守恒硬检；HH 参数和通道结构不是全细胞普适规律 |
| 附录 A，书 158—167 | Jacobian、平面平衡点、Floquet、边值与上下解/唯一性前提 | `equilibrium_and_jacobian`、`planar_equilibrium_classification`、`periodic_stability`、`upper_lower_certificate` | 定理结论只有在前提证书通过后才能使用 |
| 附录 B，书 168—176 | Itô/Stratonovich、Itô 公式、概率流 FPE、随机差分与随机数 | `stratonovich_to_ito`、`probability_flux`、`probability_report`、`convergence_test` | 随机积分解释、\(D_{qv}=GG^T\)、\(dW\) 方差和收敛类型必须显式 |

统一分层规则：**数学可容许域、守恒与定理前提是硬结构；方程由结构保持求解器实现时是硬结构，作为近似拟合残差时才是软约束。经验合理区间、参数先验、分布指纹、周期/振幅和拟合优度是软统计或测试；具体通路、疾病、物种与实验参数只能作为有作用域的模型模块。** 原书疑点必须产生警告或拒绝，不得通过“公式忠实”名义进入生产硬约束。

### 10.5 疑点验证用例目录

<a id="aivc-planned-tests"></a>

以下测试是把教材疑点接入实现后的**计划验收契约**，当前状态均为 `PLANNED`，不表示代码已经实现或测试已经通过。已执行的文档与解析回归在各条目的 `existing_regression` 中另列；页图复核只说明转录证据，不替代这些性质测试。

| 测试 ID | 核心断言 | 关连接口 | 状态 |
|---|---|---|---|
| <a id="pt-reaction-stoichiometry"></a>`PT-REACTION-STOICHIOMETRY` | 水合成例按 2H₂+O₂→2H₂O 检查状态改变向量及原子收支。 | `state_change_matrix` | `PLANNED` |
| <a id="pt-mass-action"></a>`PT-MASS-ACTION` | 2A→B 在 X=0,1,2 时倾向为 0,0,c；组合率与幂律常数及体积映射不得混用。 | `mass_action_channels, scale_rate_law` | `PLANNED` |
| <a id="pt-cme-structure"></a>`PT-CME-STRUCTURE` | 零增量事件流入流出相消；两态链回归精确解；可约系统不得默认唯一平稳分布。 | `cme_residual, jump_generator_apply` | `PLANNED` |
| <a id="pt-ssa-time-varying"></a>`PT-SSA-TIME-VARYING` | 含时倾向或完成时延进入齐次 SSA 时拒绝；含时后端检验强度积分与通道权重。 | `simulate, validate_compilation` | `PLANNED` |
| <a id="pt-moment-closure"></a>`PT-MOMENT-CLOSURE` | 非线性倾向不得把 Sa(E[X]) 当精确均值；仿射六通道模型则须精确闭合并保持 E[a]=a(E[X])。 | `drift, ode_residual, moment_statistics` | `PLANNED` |
| <a id="pt-covariance-lyapunov"></a>`PT-COVARIANCE-LYAPUNOV` | 协方差保持对称半正定并满足 Lyapunov 残差；守恒方向在切空间检验，零均值相对方差不得求值。 | `gene_stationary_covariance, cross_scale_check` | `PLANNED` |
| <a id="pt-cle-domain"></a>`PT-CLE-DOMAIN` | CLE 漂移与扩散由同一反应核心派生；连续轨迹越界须报告，不得静默裁剪或宣称保持整数计数。 | `drift, diffusion, simulate` | `PLANNED` |
| <a id="pt-tau-leap"></a>`PT-TAU-LEAP` | τ 跳跃使用非负整数 Poisson 计数；对称游走零期望位移仍须拒绝非法后继并检查冻结倾向误差。 | `cle_leap_conditions, simulate` | `PLANNED` |
| <a id="pt-fpe-probability"></a>`PT-FPE-PROBABILITY` | FPE 同时检查非负、归一、概率流边界及与 CLE 系数一致；跳跃过程的二阶截断须记录近似。 | `fpe_probability_residual, probability_report` | `PLANNED` |
| <a id="pt-noise-semantics"></a>`PT-NOISE-SEMANTICS` | 白噪声按分布/随机增量处理；OU 平稳协方差要求平稳初始化；仅有限方差高斯变量可定义归一对数正态因子。 | `stratonovich_to_ito, brownian_increment` | `PLANNED` |
| <a id="pt-gene-conservation"></a>`PT-GENE-CONSERVATION` | 六通道模型只在显式加入失活启动子后保持 X₀+X₁=n；mRNA、蛋白及单独 X₁ 不得误判为守恒。 | `gene_expression_reactions, linear_conservation` | `PLANNED` |
| <a id="pt-fast-slow"></a>`PT-FAST-SLOW` | 钙通道拟平衡由慢组合 y=x_C+x_O 派生，且 x_C+x_O+x_I=1；不得机械地把单变量导数置零。 | `reduce_fast_slow, algebraic_balance` | `PLANNED` |
| <a id="pt-hill-endpoints"></a>`PT-HILL-ENDPOINTS` | 米氏/Hill 核检查正分母、单调方向、X=0、X=K 和无穷端点；多聚反应须核对因子 n 的一致去向。 | `michaelis_menten, hill_activate/repress` | `PLANNED` |
| <a id="pt-lomb-global"></a>`PT-LOMB-GLOBAL` | Lomb 扫描 z=ln10、M=2 时，全扫描假警概率 0.19 必须反解回 ln10。 | `qualitative_fingerprint` | `PLANNED` |
| <a id="pt-ode-jacobian"></a>`PT-ODE-JACOBIAN` | 平衡点 Jacobian 由速率 DAG 求导；核对迹、行列式、PER/TIM 上右项 +f′，并区分结点、焦点和鞍点。 | `jacobian_at, stability, planar_equilibrium_classification` | `PLANNED` |
| <a id="pt-dde-stability"></a>`PT-DDE-STABILITY` | 同时使用特征方程实虚部；覆盖 e^{-τλ}、2π/ω 分支、首次穿轴、零根及可去奇点，并另检 Hopf 非退化条件。 | `delay_characteristic, hopf_delay, dde_characteristic` | `PLANNED` |
| <a id="pt-lambda-reduction"></a>`PT-LAMBDA-REDUCTION` | λ 阻抑物约化检查 DNA 守恒、K₁K₂ 无量纲化及未受扰本底项 +γ；不得混入 +γx。 | `reduce_fast_slow, nondimensionalize_model_b` | `PLANNED` |
| <a id="pt-toggle-generator"></a>`PT-TOGGLE-GENERATOR` | 互抑表按字面公式检验块生成元、乘积初始律和非线性均值闭合；不得预置未证实的跨块依赖。 | `jump_generator_apply, moment_statistics` | `PLANNED` |
| <a id="pt-qualitative-statistics"></a>`PT-QUALITATIVE-STATISTICS` | 唯一不稳定平衡点与有界性分别核验；噪声回返不自动等于极限环，切换率、周期和多峰性须报告统计误差。 | `equilibria, bifurcation_scan, qualitative_fingerprint` | `PLANNED` |
| <a id="pt-erlang-history"></a>`PT-ERLANG-HISTORY` | Erlang 核为 s≥0 的密度，节点数 n+1、均值 (n+1)/c；链初值由同一历史卷积生成并检验离散时滞极限。 | `history_generator_apply, history_consistency` | `PLANNED` |
| <a id="pt-per-tim-conservation"></a>`PT-PER-TIM-CONSERVATION` | PER/TIM 模型检查 P_T=P₁+2P₂、0<q≤1、共享正分母；约 24 小时周期只属给定参数例。 | `linear_conservation, qualitative_fingerprint` | `PLANNED` |
| <a id="pt-integrated-budget"></a>`PT-INTEGRATED-BUDGET` | 积分收支只含一个外层 dx；总量变化为左端通量减右端通量加源项，端点符号不得颠倒。 | `integrated_budget, flux` | `PLANNED` |
| <a id="pt-matrix-boundary"></a>`PT-MATRIX-BOUNDARY` | 矩阵扩散张量及散度逐指标检查；动态源端不得误装成 Neumann 边界，显式格式另做步长与网格收敛。 | `field_evolution, boundary_residual, boundary_flux` | `PLANNED` |
| <a id="pt-morphogen-bvp"></a>`PT-MORPHOGEN-BVP` | 能量积分、模型 B/C 候选解和可去极限均代回方程及原始端点；近似参数域和上下解证书分别记录。 | `model_a/b/c_rhs, upper_lower_certificate` | `PLANNED` |
| <a id="pt-age-dde-history"></a>`PT-AGE-DDE-HISTORY` | 年龄方程覆盖 t≥a 与 t<a 两支、生存因子和相容条件；β=0 时不得由 g(0)/β 恢复 N(0)。 | `age_to_dde_history, history_consistency` | `PLANNED` |
| <a id="pt-hematopoiesis-equilibrium"></a>`PT-HEMATOPOIESIS-EQUILIBRIUM` | 核对 β+κ=2βe^{-γτ}、正平衡充要条件及 δ=0/γ=0 退化分支；无量纲变量须解析 Q/N 疑点后再绑定。 | `hematopoiesis_dde_rhs, equilibria` | `PLANNED` |
| <a id="pt-parameter-provenance"></a>`PT-PARAMETER-PROVENANCE` | 未定义符号、参数单位、治疗方向和图注标签均触发来源诊断；不得静默补值或把数值例升级为普适规律。 | `validate_model, validate_problem, validate_claims` | `PLANNED` |
| <a id="pt-nernst-current-sign"></a>`PT-NERNST-CURRENT-SIGN` | 氯离子用外/内浓度比为 2 的非对称例检验 Nernst 符号；习题钾电流与主方程逐项对号。 | `membrane_rhs` | `PLANNED` |
| <a id="pt-gating-limits"></a>`PT-GATING-LIMITS` | 双零速率保持初值；HH 在 V=-35/-50 mV 用连续极限或 expm1；温度因子只作用于规定门控项。 | `gating_inf_tau, hh_rates` | `PLANNED` |
| <a id="pt-cable-network"></a>`PT-CABLE-NETWORK` | 空间 HH 使用局部时间导数并保持电荷收支；零梯度/断耦合回归独立 HH，节点门控下标逐节点一致。 | `cable_rhs, electrical_coupling` | `PLANNED` |
| <a id="pt-floquet"></a>`PT-FLOQUET` | 以 R 的实部或 C 的模判断周期系统稳定性；自治周期轨道保留平凡乘子 1，并检查横截乘子。 | `periodic_stability` | `PLANNED` |
| <a id="pt-upper-lower-certificate"></a>`PT-UPPER-LOWER-CERTIFICATE` | 严格/非严格次序、逆算子负性、唯一性单调方向、上下解残差和共同端点分别验证，不采用未满足原方程的反例。 | `upper_lower_certificate, boundary_residual` | `PLANNED` |
| <a id="pt-ito-formula"></a>`PT-ITO-FORMULA` | 一维与高维 Itô 公式保留梯度及 g²/BBᵀ 项；常数测试函数为零，对数变换要求正状态，积分解释不得重复转换。 | `stratonovich_to_ito, diffusion_generator_apply` | `PLANNED` |
| <a id="pt-milstein-multinoise"></a>`PT-MILSTEIN-MULTINOISE` | dX=dW₁、dY=X dW₂ 检查交叉迭代积分方差 h²/2；不得将零均值交叉项作为路径可略依据。 | `brownian_increment, convergence_test` | `PLANNED` |
| <a id="pt-brownian-rng"></a>`PT-BROWNIAN-RNG` | Box–Muller 含因子 2，Δt=1/4 时增量方差为 1/4；另检验均匀区间、种子、子流和固定种子重放。 | `brownian_increment, simulate` | `PLANNED` |
| <a id="pt-xppaut-dde"></a>`PT-XPPAUT-DDE` | eq2.ode 编译前显式选择并记录公式/代码版本；历史覆盖延迟区间，平方项差异不得静默消解。 | `history_consistency, validate_problem` | `PLANNED` |
| <a id="pt-xppaut-pde"></a>`PT-XPPAUT-PDE` | 式（3.4）源端时间导数与代码 c0 动态节点一致；c100=0 和离散边界分别验收。 | `field_evolution, boundary_residual` | `PLANNED` |
| <a id="pt-software-provenance"></a>`PT-SOFTWARE-PROVENANCE` | XPPAUT 图题和 run.csh 仅作来源证据保存；任何可执行修正版须另有版本、差异和运行记录。 | `validate_claims, persistence manifest` | `PLANNED` |
| <a id="pt-bifurcation-label"></a>`PT-BIFURCATION-LABEL` | 分岔输出区分原书 HB/HP 标签与内部规范枚举；映射须显式，不能据标签误改分支类型。 | `bifurcation_scan` | `PLANNED` |

### 10.6 85 条疑点的双向追溯表

<a id="aivc-issue-crosswalk"></a>

“疑点”列给出疑点编号与原书页码，逐页转录和原始注记保存在不随仓库分发的本地研究记录中；“公式整理”跳到相应数学骨架；“设计落点”和“计划测试”跳到本文稳定锚点。`FC-nn` 是 `tools/verify/verify_audit_fixes.py::foundation_checks[nn]` 的既有回归，已在当前文档上执行；`VR-TR-nnn` 是页图复核记录。附录 C 的界面图题与脚本两条标为 `BACKGROUND`，其余为 `DIRECT`，该分类不关闭任何原书疑点。

| 疑点与主题 | 原书来源 | 公式整理 | 设计落点 | 计划测试 | 已执行证据 |
|---|---|---|---|---|---|
| TR-001 水合成反应计量<br>`DIRECT` | 书 2／图 `page-010.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-1) | [§1.3 反应主表示](#design-reaction-core) | [`PT-REACTION-STOICHIOMETRY`](#pt-reaction-stoichiometry) | VR-TR-001=OPEN |
| TR-002 组合率常数与幂律<br>`DIRECT` | 书 3／图 `page-011.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-1) | [§1.3 反应主表示](#design-reaction-core)<br>[§1.6 跨层一致性](#design-cross-scale) | [`PT-MASS-ACTION`](#pt-mass-action) | [FC-01（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-002=OPEN |
| TR-003 CME 零增量与平稳性<br>`DIRECT` | 书 6／图 `page-014.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-2) | [§1.4A CME](#design-cme) | [`PT-CME-STRUCTURE`](#pt-cme-structure) | [FC-02（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-003=OPEN |
| TR-004 SSA 含时倾向<br>`DIRECT` | 书 8／图 `page-016.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-3) | [§1.4B SSA](#design-ssa)<br>[§3.5 模拟前置](#design-problem) | [`PT-SSA-TIME-VARYING`](#pt-ssa-time-varying) | VR-TR-004=OPEN |
| TR-005 非线性矩闭合<br>`DIRECT` | 书 9／图 `page-017.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-4) | [§1.4D ODE](#design-ode)<br>[§1.4A CME](#design-cme) | [`PT-MOMENT-CLOSURE`](#pt-moment-closure) | [FC-03（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-005=OPEN |
| TR-006 协方差与守恒方向<br>`DIRECT` | 书 12／图 `page-020.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-5) | [§1.6 跨层一致性](#design-cross-scale)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-COVARIANCE-LYAPUNOV`](#pt-covariance-lyapunov) | [FC-03（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-006=OPEN |
| TR-007 CLE 连续状态域<br>`DIRECT` | 书 17／图 `page-025.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-6) | [§1.4C CLE](#design-cle)<br>[§3.5 模拟前置](#design-problem) | [`PT-CLE-DOMAIN`](#pt-cle-domain) | VR-TR-007=OPEN |
| TR-008 τ 跳跃合法性<br>`DIRECT` | 书 19／图 `page-027.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-7) | [§1.4B SSA](#design-ssa)<br>[§3.4 约束作用域](#design-constraints) | [`PT-TAU-LEAP`](#pt-tau-leap) | [FC-04（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-008=OPEN |
| TR-009 FPE 截断与边界<br>`DIRECT` | 书 20／图 `page-028.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-8) | [§1.4E FPE](#design-fpe) | [`PT-FPE-PROBABILITY`](#pt-fpe-probability) | [FC-16（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-009=OPEN |
| TR-010 白噪声相关函数<br>`DIRECT` | 书 22／图 `page-030.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-9) | [§5.3 数学函数契约](#design-api-math) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-010=OPEN |
| TR-011 多维随机积分修正<br>`DIRECT` | 书 23／图 `page-031.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-9) | [§5.3 数学函数契约](#design-api-math)<br>[§1.5 生成元组合](#design-generators) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics)<br>[`PT-ITO-FORMULA`](#pt-ito-formula) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-011=OPEN |
| TR-012 平均漂移记号<br>`DIRECT` | 书 24／图 `page-032.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-9) | [§1.4D ODE](#design-ode) | [`PT-MOMENT-CLOSURE`](#pt-moment-closure) | VR-TR-012=OPEN |
| TR-013 OU 平稳初始化<br>`DIRECT` | 书 24／图 `page-032.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-9) | [§5.3 数学函数契约](#design-api-math)<br>[§3.5 模拟前置](#design-problem) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-013=OPEN |
| TR-014 CME 习题的谱与可约性<br>`DIRECT` | 书 26／图 `page-034.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-1-2) | [§1.4A CME](#design-cme)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-CME-STRUCTURE`](#pt-cme-structure) | VR-TR-014=OPEN |
| TR-015 六通道启动子守恒<br>`DIRECT` | 书 30／图 `page-038.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-1) | [§1.3 反应主表示](#design-reaction-core)<br>[§1.4A CME](#design-cme) | [`PT-GENE-CONSERVATION`](#pt-gene-conservation) | VR-TR-015=OPEN |
| TR-016 仿射均值精确闭合<br>`DIRECT` | 书 31／图 `page-039.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-2) | [§1.4D ODE](#design-ode) | [`PT-MOMENT-CLOSURE`](#pt-moment-closure) | [FC-03（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-016=OPEN |
| TR-017 协方差方程精确性<br>`DIRECT` | 书 32／图 `page-040.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-2) | [§1.6 跨层一致性](#design-cross-scale) | [`PT-COVARIANCE-LYAPUNOV`](#pt-covariance-lyapunov) | [FC-03（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-017=OPEN |
| TR-018 相对方差的参数依赖<br>`DIRECT` | 书 33／图 `page-041.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-2) | [§1.6 跨层一致性](#design-cross-scale)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-COVARIANCE-LYAPUNOV`](#pt-covariance-lyapunov) | VR-TR-018=OPEN |
| TR-019 式（2.12）漂移与 CLE 域<br>`DIRECT` | 书 35／图 `page-043.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-3) | [§1.4C CLE](#design-cle) | [`PT-CLE-DOMAIN`](#pt-cle-domain)<br>[`PT-ODE-JACOBIAN`](#pt-ode-jacobian) | VR-TR-019=OPEN |
| TR-020 弱噪声有限正性<br>`DIRECT` | 书 39／图 `page-047.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-3) | [§5.3 数学函数契约](#design-api-math) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-020=OPEN |
| TR-021 翻译效率最优关系<br>`DIRECT` | 书 41／图 `page-049.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-2-3) | [§2.1 调控函数](#design-regulation)<br>[§1.6 跨层一致性](#design-cross-scale) | [`PT-COVARIANCE-LYAPUNOV`](#pt-covariance-lyapunov) | VR-TR-021=OPEN |
| TR-022 钙通道快慢约化<br>`DIRECT` | 书 47／图 `page-055.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-1) | [§2.5 代数与准稳态](#design-algebraic) | [`PT-FAST-SLOW`](#pt-fast-slow) | VR-TR-022=OPEN |
| TR-023 米氏推导的因子 n<br>`DIRECT` | 书 52／图 `page-060.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-2) | [§2.1 调控函数](#design-regulation)<br>[§1.3 反应主表示](#design-reaction-core) | [`PT-HILL-ENDPOINTS`](#pt-hill-endpoints) | VR-TR-023=OPEN |
| TR-024 广义 Hill 端点<br>`DIRECT` | 书 53／图 `page-061.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-2) | [§2.1 调控函数](#design-regulation) | [`PT-HILL-ENDPOINTS`](#pt-hill-endpoints) | VR-TR-024=OPEN |
| TR-025 Lomb 全扫描显著性<br>`DIRECT` | 书 55／图 `page-063.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-3) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-LOMB-GLOBAL`](#pt-lomb-global) | [FC-06（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-025=OPEN |
| TR-026 正反馈 Jacobian 时间尺度<br>`DIRECT` | 书 59／图 `page-067.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-4) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-026=OPEN |
| TR-027 白噪声指数化<br>`DIRECT` | 书 61／图 `page-069.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-5) | [§5.3 数学函数契约](#design-api-math) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-027=OPEN |
| TR-028 二阶矩与方差<br>`DIRECT` | 书 62／图 `page-070.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-5) | [§5.3 数学函数契约](#design-api-math)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-NOISE-SEMANTICS`](#pt-noise-semantics)<br>[`PT-QUALITATIVE-STATISTICS`](#pt-qualitative-statistics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-028=OPEN |
| TR-029 λ 阻抑物 DNA 守恒<br>`DIRECT` | 书 64／图 `page-072.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-6) | [§2.5 代数与准稳态](#design-algebraic)<br>[§1.3 反应主表示](#design-reaction-core) | [`PT-LAMBDA-REDUCTION`](#pt-lambda-reduction) | VR-TR-029=OPEN |
| TR-030 λ 模型无量纲 K₁K₂<br>`DIRECT` | 书 65／图 `page-073.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-6) | [§2.5 代数与准稳态](#design-algebraic)<br>[§1.3 反应主表示](#design-reaction-core) | [`PT-LAMBDA-REDUCTION`](#pt-lambda-reduction) | VR-TR-030=OPEN |
| TR-031 λ 模型本底项 +γ<br>`DIRECT` | 书 67／图 `page-075.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-6) | [§2.1 调控函数](#design-regulation)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-LAMBDA-REDUCTION`](#pt-lambda-reduction)<br>[`PT-NOISE-SEMANTICS`](#pt-noise-semantics) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-031=OPEN |
| TR-032 互抑表块可分离性<br>`DIRECT` | 书 69／图 `page-077.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-7) | [§1.5 生成元组合](#design-generators)<br>[§1.4A CME](#design-cme) | [`PT-TOGGLE-GENERATOR`](#pt-toggle-generator) | [FC-07（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-032=VERIFIED |
| TR-033 随机均值闭合与切换统计<br>`DIRECT` | 书 70／图 `page-078.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-7) | [§1.4D ODE](#design-ode)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-MOMENT-CLOSURE`](#pt-moment-closure)<br>[`PT-QUALITATIVE-STATISTICS`](#pt-qualitative-statistics) | VR-TR-033=OPEN |
| TR-034 阿特金森模型 α₃<br>`DIRECT` | 书 74／图 `page-082.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-8) | [§3.1 模块组合](#design-composition) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-034=OPEN |
| TR-035 Hill 项导数<br>`DIRECT` | 书 76／图 `page-084.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-8) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian) | VR-TR-035=OPEN |
| TR-036 稳定性与周期解前提<br>`DIRECT` | 书 76／图 `page-084.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-8) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian)<br>[`PT-QUALITATIVE-STATISTICS`](#pt-qualitative-statistics) | VR-TR-036=OPEN |
| TR-037 随机振子初值守恒<br>`DIRECT` | 书 79／图 `page-087.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-9) | [§3.5 模拟前置](#design-problem)<br>[§1.4A CME](#design-cme) | [`PT-GENE-CONSERVATION`](#pt-gene-conservation)<br>[`PT-QUALITATIVE-STATISTICS`](#pt-qualitative-statistics) | VR-TR-037=OPEN |
| TR-038 分岔图 K 与图注<br>`DIRECT` | 书 81／图 `page-089.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-9) | [§10.4 来源与使用边界](#design-provenance) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-038=OPEN |
| TR-039 零斜线和路径线型<br>`DIRECT` | 书 82／图 `page-090.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-9) | [§10.4 来源与使用边界](#design-provenance) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-039=OPEN |
| TR-040 噪声回返与极限环<br>`DIRECT` | 书 82／图 `page-090.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-9) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-QUALITATIVE-STATISTICS`](#pt-qualitative-statistics) | VR-TR-040=OPEN |
| TR-041 Erlang 密度<br>`DIRECT` | 书 83／图 `page-091.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde) | [`PT-ERLANG-HISTORY`](#pt-erlang-history) | [FC-09（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-041=OPEN |
| TR-042 分布时滞极限变量<br>`DIRECT` | 书 83／图 `page-091.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde) | [`PT-ERLANG-HISTORY`](#pt-erlang-history) | VR-TR-042=OPEN |
| TR-043 链长与历史初值<br>`DIRECT` | 书 84／图 `page-092.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde)<br>[§3.5 模拟前置](#design-problem) | [`PT-ERLANG-HISTORY`](#pt-erlang-history) | [FC-09（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-043=OPEN |
| TR-044 时滞根实虚部条件<br>`DIRECT` | 书 85／图 `page-093.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-DDE-STABILITY`](#pt-dde-stability) | [FC-09（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-044=OPEN |
| TR-045 二维时滞矩阵指数符号<br>`DIRECT` | 书 88／图 `page-096.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-DDE-STABILITY`](#pt-dde-stability) | VR-TR-045=OPEN |
| TR-046 首次 Hopf 分支与 2π 周期<br>`DIRECT` | 书 89／图 `page-097.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-10) | [§2.2 时延系统](#design-dde)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-DDE-STABILITY`](#pt-dde-stability) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-046=OPEN |
| TR-047 PER/TIM 守恒与参数域<br>`DIRECT` | 书 93／图 `page-101.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-12) | [§1.3 反应主表示](#design-reaction-core)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-PER-TIM-CONSERVATION`](#pt-per-tim-conservation) | VR-TR-047=OPEN |
| TR-048 PER/TIM Jacobian 符号<br>`DIRECT` | 书 94／图 `page-102.jpg` | [第 1—3 章汇总](../reference/textbook-math-ch01-03.md#source-a-3-12) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian)<br>[`PT-PER-TIM-CONSERVATION`](#pt-per-tim-conservation) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-048=VERIFIED |
| TR-049 积分收支与端点通量<br>`DIRECT` | 书 99／图 `page-107.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-1) | [§2.3 空间反应–扩散](#design-spatial) | [`PT-INTEGRATED-BUDGET`](#pt-integrated-budget) | [FC-10（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-049=VERIFIED |
| TR-050 矩阵扩散与端点通量<br>`DIRECT` | 书 102／图 `page-110.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-1) | [§2.3 空间反应–扩散](#design-spatial)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-MATRIX-BOUNDARY`](#pt-matrix-boundary) | [FC-10（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-050=OPEN |
| TR-051 动态源端与 CFL<br>`DIRECT` | 书 103／图 `page-111.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-2) | [§2.3 空间反应–扩散](#design-spatial)<br>[§3.5 模拟前置](#design-problem) | [`PT-MATRIX-BOUNDARY`](#pt-matrix-boundary) | [FC-10（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-051=VERIFIED |
| TR-052 能量积分未定义符号<br>`DIRECT` | 书 110／图 `page-118.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-5) | [§2.3 空间反应–扩散](#design-spatial) | [`PT-MORPHOGEN-BVP`](#pt-morphogen-bvp) | [FC-10（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-052=OPEN |
| TR-053 模型 B 近似下解<br>`DIRECT` | 书 112／图 `page-120.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-5) | [§2.3 空间反应–扩散](#design-spatial) | [`PT-MORPHOGEN-BVP`](#pt-morphogen-bvp) | VR-TR-053=OPEN |
| TR-054 模型 C 分母与可去极限<br>`DIRECT` | 书 116／图 `page-124.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-6) | [§2.3 空间反应–扩散](#design-spatial) | [`PT-MORPHOGEN-BVP`](#pt-morphogen-bvp) | [FC-10（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-054=OPEN |
| TR-055 习题 a₀/β 符号<br>`DIRECT` | 书 118／图 `page-126.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-4-5) | [§10.4 来源与使用边界](#design-provenance)<br>[§2.3 空间反应–扩散](#design-spatial) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance)<br>[`PT-MORPHOGEN-BVP`](#pt-morphogen-bvp) | VR-TR-055=OPEN |
| TR-056 年龄特征线两支<br>`DIRECT` | 书 123／图 `page-131.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-1) | [§2.2 时延系统](#design-dde)<br>[§2.4 群体与分裂](#design-population) | [`PT-AGE-DDE-HISTORY`](#pt-age-dde-history) | [FC-11（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-056=OPEN |
| TR-057 式（5.30）平衡因子<br>`DIRECT` | 书 126／图 `page-134.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-2) | [§2.4 群体与分裂](#design-population) | [`PT-HEMATOPOIESIS-EQUILIBRIUM`](#pt-hematopoiesis-equilibrium) | [FC-11（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-057=OPEN |
| TR-058 无量纲 q=Q/θ<br>`DIRECT` | 书 129／图 `page-137.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-3) | [§2.2 时延系统](#design-dde)<br>[§3.1 模块组合](#design-composition) | [`PT-HEMATOPOIESIS-EQUILIBRIUM`](#pt-hematopoiesis-equilibrium)<br>[`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-058=OPEN |
| TR-059 正平衡充要条件<br>`DIRECT` | 书 130／图 `page-138.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-2) | [§2.4 群体与分裂](#design-population)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-HEMATOPOIESIS-EQUILIBRIUM`](#pt-hematopoiesis-equilibrium) | [FC-11（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-059=OPEN |
| TR-060 首个纯虚边界与零根<br>`DIRECT` | 书 130／图 `page-138.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-3) | [§2.2 时延系统](#design-dde)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-DDE-STABILITY`](#pt-dde-stability) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-060=OPEN |
| TR-061 表 5.2 数量尺度<br>`DIRECT` | 书 134／图 `page-142.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-4) | [§10.4 来源与使用边界](#design-provenance) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-061=OPEN |
| TR-062 G–CSF 的 τ_S 方向<br>`DIRECT` | 书 138／图 `page-146.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-5) | [§10.4 来源与使用边界](#design-provenance)<br>[§2.4 群体与分裂](#design-population) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-062=OPEN |
| TR-063 表 5.3 单位指数<br>`DIRECT` | 书 140／图 `page-148.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-5-4) | [§10.4 来源与使用边界](#design-provenance)<br>[§3.1 模块组合](#design-composition) | [`PT-PARAMETER-PROVENANCE`](#pt-parameter-provenance) | VR-TR-063=OPEN |
| TR-064 Nernst 氯离子符号<br>`DIRECT` | 书 143／图 `page-151.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-1) | [§10.4 领域模块对照](#design-source-map)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-NERNST-CURRENT-SIGN`](#pt-nernst-current-sign) | VR-TR-064=OPEN |
| TR-065 两态门控零速率退化<br>`DIRECT` | 书 147／图 `page-155.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-3) | [§10.4 领域模块对照](#design-source-map)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-GATING-LIMITS`](#pt-gating-limits) | [FC-13（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-065=OPEN |
| TR-066 HH 可去奇点与温度因子<br>`DIRECT` | 书 153／图 `page-161.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-5) | [§10.4 领域模块对照](#design-source-map)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-GATING-LIMITS`](#pt-gating-limits) | [FC-13（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-066=OPEN |
| TR-067 电缆局部导数与电荷<br>`DIRECT` | 书 155／图 `page-163.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-6) | [§2.3 空间反应–扩散](#design-spatial)<br>[§10.4 领域模块对照](#design-source-map) | [`PT-CABLE-NETWORK`](#pt-cable-network) | VR-TR-067=OPEN |
| TR-068 网络门控下标 n_i<br>`DIRECT` | 书 155／图 `page-163.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-7) | [§3.1 模块组合](#design-composition)<br>[§10.4 领域模块对照](#design-source-map) | [`PT-CABLE-NETWORK`](#pt-cable-network) | VR-TR-068=OPEN |
| TR-069 习题钾电流符号<br>`DIRECT` | 书 157／图 `page-165.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-6-5) | [§10.4 领域模块对照](#design-source-map) | [`PT-NERNST-CURRENT-SIGN`](#pt-nernst-current-sign) | VR-TR-069=OPEN |
| TR-070 有界性、Hurwitz 与 Floquet<br>`DIRECT` | 书 159／图 `page-167.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-1) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian)<br>[`PT-FLOQUET`](#pt-floquet) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-070=OPEN |
| TR-071 平面平衡点分类与周期<br>`DIRECT` | 书 161／图 `page-169.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-2) | [§5.5 定性分析与验证](#design-qualitative) | [`PT-ODE-JACOBIAN`](#pt-ode-jacobian) | VR-TR-071=OPEN |
| TR-072 严格次序的相等点<br>`DIRECT` | 书 162／图 `page-170.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-3) | [§2.3 空间反应–扩散](#design-spatial)<br>[§3.4 约束作用域](#design-constraints) | [`PT-UPPER-LOWER-CERTIFICATE`](#pt-upper-lower-certificate) | [FC-15（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-072=OPEN |
| TR-073 上下解算子与边界<br>`DIRECT` | 书 165／图 `page-173.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-3) | [§2.3 空间反应–扩散](#design-spatial)<br>[§3.4 约束作用域](#design-constraints) | [`PT-UPPER-LOWER-CERTIFICATE`](#pt-upper-lower-certificate) | [FC-15（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-073=OPEN |
| TR-074 唯一性、上下解标签与积分界<br>`DIRECT` | 书 166／图 `page-174.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-4) | [§2.3 空间反应–扩散](#design-spatial)<br>[§5.5 定性分析与验证](#design-qualitative) | [`PT-UPPER-LOWER-CERTIFICATE`](#pt-upper-lower-certificate) | [FC-15（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-074=OPEN |
| TR-075 比较定理内部与端点<br>`DIRECT` | 书 167／图 `page-175.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-a-4) | [§2.3 空间反应–扩散](#design-spatial) | [`PT-UPPER-LOWER-CERTIFICATE`](#pt-upper-lower-certificate) | [FC-15（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-075=OPEN |
| TR-076 一维 Itô 公式 g²<br>`DIRECT` | 书 170／图 `page-178.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-b-2) | [§5.3 数学函数契约](#design-api-math) | [`PT-ITO-FORMULA`](#pt-ito-formula) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-076=OPEN |
| TR-077 高维 Itô 梯度因子<br>`DIRECT` | 书 171／图 `page-179.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-b-2) | [§5.3 数学函数契约](#design-api-math)<br>[§1.5 生成元组合](#design-generators) | [`PT-ITO-FORMULA`](#pt-ito-formula) | [FC-16（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-077=OPEN |
| TR-078 FPE 概率流与 KM 截断<br>`DIRECT` | 书 174／图 `page-182.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-b-3) | [§1.4E FPE](#design-fpe)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-FPE-PROBABILITY`](#pt-fpe-probability)<br>[`PT-ITO-FORMULA`](#pt-ito-formula) | [FC-05（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-078=OPEN |
| TR-079 多噪声格式与交叉积分<br>`DIRECT` | 书 175／图 `page-183.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-b-4) | [§5.3 数学函数契约](#design-api-math) | [`PT-MILSTEIN-MULTINOISE`](#pt-milstein-multinoise) | [FC-16（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-079=VERIFIED |
| TR-080 Box–Muller 与 Brownian 增量<br>`DIRECT` | 书 176／图 `page-184.jpg` | [第 4—6 章及附录汇总](../reference/textbook-math-ch04-06-appendix.md#source-b-b-5) | [§5.4 模拟与随机流](#design-simulation)<br>[§5.3 数学函数契约](#design-api-math) | [`PT-BROWNIAN-RNG`](#pt-brownian-rng) | [FC-17（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-080=OPEN |
| TR-081 XPPAUT 延迟公式/代码<br>`DIRECT` | 书 178／图 `page-186.jpg` | 附录 C：主稿原码／图题 | [§2.2 时延系统](#design-dde)<br>[§10.4 来源与使用边界](#design-provenance) | [`PT-XPPAUT-DDE`](#pt-xppaut-dde) | VR-TR-081=VERIFIED |
| TR-082 XPPAUT PDE 源端导数<br>`DIRECT` | 书 179／图 `page-187.jpg` | 附录 C：主稿原码／图题 | [§2.3 空间反应–扩散](#design-spatial)<br>[§10.4 来源与使用边界](#design-provenance) | [`PT-XPPAUT-PDE`](#pt-xppaut-pde) | VR-TR-082=OPEN |
| TR-083 XPPAUT 图题与窗口<br>`BACKGROUND` | 书 180／图 `page-188.jpg` | 附录 C：主稿原码／图题 | [§10.4 来源与使用边界](#design-provenance) | [`PT-SOFTWARE-PROVENANCE`](#pt-software-provenance) | VR-TR-083=OPEN |
| TR-084 HB/HP 分岔标签<br>`DIRECT` | 书 183／图 `page-191.jpg` | 附录 C：主稿原码／图题 | [§5.5 定性分析与验证](#design-qualitative)<br>[§10.4 来源与使用边界](#design-provenance) | [`PT-BIFURCATION-LABEL`](#pt-bifurcation-label) | [FC-08（已执行）](../../tools/verify/verify_audit_fixes.py)；VR-TR-084=OPEN |
| TR-085 run.csh 脚本疑点<br>`BACKGROUND` | 书 184／图 `page-192.jpg` | 附录 C：主稿原码／图题 | [§10.4 来源与使用边界](#design-provenance) | [`PT-SOFTWARE-PROVENANCE`](#pt-software-provenance) | VR-TR-085=VERIFIED |
