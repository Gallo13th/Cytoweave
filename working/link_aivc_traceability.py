from pathlib import Path
from collections import Counter
import json
import re

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / 'transcription_issues.json'
DESIGN_PATH = ROOT / 'AIVC可组装约束系统_数学与函数设计.md'
BOOK_NAME = '雷书全书内容提取与精修.md'
SUMMARY_A = '雷书数学约束汇总_第1至3章.md'
SUMMARY_B = '雷书数学约束汇总_第4至6章及附录.md'

# 所有测试均为待实现性质测试；已执行的文档/解析回归另由 verification_case 记录。
TESTS = {
    'PT-REACTION-STOICHIOMETRY': ('水合成例按 2H₂+O₂→2H₂O 检查状态改变向量及原子收支。', 'state_change_matrix'),
    'PT-MASS-ACTION': ('2A→B 在 X=0,1,2 时倾向为 0,0,c；组合率与幂律常数及体积映射不得混用。', 'mass_action_channels, scale_rate_law'),
    'PT-CME-STRUCTURE': ('零增量事件流入流出相消；两态链回归精确解；可约系统不得默认唯一平稳分布。', 'cme_residual, jump_generator_apply'),
    'PT-SSA-TIME-VARYING': ('含时倾向或完成时延进入齐次 SSA 时拒绝；含时后端检验强度积分与通道权重。', 'simulate, validate_compilation'),
    'PT-MOMENT-CLOSURE': ('非线性倾向不得把 Sa(E[X]) 当精确均值；仿射六通道模型则须精确闭合并保持 E[a]=a(E[X])。', 'drift, ode_residual, moment_statistics'),
    'PT-COVARIANCE-LYAPUNOV': ('协方差保持对称半正定并满足 Lyapunov 残差；守恒方向在切空间检验，零均值相对方差不得求值。', 'gene_stationary_covariance, cross_scale_check'),
    'PT-CLE-DOMAIN': ('CLE 漂移与扩散由同一反应核心派生；连续轨迹越界须报告，不得静默裁剪或宣称保持整数计数。', 'drift, diffusion, simulate'),
    'PT-TAU-LEAP': ('τ 跳跃使用非负整数 Poisson 计数；对称游走零期望位移仍须拒绝非法后继并检查冻结倾向误差。', 'cle_leap_conditions, simulate'),
    'PT-FPE-PROBABILITY': ('FPE 同时检查非负、归一、概率流边界及与 CLE 系数一致；跳跃过程的二阶截断须记录近似。', 'fpe_probability_residual, probability_report'),
    'PT-NOISE-SEMANTICS': ('白噪声按分布/随机增量处理；OU 平稳协方差要求平稳初始化；仅有限方差高斯变量可定义归一对数正态因子。', 'stratonovich_to_ito, brownian_increment'),
    'PT-GENE-CONSERVATION': ('六通道模型只在显式加入失活启动子后保持 X₀+X₁=n；mRNA、蛋白及单独 X₁ 不得误判为守恒。', 'gene_expression_reactions, linear_conservation'),
    'PT-FAST-SLOW': ('钙通道拟平衡由慢组合 y=x_C+x_O 派生，且 x_C+x_O+x_I=1；不得机械地把单变量导数置零。', 'reduce_fast_slow, algebraic_balance'),
    'PT-HILL-ENDPOINTS': ('米氏/Hill 核检查正分母、单调方向、X=0、X=K 和无穷端点；多聚反应须核对因子 n 的一致去向。', 'michaelis_menten, hill_activate/repress'),
    'PT-LOMB-GLOBAL': ('Lomb 扫描 z=ln10、M=2 时，全扫描假警概率 0.19 必须反解回 ln10。', 'qualitative_fingerprint'),
    'PT-ODE-JACOBIAN': ('平衡点 Jacobian 由速率 DAG 求导；核对迹、行列式、PER/TIM 上右项 +f′，并区分结点、焦点和鞍点。', 'jacobian_at, stability, planar_equilibrium_classification'),
    'PT-DDE-STABILITY': ('同时使用特征方程实虚部；覆盖 e^{-τλ}、2π/ω 分支、首次穿轴、零根及可去奇点，并另检 Hopf 非退化条件。', 'delay_characteristic, hopf_delay, dde_characteristic'),
    'PT-LAMBDA-REDUCTION': ('λ 阻抑物约化检查 DNA 守恒、K₁K₂ 无量纲化及未受扰本底项 +γ；不得混入 +γx。', 'reduce_fast_slow, nondimensionalize_model_b'),
    'PT-TOGGLE-GENERATOR': ('互抑表按字面公式检验块生成元、乘积初始律和非线性均值闭合；不得预置未证实的跨块依赖。', 'jump_generator_apply, moment_statistics'),
    'PT-QUALITATIVE-STATISTICS': ('唯一不稳定平衡点与有界性分别核验；噪声回返不自动等于极限环，切换率、周期和多峰性须报告统计误差。', 'equilibria, bifurcation_scan, qualitative_fingerprint'),
    'PT-ERLANG-HISTORY': ('Erlang 核为 s≥0 的密度，节点数 n+1、均值 (n+1)/c；链初值由同一历史卷积生成并检验离散时滞极限。', 'history_generator_apply, history_consistency'),
    'PT-PER-TIM-CONSERVATION': ('PER/TIM 模型检查 P_T=P₁+2P₂、0<q≤1、共享正分母；约 24 小时周期只属给定参数例。', 'linear_conservation, qualitative_fingerprint'),
    'PT-INTEGRATED-BUDGET': ('积分收支只含一个外层 dx；总量变化为左端通量减右端通量加源项，端点符号不得颠倒。', 'integrated_budget, flux'),
    'PT-MATRIX-BOUNDARY': ('矩阵扩散张量及散度逐指标检查；动态源端不得误装成 Neumann 边界，显式格式另做步长与网格收敛。', 'field_evolution, boundary_residual, boundary_flux'),
    'PT-MORPHOGEN-BVP': ('能量积分、模型 B/C 候选解和可去极限均代回方程及原始端点；近似参数域和上下解证书分别记录。', 'model_a/b/c_rhs, upper_lower_certificate'),
    'PT-AGE-DDE-HISTORY': ('年龄方程覆盖 t≥a 与 t<a 两支、生存因子和相容条件；β=0 时不得由 g(0)/β 恢复 N(0)。', 'age_to_dde_history, history_consistency'),
    'PT-HEMATOPOIESIS-EQUILIBRIUM': ('核对 β+κ=2βe^{-γτ}、正平衡充要条件及 δ=0/γ=0 退化分支；无量纲变量须解析 Q/N 疑点后再绑定。', 'hematopoiesis_dde_rhs, equilibria'),
    'PT-PARAMETER-PROVENANCE': ('未定义符号、参数单位、治疗方向和图注标签均触发来源诊断；不得静默补值或把数值例升级为普适规律。', 'validate_model, validate_problem, validate_claims'),
    'PT-NERNST-CURRENT-SIGN': ('氯离子用外/内浓度比为 2 的非对称例检验 Nernst 符号；习题钾电流与主方程逐项对号。', 'membrane_rhs'),
    'PT-GATING-LIMITS': ('双零速率保持初值；HH 在 V=-35/-50 mV 用连续极限或 expm1；温度因子只作用于规定门控项。', 'gating_inf_tau, hh_rates'),
    'PT-CABLE-NETWORK': ('空间 HH 使用局部时间导数并保持电荷收支；零梯度/断耦合回归独立 HH，节点门控下标逐节点一致。', 'cable_rhs, electrical_coupling'),
    'PT-FLOQUET': ('以 R 的实部或 C 的模判断周期系统稳定性；自治周期轨道保留平凡乘子 1，并检查横截乘子。', 'periodic_stability'),
    'PT-UPPER-LOWER-CERTIFICATE': ('严格/非严格次序、逆算子负性、唯一性单调方向、上下解残差和共同端点分别验证，不采用未满足原方程的反例。', 'upper_lower_certificate, boundary_residual'),
    'PT-ITO-FORMULA': ('一维与高维 Itô 公式保留梯度及 g²/BBᵀ 项；常数测试函数为零，对数变换要求正状态，积分解释不得重复转换。', 'stratonovich_to_ito, diffusion_generator_apply'),
    'PT-MILSTEIN-MULTINOISE': ('dX=dW₁、dY=X dW₂ 检查交叉迭代积分方差 h²/2；不得将零均值交叉项作为路径可略依据。', 'brownian_increment, convergence_test'),
    'PT-BROWNIAN-RNG': ('Box–Muller 含因子 2，Δt=1/4 时增量方差为 1/4；另检验均匀区间、种子、子流和固定种子重放。', 'brownian_increment, simulate'),
    'PT-XPPAUT-DDE': ('eq2.ode 编译前显式选择并记录公式/代码版本；历史覆盖延迟区间，平方项差异不得静默消解。', 'history_consistency, validate_problem'),
    'PT-XPPAUT-PDE': ('式（3.4）源端时间导数与代码 c0 动态节点一致；c100=0 和离散边界分别验收。', 'field_evolution, boundary_residual'),
    'PT-SOFTWARE-PROVENANCE': ('XPPAUT 图题和 run.csh 仅作来源证据保存；任何可执行修正版须另有版本、差异和运行记录。', 'validate_claims, persistence manifest'),
    'PT-BIFURCATION-LABEL': ('分岔输出区分原书 HB/HP 标签与内部规范枚举；映射须显式，不能据标签误改分支类型。', 'bifurcation_scan'),
}

DESIGNS = {
    'reaction': ('§1.3 反应主表示', 'design-reaction-core'),
    'cme': ('§1.4A CME', 'design-cme'),
    'ssa': ('§1.4B SSA', 'design-ssa'),
    'cle': ('§1.4C CLE', 'design-cle'),
    'ode': ('§1.4D ODE', 'design-ode'),
    'fpe': ('§1.4E FPE', 'design-fpe'),
    'generator': ('§1.5 生成元组合', 'design-generators'),
    'cross': ('§1.6 跨层一致性', 'design-cross-scale'),
    'regulation': ('§2.1 调控函数', 'design-regulation'),
    'dde': ('§2.2 时延系统', 'design-dde'),
    'spatial': ('§2.3 空间反应–扩散', 'design-spatial'),
    'population': ('§2.4 群体与分裂', 'design-population'),
    'algebraic': ('§2.5 代数与准稳态', 'design-algebraic'),
    'composition': ('§3.1 模块组合', 'design-composition'),
    'constraints': ('§3.4 约束作用域', 'design-constraints'),
    'problem': ('§3.5 模拟前置', 'design-problem'),
    'math': ('§5.3 数学函数契约', 'design-api-math'),
    'simulation': ('§5.4 模拟与随机流', 'design-simulation'),
    'qualitative': ('§5.5 定性分析与验证', 'design-qualitative'),
    'provenance': ('§10.4 来源与使用边界', 'design-provenance'),
    'domain': ('§10.4 领域模块对照', 'design-source-map'),
}

TOPICS = [
    '水合成反应计量', '组合率常数与幂律', 'CME 零增量与平稳性', 'SSA 含时倾向',
    '非线性矩闭合', '协方差与守恒方向', 'CLE 连续状态域', 'τ 跳跃合法性',
    'FPE 截断与边界', '白噪声相关函数', '多维随机积分修正', '平均漂移记号',
    'OU 平稳初始化', 'CME 习题的谱与可约性', '六通道启动子守恒', '仿射均值精确闭合',
    '协方差方程精确性', '相对方差的参数依赖', '式（2.12）漂移与 CLE 域', '弱噪声有限正性',
    '翻译效率最优关系', '钙通道快慢约化', '米氏推导的因子 n', '广义 Hill 端点',
    'Lomb 全扫描显著性', '正反馈 Jacobian 时间尺度', '白噪声指数化', '二阶矩与方差',
    'λ 阻抑物 DNA 守恒', 'λ 模型无量纲 K₁K₂', 'λ 模型本底项 +γ', '互抑表块可分离性',
    '随机均值闭合与切换统计', '阿特金森模型 α₃', 'Hill 项导数', '稳定性与周期解前提',
    '随机振子初值守恒', '分岔图 K 与图注', '零斜线和路径线型', '噪声回返与极限环',
    'Erlang 密度', '分布时滞极限变量', '链长与历史初值', '时滞根实虚部条件',
    '二维时滞矩阵指数符号', '首次 Hopf 分支与 2π 周期', 'PER/TIM 守恒与参数域', 'PER/TIM Jacobian 符号',
    '积分收支与端点通量', '矩阵扩散与端点通量', '动态源端与 CFL', '能量积分未定义符号',
    '模型 B 近似下解', '模型 C 分母与可去极限', '习题 a₀/β 符号', '年龄特征线两支',
    '式（5.30）平衡因子', '无量纲 q=Q/θ', '正平衡充要条件', '首个纯虚边界与零根',
    '表 5.2 数量尺度', 'G–CSF 的 τ_S 方向', '表 5.3 单位指数', 'Nernst 氯离子符号',
    '两态门控零速率退化', 'HH 可去奇点与温度因子', '电缆局部导数与电荷', '网络门控下标 n_i',
    '习题钾电流符号', '有界性、Hurwitz 与 Floquet', '平面平衡点分类与周期', '严格次序的相等点',
    '上下解算子与边界', '唯一性、上下解标签与积分界', '比较定理内部与端点', '一维 Itô 公式 g²',
    '高维 Itô 梯度因子', 'FPE 概率流与 KM 截断', '多噪声格式与交叉积分', 'Box–Muller 与 Brownian 增量',
    'XPPAUT 延迟公式/代码', 'XPPAUT PDE 源端导数', 'XPPAUT 图题与窗口', 'HB/HP 分岔标签',
    'run.csh 脚本疑点',
]
assert len(TOPICS) == 85

# 每个疑点至少有一个设计落点和一个计划测试；DIRECT/BACKGROUND 不表示疑点状态已关闭。
ASSIGNMENTS = {}
def assign(ids, designs, tests, linkage='DIRECT'):
    for number in ids:
        assert number not in ASSIGNMENTS
        ASSIGNMENTS[number] = (designs, tests, linkage)

assign([1], ['reaction'], ['PT-REACTION-STOICHIOMETRY'])
assign([2], ['reaction', 'cross'], ['PT-MASS-ACTION'])
assign([3], ['cme'], ['PT-CME-STRUCTURE'])
assign([4], ['ssa', 'problem'], ['PT-SSA-TIME-VARYING'])
assign([5], ['ode', 'cme'], ['PT-MOMENT-CLOSURE'])
assign([6], ['cross', 'math'], ['PT-COVARIANCE-LYAPUNOV'])
assign([7], ['cle', 'problem'], ['PT-CLE-DOMAIN'])
assign([8], ['ssa', 'constraints'], ['PT-TAU-LEAP'])
assign([9], ['fpe'], ['PT-FPE-PROBABILITY'])
assign([10], ['math'], ['PT-NOISE-SEMANTICS'])
assign([11], ['math', 'generator'], ['PT-NOISE-SEMANTICS', 'PT-ITO-FORMULA'])
assign([12], ['ode'], ['PT-MOMENT-CLOSURE'])
assign([13], ['math', 'problem'], ['PT-NOISE-SEMANTICS'])
assign([14], ['cme', 'qualitative'], ['PT-CME-STRUCTURE'])
assign([15], ['reaction', 'cme'], ['PT-GENE-CONSERVATION'])
assign([16], ['ode'], ['PT-MOMENT-CLOSURE'])
assign([17], ['cross'], ['PT-COVARIANCE-LYAPUNOV'])
assign([18], ['cross', 'qualitative'], ['PT-COVARIANCE-LYAPUNOV'])
assign([19], ['cle'], ['PT-CLE-DOMAIN', 'PT-ODE-JACOBIAN'])
assign([20], ['math'], ['PT-NOISE-SEMANTICS'])
assign([21], ['regulation', 'cross'], ['PT-COVARIANCE-LYAPUNOV'])
assign([22], ['algebraic'], ['PT-FAST-SLOW'])
assign([23], ['regulation', 'reaction'], ['PT-HILL-ENDPOINTS'])
assign([24], ['regulation'], ['PT-HILL-ENDPOINTS'])
assign([25], ['qualitative'], ['PT-LOMB-GLOBAL'])
assign([26], ['qualitative'], ['PT-ODE-JACOBIAN'])
assign([27], ['math'], ['PT-NOISE-SEMANTICS'])
assign([28], ['math', 'qualitative'], ['PT-NOISE-SEMANTICS', 'PT-QUALITATIVE-STATISTICS'])
assign([29, 30], ['algebraic', 'reaction'], ['PT-LAMBDA-REDUCTION'])
assign([31], ['regulation', 'math'], ['PT-LAMBDA-REDUCTION', 'PT-NOISE-SEMANTICS'])
assign([32], ['generator', 'cme'], ['PT-TOGGLE-GENERATOR'])
assign([33], ['ode', 'qualitative'], ['PT-MOMENT-CLOSURE', 'PT-QUALITATIVE-STATISTICS'])
assign([34], ['composition'], ['PT-PARAMETER-PROVENANCE'])
assign([35], ['qualitative'], ['PT-ODE-JACOBIAN'])
assign([36], ['qualitative'], ['PT-ODE-JACOBIAN', 'PT-QUALITATIVE-STATISTICS'])
assign([37], ['problem', 'cme'], ['PT-GENE-CONSERVATION', 'PT-QUALITATIVE-STATISTICS'])
assign([38, 39], ['provenance'], ['PT-PARAMETER-PROVENANCE'])
assign([40], ['qualitative'], ['PT-QUALITATIVE-STATISTICS'])
assign([41, 42], ['dde'], ['PT-ERLANG-HISTORY'])
assign([43], ['dde', 'problem'], ['PT-ERLANG-HISTORY'])
assign([44, 45], ['dde', 'qualitative'], ['PT-DDE-STABILITY'])
assign([46], ['dde', 'qualitative'], ['PT-DDE-STABILITY'])
assign([47], ['reaction', 'qualitative'], ['PT-PER-TIM-CONSERVATION'])
assign([48], ['qualitative'], ['PT-ODE-JACOBIAN', 'PT-PER-TIM-CONSERVATION'])
assign([49], ['spatial'], ['PT-INTEGRATED-BUDGET'])
assign([50], ['spatial', 'math'], ['PT-MATRIX-BOUNDARY'])
assign([51], ['spatial', 'problem'], ['PT-MATRIX-BOUNDARY'])
assign([52, 53, 54], ['spatial'], ['PT-MORPHOGEN-BVP'])
assign([55], ['provenance', 'spatial'], ['PT-PARAMETER-PROVENANCE', 'PT-MORPHOGEN-BVP'])
assign([56], ['dde', 'population'], ['PT-AGE-DDE-HISTORY'])
assign([57], ['population'], ['PT-HEMATOPOIESIS-EQUILIBRIUM'])
assign([58], ['dde', 'composition'], ['PT-HEMATOPOIESIS-EQUILIBRIUM', 'PT-PARAMETER-PROVENANCE'])
assign([59], ['population', 'qualitative'], ['PT-HEMATOPOIESIS-EQUILIBRIUM'])
assign([60], ['dde', 'qualitative'], ['PT-DDE-STABILITY'])
assign([61], ['provenance'], ['PT-PARAMETER-PROVENANCE'])
assign([62], ['provenance', 'population'], ['PT-PARAMETER-PROVENANCE'])
assign([63], ['provenance', 'composition'], ['PT-PARAMETER-PROVENANCE'])
assign([64], ['domain', 'math'], ['PT-NERNST-CURRENT-SIGN'])
assign([65, 66], ['domain', 'math'], ['PT-GATING-LIMITS'])
assign([67], ['spatial', 'domain'], ['PT-CABLE-NETWORK'])
assign([68], ['composition', 'domain'], ['PT-CABLE-NETWORK'])
assign([69], ['domain'], ['PT-NERNST-CURRENT-SIGN'])
assign([70], ['qualitative'], ['PT-ODE-JACOBIAN', 'PT-FLOQUET'])
assign([71], ['qualitative'], ['PT-ODE-JACOBIAN'])
assign([72, 73], ['spatial', 'constraints'], ['PT-UPPER-LOWER-CERTIFICATE'])
assign([74], ['spatial', 'qualitative'], ['PT-UPPER-LOWER-CERTIFICATE'])
assign([75], ['spatial'], ['PT-UPPER-LOWER-CERTIFICATE'])
assign([76], ['math'], ['PT-ITO-FORMULA'])
assign([77], ['math', 'generator'], ['PT-ITO-FORMULA'])
assign([78], ['fpe', 'math'], ['PT-FPE-PROBABILITY', 'PT-ITO-FORMULA'])
assign([79], ['math'], ['PT-MILSTEIN-MULTINOISE'])
assign([80], ['simulation', 'math'], ['PT-BROWNIAN-RNG'])
assign([81], ['dde', 'provenance'], ['PT-XPPAUT-DDE'])
assign([82], ['spatial', 'provenance'], ['PT-XPPAUT-PDE'])
assign([83], ['provenance'], ['PT-SOFTWARE-PROVENANCE'], 'BACKGROUND')
assign([84], ['qualitative', 'provenance'], ['PT-BIFURCATION-LABEL'])
assign([85], ['provenance'], ['PT-SOFTWARE-PROVENANCE'], 'BACKGROUND')
assert set(ASSIGNMENTS) == set(range(1, 86))

# 公式整理稿的稳定锚点；附录 C 不在两份数学汇总范围内，只链接全书原式。
SOURCE_A = {
    **{n: '1-1' for n in [1, 2]}, **{n: '1-2' for n in [3, 14]}, 4: '1-3', 5: '1-4',
    6: '1-5', 7: '1-6', 8: '1-7', 9: '1-8', **{n: '1-9' for n in range(10, 14)},
    15: '2-1', **{n: '2-2' for n in [16, 17, 18]}, **{n: '2-3' for n in [19, 20, 21]},
    22: '3-1', **{n: '3-2' for n in [23, 24]}, 25: '3-3', 26: '3-4',
    **{n: '3-5' for n in [27, 28]}, **{n: '3-6' for n in [29, 30, 31]},
    **{n: '3-7' for n in [32, 33]}, **{n: '3-8' for n in [34, 35, 36]},
    **{n: '3-9' for n in [37, 38, 39, 40]}, **{n: '3-10' for n in range(41, 47)},
    **{n: '3-12' for n in [47, 48]},
}
SOURCE_B = {
    **{n: '4-1' for n in [49, 50]}, 51: '4-2', **{n: '4-5' for n in [52, 53, 55]}, 54: '4-6',
    56: '5-1', **{n: '5-2' for n in [57, 59]}, **{n: '5-3' for n in [58, 60]},
    **{n: '5-4' for n in [61, 63]}, 62: '5-5', 64: '6-1', 65: '6-3', 66: '6-5',
    67: '6-6', 68: '6-7', 69: '6-5', 70: 'a-1', 71: 'a-2', **{n: 'a-3' for n in [72, 73]},
    **{n: 'a-4' for n in [74, 75]}, **{n: 'b-2' for n in [76, 77]}, 78: 'b-3', 79: 'b-4', 80: 'b-5',
}

DESIGN_HEADINGS = {
    'design-reaction-core': '### 1.3 反应系统的主表示',
    'design-cme': '#### A. 化学主方程（CME）',
    'design-ssa': '#### B. 吉莱斯皮随机模拟（SSA）',
    'design-cle': '#### C. 化学朗之万方程（CLE）',
    'design-ode': '#### D. 确定性速率方程（ODE）',
    'design-fpe': '#### E. 福克尔–普朗克方程（FPE）',
    'design-generators': '### 1.5 异质模块的统一：生成分量的加性组合',
    'design-cross-scale': '### 1.6 跨层一致性的必要接口',
    'design-regulation': '### 2.1 调控函数与 UDE',
    'design-dde': '### 2.2 时延系统',
    'design-spatial': '### 2.3 空间反应–扩散系统',
    'design-population': '### 2.4 群体与分裂',
    'design-algebraic': '### 2.5 代数、准稳态与通量约束',
    'design-composition': '### 3.1 模块是带端口的开放系统',
    'design-constraints': '### 3.4 约束作用域与阶段',
    'design-problem': '### 3.5 “若干约束合并成模拟前置”的精确定义',
    'design-api-math': '### 5.3 核心数学函数与张量契约',
    'design-simulation': '### 5.4 模拟、观测、约束与推断',
    'design-qualitative': '### 5.5 定性分析与验证',
    'design-provenance': '### 10.4 雷书公式到模块库的逐项对照',
    'design-source-map': '### 10.4 雷书公式到模块库的逐项对照',
}
SUMMARY_HEADINGS_A = {
    '1-1': '### 1.1 状态、倾向函数与状态改变向量', '1-2': '### 1.2 化学主方程（CME）与生成矩阵',
    '1-3': '### 1.3 随机模拟算法（SSA）', '1-4': '### 1.4 精确均值方程与 ODE 闭合',
    '1-5': '### 1.5 协方差方程与涨落—耗散关系', '1-6': '### 1.6 化学朗之万方程（CLE）',
    '1-7': '### 1.7 τ 跳跃', '1-8': '### 1.8 Fokker–Planck 方程（FPE）',
    '1-9': '### 1.9 外源白噪声与有色噪声', '2-1': '### 2.1 启动子—mRNA—蛋白质六通道模型',
    '2-2': '### 2.2 平衡协方差、相对方差与转录爆发', '2-3': '### 2.3 内外源噪声共同模型与弱噪声修正',
    '3-1': '### 3.1 快慢尺度分离与拟平衡', '3-2': '### 3.2 米氏函数、Hill 函数与带本底调控',
    '3-3': '### 3.3 非均匀采样的洛姆周期图', '3-4': '### 3.4 正反馈、协作性与双稳态',
    '3-5': '### 3.5 外源噪声诱导的乳糖操纵子状态切换', '3-6': '### 3.6 λ 阻抑物：拟平衡约化、双稳及外源扰动',
    '3-7': '### 3.7 内部噪声诱导的双基因互抑切换', '3-8': '### 3.8 阿特金森振子：约化与平面稳定性',
    '3-9': '### 3.9 随机激励振子', '3-10': '### 3.10 离散／分布时滞与负反馈 Hopf 条件',
    '3-12': '### 3.12 PER／TIM 二聚化与水解模型',
}
SUMMARY_HEADINGS_B = {
    '4-1': '## 4.1 守恒律、通量与反应扩散方程', '4-2': '## 4.2 边界条件与一维半离散例',
    '4-5': '## 4.5 模型 B：积分、近似解、上下解与突变模拟', '4-6': '## 4.6 模型 C：配体不扩散、复合物扩散',
    '5-1': '## 5.1 年龄结构模型到时滞微分方程', '5-2': '## 5.2 配体—受体反馈、平衡关系与参数先验',
    '5-3': '## 5.3 无量纲单时滞方程与稳定区域', '5-4': '## 5.4 周期性白细胞减少症双时滞模型',
    '5-5': '## 5.5 G–CSF 干预的模型结论与原书内部不一致', '6-1': '## 6.1 Nernst 电位与 GHK 公式',
    '6-3': '## 6.3 两态门控与电压依赖速率', '6-5': '## 6.5 Hodgkin–Huxley 方程、速率与数值极限',
    '6-6': '## 6.6 电缆方程与空间 HH 耦合', '6-7': '## 6.7 电耦合神经网络动力学',
    'a-1': '## A.1 ODE 模型、有界性、线性化与 Floquet 变换', 'a-2': '## A.2 平面系统、庞加莱环域与平衡点分类',
    'a-3': '## A.3 二阶边值问题与上下解存在性框架', 'a-4': '## A.4 唯一性与比较定理',
    'b-2': '## B.2 伊藤公式与线性随机微分方程', 'b-3': '## B.3 Fokker–Planck 方程、概率流与 Kramers–Moyal 展开',
    'b-4': '## B.4 原书 1.0 阶差分格式与无导数形式', 'b-5': '## B.5 正态随机数与 Marsaglia 随机数发生器',
}


def insert_anchor(path, anchor, heading):
    text = path.read_text()
    token = f'<a id="{anchor}"></a>'
    if token in text:
        return
    if text.count(heading) != 1:
        raise RuntimeError(f'{path.name}: heading not unique: {heading}')
    path.write_text(text.replace(heading, token + '\n\n' + heading, 1))


for anchor, heading in DESIGN_HEADINGS.items():
    insert_anchor(DESIGN_PATH, anchor, heading)
for key, heading in SUMMARY_HEADINGS_A.items():
    insert_anchor(ROOT / SUMMARY_A, f'source-a-{key}', heading)
for key, heading in SUMMARY_HEADINGS_B.items():
    insert_anchor(ROOT / SUMMARY_B, f'source-b-{key}', heading)

registry = json.loads(REGISTRY_PATH.read_text())
assert len(registry['issues']) == 85
for number, issue in enumerate(registry['issues'], 1):
    issue_id = f'TR-{number:03d}'
    assert issue['id'] == issue_id
    designs, tests, linkage = ASSIGNMENTS[number]
    formula_reference = None
    if number in SOURCE_A:
        formula_reference = {'document': SUMMARY_A, 'anchor': f'source-a-{SOURCE_A[number]}'}
    elif number in SOURCE_B:
        formula_reference = {'document': SUMMARY_B, 'anchor': f'source-b-{SOURCE_B[number]}'}
    issue['aivc_traceability'] = {
        'linkage': linkage,
        'source': {'document': BOOK_NAME, 'anchor': f'tr-{number:03d}'},
        'formula_reference': formula_reference,
        'design_targets': [
            {'document': DESIGN_PATH.name, 'section': DESIGNS[key][0], 'anchor': DESIGNS[key][1]}
            for key in designs
        ],
        'planned_test_ids': tests,
        'existing_regression': issue['verification_case'],
        'visual_review_case': {'id': f'VR-{issue_id}', 'status': issue['visual_status']},
    }

    # 正文注记前加入稳定锚点，主稿由既有 assemble_book.py 重新生成。
    part_path = ROOT / issue['source_file']
    part_text = part_path.read_text()
    anchor = f'<a id="tr-{number:03d}"></a>'
    marker = f'【待核：{issue_id}；'
    if anchor not in part_text:
        if part_text.count(marker) != 1:
            raise RuntimeError(f'{issue_id}: source marker count mismatch')
        part_path.write_text(part_text.replace(marker, anchor + '\n\n' + marker, 1))

registry['aivc_traceability'] = {
    'schema_version': '1.0.0',
    'issue_coverage': 85,
    'direct_count': sum(value[2] == 'DIRECT' for value in ASSIGNMENTS.values()),
    'background_count': sum(value[2] == 'BACKGROUND' for value in ASSIGNMENTS.values()),
    'planned_test_count': len(TESTS),
    'design_document': DESIGN_PATH.name,
    'design_crosswalk_anchor': 'aivc-issue-crosswalk',
    'planned_test_catalog_anchor': 'aivc-planned-tests',
    'status_rule': 'PLANNED 不表示已执行；VERIFIED 只表示页图转录复核；FC-nn 只有 verification_case 指向的既有回归已执行。',
}
REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')

# 设计文档中的测试目录和 85 条反向链接整体重建，重复运行不会累积附录。
design_text = DESIGN_PATH.read_text()
design_text = design_text.replace(
    '> 版本：设计稿 v0.2（已按数学基础与软件契约审计修正）',
    '> 版本：设计稿 v0.3（已按数学基础与软件契约审计修正；新增全书疑点双向追溯）',
    1,
)
start_marker = '\n## 10.5 疑点验证用例目录\n'
if start_marker in design_text:
    design_text = design_text.split(start_marker, 1)[0].rstrip() + '\n'

lines = [
    '', '## 10.5 疑点验证用例目录', '',
    '<a id="aivc-planned-tests"></a>', '',
    '以下测试是把教材疑点接入实现后的**计划验收契约**，当前状态均为 `PLANNED`，不表示代码已经实现或测试已经通过。已执行的文档与解析回归在各条目的 `existing_regression` 中另列；页图复核只说明转录证据，不替代这些性质测试。', '',
    '| 测试 ID | 核心断言 | 关连接口 | 状态 |', '|---|---|---|---|',
]
for test_id, (assertion, interfaces) in TESTS.items():
    anchor = 'pt-' + test_id.lower().removeprefix('pt-')
    lines.append(f'| <a id="{anchor}"></a>`{test_id}` | {assertion} | `{interfaces}` | `PLANNED` |')

lines.extend([
    '', '## 10.6 85 条疑点的双向追溯表', '',
    '<a id="aivc-issue-crosswalk"></a>', '',
    '“疑点”列跳到全书主稿的原式／原码及注记；“公式整理”跳到相应数学汇总；“设计落点”和“计划测试”跳到本文稳定锚点。`FC-nn` 是 `working/verify_audit_fixes.py::foundation_checks[nn]` 的既有回归，已在当前文档上执行；`VR-TR-nnn` 是页图复核记录。附录 C 的界面图题与脚本两条标为 `BACKGROUND`，其余为 `DIRECT`，该分类不关闭任何原书疑点。', '',
    '| 疑点与主题 | 原书来源 | 公式整理 | 设计落点 | 计划测试 | 已执行证据 |', '|---|---|---|---|---|---|',
])
for number, issue in enumerate(registry['issues'], 1):
    issue_id = f'TR-{number:03d}'
    designs, tests, linkage = ASSIGNMENTS[number]
    source = f'[{issue_id}]({BOOK_NAME}#tr-{number:03d}) {TOPICS[number - 1]}'
    book_page = f'书 {issue["printed_page"]}／图 `{issue["image"]}`'
    if number in SOURCE_A:
        formula = f'[第 1—3 章汇总]({SUMMARY_A}#source-a-{SOURCE_A[number]})'
    elif number in SOURCE_B:
        formula = f'[第 4—6 章及附录汇总]({SUMMARY_B}#source-b-{SOURCE_B[number]})'
    else:
        formula = '附录 C：主稿原码／图题'
    design_links = '<br>'.join(f'[{DESIGNS[key][0]}](#{DESIGNS[key][1]})' for key in designs)
    test_links = '<br>'.join(f'[`{test}`](#pt-{test.lower().removeprefix("pt-")})' for test in tests)
    evidence = []
    if issue['verification_case']:
        match = re.search(r'foundation_checks\[(\d+)\]$', issue['verification_case'])
        if not match:
            raise RuntimeError(f'{issue_id}: unknown existing regression format')
        evidence.append(f'[FC-{int(match.group(1)):02d}（已执行）](working/verify_audit_fixes.py)')
    evidence.append(f'VR-{issue_id}={issue["visual_status"]}')
    lines.append(f'| {source}<br>`{linkage}` | {book_page} | {formula} | {design_links} | {test_links} | {"；".join(evidence)} |')

DESIGN_PATH.write_text(design_text.rstrip() + '\n' + '\n'.join(lines) + '\n')

counts = Counter(value[2] for value in ASSIGNMENTS.values())
print(f'Linked 85 issues: {counts["DIRECT"]} DIRECT, {counts["BACKGROUND"]} BACKGROUND.')
print(f'Catalogued {len(TESTS)} planned tests; existing regressions and visual reviews remain distinct.')
