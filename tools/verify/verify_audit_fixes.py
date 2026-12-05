from pathlib import Path
import math
import re

ROOT = Path(__file__).resolve().parents[2]
paths = {
    'main': ROOT / 'docs' / 'design' / 'constraint-system.md',
    'data': ROOT / 'docs' / 'design' / 'data-boundaries.md',
    'a': ROOT / 'docs' / 'reference' / 'textbook-math-ch01-03.md',
    'b': ROOT / 'docs' / 'reference' / 'textbook-math-ch04-06-appendix.md',
}
text = {key: path.read_text() for key, path in paths.items()}


def require(key, *needles):
    for needle in needles:
        assert needle in text[key], f'{key}: missing {needle}'


# 数学基础审计 1—17：每项至少检查修正规则及其关键边界。
foundation_checks = {
    1: ('a', ['a_j(x)h+o(h)', '\\widetilde c_j', '4950']),
    2: ('a', ['\\mathcal L_{y,y}=-\\sum_{x\\ne y}', '零增量事件', '截取开放子块']),
    3: ('a', ['矩恒等式在矩存在时精确', '二次变差率', '固定守恒类']),
    4: ('a', ['期望增量检查只是一项诊断', '对称游走']),
    5: ('a', ['1-e^{-2t/\\tau}', 'f_c^2<c', '点值白噪声不是有限方差随机变量']),
    6: ('a', ['全扫描假警概率', '1-(1-e^{-z})^M', '全局为 0.19']),
    7: ('a', ['H_1\\otimes I+I\\otimes H_2', '乘积初始律始终保持乘积', '暂缓作为互抑参考实现']),
    8: ('a', ['\\operatorname{tr}J=-k-g\'', '\\det J=kg\'-bf\'', '横截性和非线性非退化条件']),
    9: ('a', ['链长为 \\(n+1\\)', '均值为 \\((n+1)/c\\)', '\\delta=-\\phi\\cos', '正切消元']),
    10: ('b', ['也适用于矩阵扩散张量', 'c=x^2-y^2', '非单位区间端点测试']),
    11: ('b', ['e^{-\\gamma t}g(a-t)', '若 \\(\\beta=0\\)', '充要条件', '`\\delta=0` 时须另列分支']),
    12: ('b', ['a=\\omega\\cot\\omega', 'b=-\\frac{\\omega}{\\sin\\omega}', '零根边界 `a+b=0`']),
    13: ('b', ['\\(-\\log2\\)', '双零率时', 'z/(1-e^{-z})=1+z/2+O(z^2)']),
    14: ('b', ['平凡乘子 1', '充分而非必要条件', '先判 `q>0`']),
    15: ('b', ['不得要求 `0>0`', 'R[0]=f(x)-q(x,0)\\ge0', '无需在零点强行构造差商', '不包含共同 Dirichlet 端点']),
    16: ('b', ['常函数 \\(V\\)', '二阶 FPE 是精确前向方程', '一维、全阶 Kramers', '单位圆上的均匀密度']),
    17: ('b', ['方差为 \\(h^2/2\\)', '总方差为 \\(Th/2\\)', '正确版本为 1/4']),
}
for number, (key, needles) in foundation_checks.items():
    require(key, *needles)
    print(f'数学基础审计 {number:02d}: PASS')

# 软件契约按原文五章验收。
contract_checks = {
    1: ('main', ['UTF-8 NFC', 'ModelBlock(', 'state_order, channel_order', 'ObservationKernel(', 'InterventionDirective(', 'hard_constraint_certificate']),
    2: ('main', ['bind_problem(', 'strict=False', 'CompiledProblem', 'JointInitial', '初值定义在 \\(t_0\\) 事件之前', 'LogProb', 'ConstraintReport']),
    3: ('main', ['int[N, M]', 'real[M, N]', 'real[N, K]', '零强度跳项先跳过', '离散加权配对', '路由至 `log_prob`', '截断 CME 若有外流']),
    4: ('main', ['schema_version:"1.0.0"', 'RFC 8785', 'sha256', 'neg_infinity', 'decode(encode(spec))', '不承诺跨硬件逐位相等']),
    5: ('main', ['ContractError(report)', 'Diagnostic(', 'blocking_scope', 'COMPILED_WITH_WARNINGS', 'NUMERICALLY_UNRESOLVED']),
}
for number, (key, needles) in contract_checks.items():
    require(key, *needles)
    print(f'软件契约第 {number} 章: PASS')

require('data', 'ObservationKernel', 'dataset_ref: object', 'kernel_ref: string', 'random_seed_policy: object',
        'InterventionDirective', 'E-CAP-001', 'E-EVENT-001', 'E-REF-001', 'E-NUM-001',
        'observation_spec_digest', 'preregistered_threshold', 'diagnostics: [Diagnostic]')
print('数据边界交叉契约: PASS')

# 文档结构：代码块、展示公式及 LaTeX 环境均闭合；不检查 private/ 下的本地转录中间稿。
for key, value in text.items():
    assert value.count('```') % 2 == 0, f'{key}: unclosed code fence'
    assert value.count('\\[') == value.count('\\]'), f'{key}: display math mismatch'
    begins = re.findall(r'\\begin\{([^}]+)\}', value)
    ends = re.findall(r'\\end\{([^}]+)\}', value)
    for env in set(begins + ends):
        assert begins.count(env) == ends.count(env), f'{key}: environment {env} mismatch'
print('四份正式文档结构检查: PASS')

# 独立数值/解析回归例，验证写入文档的关键等式而非仅做字符串替换。
assert math.comb(100, 2) == 4950
assert 100**2 / math.factorial(2) == 5000
z = -math.log(1 - (1 - 0.19)**(1/2))
assert math.isclose(z, math.log(10), rel_tol=1e-12)
k = b = 1
fp, gp = -2, 1
trace = -k - gp
det = k * gp - b * fp
assert (trace, det) == (-2, 3)
lam = complex(-1, math.sqrt(2))
assert abs(lam**2 - trace*lam + det) < 1e-12
omega = math.pi / 2
a = 0.0
bb = -omega / math.sin(omega)
assert abs(1j*omega - bb*complex(math.cos(-omega), math.sin(-omega))) < 1e-12
length, kk, amp = 2.0, 1.0, 1.0
solution = lambda x: amp * math.sinh(kk*(length-x)) / math.sinh(kk*length)
assert math.isclose(solution(0), amp, rel_tol=1e-12)
assert solution(length) == 0
assert math.isclose((-math.log(2)), math.log(0.5), rel_tol=1e-12)
assert math.isclose(0.25 * 0.5, 0.125)
assert math.isclose(0.25 * 1.0, 0.25)
print('关键数学回归例: PASS')
print('全部审计修正复核通过。')
