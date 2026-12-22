# P1.1 反应网络后端的独立核验

2026-12-21。[资产锁](external-asset-disposition.tsv) EXT-01 至 EXT-03。验收对象为上游 Mathlib、CRNT-Lean 和独立版本的 Gym 适配包。原版 Gym 仍有四项失败。

## 输入边界与手算对照

对第 j 条反应保留两个非负整数向量 αⱼ 和 βⱼ，分别表示反应物与产物。矩阵 S 的第 j 列为 βⱼ − αⱼ。以不同复合物作顶点，以反应作有向边。设 n 为顶点数，ℓ 为忽略边方向后的连通分支数，s 为 S 在有理数域上的秩。亏格 δ = n − ℓ − s。弱可逆要求每条边的终点能循有向路径返回起点。

| 网络 | n | ℓ | s | δ | 弱可逆 |
|---|---:|---:|---:|---:|---|
| A ⇌ B | 2 | 1 | 1 | 0 | 是 |
| A → B | 2 | 1 | 1 | 0 | 否 |
| A → B 和 2A → A+B | 4 | 2 | 1 | 1 | 否 |

第三例两列均为 (−1, 1)，有四个不同复合物。按净变化去重会错误得到第二例。这些检验不涉及速率、稳态存在性或实验拟合。

[上游重建](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/CRNT/Interop/NetworkData.lean)会自动补零或截断向量。探针在调用前检查精确维度、整数类型、非负性和字段集合。布尔值不能充当整数。

## 协议与证据等级

[Lean 源码](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/CRNT/Interop/Analysis.lean)声明版本 19。[Gym 属性表](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/crnt_gym/properties.py)映射版本 14，默认对错版发出提示并逐字段降级。已用安装后的 wheel 调用 version_mismatch(19) 确认。项目采取严格策略。

- 版本 14 才可通过本探针的协议门槛。逐项核对物种数、通道数和表中五个结构量。任何成功结果都保留 `proof=false`。
- 版本 19 仅输出上述字段的诊断性比较。即使逐项一致，也返回 `protocol_mismatch` 和非零退出码。未知或缺失版本拒绝解释。
- 工具调用失败记为 `run_failed`，结构量不符记为 `wrong_result`。两者均不构成数学反例。
- [协议 14 的历史提交](https://github.com/marpaia/crnt-lean/tree/7e342b9d56d417a403cfa403ce05cae7d0d42fbe)固定 Lean 4.31.0 和 Mathlib `fabf563a7c95a166b8d7b6efca11c8b4dc9d911f`。已检查其声明，未用它替换当前 4.34.0 工具链。后续优先审查版本 19 的字段语义和证书路径，再决定适配范围。

## 内核证明和独立数值检查

[Lean 样例](../../tools/verify/lean/CrntProbe.lean)明确编码 A = (1,0)、B = (0,1)。使用锁定的 CRNT-Lean，已核验单向与双向网络的通道数分别为 1、2，并用 `decide +kernel` 证明双向网络弱可逆和单向网络不弱可逆。四项各自用 `#guard_msgs` 固定公理集合 propext、Classical.choice、Quot.sound。没有使用 native_decide。此处证明只作用于文件内给出的两个 NetworkData，不覆盖外部数据到 Lean 的投影或任何动力学命题。

[独立核对脚本](../../tools/verify/crnt_oracle.py)使用有理数消元计算秩 s，使用并查集数弱连通分支、两遍深度优先搜索数强连通分支。每个弱连通分支至少包含一个强连通分支，所以两者总数相等当且仅当每个弱分支都强连通。左零空间维数为物种数减 s，表示独立线性守恒关系的维数。检验保留零复合物、自环与重复通道，独立参考计算只接受最多 16 个物种和 64 个通道。

验证集枚举 {∅, A, B} 上含自环的 9 条可能有向边的全部 512 个子集。枚举顺序为源、目标依次取 ∅、A、B，首条边对应最低位。另加 4 个重复通道、相同净变化和高阶复合物样例。固定以协议 19 的九个字段比较，不通过 Gym 14 属性注册表解释其余字段。包括版本号在内都严查类型。[测试](../../tests/test_crnt_oracle.py)另含两个相差 1 的大整数系数构成的非奇异矩阵，避免浮点舍入掩盖秩。

[结构字段定理](../../tools/verify/lean/StructuralFields.lean)对任意 NetworkData 复用上游定义和等式，证明 Lean 中 analyze 的物种数、通道数、复合物数、弱与强连通分支数、秩、亏格、守恒空间维数及弱可逆布尔值与重建网络的对应数学量一致。该定理同样通过三公理检查。它从重建后的语义出发，不保证输入向量被补齐或截断后仍保留原意，也未证明编译器、JSON 或 Python 实现正确。

**负对照。** 在独立临时副本移除单向网络命题中的否定符号，Lean 退出 1，明确报告该命题为假。错误恢复引入的 sorryAx 同时被公理检查拦截。原件未改动。

在已激活 Gym 环境并配置好 Lean 的项目根目录执行

```sh
probe="$PWD/tools/verify/lean/CrntProbe.lean"
fields="$PWD/tools/verify/lean/StructuralFields.lean"
(cd "$CRNT_LEAN_PATH" && lake env lean "$probe" && lake env lean "$fields")
python -m tools.verify.crnt_oracle "$CRNT_LEAN_PATH"
```

## Gym 双定理审计

对 A ⇌ B，两个复合物组成一个连通分支，计量矩阵的两列互为相反数且非零，秩为 1。因此 δ = 2 − 1 − 1 = 0。每条边均有反向边，故弱可逆。这是两个分别需要证明的命题。证明范围不含速率律、稳态、拟合或真实细胞。

已将远端构建目录与独立拉取的锁定提交逐项比对，1,417 个跟踪文件无差异，补齐真实 Git 元数据后重新读取来源。直接调用 Gym 的 LeanBackend.check 检查单向、双向和两条平行净反应网络。三次均返回实际提交号和协议 19，并提示与映射版本 14 不符。双向案例的整体状态为 verified，四个属性的 certified 均为 false。前者仅代表本次属性求值，在项目中不授予证明权限。

[双定理审计脚本](../../tools/verify/crnt_cert_audit.py)调用 Gym 生成固定网络源文件，核对已审阅模板的 SHA-256，再在同一导入范围内比较两种设置。[复核摘要](crnt-checks.json)保留原始日志摘要、退出状态、错误摘录和两条定理的公理列表。

| 导入范围 | 默认设置 | 加入局部兼容设置 |
|---|---|---|
| DeficiencyZeroTactic 和 DirectedReachability | Species、Rxn 自动推导 Fintype 失败，退出 1，错误恢复含 sorryAx | 退出 0，弱可逆和零亏格均通过 |
| 完整 CRNT | 两个 Fintype 声明失败，退出 1 | 退出 0，两条定理公理集合符合预期 |

兼容设置为 `set_option backward.isDefEq.respectTransparency false`，依据[同版本上游示例](https://github.com/marpaia/crnt-lean/blob/7386777488a41efd92e6abc2bccf889fb611660e/CRNT/Examples/ConservativeNonPersistent.lean)。它仅在临时生成的文件中调整 elaborator 的定义相等性检查。两份源文件使用相同的反应、命题和证明策略。受限导入实验未修改上游仓库，也不能据此判断完整导入结果。

**反例。** 从真实 Lean 输出中删去第二条定理，或把第二条名称替换为 Other.name，锁定版本的 Gym 内部函数 _axioms_clean 两次都返回 True。该函数没有接收预期定理清单。这里检验的是公理输出解析器，未观察到 Lean 内核接受错误命题。项目要求过程成功、标准错误为空、全部期望全名恰好出现一次、无其他输出，且公理限于 propext、Classical.choice、Quot.sound。两个反例均被拒绝。[测试](../../tests/test_crnt_cert_audit.py)同时覆盖命题替换、重复项、截断和非零退出。

在隔离 Gym 环境中运行以下命令。脚本的退出码表示适配组是否通过，基线结果单独读 JSON 的 baseline.status。第二条依赖完整 CRNT.olean。

```sh
python -I tools/verify/crnt_cert_audit.py "$CRNT_LEAN_PATH" --minimal-imports
python -I tools/verify/crnt_cert_audit.py "$CRNT_LEAN_PATH"
```

## 完整测试和两个未决判定

CRNT-Lean 在锁定依赖上完成 5,221 项构建作业，lake test 成功，包括 test.AxiomAudit。上游声明审计覆盖 99 行映射和 1,397 个不同声明，收到 1,397 份公理报告，无缺项、多余项或预期外公理。此处未独立运行 Mathlib 自身的完整测试。

使用同版 [Lean REPL](https://github.com/leanprover-community/repl/tree/193cf4bb9a22bb3fc6d25774f0fe6a70db1fd6ee)，在 Gym 源码目录重跑全部 190 项测试。原始结果 186 通过、4 失败。[兼容实验](../../tools/verify/run_gym_compat.py)只在生成的 Lean 命名空间中增加一行透明度设置，不改上游断言。单进程和常驻进程证书测试均恢复，188 通过、2 失败，无跳过。用已安装的 wheel 单独运行时默认 REPL 路径与源码目录不同，适配后仍有 3 项失败。日志分别为 proof/gym-src.log、proof/gym-compat-src.log 和 proof/gym-compat.log。

余下两例都是[上游判定代码](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/crnt_gym/objectives.py)返回 inconclusive，和[测试要求](https://github.com/marpaia/crnt-gym/blob/6ced89ff32a58661df96f47f1a9e5ee3e0373d25/tests/test_lean_integration.py)有差异。[两个独立 Lean 命题](../../tools/verify/lean/ConditionalCases.lean)均已通过，范围如下。

1. 单向链 A → B → C 的首个分量满足 \(a'=-ka\)。若 \(k>0\)，且 a 在实数轴上可微并处处为正，则导数严格为负，任意 \(T>0\) 都有 \(a(t+T)<a(t)\)。这排除了该情形的正周期解。Gym 在此判据中还要求弱可逆，单向链不满足。
2. 对 A+B → 2B、B → A，在质量作用律下，稳态约束为 \(k_1ab-k_2b=0\)。若 \(b>0,k_1>0\)，则 \(a=k_2/k_1\)。若 \(b=0\)，原等式不再约束 a。这个条件等式未证明正稳态存在、收敛性或一般网络的稳态鲁棒性。

在原版上，具体命题与自动判定之间仍缺从网络、速率律和状态域到定理假设的逐项验证。保留两个未决结果和版本拒绝，禁止用测试期望值覆盖判定。完整导入的证书对照与原始结果见 proof/pair-full.json 和 proof/metadata.json。

## 运行与验收

在 biocourse-glt 的 `~/aivc_data/cytoweave-dev/20261221-p0/` 记录本轮证据。已校验 Lean 4.34.0 发布包 SHA-256 和 lake-manifest 的九个依赖提交。上游 check_imports、check_stubs、check_undefined_names、gen_lakefile --check、check_exclusions 均通过。未编译时运行 CLI 测试找不到 analyze，保留在 proof/lean-cli.log。

Gym 在 Python 3.12 隔离环境构建 wheel 并安装，以 `python -I -m pytest -m 'not lean' -q` 运行上游测试，167 通过、23 未选。环境和输出见 proof/gym-freeze 与 proof/gym-tests.log。包含 Lean 的完整重跑见上文。

[探针](../../tools/verify/check_crnt_probe.py)与[离线测试](../../tests/test_check_crnt_probe.py)使用以下命令。第二条要求已安装 Gym 和已构建的 analyze。

```sh
python -m pytest -q tests/test_check_crnt_probe.py
python -I tools/verify/check_crnt_probe.py "$CRNT_LEAN_PATH"
```

| 检验 | 结果 | 远端 proof 目录下的记录 |
|---|---|---|
| Mathlib 缓存和分析器 | 8,908 个文件解压成功，analyze 构建成功 | cache.log、analyze.log |
| 上游 CLI | 编译后 5 项全部通过，保留编译前失败记录 | lean-cli-built.log |
| Gym 原始调用与 v19 独立核对 | 516 例 × 9 字段，4,644 次比较，差异 0 | oracle.json |
| Gym 14 版本检查 | 3 例基础字段相符，3 例均拒绝协议 19，退出 1 | probe.json |
| Lean 检查 | 4 个样例命题和 1 个合取定理通过，错误命题被拒绝 | small-lean.log、bridge-lean.log、false-lean.log |
| Gym 公开接口与双定理审计 | 三例求值与最小导入对照，保留失败组 | gym-values.log、pair-minimal.json |
| 项目选定回归 | 共 350 项通过，含 19 项探针、6 项独立核对和 20 项证书审计测试 | p1-cert-regression.log |

实测分析器 SHA-256 为 `dc3de77df05c494307bc6edaec34af706157ff0a10ad83a9679765ba5e7d4b4d`。Gym 的 AnalyzeRunner 仅负责与分析器交换 JSON。九字段独立核对绕过版本 14 的属性解释，另行运行的 Gym 公开接口则记录版本警告。350 项回归集合不包含历史 Stage I–L 的 49 项失败，也不包含上游 Lean 集成。结构字段一致并未检验真实细胞预测精度。

远端 p1/run.sh 分步记录 Mathlib 缓存、analyze 编译、原生 CLI、协议探针、核心构建、lake test、公理清单、Gym 集成测试。检查 proof/run.log 及各阶段日志。探针失败后允许独立上游测试继续，脚本结束状态不能单独用作验收结果。需核实无跳过、无未批准公理、版本冲突已显式处理，才能结束 P1.1。

重放注意事项包括使用原始上游地址、在进程内为 curl 7.88.1 指定系统证书库，以及限制解压并发。首次解压因进程打开文件数上限为 1024 失败，见 proof/cache-fd.log。后续构建只在子进程内将软上限提高至 65536。不得以缓存下载数代替解压和编译结果。

## 最终验收范围

Mathlib 提交 5ed2965 在 Lean 4.34 上独立构建 8,923 个作业，完整测试到 9,341/9,341，退出 0。见 proof/mathlib-build.log、mathlib-test.log 和 mathlib-status.log。

[适配构建器](../../tools/verify/stage_gym_adapter.py)逐文件校验输入，生成独立源码树。仅在生成模块内调整透明度，允许用环境变量 CYTOWEAVE_REPL 指定 REPL 路径，并在指定提交、协议 19、无额外假设且原结论未决时尝试[两个充分条件](../../tools/verify/crnt_witness.py)。[通用定理](../../tools/verify/lean/StructuralWitness.lean)的假设包括严格正通量和导数等式，或正稳态的公共因子和系数条件。具体模型的适用性需另证。Gym 描述性输出不进入内核证据通道。

远端在源码目录通过 190/190，另建 Python 3.12 环境安装适配 wheel，以 python -I 在上游目录执行全部原始测试，190/190 通过。见 proof/gym-witness.log、gym-installed.log、witness-lean.log。适配 wheel SHA-256 为 7e3ac35724135f3879865b4231d03109cbb69f07b107b0e0f1f1248357d9b855。原版日志继续保留。旧 14 版探针继续拒绝 19，项目读取走[显式 v19 子集](../../src/cytoweave/crn_value.py)。[模型绑定和独立重放](p1-validation.md)限定可签发结论。
