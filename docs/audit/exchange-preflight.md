# P1.5 首个 SBML 与 PEtab 交换对照

本轮只验一个固定的解析样例。它的作用是发现单位、初值、重复测量与误差模型在转换时的变化。下表观测值为手工构造，不能作为生物实验、优势区间或生产模型证据。

## 数学约束

单区室 cell 体积固定为 1 L，状态 A、B 是物质的量，单位 mol。无外部输入、事件、延迟或边界物种。反应 \(A\to B\) 的计量向量为 \((-1,1)^\top\)，速率 \(v=kA\)。各行共享 \(k=0.25\,\mathrm{s}^{-1}\)，PEtab 标记为可估参数，线性尺度、界限 [0.01, 2]。本轮固定名义值，没有拟合。

\[
\dot A=-kA,\quad \dot B=kA,\quad A(0)=2,\quad B(0)=0,
\qquad A(t)=2e^{-kt},\quad B(t)=2(1-e^{-kt}).
\]

观测为 \(y_i=B(t_i)+\epsilon_i\)，误差独立且服从标准差 \(\sigma=0.1\) mol 的零均值正态分布。状态非负，噪声读数允许为负。两次 1 秒读数各贡献一个似然项，2 秒处没有观测。初始值由模型给定，0 秒读数仍作为带噪声记录参与评分。

| 时间（秒） | 原始读数（mol） | 模型均值（mol） |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0.42 | 0.44239843 |
| 1 | 0.46 | 0.44239843 |
| 4 | 1.27 | 1.26424112 |

\[
-\log L = \sum_i \left[\log(\sqrt{2\pi}\sigma)+\frac{(y_i-B(t_i))^2}{2\sigma^2}\right].
\]

按 mol 读数计算的负对数似然为 −5.492353。密度可以超过 1，因而该值可以为负。

## 分工和实测

| 工作包 | 实现与验收范围 |
|---|---|
| 1.5a | [SBML L3V2](../../tools/verify/exchange_sbml.py) 写出并检查物种、单位、初值、常量、计量和乘法 AST。拒绝额外事件、规则、局部参数及浓度替代 |
| 1.5b | [PEtab v1](../../tools/verify/exchange_petab.py) 核对原始四张表、运行 lint，调用官方 Python 库重写整套文件后重读并再验 |
| 1.5c | [独立参考](../../tools/verify/exchange_reference.py) 用 RK45 积分与解析解对照，保留重复和缺测并计算似然 |
| 1.5d | [原生重建](../../tools/verify/exchange_native.py) 对通过检查的固定结构构造 ModelSpec、ReactionSpec 和 RateDAG，调用 reaction_drift 与 DOP853，逐点核对 |

远端 25 项测试通过。原生轨迹相对闭式解的最大绝对差为 1.74×10⁻¹³ mol，和独立参考的 B 最大差为 1.04×10⁻¹¹ mol，两组积分的最大守恒误差为 8.88×10⁻¹⁶ mol，均小于 10⁻⁹ mol。这里检查的是固定模型语义，未验证任意 ModelSpec 的双向转换。下一批须加入多区室体积缩放、非名义参数、事件和可逆反应，明确哪些可以往返，哪些必须拒绝。

## 复核环境

在独立 Python 3.12 环境、项目根目录运行

 ```sh
python -m pip install pytest scipy petab==0.11.0 python-libsbml==5.22.0
PYTHONPATH=src python -m pytest -q tests/test_exchange_*.py
PYTHONPATH=src python -m tools.verify.exchange_native
```

[libSBML v5.22.0 许可](https://github.com/sbmlteam/libsbml/blob/d9314bee6a258ad1d89b4e2592466ef50a21fa43/LICENSE.txt)和 [PEtab 规范快照](https://github.com/PEtab-dev/PEtab/tree/c3d51d6ce98a533c686243dd9ba163276785fc44)登记于[资产表](external-asset-disposition.tsv)。Python 实现另锁定到 [libpetab-python v0.11.0](https://github.com/PEtab-dev/libpetab-python/tree/a3f98a7719d1d97b08afe42dae78c8a1832df724)。仅作可选工具使用，尚未复跑两个上游的完整测试套件。

远端 biocourse-glt 的 `~/aivc_data/cytoweave-dev/20261221-p0/exchange/` 留存 install.json、environment.txt、tests.log 和 report.json。安装包 SHA-256 如下。

- python-libsbml Linux x86_64 CPython 3.12 wheel 为 `9b41900bd07711a9e3e141107f93bc87bdbf7b5a3550f692e28745ef1f869840`
- petab 0.11.0 源码包为 `534acad6b62c28c25fc23ba6cbdd6840d5f1003c0cb725641b96f4d4b89e7d45`

## P1.5 受限交换验收

[导入与导出接口](../../src/cytoweave/petab_bundle.py) · [正反例](../../tests/test_exchange_bundle.py) · [数学说明](../math/40-p1.md) · [重放记录](p1-validation.md)

| 内容 | 支持及拒绝条件 |
|---|---|
| 模型 | 单个固定 1 L 区室，标量物质的量，非负 mol，显式初值，时间从零秒起。拒绝把浓度、计数或其他区室解释成该状态 |
| 通量 | 每通道单个一阶反应物，正的全局速率参数，单位 1/s，可跨通道复用。读取 libSBML 乘法 AST 重建质量作用 DAG。拒绝其他动力学、规则、延迟、外部输入、先验及近似 |
| 干预 | 正时刻单变量赋值，按事件重置。拒绝同时跳变和未支持的目标 |
| PEtab v1 | 固定 c0 条件，直接观测，正的已知高斯标准差，线性尺度、有限正参数界限。重复不聚合，缺失掩码和行序另存 |
| 导入 | 仅接收该接口生成的完整包，调用官方 lint，校验原始独立摘要并逐文件重新生成比较。拒绝额外或缺少的文件、未声明规则和改动。等价但不同排版的第三方文件也不在此入口的支持范围 |

调用 export_bundle(problem, rows, dest) 并独立保存返回的摘要表。每条记录为观测 ID、时间、数值或 None。import_bundle(dest, digests) 读回 ProblemSpec 和全部行。declaration.json 保存完整声明和来源，rows.json 与 missing_mask.tsv 保留缺失位置。外部摘要表由调用方保管，避免改写数据后同时替换校验依据。测试中还独立核对共享参数双向模型事件前后的闭式解，绝对容差 1e-9 mol。

## 公开参考模型 BIOMD0000000010

[BioModels 条目](https://www.ebi.ac.uk/biomodels/BIOMD0000000010) · [原始 SBML](https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000010?filename=BIOMD0000000010_url.xml) · [重算脚本](../../tools/verify/mapk_replay.py)

Kholodenko 2000 模型的 SBML L2V4 文件自带 CC0 1.0 声明，文件摘要为 906964e07ffd570ad94a03c1222e230b54b913cd536b008392bfb6155930a966。此处锁定具体文件，EXT-14 整个数据库仍只作候选。该模型包含局部常数与非线性反馈，独立参考读取器逐项解释，不交给一阶接口做有损转换。

远端根目录运行以下命令可输出完整原始初值、局部参数、计量矩阵、时间和两套轨迹。

```sh
exchange/py/bin/python work/tools/verify/mapk_replay.py exchange/biomodels/mapk.xml
```

8 状态的初值依次为 90、10、280、10、10、280、10、10。10 个通道，0 到 100 的 101 个采样点，最大绝对轨迹差为 3.0211e-7，三个守恒池的最大漂移分别为 7.11e-14、1.71e-13、1.71e-13。使用模型原单位。此处没有测量误差或独立预测评分。真实数据示例见 [STAT5 的 48 个实验读数](boehm-replay.md)。
