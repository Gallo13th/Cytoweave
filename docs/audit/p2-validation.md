# P2　观测约束与数值推断验收

2026-12-22 · [数学推导](../math/41-p2.md) · [冻结协议](p2-protocol.md) · [任务表](../design/aivc-tasks.tsv) · [版本与许可](external-asset-disposition.tsv)

## 读数究竟约束了什么

[Boehm 原始观测、初值与曲线](boehm-replay.md)来自公开的双区室 STAT5 问题。48 个实测值全部保留。对重算的每个状态向量施加两倍尺度后，三个相对读出最大绝对变化为 0。完整记录见远端 boundary.json，每条同时给出原始值、原尺度和翻倍后的预测。这只检验状态给定时的测量映射，不能用来取消发表模型固定的初始总量。

| 任务 | 实测证据 |
|---|---|
| P2.1 | StructuralIdentifiability.jl 0.6.1 上游 test/bodies/identifiability.jl 12/12 通过。独立解析组 11 项断言覆盖全局、局部、不可辨及增益锚定 |
| P2.2 | 原生双池的两个状态、共享速率、输入系数均判为全局可识别。导出保留输入和未知初态，反向表保留每个共享成员。动态延迟、计数、未知引用及不兼容共享组均拒绝 |
| P2.3 | Lean 4.34 验证四个定理，每项只依赖 propext、Classical.choice、Quot.sound。未用 sorry 或原生判定。保留未用类型类变量的提示 |
| P2.4 | SBML 经 AMICI 编译，CVODES 前向灵敏度与原生闭式解、DOP853、中心差分交叉核验。pyPESTO 与原生优化均做三个起点，两者的零步上限均正确记录失败 |
| P2.5 | PEtab Select 实例化固定和自由候选，依据各自 PEtab 自由维数计算 AIC。独立公式重算排名一致，留出值在选定模型后才传入评分函数 |
| P2.6 | 两次推断报告 SHA-256 均为 8a025bbf84cb0ba864e5783885726d43c70628cdb6e085f35556733cd0862349。独立记录结构判别、有限样本区间和数值误差 |

## 数值验收

以下是构造的解析对照。训练三行 (时间, 读数) 为 (0, 0)、(1, 0.42)、(1, 0.46)，留出行 (4, 1.27)。同一时刻的重复读数都在训练集。模型选择代码只接收训练文件和拟合结果。原始例子已公开，不能将该划分视为盲测。PEtab 未提供可视化表，lint 提示跳过该可选表，未跳过推断测试。

| 最大绝对差 | 实测 | 预设上限 |
|---|---:|---:|
| B 预测 | 1.78e-11 以下 | 1e-7 |
| k 灵敏度 | 1.64e-10 以下 | 1e-6 |
| 负对数似然 | 2.35e-9 以下 | 1e-5 |
| 解析与外部梯度 | 1.84e-8 以下 | 1e-4 |
| 外部与中心差分梯度 | 9.39e-7 以下 | 1e-4 |
| 三组配对最优 k | 4.3e-12 以下 | 1e-5 |

| 候选 | k | 训练负对数似然 | AIC |
|---|---:|---:|---:|
| 固定 | 0.25 | −4.110364 | −8.220729 |
| 自由 | 0.24846136 | −4.110940 | −6.221879 |

固定模型的留出预测 1.264241，绝对误差 0.005759。自由模型的训练损失改善约 0.000575，未抵消新增参数的惩罚。自由模型的单参数似然比参考区间为 [0.164225, 0.341335]。2,001 点网格、均匀先验、4,000 次离散抽样得到后验分位数 0.16522、0.25079 和 0.34136。参数存在唯一解析解，有限观测仍允许较宽的估计范围。这里没有检验真实外部泛化或相对 AIVC 模型的优势。

## 复现与范围

在已部署的 biocourse-glt 上运行[重放入口](../../tools/verify/replay_p2.sh)。脚本检查预注册文件摘要、安装版本、Julia 清单及两个 wheel 模块与源码的一致性。每次使用新输出目录。

```sh
ssh biocourse-glt
cd ~/aivc_data/cytoweave-dev/20261221-p0
bash work/tools/verify/replay_p2.sh "$PWD"
```

远端 p2/replay.0sjfbvN7/ 包括 gauge.log、identify.log、export.jl、export.log、tests.log、boundary.json 和 inference.json。安装包回归 47 项通过。另见 p2/upstream.log 内 Julia 上游测试结果。p2/dist 下 0.1.0 wheel 摘要为 1d890185d88cf4ff02bddc41d53c4e8f6b1fddb76b4b8163303ea51a7feac67f，独立安装在 p2/py。保留 P1 的部署。未发布到软件包仓库。

[Julia 清单](../../tools/verify/p2_env/Manifest.toml)对应 Julia 1.11.7，StructuralIdentifiability 包树为 903d01f982ecc8133a2911a6a08ac015c2aa694b。[Python 依赖](../../tools/verify/p2_env/requirements.txt)对应 CPython 3.12 Linux x86_64。资产表的 VERIFIED 只覆盖列出的安装和案例。AMICI 构建自 0.34.2 源码包，生成模型内的参数标识为 amici_k。pyPESTO 0.8.0 和 PEtab Select 0.4.0 使用公开发行包。没有认证各上游库的全部能力。求解适配器限于此单参数模型，未把复杂干预或任意观测自动转换成可拟合模型。

## 扩展回归

普通环境 534 项通过，4 项因独立 Lean 环境跳过，6 条警告，见 p2/expanded.log。另行分环境补测，CRNT 1/1 通过。GRN 冷启动两轮各有 3 项超时，保留 grn.log、grn-repeat.log。独立导入 GRN.Certificate 并预读 Mathlib 4.31 缓存后，按相同 60 秒单次限制重跑 3/3 通过，总计 27.30 秒，见 grn-warm.log。冷启动耗时仍依赖文件系统缓存状态。这些测试与 P2 专项测试有重叠，不能将两组数目直接相加。
