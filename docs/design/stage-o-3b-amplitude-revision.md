# Stage O-3b：ERK 幅度修订设计（两臂 A/B + G2b）

> 实施状态（2026-12-12）：O-3b-1..4 已实现。合成 G2b PASS；真实数据缺独立靶抑制锚 → Arm B `NOT_TESTABLE`，O-4 未解锁。报告见 [stage-o-3b-g2b-audit.md](../reports/stage-o-3b-g2b-audit.md)。
> 状态：实施中。目标：修复 O-3 的共享标量抑制与幅度 under-dispersion；不改 PI3K/CDK/DNA 范围。无黑箱。日期：2026-12-12。

## 1. 修订模型

### 1.1 逐节点 ERK 求解器（替代共享标量）

注册 ERK 节点与产生/活性项；药物 j 对已裁定靶边施加：

```text
f_j = 1 − e_j · q_j(d),   q_j(d) = d^h / (K_j^h + d^h),   h = 1 固定
```

- RAF 抑制剂乘在 RAF 产生/激活项；MEK 抑制剂乘在 MEK 产生/激活项；不得只乘末端共享标量。
- 逐节点求解 DUSP6/ERK 反馈；残差 ≤1e−9；无解/多解选支失败 → 拒答。
- `e_j`：药物对已裁定靶边的**有效最大抑制**，跨细胞共享；`0 < e_j ≤ 1`。它不是真实结合率、不是读出伸缩、不是每药截距。
- `G`：共享 log2 读出系数；`ŷ = G·[P_c(d) − P_c(0)]`。
- `A` 臂：`e_j = 1`（旧完全抑制假设，历史对照；与旧压缩代码分开标识）。
- `B` 臂：`e_j` 可估（药物级药理参数）。
- **没有独立靶抑制锚时 `G·e_j` 不可分**：在近线性区不能估绝对 `e_j`；需在盲态前找独立足量靶抑制参考，固定该药 `e_j` 并登记来源/浓度/背景；无锚则 `NOT_TESTABLE`。

### 1.2 约束

- 两臂相同固定节点尺度、BRAF 表达系数=0、无细胞 ID 参数、无每药截距/每细胞伸缩。
- 不加死亡项（需独立 arrest/death 终点；O-3b 不做）。
- 正 LFC 全部保留计分，不得按观测符号剔除；只对预先定义的未知药理背景拒答。
- 负 LFC 不是死亡证明。

## 2. 封存与新盲态

- 旧 72 inner 已看；旧 297 也曾被拟合：不可重新称 virgin。
- 从原开发训练侧（297）按预定哈希/seed 封存 **prospective-to-revision inner**（例如 20%，其余重拟），明确历史训练暴露；旧 72 仅历史复现。
- 111 外折继续封存。
- 两臂在**同一个新封存清单**上一次解封；预先签署快照/映射/节点/掩码/算法/规则/分割哈希。
- 如需真正独立内折，需额外从未使用的同版新数据；没有就不要称盲验。
- 拟合准入仅训练：≥10 细胞/药、≥4 剂量且至少一个居 K 两侧（训练 profile 判定），结构/背景/µM 窗先签；不因留出缺失改候选。
- holdout：≥10 独立细胞、≥2 药、≥100 有限点；每 cell-drug 选 MTS010 优先的整曲线；`w_i=1/n_curve`；全体合法正负观测，同键同权 A/B/B0；覆盖已冻结合法键 100%；缺训练 exact key、拒答或零宽度 → `NOT_TESTABLE`/不放行；另报从原 32 候选到面板覆盖，禁止交集删难例。

## 3. G2b 预注册门槛

基线 **B0 = fit 药 × exact µM 算术均值**；零载体/global log-dose bin 仅诊断。

| 指标 | 定义 | B 对 B0 | B 对 A |
|---|---|---|---|
| R | 加权 RMSE（log2 LFC） | R 至少低 **0.02** | R 至少低 **0.02** |
| D | `abs(预测Q90−Q10宽 / 实测宽 − 1)`（左连续权 CDF 首次≥p） | D 至少低 **0.05** | D/T 不恶化 |
| T | 观测≤加权 Q10 的加权 MAE（含并列） | T 至少低 **0.05** log2 | D/T 不恶化 |

- 全部 AND；小数以未四舍五入判；按 cell 整块成对 bootstrap（2000、固定 seed、重复样本重算阈值与指标）报告区间。
- 数值是工程 SMI，非临床意义；未获签不可开封。
- 正端 MAE、signed bias、每药/每 screen、分剂量、校准斜率、重复离散度只作解释，不换主门。
- G1 + G2b + 训练有效 G3 方可 O-4。

## 4. 工作包

| 包 | 文件 | 验收 |
|---|---|---|
| O-3b-1 contract | `src/cytoweave/stage_o_3b_contract.py`、`tests/test_stage_o_3b_contract.py` | 身份/证据/药窗/锚/封存/训练-only admission；改变 holdout 值及 mask 不得改训练；alias/同药/同细胞泄漏或无独立锚 → 停 |
| O-3b-2 solver | `src/cytoweave/stage_o_erk_solver.py`、`tests/test_stage_o_erk_solver.py` | 逐节点 clamp RAF/MEK；DUSP6 残差≤1e−9；置零/断边/错符号/单体背景测试；不闭合禁出分 |
| O-3b-3 fit | `src/cytoweave/stage_o_3b_fit.py`、`tests/test_stage_o_3b_fit.py` | 两臂共享 `Σw Huber`；data jac 排除岭、tol 1e−6；多起点比参数与预测；Huber profile + cell block bootstrap；拒边界/开放/无平台；合成可辨恢复与低剂量反例 |
| O-3b-4 gate | `src/cytoweave/stage_o_3b_gate.py`、`tests/test_stage_o_3b_gate.py`、`tools/verify/verify_stage_o_3b.py` | 纯指标黄金向量；错误哈希/支持差异/边界等号/真假身份；`--fixture` 一次；独立保管方 `--root "$ROOT" --lock "$LOCK" --out "$OUT"` |
| 集成 | O-4 只消费同一已锁读出/机制接口；O-5 单次 cell+药外折；新药无外部 e/K/共享机制参数直接拒答 |

命令示例（拟议）：

```bash
PYTHONPATH=src python3.12 -m pytest -q tests/test_stage_o_3b_contract.py
PYTHONPATH=src python3.12 -m pytest -q tests/test_stage_o_erk_solver.py
PYTHONPATH=src python3.12 -m pytest -q tests/test_stage_o_3b_fit.py
PYTHONPATH=src python3.12 -m pytest -q tests/test_stage_o_3b_gate.py
PYTHONPATH=src python3.12 tools/verify/verify_stage_o_3b.py --fixture
PYTHONPATH=src python3.12 tools/verify/verify_stage_o_3b.py --root "$ROOT" --lock "$LOCK" --out "$OUT"
```

## 5. 停止条件与决定

- 无独立靶抑制锚 → `NOT_TESTABLE`，不估绝对 e。
- G1 未重做/结构反例失败 → 不进 O-4。
- G2b 任一门槛不通过 → 第二波不解锁，保留失败审计。
- 需维护者：签药理裁定人/参考锚、门阈值、内折暴露披露/外部盲集、预算；不做黑箱、串扰、death 分解、每药截距/每细胞伸缩或 AUC 救场。

## P0.2 本地保管协议（2026-12-14）

真实入口限定为独立保管方的固定本地目录 `~/.cytoweave/stage-o-3b/`。下述布局是新协议，原始混合矩阵不能作为该入口的输入。不得将旧快照直接移动到 masked 目录。保管方须在评分进程之外准备并审查三个输入。

| 文件 | 约束 |
|---|---|
| `masked/` | 沿用数据读取器布局。仅 revision fit 保留响应。其余所有行的有限观测置零，保留缺失模式与公开支持集。训练侧仅使用这份数据，快照和合同按此副本重算 |
| `contract.json` | 沿用 artifact 和独立锚要求。expected 另需 masked_support_digest（零响应 ObservationTable.digest）和 observations_digest（按相同顺序恢复标签后的 G2bObservations.digest）。摘要由保管方预登记。签署和保管权限由外部流程负责，代码校验摘要，不验证数字签名 |
| `responses.json` | 只读 JSON 数值数组，按冻结支持集的行序排列，仅含 revision sealed，禁止包含 outer。仅开封函数读取 |

进入真实评分前，先检查双臂就绪、B0 覆盖、支持集、固定配置和预测。按研究标识和排序后的 revision sealed 细胞集合生成唯一文件名。用独占创建写入 `*.receipt.json`，权限 0600，记录合同、规则、配置、支持集、观测和预测摘要。文件与父目录同步完成后才读响应向量。重启、改输出、改规则、改预测均不能释放同一占用。部分写入、摘要失败、崩溃或评分失败也不自动重试。原有 ledger_count 仅表示内存评分次数，开封以持久记录为准。

仅在支持独占创建和目录同步的本地 POSIX 文件系统运行。独立保管方负责目录权限和持久性。该协议不防止有权人员复制、回滚、删除记录或绕开工具直接访问原始文件。报告放在保管目录外，每次使用新路径，JSON、Markdown 各自禁止覆盖，两文件不构成原子事务。退出 5 也可能表示报告冲突。无独立锚时仍返回 4。不得据此开启 O-4。
