# Stage O-3b 报告：两臂幅度修订与 G2b

> 状态：**合成 G2b PASS；真实数据 `NOT_TESTABLE`（缺独立靶抑制锚），O-4 未解锁**。本报告不包含真实 e_j 估计。日期：2026-12-12。

## 1. 实现

| 包 | 内容 |
|---|---|
| O-3b-1 contract | 快照/claim/身份/药物窗/独立锚/封存/两臂/训练-only admission/lock；真实 revision seal 258 fit / 39 sealed，111 outer sealed |
| O-3b-2 solver | 逐节点 ERK 稳态求解器：RAF/MEK 分别 clamp，DUSP6 反馈残差 ≤1e−9；断边/置零/错符号/二聚体背景测试；不闭合拒答 |
| O-3b-3 fit | 两臂 A（e=1）与 B（锚定 e_j）；共享 `g_p`、`γ`、每药 `log10K`；Huber IRLS、data Jacobian 排除岭、多起点、Huber-consistent profile、cell-block bootstrap |
| O-3b-4 gate | 预注册 G2b：R/D/T、B0=fit 药×exact µM 均值、2000 次 cell-block 成对 bootstrap、一次性 unseal、NOT_TESTABLE 规则 |

## 2. 合成研究（自造 truth）

- 96 细胞、4 药；36 fit / 12 sealed；576 train / 192 holdout。
- Arm B 恢复 truth：`g_p 4.0225`（真值 4.0）、feedback `0.5195`（0.5）、每个 `log10K` 误差 ≤0.033；Arm A（e=1）有偏（`g_p 2.277`）。
- **G2b PASS**（全 AND，未四舍五入）：

| 指标 | A | B | B0 | B−B0 | B−A |
|---|---|---|---|---|---|
| R | 0.1194 | **0.0776** | 0.1939 | +0.1163 | +0.0419 |
| D | 0.0749 | **0.0550** | 0.1569 | +0.1019 | +0.0199 |
| T | 0.1284 | **0.0641** | 0.2326 | +0.1684 | +0.0643 |

- Bootstrap 区间：R vs B0 [0.0566,0.1851]；D vs A 下界 −0.0228（合成 12 细胞上偏脆，已如实记录）。

## 3. 真实数据：NOT_TESTABLE（无独立锚）

- 真实快照：480 细胞 / 1,449 化合物 / 12,901 条件；O-1 369 train / 111 outer；revision seal 258 fit / 39 sealed。
- 训练侧可准入 RAF/MEK 候选 **13 个化学实体（9 MEK、4 RAF）**；需要 13 个独立靶抑制锚；当前无锚 → `build_contract_from_dataset(anchors=())` 拒答 `E-EVIDENCE-001`，Arm B/绝对 e_j **NOT_TESTABLE**。
- 历史 Arm A 在该 13 药窗口也 `NOT_TESTABLE`（`holdout_coverage_incomplete`、`missing_training_curve`）；因此没有真实 G2b 数字，也不伪造 e=1 锚。
- Verifier 本地模式 `--root` 无 lock → 退出 4 / `missing_independent_target_inhibition_anchor`。

## 4. 结论与下一步

1. 幅度修订在**合成可辨场景**通过 G2b；真实数据按设计拒绝，不能据此解锁 O-4。
2. 要让真实 G2b 可执行，需要维护者提供独立靶抑制锚（compound、浓度、背景、测得 max inhibition/CI），并签署 K_ref/候选/阈值/内折暴露。
3. 若拿不到锚，应在设计中明确把真实阶段限定为“仅 A 臂历史复现”或另立可观测项目；不能把 e=1 当实测、不能用 AUC 救场。
4. 真实 A 臂还需重设候选窗口/覆盖规则，否则即使无锚也无法完成历史对照。

## 5. 复现

```bash
PYTHONPATH=src python3 tools/verify/verify_stage_o_3b.py --fixture
PYTHONPATH=src python3 tools/verify/verify_stage_o_3b.py --root /Users/letiangao/aivc_data/stage_n --out /tmp/stage-o-3b
```

代码：`stage_o_3b_contract.py`、`stage_o_erk_solver.py`、`stage_o_3b_fit.py`、`stage_o_3b_gate.py`；真实矩阵 local-only。
