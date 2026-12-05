# 五阶段复审响应（`audit/five-stage-project-review.md`）

> 基线：审计针对 `11886ac`；修复提交 `c961d65`；本响应提交见 git 历史。
> 结论：审计列出的 8 项 P1 全部修复并回归；审计正文称"共 9 项阻塞或条件性风险"，但编号列表只有 8 条，未发现第 9 条独立编号问题（见 §3）。

---

## 1. 八项 P1 的修复与回归映射

| 审计编号 | 问题 | 修复要点 | 回归测试 | 修复前验证（`11886ac`） |
|---|---|---|---|---|
| **A1** | 绑定值丢失单位尺度 | `specs.binding_value_in_declared_unit` / `normalized_parameter_bindings`；域与边界判定、backends、constraints、cross_scale、inference、observation 参数引用统一先换算到声明单位 | `tests/test_review_regressions.py::test_A1_unit_bearing_binding_keeps_the_declared_scale`；`tests/test_backends.py::UnitBearingBindingTests`（3 项） | FAIL（漂移 60 ≠ 1） |
| **A2** | 同一事件可执行两次 | 事件按唯一索引在（时间，顺序）上消费一次，精确 `<=` 比较，日志含事件时间与 `applied_at` | `test_A2_scheduled_event_executes_exactly_once`；`tests/test_backends.py::ScheduledEventConsumptionTests`（2 项） | FAIL（`[3,4,4]`） |
| **B1** | 带单位可训练绑定在拟合路径抛原始异常 | 推断打包改用同一规范化绑定对象；契约错误统一为 `ContractError` | `test_B1_unit_bearing_trainable_binding_does_not_raise_a_raw_error`；`tests/test_stage_b.py::UnitBearingFitBindingTests`（2 项） | ERROR（原始 `ValueError`） |
| **C1** | DAE 多根代数约束跳分支 | 以上一步解与线性预测器延拓；预测器起点与上一步解起点收敛到不同根时以 `E-STATE-001` 终止 | `test_C1_multi_root_algebraic_branch_stays_continuous`；`tests/test_stage_c_completion.py::MultiRootAlgebraicBranchTests` | FAIL（`[2,2.25,1.75,2,2.5,3]`） |
| **D1** | 前向分裂把权重乘在子节点 | 前向子源改为 `(w·b·n) @ K`，伴随不变 | `test_D1_non_uniform_weighted_adjoint_pairing_vanishes`；`tests/test_stage_d.py` 非均匀配对／总量预算／随机网格（3 项） | FAIL（配对 2.0 ≠ 0） |
| **E1** | 校准未换算乘积单位 | 执行时把 `response_unit × input_unit` 换算到输出单位并记录 `product_to_output_factor` | `test_E1_calibration_converts_the_response_product_to_the_output_unit`；`tests/test_pathway_e3.py::CalibrationUnitConversionTests`（2 项） | FAIL（1 ≠ 1000） |
| **E2** | 缓存似然与当前证据不匹配仍可入目标 | `LogProb` 绑定数据 SHA、观测设计、问题、模拟与校准摘要；复用必须同时提供潜变量模拟并逐项核对 | `test_E2_stale_cached_likelihood_cannot_replace_the_current_one`；`tests/test_pathway_e3.py::CachedLikelihoodEvidenceTests`（4 项）；`tests/test_omics_constraints.py` 契约更新 | FAIL（旧 `−1` 未被拒绝） |
| **E3/F** | 手填情境标签可覆盖问题情境 | 模态 `context_id` 必须匹配绑定问题 `context.context_id` 与数据设计 `design.context_id`；声明 `pairing="same_cells"` 时强制条码对齐与同一 `cohort_id` | `test_E3F_hand_filled_context_label_cannot_override_the_problem`；`tests/test_pathway_real_omics.py::ContextProvenanceTests`（3 项） | FAIL（未抛错） |

**修复前验证方法**：`git worktree add --detach <tmp> 11886ac`，复制 `tests/test_review_regressions.py` 后运行，结果为 **7 FAIL + 1 ERROR**（B1 的原始 `ValueError`），与上表一致；修复后 8 项全绿。

## 2. 复验命令

```bash
PYTHONPATH=src python -m unittest discover -s tests
python -m compileall -q src tests tools/build_notebooks.py
python tools/build_notebooks.py --check
# 文字与审计记录：逐页转录与疑点追溯复核仅在维护者本地工作区运行，
# 相关材料（教材逐页转录、transcription_issues.json）不随本仓库分发。
python tools/verify/verify_audit_fixes.py
```

独立安装检查：`python -m pip install --no-deps --no-build-isolation --target <tmp> .`，随后在仓库外 `import cytoweave` 并执行一次 `compile` + `simulate`。

## 3. 关于"9 项"与未编号风险

审计正文写"当前共 9 项阻塞或条件性风险"，编号列表为 1—8 共 8 条。逐段复核后未发现第 9 条独立编号问题；正文其余风险表述均为**非编号的条件性风险**，已并入 §4 的放行边界映射。若审计方确有第 9 项，请补充条目，本响应按同样流程处理。

## 4. 按阶段放行边界映射

| 阶段 | 审计放行边界 | 当前状态与依据 |
|---|---|---|
| A 规格与反应后端 | A1/A2 修复前不放行任意单位或任意时间原点的运行 | 已修复；见 §1 的 A1/A2 回归测试 |
| B 约束与推断 | 现有合成拟合是回归基线，不授权把缓存似然跨数据／校准复用 | 已强制：缓存似然必须绑定并核对数据、设计、问题、模拟与校准摘要（E2 回归测试） |
| C 时延、代数与稳定性 | 只按已测试的方程族、参数域和求解接口声明能力 | 新增 `tests/test_backends.py::DeclaredSolverSurfaceTests`（3 项）：DAE 的 6 个声明方法均实际运行、未知方法被拒绝；SSA/CLE 只接受各自单一方法；能力声明与强制运行模式一致。C1 已修复 |
| D 空间、群体与降维 | D1 修复前限制加权网格用途 | 已修复；非均匀网格配对与总量预算有测试 |
| E0–E3 通路与组学 | 结构来源与速率证据继续分开；E1—E3 关闭前不批准通用联合观测推断 | E1/E2/E3F 已关闭；结构与动力学分离由 E2 适配器测试与演示模块测试覆盖；`simulate / fit / identify` 仍为 `False` |
| F0/F1 数据扩展 | 仅观测层；标签不是配对证据，真实子集不是识别证书 | 仅观测层由 readiness 测试保证；标签不是配对证据由 pairing 校验与摘要声明保证；真实子集不是识别证书由不可识别断言测试保证 |

## 5. 仍然关闭的门禁

`simulation_ready / fit_ready / identify_ready` 在所有真实数据路径上保持 `False`；绝对分子数、绝对浓度、绝对速率、唯一动力学、个体轨迹、仪器响应与反应通量的识别断言仍被禁止。声明的动力学覆盖、响应因子、噪声、检测限与初值仍不得表述为已识别量。

## 6. 阶段 1 同类缺陷加固（已完成）

1. **单位绑定消费点**：`analysis` 在比较参数切片前先规范化到声明单位；duck-typed `constraints` 输入不再直接剥离 `{"value", "unit"}` 的数值。分析／平衡点与分岔扫描、干预覆盖、公共示例、跨尺度统计、约束残差和观测参数均有等价单位回归。对应测试为 `BifurcationScanTests.test_equivalent_binding_units_preserve_equilibria_and_scan`、`ProblemOverrideTests.test_parameter_overrides_with_equivalent_units_have_identical_dynamics`、`SelfRepressingGeneTests.test_equivalent_rate_units_produce_the_same_public_ode_trajectory`、`BirthDeathCrossScaleTests.test_equivalent_rate_units_replay_identical_cross_scale_statistics`、`ConstraintEvaluationTests.test_cme_residual_on_closed_two_state_chain` 与 `IntensityUnitAndCachedLikelihoodTests.test_equivalent_observation_parameter_units_preserve_sampling_and_log_prob`。
2. **缓存证据契约**：计数与强度入口在读取证据前都校验 `LogProb` 类型，并要求同时提供原潜变量模拟；强度模拟摘要复核改用与似然生成一致的响应单位策略。直接强度缓存与真实 PBMC 联合缓存均验证匹配复用、缺失证据拒绝和 stale 拒绝，见 `IntensityUnitAndCachedLikelihoodTests`（3 项）、`OmicsConstraintTests.test_non_log_prob_cached_likelihood_is_a_contract_error` 与 `PbmcJointTests.test_cached_joint_likelihoods_require_the_same_calibrated_latent_evidence`。AIVC §5.4 与 Stage E 规范的既有契约措辞已复核，无需改动。
3. **DAE 延拓**：不采用“猜测无多根风险”的启发式跳过。仅复用相同 `(time, x)` 的已接受求值，并在预测起点与上一解完全相同时消除重复求解；预测起点不同仍执行 previous-start 第二次求解，根不一致继续以 `E-STATE-001` 终止。`AlgebraicContinuationEvaluationTests`（3 项）直接覆盖 fold 双根歧义、求解计数和 `IncompleteResult`；原 `MultiRootAlgebraicBranchTests` 保持通过。
4. **多后端事件**：SSA 现以计划事件为分段边界执行直接法，`t0`／最终时刻右限、同刻顺序、晚于最后输出的事件、吸收态后续唤醒和参数单位换算均与 ODE/CLE 对齐；小数计数右限以 `E-STATE-001` 拒绝，`max_steps` 仍只计反应跳跃。显式 time DAG 仍不支持。`CrossBackendScheduledEventTests`（8 项）覆盖三种后端及负例，其中 `test_ssa_absorbing_state_reactivates_after_parameter_event` 明确验证吸收态推进、参数事件唤醒与事件后反应时刻。

**阶段 1 验收**：442 项单元测试全部通过；语法编译通过；15 个 Notebook 校验通过；85 项 AIVC 可追溯性与全部审计复核 PASS。真实数据门禁仍按 §5 保持关闭。

## 7. 阶段 2 工程化与可复现（本地实施完成）

1. **CI 与报告**：`.github/workflows/ci.yml` 声明 Python 3.11／3.12／3.13 矩阵，执行全部既有验收及仓库外独立安装冒烟，并逐版本上传控制台报告和 `pip freeze` 环境清单。工作流 YAML 与矩阵已在本地解析验证；远端结果尚未产生。
2. **依赖边界**：`pyproject.toml` 限定 Python `>=3.11,<3.14`、NumPy `>=1.26,<3`、SciPy `>=1.11,<2`，Notebook 依赖亦有上界。README 记录审计参考环境 Python 3.12.2、NumPy 1.26.4、SciPy 1.15.3，不把它替代为跨版本证明。
3. **独立安装**：`tools/verify/verify_install.py` 在 `python -I` 下只从显式 `pip --target` 导入 Cytoweave，并核对出生—死亡 ODE 的解析解。禁用构建隔离所导致的本机 `setuptools.build_meta` 缺失已通过正常隔离构建避开，没有修改全局环境。
4. **发布边界**：`../release.md` 要求阶段 0／1 闭环、目标提交三版本 CI 全绿、报告构件和依赖清单齐备；研究演示基线与可发布库不得混称，真实数据科学门禁继续保持关闭。

**阶段 2 本地验收**：干净 Python 3.12.16 环境实际解析 NumPy 2.5.5、SciPy 1.18.1；442 项测试、语法编译、15 个 Notebook、85 项可追溯性与全部审计复核 PASS；独立安装导入与 ODE 模拟 PASS。Python 3.11／3.12／3.13 的远端 GitHub Actions 验收仍待目标提交推送后完成，故不提前声明可发布库验收关闭。
