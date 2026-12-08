# 里程碑与状态记录

本页记录 Cytoweave 在 2026-12 各轮审计与修复中的里程碑，以及当前权威文档的位置。历史计划与逐条过程报告的原文已从活动文档树移除；其中部分文件未纳入版本控制，本页与保留的审计报告只收录其仍生效的结论，需要原文时由维护者从本轮工作副本或备份恢复。当前承诺与门禁以 [路线图](roadmap.md) 与 [发布清单](release.md) 为准，本页不重复计划细节。

## 2026-12 轮次

1. **形式化审计**：四路独立审计（核心形式化、独立重推导、代码-规范一致性、Stage/教材文档一致性）共 58 项发现，其中 P0 两项（含源 FPE 的测度错误、`𝒟` 记号冲突）与 26 条 P1 已修订、修复或登记；24 条关键恒等式经独立重推导与数值核对；同一时刻多事件分组的验证器崩溃已修复并回归。新增函数设计规则 `FN-01`–`FN-92`、数据结构规范 `INV`/`DIFF` 编号，并把记号、公式、ID 完整性与错误码闭包机器化为 `tools/verify/verify_formalization.py`。合并后的总报告见 [形式化审计（2026-12）](audit/formalization-audit-2026-12.md)。

2. **WP 轮（先保证结果可解释）**：WP-1 验证器全域性与数组 `bounds`；WP-2 跨层输出语义（成功与截断结果共用表示、单位与定义域，不再静默复用 `molecule` 标签）；WP-3 `semantic-v1` 语义身份旁路（原始摘要不变）；WP-4 `RateDAG` 严格 v1 信封。

3. **RP 轮（修复）**：RP-1 数值可表示性与诊断幂等、区分同尺度近似与体积主张；RP-2 冻结 `semantic-v1` 边界并补回归；RP-3 `dict` 与文本入口共用严格校验、新增 `E-BRANCH-001`、遗留错误码别名只做路由。

4. **NX 轮（残余）**：错误码运行期闭包与三个目录版本策略；`RateNode.from_dict` 默认严格；用户标量边界；派生标签确定性。

5. **解冻轮（A–F）**：DIFF-17 本仓发射切换到规范码并保留别名读取；`ClaimGateReport`；opt-in 持久编译缓存；集中生命周期状态机（前置守卫，不改公共签名）；数组/求解器标量审计；`ModelSpec`/`ProblemSpec` v1 信封。

6. **清理轮（去冗余/解耦/文档瘦身）**：移除历史 `aivc` 兼容别名与 `RateDAG.from_dict(..., strict=False)` 有损路径；文档树删除五轮计划/过程报告/五阶段复审/转录与逐条发现（权威结论并入本页、[形式化审计](audit/formalization-audit-2026-12.md)与[路线图](roadmap.md)）；后端私有导入改为 `_backend_contract.py`，观测/组学重复校验与报告收敛到 `_omics_checks.py`/`_omics_report.py`，指针、只读数组、哈希与文本助手收敛到 `_jsonptr.py`/`_numeric.py`/`_hashing.py`；新增 `tests/test_public_surface.py` 冻结公共面与关键签名。

## 2026-12 清理轮结果

- 活动文档树从 42 份 Markdown 收敛到 26 份：删除五轮过程计划、执行日志、逐条发现、五阶段复审、转录审计与历史开发计划；保留并更新四份设计规范、形式化审计总报告、软件契约与数学基础报告、路线图/发布/来源/架构/入口与本页。
- 源码去冗余：消除后端/观测/报告/指针/只读数组/哈希/`_fail` 构造等重复实现（精确克隆组由 77 组降到 60 组，克隆函数体由 168 个降到 155 个）；新增内部模块 `_backend_contract.py`、`_omics_checks.py`、`_omics_report.py`、`_jsonptr.py`、`_hashing.py`，并扩展 `_numeric.py`。
- 解耦：`analysis`/`dae`/`spatial` 不再导入 `backends` 的私有名；`cache`/`claims` 的私有依赖已限制在少数明确边界（见 `docs/architecture.md` §3.10）。
- 历史包袱移除：删除 `aivc` 兼容别名与 `RateDAG.from_dict(..., strict=False)`/`_from_legacy_dict` 有损路径；错误码历史别名仅保留读取。
- 有意保留的重复：各报告类的 `digest` 属性样板、按 stage 绑定的 7 个 `_fail` 变体、模态特有的 `__post_init__` 与 `_brief` 默认 limit 差异；这些属于接口语义差异而非可合并实现。
- 公共面由 `tests/test_public_surface.py` 冻结；`tools/verify/verify_formalization.py` 增加清理检查（无 `src/aivc`、无 `docs/plans`、无有损 DAG 读取、无后端私有穿透）。

## 当前权威文档

- 形式化验收以四份设计规范为准：[约束系统](design/constraint-system.md)、[数据边界](design/data-boundaries.md)、[函数设计规则](design/function-design-rules.md)、[数据结构规范](design/data-structure-spec.md)；`verify_formalization.py` 直接绑定这四份与形式化审计总报告。
- 审计记录保留总报告与既有数学基础、独立重推导、软件契约报告；逐条发现、五阶段复审、转录审计与历史开发计划不再作为活动文档，其结论已并入本页与总报告。
- 状态、门槛与来源分别见 [路线图](roadmap.md)、[发布清单](release.md)、[数据来源与许可](data-sources.md)、[架构与模块地图](architecture.md)。

## 验证入口

```bash
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
python3 tools/verify/verify_audit_fixes.py
```

## 保持关闭与已结案

- **G4 真实数据决策门保持 `NO_GO`（关闭）**：真实数据的 `simulate / fit / identify` 继续关闭；绝对分子数、绝对浓度、绝对速率、唯一动力学、反应通量与跨上下文联合仍为拒绝或 `NOT_TESTABLE`。工程验收与测试全绿不改变科学授权。
- 已结案：五阶段复审的 8 项 P1 全部修复，回归测试保留在 `tests/test_review_regressions.py`；形式化审计发现的验证器崩溃、记号冲突与测度错误已修复并有机器检查。
- 仍开放：缓存淘汰与跨进程锁策略；CME/FPE/POP_DDE 等模拟后端与通用交换标准；教材逐页转录的独立视觉核对（材料不随仓库分发）；`RateNode.from_dict(strict=False)` 节点级弃用逃逸的最终退役；历史错误码别名的读取期收尾（发射已切换为规范码）。
