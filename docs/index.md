# Cytoweave 文档导航

Cytoweave 是面向 AI 虚拟细胞（AIVC）的可组装、可审计数学约束与反应系统。本页是整个文档体系的入口；设计文档与代码契约一一对应，任何"设计已写但实现未做"的内容都在文档中显式标为 `NOT_IMPLEMENTED`。

## 从这里开始

1. [项目 README](../README.md) — 定位、安装、快速开始、Notebook 索引、科学边界。
2. [架构与模块地图](architecture.md) — 编译链、包结构、模块职责、门禁与错误契约。
3. [数据来源与许可](data-sources.md) — 真实数据夹具的来源、许可证、复现方式与版权政策。

## 权威设计规范

按数学对象 → 数据边界 → 分阶段实现的顺序阅读：

| 文档 | 主题 |
|---|---|
| [AIVC 研究总述](design/aivc-overview.md) | 为什么 AIVC 需要动力学结构；研究目标与系统边界 |
| [可组装约束系统：数学形式化与函数设计](design/constraint-system.md) | 核心数学对象、统一编译链、函数契约、验收门槛、疑点双向追溯 |
| [数据语义边界与可机器检查约束](design/data-boundaries.md) | 组学模态、观测/干预语义、时间角色、可识别性与拒绝条件 |
| [Stage E：单位化、可插拔通路整合规范](design/stage-e-pathway-integration.md) | E0 模块与端口、E1 组装与解耦、E2 Reactome 固定快照、E3 联合观测 |
| [Stage F0：真实转录组接入规范](design/stage-f0-transcriptome-integration.md) | 原始 UMI 计数、捕获 thinning、复合分布、尺度不可识别性 |
| [Stage F1：真实蛋白组与代谢组观测核规范](design/stage-f1-intensity-observation.md) | 对数正态仪器响应、检测限左删失似然、相对强度与分析物映射边界 |
| [Stage E 真实组学接入演示规范](design/stage-e-real-omics-demo.md) | 真实 Reactome 模块 + 真实观测绑定 + 跨上下文拒绝 |

## 教材数学骨架

参考教材（雷锦志《系统生物学：建模、分析、模拟》，上海科学技术出版社，2010）的公式、前提与函数映射整理：

- [第 1—3 章](reference/textbook-math-ch01-03.md)
- [第 4—6 章及附录](reference/textbook-math-ch04-06-appendix.md)

这两份文档是**派生整理**，不是教材原文；逐页转录与疑点登记表受版权限制，不随仓库分发。设计文档中出现的 `TR-NNN` 是疑点编号，可在本地研究记录中追溯。

## 审计与工程记录

| 文档 | 主题 |
|---|---|
| [数学基础审计](audit/foundations.md) | 教材公式的前提、修正与适用范围 |
| [软件契约审计](audit/contracts.md) | 声明层到可核验结果的接口契约 |
| [第二轮推导审计](audit/second-derivations.md) | 独立推导复核 |
| [转录审计](audit/second-transcription.md) | 逐页转录流程与已知缺口 |
| [五阶段项目复审](audit/five-stage-project-review.md) | 8 项 P1 阻塞问题与复现反例 |
| [五阶段复审响应](audit/five-stage-review-response.md) | 修复方案、回归测试与验收记录 |
| [历史开发计划（2026-12）](audit/development-plan-history.md) | 当时的阶段 0—5 计划、验收快照与开放决策点（非当前承诺） |

## 发布、路线与验收

- [发布清单](release.md)：研究演示基线与可发布库的工程门槛、必须留存的报告、不可改变的科学边界。
- [路线图](roadmap.md)：当前能力状态、保持关闭的门禁与下一阶段方向。
- [端到端真实数据管线报告](reports/real-data-pipeline-report.json)：四个公开来源的下载摘要、解包与逐字节比较结果。

## 可执行实例

[`notebooks/`](../notebooks/) 中的 16 个实例带有保存的执行输出，可直接打开查看数值与图形。索引与内容说明见 [README](../README.md#可执行实例)。

## 规范约定

- **文件名**：文档与脚本使用 ASCII 小写短横线命名；中文标题写在文件内容里。
- **链接**：相对链接必须可解析，锚点使用显式 `<a id="...">`；CI 运行 [`tools/verify/check_docs_links.py`](../tools/verify/check_docs_links.py) 校验。
- **状态标记**：`IMPLEMENTED` / `NOT_IMPLEMENTED` / `NOT_TESTABLE` / `PLANNED` 只用于其字面含义，不得互相替换。
- **数据**：只有确定性真实子集夹具入库；完整来源与本地产物分别放在 `local-data/`、`artifacts/`，均被 `.gitignore` 屏蔽。见 [数据来源与许可](data-sources.md)。
