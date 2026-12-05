# 贡献指南

感谢你对 Cytoweave 感兴趣。本仓库的目标是成为 AIVC 研究者可复用的"轮子库"，因此**接口契约、科学边界和可复现性**比新增功能更重要。提交前请先读 [README](README.md)、[架构文档](docs/architecture.md) 与 [科学边界](README.md#科学边界)。

## 1. 开发环境

```bash
python -m pip install -e ".[notebooks]"
PYTHONPATH=src python -m unittest discover -s tests -v
```

需要 Python 3.11–3.13。审计结论的复现参考环境是 Python 3.12.2 / NumPy 1.26.4 / SciPy 1.15.3，但它不替代跨版本 CI。

## 2. 提交前必须通过的检查

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src tests tools
python tools/verify/check_docs_links.py
python tools/build_notebooks.py --check
python tools/data/real_data_pipeline.py catalog --fixtures tests/fixtures
PYTHONPATH=src python tools/verify/verify_real_data_snapshots.py
python tools/verify/verify_audit_fixes.py
```

修改 Notebook 源内容时请改 `tools/build_notebooks.py`，再重新构建并执行对应 Notebook；不要手工编辑 `.ipynb` 的代码单元。

## 3. 代码约定

- 新代码统一 `import cytoweave as cw`；`src/aivc` 只是兼容别名，不新增实现。
- 声明对象保持深不可变；新增字段必须有默认值或显式迁移，不得破坏确定性摘要。
- 单位、定义域、后端能力不匹配时**抛错**，不要静默降级或隐式换算。
- 近似必须登记 `ApproximationRecord`；硬约束不得降级为软残差。
- 新增公开 API 必须在 `src/cytoweave/__init__.py` 中显式导出，并补充测试。
- 数值回归优先用解析解或固定种子，不要依赖平台相关的浮点比较。

## 4. 科学边界约定

- 不因为数据能接入就打开 `simulate / fit / identify`。
- 声明值（捕获效率、响应因子、噪声、检测限、初值、动力学覆盖）不得写成已识别量或数据库事实。
- 不跨生物学上下文联合观测；不把伪时序或横截面样本连成个体轨迹。
- 真实数据只进入观测层；结构证据与动力学证据分开登记。
- 参考教材只作引用；**不要提交逐页转录原文、扫描页、或 `transcription_issues.json` 等版权敏感材料**。

## 5. 数据夹具约定

新增真实数据夹具请遵守 [数据来源与许可](docs/data-sources.md#4-新增数据夹具的政策)：固定来源、记录 SHA-256 与许可证、只提交最小确定性派生，并同时提交构造脚本与核验路径。

## 6. 文档约定

- 文件名使用 ASCII 小写短横线；中文标题写在内容中。
- 相对链接必须可解析，锚点用显式 `<a id="...">`；CI 会运行 `tools/verify/check_docs_links.py`。
- 设计文档与实现不一致时，先修正文档中的状态标记（`IMPLEMENTED` / `NOT_IMPLEMENTED` / `NOT_TESTABLE` / `PLANNED`），再改代码。
- 本地生成物写到 `artifacts/` 或 `local-data/`，两者均被 `.gitignore` 屏蔽。

## 7. 许可证

提交即表示你同意代码按 [Apache License 2.0](LICENSE)、文档按 [CC BY 4.0](LICENSES/CC-BY-4.0.txt) 发布。第三方数据必须附带其原始许可证与归属信息。
