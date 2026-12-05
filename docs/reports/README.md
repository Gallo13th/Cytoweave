# 验收报告快照

本目录存放端到端验收报告，用于追溯特定提交对应的工程结论。报告属于**运行产物快照**而非数据源；重新生成请运行：

```bash
python tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

| 报告 | 内容 |
|---|---|
| [real-data-pipeline-report.json](real-data-pipeline-report.json) | 四个公开来源的下载摘要、10x 成员安全解包及夹具逐字节比对结果 |

CI 各版本完整报告（含测试输出、Notebook 结果、文档检查、wheel 元数据、安装冒烟测试及实际依赖清单）作为 `validation-report-py3.*` 构件上传，不写入仓库。
