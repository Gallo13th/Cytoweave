# 验收报告快照

本目录保存端到端验收报告，用于追溯特定提交上的工程结论。报告是**运行产物快照**，不是数据源；重新生成请运行：

```bash
python tools/data/real_data_pipeline.py all \
  --data-root "$HOME/aivc_data" --fixtures tests/fixtures --force
```

| 报告 | 内容 |
|---|---|
| [real-data-pipeline-report.json](real-data-pipeline-report.json) | 四个公开来源的下载摘要、10x 成员安全解包与逐字节夹具比较结果 |

CI 的每版本完整报告（测试输出、Notebook 结果、文档检查、wheel 元数据、安装冒烟与实际依赖清单）作为 `validation-report-py3.*` 构件上传，不写入仓库。
