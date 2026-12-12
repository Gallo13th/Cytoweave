# 通路图可视化：选型与视觉规范

> 目的：为 Stage N ERK 机理模型提供可复用、离线、确定性、可审计的通路图；不嵌入许可不明的外部图片。

## 1. 选型评估

| 方案 | 优点 | 问题 |
|---|---|---|
| KEGG pathway images | 权威、节点丰富 | KEGG 图像不可随仓库再分发；无法覆盖我们声明的边集/拟合结果 |
| GO / GO-Slim | 本体与注释标准 | GO 不是通路图渲染器；只提供 term/富集，不提供反应拓扑 |
| Reactome ContentService diagrams | 与 Reactome 数据一致、CC0 数据 | 需联网、固定于 Reactome 图，不能精确显示我们的 ERK 模块/抑制边；图像再分发需逐项核 |
| WikiPathways | CC BY 4.0，可复用 | 外部图像/API，样式与声明图不一致；不适合作为生成器 |
| graphviz/networkx 自动布局 | 通用 | 当前环境无 graphviz/pygraphviz；自动布局对膜/区室/反馈边不稳定 |
| **自研 `pathway_diagram`** | 离线、确定性、可测试、与声明图/模型一致 | 需维护视觉规范与布局坐标 |

结论：使用 `src/cytoweave/pathway_diagram.py` 的自研 SBGN-inspired 渲染器；不嵌入外部 KEGG/Reactome 图片，仅引用来源。

## 2. 视觉规范

- **画布**：固定坐标系，10×4.9 英寸，180 dpi；节点固定坐标，禁止自动布局漂移。
- **字形**：受体（圆角矩形、蓝）、GTPase（椭圆、绿）、激酶（矩形、黄）、磷酸酶（矩形、红）、药物（圆角矩形、紫）；与 SBGN 词表精神一致但非完整 SBGN。
- **边语义**：激活=蓝色实线箭头；抑制=红色实线 + T-bar；反馈=琥珀色虚线弯箭头 + T-bar；转录诱导=灰色虚线箭头。
- **区室**：质膜带、cytosol 背景、区室标签；细胞外药物位于膜上方。
- **图例**：激活/抑制/反馈/药物/激酶；不依赖颜色单一编码（同时用箭头/T-bar/线型）。
- **排版**：标题粗体；节点名粗体、子标签灰色小字；标签不重叠（布局验证器检查 bbox）。
- **确定性**：固定 `svg.hashsalt` 与 metadata；SVG 重放逐字节一致。

## 3. 验收

- `validate_diagram`：节点/边 ID 唯一、端点存在、画布边界、节点 bbox 不重叠。
- `tests/test_pathway_diagram.py`：结构与 ERK 模块节点/边一致、RAF/MEK 抑制边、反馈边、PNG/SVG 渲染、SVG 确定性、非法布局拒绝。
- 人工视觉复核：膜/药物/反馈/标签不重叠；README/Notebook 中使用生成图而非手绘。

## 4. 使用

```python
from cytoweave.pathway_diagram import erk_diagram_spec, render_pathway_diagram
render_pathway_diagram(erk_diagram_spec(), "erk_module.svg")
```
