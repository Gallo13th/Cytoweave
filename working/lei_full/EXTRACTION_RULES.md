# 雷书全书提取与精修：内部统一规范

## 目标

对用户提供的扫描书进行完整、可追溯的内容提取与精修，不是再写一份面向 AIVC 的提纲。覆盖来源范围内的每一页，包括正文叙述、定义、公式、推导、算法、图表、例子、小结和习题；不得只保留自认为重要的公式。

## 页码与覆盖

- 项目根目录由脚本位置自动推导，不依赖任何个人机器的绝对路径。
- 源 PDF：`source/textbook.pdf`，无文本层。
- 页图：`source/book_pages/page-NNN.jpg`。
- 每条页标必须分别记录 `printed_page`、`scan_page`、`pdf_index_0` 和 `image`，不得混用印刷页码与扫描页序号。
- 正文换算：`scan_page`＝1 基 PDF 页＝`printed_page + 8`；`pdf_index_0 = scan_page - 1`。
- 前置 8 页单独标识，`printed_page = null`，不套用正文印刷页码。
- 正文页标格式：`<!-- printed_page: 12; scan_page: 20; pdf_index_0: 19; image: page-020.jpg -->`。
- 前置页标格式：`<!-- front_page: 前言-1; printed_page: null; scan_page: 2; pdf_index_0: 1; image: page-002.jpg -->`。
- 印刷书页 1—196 连续；第 5 章末页 140 接第 6 章首页 141，第 6 章末页 157 接附录 A 首页 158，均为正常章节交界。
- 在文末列出实际读取的页图范围、覆盖页数、无法辨认位置及待核事项。不得把未读页写成已覆盖，也不得把文本结构检查写成独立视觉验证。

## 内容精修规则

1. 使用简体中文和规范的 Markdown 标题；保留原书章、节、子节编号和顺序。
2. 正文采用准确、通顺的提取性表述，保留前提、推导步骤、结论、适用边界和原书举例；不要把多页内容压成一句抽象总结。
3. 所有可辨识公式使用 LaTeX。逐式保留原书式号；上下标、正负号、分数、根号、极限、矩阵、分段函数须逐页核对。
4. 原书转录与精修注记分开：公式先按扫描件转录；若数学上需校正，另写“精修注记／独立校验”，不得把修正冒充原式。已有审计指出的问题应纳入注记，但仍须读取原页。
5. 所有“原书疑点”“扫描不清”“数学精修”和“审计警示”必须登记到唯一的 `transcription_issues.json`，使用 `TR-NNN` 编号，不得在不同文件中另起重复编号。
6. 每条正文注记前插入机器可检索标记：
   `【待核：TR-NNN；printed_page=…；scan_page=…；pdf_index_0=…；image=…；location=…；reason=…；status=…】`。
7. 登记表每条至少包含 `id, source_file, printed_page, scan_page, image, location, original, proposed, rationale, verification_method, impact, status, reviewer`；另记录 `pdf_index_0`、`issue_type`、`visual_status`、`audit_reference` 和 `verification_case`。
8. `OPEN` 表示所需复核尚未完成；`PARTIAL` 只表示已有数学一致性或回归检查。只要第二轮独立视觉复核未完成，`visual_status` 就必须保持 `OPEN`，不得因文本检查通过而关闭。只有直接读取页图并记录 `visual_evidence`、复核人和日期后，才可标为 `VERIFIED`；该状态仅确认所见页图的转录复核，不表示原书疑点已解决或注记成为出版社正式勘误。
9. 扫描不清时不得猜测；在 `original` 中记录可辨读内容，在 `rationale` 中说明辨识缺口。原书明显疑点须保留原式，校正版只能放入独立注记和 `proposed`。
10. 图、表逐项记录编号、标题、所在页、坐标轴／列行含义、图中趋势或表内数值；若图像细节无法可靠读取，明确登记待核。无需把页图嵌入正文。
11. 算法写成有序步骤或伪代码，保留随机变量、参数、停止条件和原书限制；不要引入原书没有的实现结论。
12. 数值例子保留参数值、单位、初值／边界和结论；经验参数不得改写成普适规律。
13. 小结与习题不得省略。习题按原编号完整提取题干、公式和各小问；不主动解答，除非题干本身含解答。
14. 不调用外部网络补写书目信息或生物事实，不把常见教材知识冒充扫描件内容。
15. 不修改源 PDF 或原始页图。图像大于 3 MB 时，先在工作目录生成小于 3 MB 的临时副本再读，不覆盖原图。

## 文末自检

附“提取记录”和“结构化覆盖统计”。统计至少包含：

- `source_file`、`registry`；
- `printed_page_range`、`scan_page_range`、`pdf_index_0_range`；
- `printed_page_count`、`page_marker_count`；
- `numbered_formula_count`、`figure_count`、`table_count`、`exercise_count`、`issue_count`；
- `independent_visual_review` 和 `text_structure_status`。

检查代码块、展示公式和 LaTeX 环境闭合；程序化检查全部 204 个页图是否实际存在、页标是否连续且唯一、正文 issue ID 是否与登记表一一对应。上述检查仍不等于逐字公式、图表和习题的独立视觉核验。
