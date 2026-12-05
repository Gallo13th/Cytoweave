from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'working/lei_full'
OUT = ROOT / '雷书全书内容提取与精修.md'
REGISTRY = ROOT / 'transcription_issues.json'

PAGE_PATTERN = re.compile(
    r'<!--\s*(?:printed_page: \d+|front_page:[^;]+; printed_page: null); '
    r'scan_page: (\d+); pdf_index_0: (\d+); image: (page-\d{3}\.jpg)\s*-->'
)


def read_part(name):
    return (BASE / name).read_text().strip()


def split_record(text):
    marker = '\n---\n\n## 提取记录\n'
    if marker not in text:
        raise RuntimeError('Cannot locate extraction record')
    body, record = text.split(marker, 1)
    return body.rstrip(), record.strip()


def normalize_editorial_wording(text):
    text = text.replace('**分配范围：**', '**来源范围**：')
    text = text.replace('**分配范围**：', '**来源范围**：')
    text = text.replace('- 分配范围：', '- 来源范围：')
    text = text.replace('页图范围与分配范围一致', '页图范围与来源范围一致')
    text = text.replace('分配范围内', '来源范围内')
    return text


registry = json.loads(REGISTRY.read_text())
issues = registry['issues']
assert registry['issue_count'] == len(issues)
verified_count = sum(issue['visual_status'] == 'VERIFIED' for issue in issues)
open_visual_count = sum(issue['visual_status'] == 'OPEN' for issue in issues)
chapter3_issues = [
    issue for issue in issues
    if Path(issue['source_file']).name in {'ch03a.md', 'ch03b.md'}
]
chapter3_verified_count = sum(issue['visual_status'] == 'VERIFIED' for issue in chapter3_issues)
assert verified_count + open_visual_count == len(issues)

front_back = read_part('00_front_back.md')
back_match = None
for pattern in (
    r'^\s*<!--\s*PART:\s*BACK\s*-->\s*$',
    r'^<!-- printed_page: 186; scan_page: 194; pdf_index_0: 193; image: page-194\.jpg -->$',
    r'^#\s+后置材料\s*$',
    r'^#{1,2}\s+参考文献\s*$',
):
    back_match = re.search(pattern, front_back, flags=re.MULTILINE | re.IGNORECASE)
    if back_match:
        break
if not back_match:
    raise RuntimeError('Cannot locate start of back matter in 00_front_back.md')
front = front_back[:back_match.start()].strip()
back = front_back[back_match.start():].strip()
front = front.replace('# 《系统生物学——建模，分析，模拟》前置与后置材料', '# 前置材料', 1)
back = re.sub(r'^\s*<!--\s*PART:\s*BACK\s*-->\s*', '', back, flags=re.IGNORECASE).strip()
if not back.startswith('# 后置材料'):
    back = '# 后置材料\n\n' + back

# 第 3 章由两个连续来源范围组成。合并正文后再统一放置校核记录，
# 避免在跨页句中间插入分工说明或提取记录。
ch03a = read_part('ch03a.md')
ch03a = ch03a.replace(
    '# 第 3 章　基因调控的数学模型（书页 44—70）',
    '# 第 3 章　基因调控的数学模型',
    1,
)
ch03a = ch03a.replace(
    '> 本稿按扫描页完整提取并精修。正文和编号公式保留原书写法；“精修注记／独立校验”另行列出，不冒充原式。本范围在书页 70 的正文句中途结束，未把后续页内容并入。',
    '> 来源范围：印刷书页 44—97。正文和编号公式保留原书写法；“精修注记／独立校验”另行列出，不冒充原式。',
    1,
)
ch03a = ch03a.replace('\n## 第 3 章　基因调控的数学模型\n', '\n', 1)
ch03a = ch03a.replace(
    '图 3.14 本身不在本分配页范围内，此处仅提取书页 70 对它的文字引用。',
    '图 3.14 见书页 71；此处先保留书页 70 对它的文字引用。',
    1,
)
ch03a = ch03a.replace(
    '远远低——**本页至此中断，后续内容见书页 71，不在本稿范围内。**',
    '远远低',
    1,
)
ch03a_body, ch03a_record = split_record(ch03a)
seam_note = '**精修注记：** 式（3.56）含状态与占位率的乘积，不能不加闭合近似就当作离散随机过程的精确均值方程。ODE 与随机模型不一致时，不能用 ODE 均值替代随机稳态；多峰性、切换率和驻留时间须由明确的样本量、状态分类及统计误差支持。上述一般性检查不改变表 3.1 尚需先核清跨块依赖的事实。'
seam_match = re.search(
    r'(?:<a id="tr-\d+"></a>\n\n)?(?:【待核：TR-\d+[^\n]*】\n\n)?' + re.escape(seam_note) + r'\s*$',
    ch03a_body,
)
if not seam_match:
    raise RuntimeError('Cannot locate the chapter 3 seam note and its issue marker')
seam_block = seam_match.group(0).strip()
ch03a_body = ch03a_body[:seam_match.start()].rstrip()

ch03b = read_part('ch03b.md')
ch03b_body, ch03b_record = split_record(ch03b)
page71 = '<!-- printed_page: 71; scan_page: 79; pdf_index_0: 78; image: page-079.jpg -->'
if page71 not in ch03b_body:
    raise RuntimeError('Cannot locate chapter 3 page 71')
ch03b_body = page71 + ch03b_body.split(page71, 1)[1]
ch03b_body = ch03b_body.replace(
    '（承接前页）……于由随机模拟得到的结果。',
    '于由随机模拟得到的结果。',
    1,
)
ch03b_body = ch03b_body.replace(
    '于由随机模拟得到的结果。',
    '于由随机模拟得到的结果。\n\n' + seam_block,
    1,
)
ch03b_body = ch03b_body.replace(page71 + '\n\n于由', page71 + '\n于由', 1)
chapter3_stats = f'''### 全章结构化覆盖统计

```yaml
source_file: [working/lei_full/ch03a.md, working/lei_full/ch03b.md]
registry: transcription_issues.json
printed_page_range: "44-97"
scan_page_range: "52-105"
pdf_index_0_range: "51-104"
printed_page_count: 54
page_marker_count: 54
numbered_formula_count: 106
figure_count: 36
table_count: 1
exercise_count: 1
issue_count: {len(chapter3_issues)}
independent_visual_review: PARTIAL_{chapter3_verified_count}_OF_{len(chapter3_issues)}
text_structure_status: VERIFIED
```
'''
chapter3 = (
    ch03a_body
    + '\n'
    + ch03b_body
    + '\n\n---\n\n## 提取记录\n\n'
    + chapter3_stats
    + '\n### 书页 44—70\n\n'
    + ch03a_record
    + '\n\n### 书页 71—97\n\n'
    + ch03b_record
)

appendix_ab = read_part('appendix_ab.md')
appendix_ab = appendix_ab.replace(
    '# 附录 A/B 完整提取与精修\n\n> 本文件按扫描页提取附录 A“常微分方程”和附录 B“随机微分方程”。原书公式、定理、证明、图和算法先行保留；数学校正与审计意见统一置于“精修注记／独立校验”，不冒充原文。式号沿用原书编号。\n\n# 附录 A　常微分方程',
    '# 附录 A　常微分方程\n\n> 来源说明：本部分按扫描页提取附录 A“常微分方程”和附录 B“随机微分方程”。原书公式、定理、证明、图和算法先行保留；数学校正与审计意见统一置于“精修注记／独立校验”，不冒充原文。式号沿用原书编号。',
    1,
)

appendix_c = read_part('appendix_c.md')
appendix_c = appendix_c.replace(
    '以下为按扫描页整理的完整提取稿。所有软件环境、安装方式、界面和操作命令均作为原书的历史说明保留，不表示其在当前系统或当前版本中仍然可用。\n\n<!-- book-page: 177; image: page-185.jpg -->\n\n# 附录 C　XPPAUT 软件使用介绍',
    '# 附录 C　XPPAUT 软件使用介绍\n\n> 来源说明：所有软件环境、安装方式、界面和操作命令均作为原书的历史说明保留，不表示其在当前系统或当前版本中仍然可用。\n\n<!-- book-page: 177; image: page-185.jpg -->',
    1,
)
# 兼容已经采用三字段页标的来源稿。
appendix_c = appendix_c.replace(
    '以下为按扫描页整理的完整提取稿。所有软件环境、安装方式、界面和操作命令均作为原书的历史说明保留，不表示其在当前系统或当前版本中仍然可用。\n\n<!-- printed_page: 177; scan_page: 185; pdf_index_0: 184; image: page-185.jpg -->\n\n# 附录 C　XPPAUT 软件使用介绍',
    '# 附录 C　XPPAUT 软件使用介绍\n\n> 来源说明：所有软件环境、安装方式、界面和操作命令均作为原书的历史说明保留，不表示其在当前系统或当前版本中仍然可用。\n\n<!-- printed_page: 177; scan_page: 185; pdf_index_0: 184; image: page-185.jpg -->',
    1,
)

parts = [
    read_part('ch01.md'),
    read_part('ch02.md'),
    chapter3,
    read_part('ch04.md'),
    read_part('ch05.md'),
    read_part('ch06.md'),
    appendix_ab,
    appendix_c,
]

header = f'''# 《系统生物学：建模、分析、模拟》全书内容提取与精修

> 来源：用户提供的 `source/textbook.pdf` 扫描件，共 204 页；原始 PDF 无可用文本层。
>
> 覆盖：内容提要、前言、目录，第 1—6 章，附录 A—C，参考文献和索引。正文及后置材料对应印刷书页 1—196。
>
> 编辑原则：保留原书章节顺序、式号、图表、算法、数值例和习题；以“精修注记／独立校验”区分后续数学核对。精修内容不冒充原书原文，也不视为出版社正式勘误。
>
> 疑点登记：共 {len(issues)} 条，唯一登记文件为 `transcription_issues.json`。正文以 `【待核：TR-NNN；…】` 给出机器可检索标记；`original`、`proposed`、`rationale`、`verification_method`、`impact`、`status` 和 `reviewer` 等字段见登记表。第二轮直接视觉复核为 {verified_count} 条 `VERIFIED`、其余 {open_visual_count} 条 `OPEN`；`VERIFIED` 只确认证据页图与转录所见一致，`PARTIAL` 只表示部分复核已完成，二者均不表示原书疑点已解决。
>
> 页码字段：`printed_page` 为原书印刷页码，`scan_page` 为页图及 1 基 PDF 页序号，`pdf_index_0` 为 0 基 PDF 索引。正文满足 `scan_page = printed_page + 8`、`pdf_index_0 = scan_page - 1`；前置 8 页的 `printed_page = null`。
>
> 页码边界：印刷书页 1—196 连续。第 5 章末页 140 接第 6 章首页 141，第 6 章末页 157 接附录 A 首页 158，均为正常章节交界，不应误判为缺页。
>
> 书目边界：扫描件不含封面、书名页和版权页，版次、出版社、出版年及 ISBN 未由该文件核实。PDF 创建时间不作为出版日期；作者姓名用字差异不在本稿中擅自定版。

---

'''

document = header + front + '\n\n---\n\n' + '\n\n---\n\n'.join(parts) + '\n\n---\n\n' + back + '\n'
document = normalize_editorial_wording(document)
document = document.replace('# 第4章　', '# 第 4 章　')
document = document.replace('# 第5章　', '# 第 5 章　')
document = re.sub(r'^## §\s+', '## §', document, flags=re.MULTILINE)
OUT.write_text(document)

markers = list(PAGE_PATTERN.finditer(document))
expected = list(range(1, 205))
assert [int(match.group(1)) for match in markers] == expected, 'Final scan-page markers are missing, duplicated, or out of order'
assert [int(match.group(2)) for match in markers] == list(range(0, 204)), 'Final 0-based PDF indices mismatch'
assert [match.group(3) for match in markers] == [f'page-{i:03d}.jpg' for i in expected], 'Final image markers mismatch'
assert document.count('```') % 2 == 0, 'Unclosed code fence'
display_opens = re.findall(r'(?m)^\s*(?:>\s*)?\\\[\s*$', document)
display_closes = re.findall(r'(?m)^\s*(?:>\s*)?\\\]\s*$', document)
assert len(display_opens) == len(display_closes), 'Display math mismatch'
assert '本页至此中断' not in document, 'Unpolished chapter 3 page break'
assert '第 3 章后半' not in document, 'Unmerged chapter 3 heading'
assert '远远低于由随机模拟得到的结果。' in re.sub(r'<!--.*?-->|\s+', '', document, flags=re.DOTALL), 'Chapter 3 cross-page sentence was not restored'
for issue in issues:
    token = f"【待核：{issue['id']}；"
    assert document.count(token) == 1, f'{issue["id"]} is missing or duplicated in final document'
print(f'Wrote {OUT}')
print(f'{len(document)} characters, 204 unique ordered page markers, {len(issues)} linked issues.')
