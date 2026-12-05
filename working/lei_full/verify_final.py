from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / '雷书全书内容提取与精修.md'
REGISTRY = ROOT / 'transcription_issues.json'
text = PATH.read_text()
registry = json.loads(REGISTRY.read_text())
issues = registry['issues']

page_pattern = re.compile(
    r'<!--\s*(?:printed_page: (\d+)|front_page:([^;]+); printed_page: null); '
    r'scan_page: (\d+); pdf_index_0: (\d+); image: (page-\d{3}\.jpg)\s*-->'
)
markers = list(page_pattern.finditer(text))
assert [int(match.group(3)) for match in markers] == list(range(1, 205)), 'Scan pages are incomplete or out of order'
assert [int(match.group(4)) for match in markers] == list(range(0, 204)), 'PDF indices are incomplete or out of order'
assert [match.group(5) for match in markers] == [f'page-{i:03d}.jpg' for i in range(1, 205)], 'Image markers mismatch'
book_pages = [int(match.group(1)) for match in markers if match.group(1)]
assert book_pages == list(range(1, 197)), 'Printed pages are incomplete or out of order'
front_pages = [match.group(2) for match in markers if match.group(2)]
assert len(front_pages) == 8, 'Front-matter page count is not eight'
assert '<!-- book-page:' not in text and '<!-- front-page:' not in text, 'Legacy page markers remain'

assert text.count('```') % 2 == 0, 'Unclosed code fence'
display_opens = re.findall(r'(?m)^\s*(?:>\s*)?\\\[\s*$', text)
display_closes = re.findall(r'(?m)^\s*(?:>\s*)?\\\]\s*$', text)
assert len(display_opens) == len(display_closes), 'Display-math delimiters do not balance'
begins = re.findall(r'\\begin\{([^}]+)\}', text)
ends = re.findall(r'\\end\{([^}]+)\}', text)
for env in set(begins + ends):
    assert begins.count(env) == ends.count(env), f'Unbalanced LaTeX environment: {env}'

chapter_ranges = {1: 64, 2: 45, 3: 106, 4: 50, 5: 60, 6: 78}
for chapter, last in chapter_ranges.items():
    start_marker = f'# 第 {chapter} 章　'
    start = text.index(start_marker)
    end = text.index(f'# 第 {chapter + 1} 章　', start) if chapter < 6 else text.index('# 附录 A　', start)
    segment = text[start:end]
    tags = [int(value) for value in re.findall(rf'\\tag\{{{chapter}\.(\d+)\}}', segment)]
    missing = sorted(set(range(1, last + 1)) - set(tags))
    assert not missing, f'Chapter {chapter} missing numbered formulas: {missing}'
    assert f'numbered_formula_count: {last}' in segment, f'Chapter {chapter} structured formula count mismatch'
    print(f'第 {chapter} 章：编号公式 1—{last} 完整；结构化计数一致。')

appendix_specs = [
    ('# 附录 A　', '# 附录 B　', 1, 23),
    ('# 附录 B　', '# 附录 C　', 2, 20),
    ('# 附录 C　', '# 后置材料', 3, 6),
]
for start_marker, end_marker, prefix, last in appendix_specs:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    segment = text[start:end]
    tags = [int(value) for value in re.findall(rf'\\tag\{{{prefix}\.(\d+)\}}', segment)]
    missing = sorted(set(range(1, last + 1)) - set(tags))
    assert not missing, f'{start_marker} missing numbered formulas: {missing}'
    print(f'{start_marker}编号公式 1—{last} 完整。')

back = text.split('# 后置材料', 1)[1].split('## 提取记录', 1)[0]
references = [int(value) for value in re.findall(r'(?m)^\[(\d+)\]\s', back)]
assert references == list(range(1, 106)), 'References [1]—[105] are incomplete or out of order'
index = back.split('## 索引', 1)[1]
index_rows = [
    line for line in index.splitlines()
    if line.startswith('|') and '---' not in line and not re.match(r'^\|\s*词条', line)
]
assert len(index_rows) == 147, f'Expected 147 index entries, got {len(index_rows)}'

compact = re.sub(r'<!--.*?-->|\s+', '', text, flags=re.DOTALL)
assert '远远低于由随机模拟得到的结果。' in compact, 'Chapter 3 cross-page sentence is not continuous'
for unwanted in ('本页至此中断', '本分配', '分配范围', '第 3 章后半', '以下为按扫描页'):
    assert unwanted not in text, f'Unpolished editorial wording remains: {unwanted}'

marked_ids = re.findall(r'【待核：(TR-\d+)；', text)
registry_ids = [issue['id'] for issue in issues]
assert registry['issue_count'] == len(issues) == len(registry_ids) == 85
assert marked_ids == registry_ids, 'Final issue markers are not in registry order'
assert len(marked_ids) == len(set(marked_ids)), 'Duplicate issue markers in final document'
verified_ids = {issue['id'] for issue in issues if issue['visual_status'] == 'VERIFIED'}
expected_verified_ids = {'TR-032', 'TR-048', 'TR-049', 'TR-051', 'TR-079', 'TR-081', 'TR-085'}
assert verified_ids == expected_verified_ids, 'Priority visual review IDs mismatch'
open_visual_count = sum(issue['visual_status'] == 'OPEN' for issue in issues)
assert len(verified_ids) == 7 and open_visual_count == 78, 'Visual review totals must be 7 VERIFIED and 78 OPEN'
for issue in issues:
    assert issue['visual_status'] in {'OPEN', 'VERIFIED'}, f'{issue["id"]} has invalid visual review status'
    if issue['visual_status'] == 'VERIFIED':
        assert issue['status'] == 'PARTIAL', f'{issue["id"]} source doubt was incorrectly closed'
        assert issue.get('visual_verified_by') and issue.get('visual_verified_at'), f'{issue["id"]} visual reviewer/date missing'
        evidence = issue.get('visual_evidence')
        assert isinstance(evidence, list) and evidence, f'{issue["id"]} visual evidence missing'
        for image in evidence:
            assert re.fullmatch(r'page-\d{3}\.jpg', image), f'{issue["id"]} invalid evidence image name'
            assert (ROOT / 'source/book_pages' / image).is_file(), f'{issue["id"]} evidence image missing: {image}'
    assert issue['proposed'] in text, f'{issue["id"]} proposed note is not linked to final text'
    assert f"printed_page={issue['printed_page']}" in text, f'{issue["id"]} printed-page link missing'
    assert f"scan_page={issue['scan_page']}" in text, f'{issue["id"]} scan-page link missing'
chapter3_issues = [issue for issue in issues if Path(issue['source_file']).name in {'ch03a.md', 'ch03b.md'}]
chapter3_verified = sum(issue['visual_status'] == 'VERIFIED' for issue in chapter3_issues)
assert len(chapter3_issues) == 27 and chapter3_verified == 2
assert f'independent_visual_review: PARTIAL_{chapter3_verified}_OF_{len(chapter3_issues)}' in text

# 审计报告中误写的第 5、6 章边界和附录 C 页码不得进入修订结果。
assert 'printed_page_range: "119-140"' in text
assert 'printed_page_range: "141-157"' in text
appendix_c_issues = [issue for issue in issues if issue['source_file'].endswith('appendix_c.md')]
assert appendix_c_issues and all(177 <= issue['printed_page'] <= 185 for issue in appendix_c_issues)

print('参考文献：[1]—[105] 连续完整。')
print('索引：147 条。')
print(f'疑点登记：{len(issues)} 条，主稿标记与 JSON 一一对应；视觉复核 {len(verified_ids)} 条 VERIFIED、{open_visual_count} 条 OPEN。')
print(f'FINAL VERIFICATION: PASS — {len(text)} characters; 204 ordered unique page markers; formulas, code fences, references, index, issue links, and chapter seams checked.')
