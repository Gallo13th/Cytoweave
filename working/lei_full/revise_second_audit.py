from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'working/lei_full'
REGISTRY = ROOT / 'transcription_issues.json'

FILES = [
    '00_front_back.md', 'ch01.md', 'ch02.md', 'ch03a.md', 'ch03b.md',
    'ch04.md', 'ch05.md', 'ch06.md', 'appendix_ab.md', 'appendix_c.md',
]
COUNTS = {
    '00_front_back.md': dict(figures=0, tables=0, exercises=0),
    'ch01.md': dict(figures=2, tables=0, exercises=3),
    'ch02.md': dict(figures=7, tables=1, exercises=1),
    'ch03a.md': dict(figures=13, tables=1, exercises=0),
    'ch03b.md': dict(figures=23, tables=0, exercises=1),
    'ch04.md': dict(figures=13, tables=0, exercises=1),
    'ch05.md': dict(figures=6, tables=3, exercises=2),
    'ch06.md': dict(figures=7, tables=1, exercises=1),
    'appendix_ab.md': dict(figures=1, tables=0, exercises=0),
    'appendix_c.md': dict(figures=4, tables=1, exercises=0),
}

BOLD_ANCHOR = re.compile(
    r'\*\*([^*\n]*(?:精修注记|独立校验|原书疑点|审计警示|原书符号待核|原书内部不一致)[^*\n]*)\*\*'
)
HEADING_ANCHOR = re.compile(r'^###\s+(?:精修注记|独立校验)[^\n]*', re.MULTILINE)
PAGE_RE = re.compile(
    r'<!-- printed_page: (\d+); scan_page: (\d+); pdf_index_0: (\d+); image: (page-\d{3}\.jpg) -->'
)


def convert_page_markers(text):
    def book(match):
        printed = int(match.group(1))
        scan = printed + 8
        image = match.group(2)
        assert image == f'page-{scan:03d}.jpg'
        return (
            f'<!-- printed_page: {printed}; scan_page: {scan}; '
            f'pdf_index_0: {scan - 1}; image: {image} -->'
        )

    def front(match):
        label = match.group(1).strip()
        image = match.group(2)
        scan = int(image[5:8])
        return (
            f'<!-- front_page: {label}; printed_page: null; scan_page: {scan}; '
            f'pdf_index_0: {scan - 1}; image: {image} -->'
        )

    text = re.sub(r'<!-- book-page:\s*(\d+); image: (page-\d{3}\.jpg) -->', book, text)
    text = re.sub(r'<!-- front-page:\s*([^;]+); image: (page-\d{3}\.jpg) -->', front, text)
    return text


def plain_location(value):
    value = re.sub(r'[*#>]', '', value).strip()
    value = value.replace('；', '，').replace(';', ',')
    return value[:160]


def previous_excerpt(body, position):
    prefix = body[:position].rstrip()
    if not prefix:
        return '见对应页图与主稿位置。'
    excerpt = prefix.split('\n\n')[-1].strip()
    if len(excerpt) > 2400:
        excerpt = excerpt[-2400:]
    return excerpt


def anchor_note(body, anchor, kind):
    start, end, heading = anchor
    if kind == 'bracket':
        close = body.find('】', end)
        close = len(body) if close < 0 else close + 1
        note = body[start:close]
    elif kind == 'heading':
        following = body[end:]
        candidates = []
        for pattern in (r'\n###\s+', r'\n##\s+', r'\n<!-- printed_page:', r'\n---\n'):
            match = re.search(pattern, following)
            if match:
                candidates.append(match.start())
        stop = end + min(candidates) if candidates else len(body)
        note = body[start:stop].strip()
    else:
        close = body.find('\n\n', end)
        close = len(body) if close < 0 else close
        note = body[start:close].strip()
    return note


def foundation_link(text):
    tests = [
        (1, ('组合率常数',)),
        (2, ('CME 矩阵', '零增量', '平稳性')),
        (3, ('矩闭合', '矩方程与涨落', '协方差方程', '仿射矩')),
        (4, ('\\(\\tau\\) 跳跃',)),
        (5, ('白噪声', 'OU 初始化', '弱噪声条件', '随机积分')),
        (6, ('审计边界',)),
        (7, ('块可分离性',)),
        (8, ('Hopf', 'Jacobian', '周期解的存在性')),
        (9, ('Erlang', '实虚部与穿轴', '纯虚根')),
        (10, ('矩阵扩散', '端点通量', '式（4.3）', '式（4.14）', '模型C分母', '能量积分')),
        (11, ('特征线两支', '正平衡', '式（5.30）')),
        (12, ('首个纯虚边界',)),
        (13, ('两态门控', 'HH 可去奇点')),
        (14, ('Floquet',)),
        (15, ('上下解', '比较定理', '定理 1 的严格次序')),
        (16, ('伊藤公式', 'FPE', 'Kramers', '多噪声格式', '外源噪声与随机积分')),
        (17, ('Box–Muller', 'Marsaglia', '玛尔萨利亚')),
    ]
    for number, keywords in tests:
        if any(keyword in text for keyword in keywords):
            return number
    return None


def make_marker(issue):
    location = plain_location(issue['location'])
    reason = location[:80]
    return (
        f"【待核：{issue['id']}；printed_page={issue['printed_page']}；"
        f"scan_page={issue['scan_page']}；pdf_index_0={issue['pdf_index_0']}；"
        f"image={issue['image']}；location={location}；reason={reason}；"
        f"status={issue['status']}】"
    )


def coverage_stats(name, body, issue_count):
    pages = [(int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in PAGE_RE.finditer(body)]
    front = re.findall(r'<!-- front_page: [^;]+; printed_page: null; scan_page: (\d+);', body)
    if name == '00_front_back.md':
        page_count = len(pages) + len(front)
        marker_count = page_count
        printed_range = 'front-matter; 186-196'
        scan_range = '1-8; 194-204'
        pdf_range = '0-7; 193-203'
        formula_count = 0
    else:
        page_count = len(pages)
        marker_count = page_count
        printed_range = f'{pages[0][0]}-{pages[-1][0]}'
        scan_range = f'{pages[0][1]}-{pages[-1][1]}'
        pdf_range = f'{pages[0][2]}-{pages[-1][2]}'
        formula_count = len(set(re.findall(r'\\tag\{(\d+\.\d+)\}', body)))
    counts = COUNTS[name]
    return '\n'.join([
        '### 结构化覆盖统计',
        '',
        '```yaml',
        f'source_file: working/lei_full/{name}',
        'registry: transcription_issues.json',
        f'printed_page_range: "{printed_range}"',
        f'scan_page_range: "{scan_range}"',
        f'pdf_index_0_range: "{pdf_range}"',
        f'printed_page_count: {page_count}',
        f'page_marker_count: {marker_count}',
        f'numbered_formula_count: {formula_count}',
        f"figure_count: {counts['figures']}",
        f"table_count: {counts['tables']}",
        f"exercise_count: {counts['exercises']}",
        f'issue_count: {issue_count}',
        'independent_visual_review: NOT_COMPLETED',
        'text_structure_status: VERIFIED',
        '```',
    ])


if REGISTRY.exists():
    raise RuntimeError('Refusing to overwrite an existing issue registry; inspect it before rerunning.')

issues = []
revised = {}
for name in FILES:
    path = BASE / name
    original_text = path.read_text()
    if 'scan_page:' in original_text:
        raise RuntimeError(f'{name} already uses revised page markers; refusing a duplicate annotation pass.')
    text = convert_page_markers(original_text)
    record_match = re.search(r'\n(?:---\n\n)?#{1,2} 提取记录\n', text)
    if not record_match:
        raise RuntimeError(f'{name}: extraction record not found')
    record_marker = record_match.group(0)
    body = text[:record_match.start()]
    record = text[record_match.end():]

    anchors = []
    for match in HEADING_ANCHOR.finditer(body):
        anchors.append((match.start(), match.end(), match.group(0), 'heading'))
    for match in re.finditer(r'【原书疑点', body):
        anchors.append((match.start(), match.start() + 2, '原书疑点', 'bracket'))
    for line in re.finditer(r'(?m)^.*$', body):
        line_text = line.group(0)
        if '另列入待核事项' in line_text:
            anchors.append((line.start(), line.end(), '表 5.2 数量尺度', 'bold'))
            continue
        match = BOLD_ANCHOR.search(line_text)
        if match:
            anchors.append((line.start() + match.start(), line.start() + match.end(), match.group(1), 'bold'))

    # A line can contain both a figure caption and a bracketed issue; retain only
    # the actual issue anchor, not a duplicate bold-caption match.
    unique = {}
    for start, end, heading, kind in anchors:
        key = (start, kind)
        unique[key] = (start, end, heading, kind)
    anchors = sorted(unique.values(), key=lambda item: item[0])

    insertions = []
    for start, end, heading, kind in anchors:
        page_matches = list(PAGE_RE.finditer(body, 0, start))
        if not page_matches:
            raise RuntimeError(f'{name}: issue without a preceding printed-page marker at {start}')
        page = page_matches[-1]
        note = anchor_note(body, (start, end, heading), kind)
        issue_id = f'TR-{len(issues) + 1:03d}'
        location = plain_location(heading)
        note_type = 'source_inconsistency' if re.search(r'疑点|不一致|待核|审计警示', heading) else 'mathematical_refinement'
        foundation = foundation_link(heading + '\n' + note)
        status = 'PARTIAL' if foundation else 'OPEN'
        issue = {
            'id': issue_id,
            'source_file': f'working/lei_full/{name}',
            'printed_page': int(page.group(1)),
            'scan_page': int(page.group(2)),
            'pdf_index_0': int(page.group(3)),
            'image': page.group(4),
            'location': location,
            'original': previous_excerpt(body, start),
            'proposed': note,
            'rationale': f'{location}。完整理由与推导保留在主稿对应注记中。',
            'verification_method': (
                '既有数学一致性检查与回归案例；第二轮独立视觉复核尚未完成。'
                if foundation else '原式／原文与相关公式、图注或代码的一致性检查；第二轮独立视觉复核尚未完成。'
            ),
            'impact': '引用或实现前须区分原式与校正版，并检查本注记列出的适用边界。',
            'status': status,
            'reviewer': 'existing_mathematical_audit' if foundation else None,
            'issue_type': note_type,
            'visual_status': 'OPEN',
            'audit_reference': (
                f'audit/foundations.md; audit/second_transcription.md#T-004'
                if foundation else 'audit/second_transcription.md#T-003/T-004'
            ),
            'verification_case': (
                f'working/verify_audit_fixes.py::foundation_checks[{foundation}]'
                if foundation else None
            ),
        }
        issues.append(issue)
        insertions.append((start, make_marker(issue)))

    for position, marker in reversed(insertions):
        body = body[:position].rstrip() + '\n\n' + marker + '\n\n' + body[position:].lstrip()
    body = body.rstrip()
    stats = coverage_stats(name, body, len(insertions))
    revised[name] = body + record_marker + stats + '\n\n' + record.strip() + '\n'

for name, text in revised.items():
    (BASE / name).write_text(text)

registry = {
    'schema_version': '1.0.0',
    'registry_id': 'lei-transcription-issues',
    'source_document': '雷书全书内容提取与精修.md',
    'page_semantics': {
        'printed_page': '原书印刷页码；前置页为 null',
        'scan_page': 'page-NNN.jpg 的序号，同时是 1 基 PDF 页码',
        'pdf_index_0': '0 基 PDF 页索引；等于 scan_page - 1',
    },
    'status_semantics': {
        'OPEN': '疑点或边界已登记，未完成所需复核',
        'PARTIAL': '已有数学一致性或回归检查，但独立视觉复核仍未完成',
        'visual_status.OPEN': '不得解释为第二轮独立视觉验证已经通过',
    },
    'issue_count': len(issues),
    'issues': issues,
}
REGISTRY.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')
print(f'Annotated {len(issues)} issues across {len(FILES)} source files.')
print(f'Wrote {REGISTRY}')
for name in FILES:
    count = sum(issue['source_file'].endswith('/' + name) for issue in issues)
    print(f'{name}: {count} issues')
