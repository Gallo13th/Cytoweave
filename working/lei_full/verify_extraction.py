from pathlib import Path
from PIL import Image
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'working/lei_full'
REGISTRY_PATH = ROOT / 'transcription_issues.json'
EXPECTED = {
    '00_front_back.md': list(range(186, 197)),
    'ch01.md': list(range(1, 27)),
    'ch02.md': list(range(27, 44)),
    'ch03a.md': list(range(44, 71)),
    'ch03b.md': list(range(71, 98)),
    'ch04.md': list(range(98, 119)),
    'ch05.md': list(range(119, 141)),
    'ch06.md': list(range(141, 158)),
    'appendix_ab.md': list(range(158, 177)),
    'appendix_c.md': list(range(177, 186)),
}
PAGE_RE = re.compile(
    r'<!-- printed_page: (\d+); scan_page: (\d+); pdf_index_0: (\d+); image: (page-\d{3}\.jpg) -->'
)
FRONT_RE = re.compile(
    r'<!-- front_page: ([^;]+); printed_page: null; scan_page: (\d+); pdf_index_0: (\d+); image: (page-\d{3}\.jpg) -->'
)
REQUIRED_ISSUE_FIELDS = {
    'id', 'source_file', 'printed_page', 'scan_page', 'image', 'location',
    'original', 'proposed', 'rationale', 'verification_method', 'impact',
    'status', 'reviewer',
}

failed = False


def fail(message):
    global failed
    failed = True
    print(message)


def yaml_value(text, key):
    match = re.search(rf'(?m)^{re.escape(key)}:\s*("?)([^\n"]+)\1\s*$', text)
    return match.group(2) if match else None


registry = json.loads(REGISTRY_PATH.read_text())
issues = registry['issues']
ids = [issue['id'] for issue in issues]
if registry['issue_count'] != len(issues) or len(ids) != len(set(ids)):
    fail('Registry issue count or unique IDs mismatch')
verified_ids = {issue['id'] for issue in issues if issue['visual_status'] == 'VERIFIED'}
expected_verified_ids = {'TR-032', 'TR-048', 'TR-049', 'TR-051', 'TR-079', 'TR-081', 'TR-085'}
if verified_ids != expected_verified_ids:
    fail(f'Priority visual review IDs mismatch: {sorted(verified_ids)}')
for issue in issues:
    missing = REQUIRED_ISSUE_FIELDS - set(issue)
    if missing:
        fail(f'{issue.get("id")}: missing fields {sorted(missing)}')
    if issue['scan_page'] != issue['printed_page'] + 8:
        fail(f'{issue["id"]}: printed/scan page mismatch')
    if issue['pdf_index_0'] != issue['scan_page'] - 1:
        fail(f'{issue["id"]}: PDF index mismatch')
    if issue['image'] != f'page-{issue["scan_page"]:03d}.jpg':
        fail(f'{issue["id"]}: image mismatch')
    visual_status = issue['visual_status']
    if visual_status not in {'OPEN', 'VERIFIED'}:
        fail(f'{issue["id"]}: invalid visual review status {visual_status}')
    elif visual_status == 'VERIFIED':
        for key in ('visual_evidence', 'visual_verified_by', 'visual_verified_at'):
            if not issue.get(key):
                fail(f'{issue["id"]}: verified review lacks {key}')
        evidence = issue.get('visual_evidence')
        if not isinstance(evidence, list) or not evidence:
            fail(f'{issue["id"]}: visual_evidence must be a nonempty list')
            continue
        for image in evidence:
            evidence_path = ROOT / 'source/book_pages' / image
            if not re.fullmatch(r'page-\d{3}\.jpg', image) or not evidence_path.is_file():
                fail(f'{issue["id"]}: missing or invalid visual evidence {image}')
        if issue['status'] != 'PARTIAL':
            fail(f'{issue["id"]}: visually checked source doubt must remain PARTIAL')

all_images = []
all_book_pages = []
all_marked_issues = []
for name, pages in EXPECTED.items():
    path = BASE / name
    if not path.exists():
        fail(f'MISSING FILE: {name}')
        continue
    text = path.read_text()
    if '<!-- book-page:' in text or '<!-- front-page:' in text:
        fail(f'{name}: legacy page marker remains')
    record_match = re.search(r'\n(?:---\n\n)?#{1,2} 提取记录\n', text)
    if not record_match:
        fail(f'{name}: extraction record missing')
        continue
    body = text[:record_match.start()]
    record = text[record_match.end():]
    matches = list(PAGE_RE.finditer(text))
    book_pages = [int(match.group(1)) for match in matches]
    images = [match.group(4) for match in matches]
    expected_images = [f'page-{page + 8:03d}.jpg' for page in pages]
    missing_pages = sorted(set(pages) - set(book_pages))
    duplicate_pages = sorted(page for page in set(book_pages) if book_pages.count(page) > 1)
    if missing_pages or duplicate_pages:
        fail(f'{name}: missing book pages={missing_pages}, duplicate={duplicate_pages}')
    if name != '00_front_back.md' and images != expected_images:
        fail(f'{name}: image markers do not match assigned range')
    for match in matches:
        printed, scan, pdf0, image = int(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4)
        if scan != printed + 8 or pdf0 != scan - 1 or image != f'page-{scan:03d}.jpg':
            fail(f'{name}: inconsistent page marker for printed page {printed}')
    if text.count('```') % 2:
        fail(f'{name}: unclosed code fence')
    display_opens = re.findall(r'(?m)^\s*(?:>\s*)?\\\[\s*$', text)
    display_closes = re.findall(r'(?m)^\s*(?:>\s*)?\\\]\s*$', text)
    if len(display_opens) != len(display_closes):
        fail(f'{name}: display math mismatch')
    begins = re.findall(r'\\begin\{([^}]+)\}', text)
    ends = re.findall(r'\\end\{([^}]+)\}', text)
    for env in set(begins + ends):
        if begins.count(env) != ends.count(env):
            fail(f'{name}: environment mismatch: {env}')

    expected_issue_count = sum(issue['source_file'] == f'working/lei_full/{name}' for issue in issues)
    marked_ids = re.findall(r'【待核：(TR-\d+)；', body)
    all_marked_issues.extend(marked_ids)
    if len(marked_ids) != expected_issue_count or len(marked_ids) != len(set(marked_ids)):
        fail(f'{name}: issue marker count or uniqueness mismatch')
    stats_expectations = {
        'printed_page_count': len(matches) + (8 if name == '00_front_back.md' else 0),
        'page_marker_count': len(matches) + (8 if name == '00_front_back.md' else 0),
        'numbered_formula_count': len(set(re.findall(r'\\tag\{(\d+\.\d+)\}', body))) if name != '00_front_back.md' else 0,
        'issue_count': expected_issue_count,
    }
    for key, expected_value in stats_expectations.items():
        actual = yaml_value(record, key)
        if actual is None or int(actual) != expected_value:
            fail(f'{name}: structured statistic {key}={actual}, expected {expected_value}')
    verified_in_part = sum(
        issue['source_file'] == f'working/lei_full/{name}' and issue['visual_status'] == 'VERIFIED'
        for issue in issues
    )
    expected_visual_status = (
        'NOT_COMPLETED' if verified_in_part == 0
        else f'PARTIAL_{verified_in_part}_OF_{expected_issue_count}'
    )
    actual_visual_status = yaml_value(record, 'independent_visual_review')
    if actual_visual_status != expected_visual_status:
        fail(
            f'{name}: visual review status {actual_visual_status}, '
            f'expected {expected_visual_status}'
        )

    all_images.extend(images)
    all_book_pages.extend(book_pages)
    print(f'{name}: {len(text)} chars, {len(book_pages)} book pages, {len(images)} total book-page markers, issues={expected_issue_count}')

front_path = BASE / '00_front_back.md'
if front_path.exists():
    front_text = front_path.read_text()
    front_matches = list(FRONT_RE.finditer(front_text))
    front_images = [match.group(4) for match in front_matches]
    expected_front = [f'page-{i:03d}.jpg' for i in range(1, 9)]
    if front_images != expected_front:
        fail(f'Front matter markers mismatch: {front_images}')
    for match in front_matches:
        scan, pdf0, image = int(match.group(2)), int(match.group(3)), match.group(4)
        if pdf0 != scan - 1 or image != f'page-{scan:03d}.jpg':
            fail(f'Front matter page semantics mismatch: {match.group(0)}')
    all_images.extend(front_images)

if len(all_images) != 204 or set(all_images) != {f'page-{i:03d}.jpg' for i in range(1, 205)}:
    missing = sorted({f'page-{i:03d}.jpg' for i in range(1, 205)} - set(all_images))
    duplicates = sorted(image for image in set(all_images) if all_images.count(image) > 1)
    fail(f'GLOBAL COVERAGE FAILURE: total={len(all_images)}, missing={missing}, duplicates={duplicates}')
if sorted(all_book_pages) != list(range(1, 197)):
    fail('GLOBAL BOOK PAGE FAILURE')
if sorted(all_marked_issues) != sorted(ids):
    fail('Global issue markers do not match registry IDs')

# 程序化验证文件存在、非空且可由图像库解码；这不等于人工视觉核对内容。
for i in range(1, 205):
    image_path = ROOT / 'source/book_pages' / f'page-{i:03d}.jpg'
    if not image_path.is_file() or image_path.stat().st_size == 0:
        fail(f'Missing or empty page image: {image_path}')
        continue
    try:
        with Image.open(image_path) as image:
            image.verify()
    except Exception as exc:
        fail(f'Invalid page image {image_path}: {exc}')
print('204 page images: EXISTS / NONEMPTY / DECODABLE (not independent visual content review).')

for chapter in ('ch01.md', 'ch02.md', 'ch03a.md', 'ch03b.md', 'ch04.md', 'ch05.md', 'ch06.md'):
    path = BASE / chapter
    if path.exists() and chapter != 'ch03a.md' and '习题' not in path.read_text():
        fail(f'{chapter}: missing exercises heading/content')

if failed:
    print('EXTRACTION VERIFICATION: FAIL')
    sys.exit(1)
print(f'EXTRACTION VERIFICATION: PASS — 204 scanned pages, 196 printed pages, {len(issues)} registered issues, structured records and image files checked.')
