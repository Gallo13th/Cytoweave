from pathlib import Path
from collections import Counter
import json
import re

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / 'transcription_issues.json'
DESIGN_PATH = ROOT / 'AIVC可组装约束系统_数学与函数设计.md'
BOOK_PATH = ROOT / '雷书全书内容提取与精修.md'
REGRESSION_PATH = ROOT / 'working/verify_audit_fixes.py'

registry = json.loads(REGISTRY_PATH.read_text())
issues = registry['issues']
design = DESIGN_PATH.read_text()
book = BOOK_PATH.read_text()
regression_source = REGRESSION_PATH.read_text()
documents = {path.name: path.read_text() for path in ROOT.glob('*.md')}
documents[DESIGN_PATH.name] = design
documents[BOOK_PATH.name] = book

assert len(issues) == registry['issue_count'] == 85
assert registry['aivc_traceability']['issue_coverage'] == 85
assert registry['aivc_traceability']['direct_count'] == 83
assert registry['aivc_traceability']['background_count'] == 2
assert registry['aivc_traceability']['planned_test_count'] == 39
assert '## 10.5 疑点验证用例目录' in design
assert '## 10.6 85 条疑点的双向追溯表' in design

all_planned = []
linkage_counts = Counter()
for number, issue in enumerate(issues, 1):
    issue_id = f'TR-{number:03d}'
    assert issue['id'] == issue_id
    trace = issue.get('aivc_traceability')
    assert trace, f'{issue_id}: missing aivc_traceability'
    linkage_counts[trace['linkage']] += 1
    assert trace['linkage'] in {'DIRECT', 'BACKGROUND'}

    source = trace['source']
    source_anchor = source['anchor']
    assert source == {'document': BOOK_PATH.name, 'anchor': f'tr-{number:03d}'}
    assert book.count(f'<a id="{source_anchor}"></a>') == 1, f'{issue_id}: source anchor missing or duplicated'
    assert re.search(
        rf'<a id="{source_anchor}"></a>\n\n【待核：{issue_id}；', book
    ), f'{issue_id}: source anchor is not attached to its issue marker'
    source_link = f'[{issue_id}]({BOOK_PATH.name}#{source_anchor})'
    assert design.count(source_link) == 1, f'{issue_id}: design backlink missing or duplicated'

    formula = trace['formula_reference']
    if number <= 80:
        assert formula, f'{issue_id}: formula summary link missing'
        formula_path = ROOT / formula['document']
        assert formula_path.is_file(), f'{issue_id}: formula document missing'
        formula_text = documents[formula['document']]
        assert formula_text.count(f'<a id="{formula["anchor"]}"></a>') == 1, f'{issue_id}: formula anchor mismatch'
        assert f'#{formula["anchor"]}' in design, f'{issue_id}: design lacks formula link'
    else:
        assert formula is None, f'{issue_id}: appendix C must not claim coverage in mathematical summaries'

    targets = trace['design_targets']
    assert targets, f'{issue_id}: no design target'
    for target in targets:
        assert target['document'] == DESIGN_PATH.name
        assert design.count(f'<a id="{target["anchor"]}"></a>') == 1, f'{issue_id}: missing design anchor {target["anchor"]}'
        assert f'](#{target["anchor"]})' in design, f'{issue_id}: no crosswalk link to {target["anchor"]}'

    planned = trace['planned_test_ids']
    assert planned and len(planned) == len(set(planned)), f'{issue_id}: planned test IDs missing or duplicated'
    all_planned.extend(planned)
    for test_id in planned:
        assert re.fullmatch(r'PT-[A-Z0-9-]+', test_id), f'{issue_id}: invalid planned test ID'
        anchor = 'pt-' + test_id.lower().removeprefix('pt-')
        assert design.count(f'<a id="{anchor}"></a>`{test_id}`') == 1, f'{issue_id}: test catalog target mismatch'
        test_link = f'[`{test_id}`](#{anchor})'
        assert test_link in design, f'{issue_id}: crosswalk test link missing'

    existing = trace['existing_regression']
    assert existing == issue['verification_case'], f'{issue_id}: existing regression differs from original registry field'
    if existing is not None:
        match = re.fullmatch(r'working/verify_audit_fixes\.py::foundation_checks\[(\d+)\]', existing)
        assert match, f'{issue_id}: unknown regression reference'
        check_number = int(match.group(1))
        assert re.search(rf'(?m)^\s*{check_number}: \(', regression_source), f'{issue_id}: regression case is not defined'
        assert f'FC-{check_number:02d}（已执行）' in design, f'{issue_id}: executed regression is not linked in crosswalk'
    else:
        row_start = design.index(f'| [{issue_id}]({BOOK_PATH.name}#{source_anchor})')
        row_end = design.index('\n', row_start)
        assert 'FC-' not in design[row_start:row_end], f'{issue_id}: null regression falsely displayed as executed'

    visual = trace['visual_review_case']
    assert visual == {'id': f'VR-{issue_id}', 'status': issue['visual_status']}
    assert f'VR-{issue_id}={issue["visual_status"]}' in design

assert linkage_counts == {'DIRECT': 83, 'BACKGROUND': 2}
background_ids = [issue['id'] for issue in issues if issue['aivc_traceability']['linkage'] == 'BACKGROUND']
assert background_ids == ['TR-083', 'TR-085']

planned_catalog = re.findall(r'<a id="pt-[a-z0-9-]+"></a>`(PT-[A-Z0-9-]+)`', design)
assert len(planned_catalog) == len(set(planned_catalog)) == 39
assert set(all_planned) == set(planned_catalog), 'Unused or undefined planned tests remain'
for test_id in set(all_planned):
    anchor = 'pt-' + test_id.lower().removeprefix('pt-')
    expected_references = all_planned.count(test_id)
    actual_references = design.count(f'[`{test_id}`](#{anchor})')
    assert actual_references == expected_references, f'{test_id}: crosswalk reference count mismatch'

# 所有目录项明确为计划状态，避免把链接建设冒充实现或执行。
catalog = design.split('## 10.5 疑点验证用例目录', 1)[1].split('## 10.6 85 条疑点的双向追溯表', 1)[0]
assert catalog.count('| `PLANNED` |') == 39
assert catalog.count('<a id="pt-') == 39

print('AIVC TRACEABILITY: PASS')
print('85 issues: 83 DIRECT + 2 BACKGROUND; 85 source anchors and 85 design backlinks verified.')
print('80 formula-summary links; 5 appendix-C source-only links; all design targets resolve.')
print('39 planned tests cover every issue; existing regressions and visual review states remain distinct.')
