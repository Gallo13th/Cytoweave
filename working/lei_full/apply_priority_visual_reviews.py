from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'working/lei_full'
REGISTRY_PATH = ROOT / 'transcription_issues.json'
registry = json.loads(REGISTRY_PATH.read_text())

reviews = {
    'TR-032': ['page-077.jpg'],
    'TR-048': ['page-102.jpg'],
    'TR-049': ['page-107.jpg'],
    'TR-051': ['page-110.jpg', 'page-111.jpg'],
    'TR-079': ['page-183.jpg'],
    'TR-081': ['page-186.jpg'],
    'TR-085': ['page-192.jpg', 'page-193.jpg'],
}
location_overrides = {
    'TR-001': '书页 2 水合成反应文字',
    'TR-032': '表 3.1 与式（3.55）—（3.56）',
    'TR-033': '式（3.56）与随机均值闭合',
    'TR-048': '式（3.104）—（3.106）Jacobian',
    'TR-049': '式（4.3）与端点通量',
    'TR-051': '式（4.14）—（4.15）动态源端',
    'TR-079': '式（2.18）—（2.20）多噪声格式',
    'TR-081': '式（3.2）与 eq2.ode',
    'TR-085': '书页 184—185 run.csh 脚本',
}

for issue in registry['issues']:
    issue_id = issue['id']
    if issue_id in location_overrides:
        old_location = issue['location']
        issue['location'] = location_overrides[issue_id]
        issue['rationale'] = location_overrides[issue_id].rstrip('。：') + '。完整理由与推导保留在主稿对应注记中。'
        path = ROOT / issue['source_file']
        text = path.read_text()
        pattern = re.compile(rf'(【待核：{issue_id}；[^】]*?)location={re.escape(old_location)}；reason={re.escape(old_location)}；')
        replacement = rf'\g<1>location={issue["location"]}；reason={issue["location"]}；'
        text, count = pattern.subn(replacement, text)
        if count != 1:
            raise RuntimeError(f'{issue_id}: location marker update count={count}')
        path.write_text(text)
    if issue_id not in reviews:
        continue
    issue['visual_status'] = 'VERIFIED'
    issue['visual_verified_by'] = 'main_agent_second_pass'
    issue['visual_verified_at'] = '2026-12-03'
    issue['visual_evidence'] = reviews[issue_id]
    issue['status'] = 'PARTIAL'
    reviewers = []
    if issue['reviewer']:
        reviewers.append(issue['reviewer'])
    reviewers.append('main_agent_second_pass_visual')
    issue['reviewer'] = '; '.join(reviewers)
    issue['verification_method'] = (
        '已按 visual_evidence 所列页图完成第二轮直接视觉复核，原式／原码转录与所见一致；'
        '数学一致性或回归检查按 verification_case 执行。原书自身的疑点或适用边界仍未因此关闭。'
    )
    path = ROOT / issue['source_file']
    text = path.read_text()
    marker = re.search(rf'【待核：{issue_id}；[^】]*】', text)
    if not marker:
        raise RuntimeError(f'{issue_id}: marker not found')
    old = marker.group(0)
    new = re.sub(r'status=[^】]+】', 'status=PARTIAL】', old)
    text = text[:marker.start()] + new + text[marker.end():]
    path.write_text(text)

registry['status_semantics']['visual_status.VERIFIED'] = (
    '仅表示 visual_evidence 所列页图已经第二轮直接视觉复核；不表示原书疑点已解决或数学校正版成为出版社勘误。'
)
registry['priority_visual_review_count'] = len(reviews)
REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')

visual_counts = {}
for issue in registry['issues']:
    name = Path(issue['source_file']).name
    if name not in visual_counts:
        visual_counts[name] = [0, 0]
    visual_counts[name][1] += 1
    if issue['visual_status'] == 'VERIFIED':
        visual_counts[name][0] += 1
for name, (verified, total) in visual_counts.items():
    if not verified:
        continue
    path = BASE / name
    text = path.read_text()
    text = text.replace(
        'independent_visual_review: NOT_COMPLETED',
        f'independent_visual_review: PARTIAL_{verified}_OF_{total}',
        1,
    )
    path.write_text(text)

print(f'Applied {len(reviews)} priority visual reviews; source doubts remain open/partial.')
