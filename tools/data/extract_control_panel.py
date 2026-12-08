"""Split the pinned S2 workbook into disjoint early and late control projections."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SOURCE = '3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5'


def extract(source, out):
    from openpyxl import load_workbook
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError('Unexpected S2 workbook bytes')
    wb = load_workbook(source, read_only=True, data_only=True)
    try:
        rows = iter(wb['S2 Data'].values)
        labels, conditions = next(rows), next(rows)
        cols = {t: [labels.index(f'dsGFP_{t}h_Rep {i}') for i in (1, 2, 3)] for t in (6, 24, 38)}
        if any(conditions[i] != 'dsGFP' for ids in cols.values() for i in ids):
            raise ValueError('Control label mismatch')
        early, late = [], {}
        for n, row in enumerate(rows, 3):
            key = f'S2:{n}'; record = {'id':key,'name':row[0],'level':row[1]}
            if row[1] == 'Level 1 ID' and row[0]:
                def values(t):
                    return [v if isinstance(v,(float,int)) and math.isfinite(v) else None for v in (row[i] for i in cols[t])]
                record.update(six=values(6), day=values(24)); late[key] = values(38)
            early.append(record)
    finally:
        wb.close()
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [('early',early),('late',late)]:
        (out/f'{name}.json').write_text(json.dumps({'source':SOURCE,'rows':obj}, ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('workbook',type=Path); p.add_argument('out',type=Path); a=p.parse_args(); extract(a.workbook,a.out)
