"""Public 2025 score positions, without retraining or estimating the contest total."""
import csv
from math import isfinite
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2] / 'docs/audit'
METRICS = {'mae':'min','des':'max','pds':'max'}
EPS = 1e-12


def position(value, peers, direction):
    if (direction not in ('min','max') or not len(peers) or not isfinite(value)
            or not all(map(isfinite,peers))):
        raise ValueError('invalid rank inputs')
    sign = 1 if direction == 'max' else -1
    return 1 + sum(sign*(x-value)>EPS for x in peers)


def acceptable(rank_loss, relative_loss, des_gain, pds_gain, *,
               places=3, mae_fraction=.10, min_gain=.01):
    """Illustrative trade-off, not an official scoring rule or significance test."""
    if (places < 0 or mae_fraction < 0 or min_gain <= 0
            or not all(map(isfinite,(rank_loss,relative_loss,des_gain,pds_gain,
                                     places,mae_fraction,min_gain)))):
        raise ValueError('invalid gate')
    return (rank_loss <= places and relative_loss <= mae_fraction+EPS
            and min(des_gain,pds_gain) >= min_gain-EPS)


def table(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def compare(panel, board, scores):
    if not ((panel=='Validation' and len(scores)==50) or (panel=='Test' and len(scores)==100)):
        raise ValueError('incomplete panel')
    if len(set(s['arm'] for s in scores))!=len(scores):
        raise ValueError('duplicate arm')
    if len(board)!=100 or any(r['status']!='compatible' for r in board):
        raise ValueError('wrong board')
    raw = {k:fmean(float(row[k]) for row in scores) for k in METRICS}
    ranks = {}
    columns = {k:[float(row[k]) for row in board] for k in METRICS}
    for k, mode in METRICS.items():
        ranks[k] = position(raw[k],columns[k],mode)
    for row in board:
        base = {k:float(row[k]) for k in METRICS}
        br = {k:position(base[k],columns[k],mode) for k,mode in METRICS.items()}
        if base['mae']<=0:
            raise ValueError('nonpositive MAE baseline')
        cost = ranks['mae']-br['mae']
        loss = raw['mae']/base['mae']-1
        des, pds = (raw[k]-base[k] for k in ['des','pds'])
        yield dict(panel=panel,team=row['team'],model=row['model'],**raw,
                   **{'rank_'+k:v for k,v in ranks.items()},
                   **{'peer_'+k:v for k,v in base.items()},
                   **{'peer_rank_'+k:v for k,v in br.items()},
                   mae_rank_cost=cost,mae_relative_cost=loss,des_gain=des,pds_gain=pds,
                   illustrative_pass=acceptable(cost,loss,des,pds))


def main():
    folder = ROOT/'peers'
    for split,name in [('Validation','validation'),('Test','final')]:
        rows = list(compare(split,table(ROOT/'vcc'/f'25_{name}.tsv'),table(folder/f'{split}.tsv')))
        with (folder/f'{split}-comparison.tsv').open('w',encoding='utf-8') as out:
            writer = csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(split, [rows[0]['rank_'+k] for k in METRICS],
              sum(r['illustrative_pass'] for r in rows),
              sum(r['des_gain']>EPS and r['pds_gain']>EPS for r in rows))


if __name__=='__main__':
    main()
