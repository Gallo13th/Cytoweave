"""Two-stage CLI: forecast before reading the held-out control table."""
import argparse
import json
from pathlib import Path
from cytoweave.panel_backtest import forecast,score,METHODS


def figure(result,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    rs=[r for r in result['rows'] if r['actual_log2fc'] is not None and r['log2fc']['candidate'] is not None]
    if not rs: raise ValueError('No common scorable observations for plot')
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout='constrained'); actual=[r['actual_log2fc'] for r in rs]; pred=[r['log2fc']['candidate'] for r in rs]; low=min(actual+pred); high=max(actual+pred)
    a.scatter(actual,pred,color='#276b82',alpha=.65); a.plot([low,high],[low,high],'k--',lw=1); a.set(xlabel='Observed log2 fold change',ylabel='Candidate log2 fold change',title='Analyte-level predictions (38 h / 24 h)')
    for name,vs in [('observed',actual)]+[(m,[r['log2fc'][m] for r in rs]) for m in METHODS]:
        x=np.sort(vs); b.step(np.r_[x[0],x],np.arange(len(x)+1)/len(x),where='post',label=name)
    b.set(xlabel='Log2 fold change',ylabel='Cumulative fraction of analytes',title=f'Common scorable panel (n={len(rs)})'); b.legend(); fig.savefig(path,dpi=150); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('forecast'); f.add_argument('early',type=Path); f.add_argument('out',type=Path)
    s=sub.add_parser('score'); s.add_argument('locked',type=Path); s.add_argument('late',type=Path); s.add_argument('out',type=Path); s.add_argument('--plot',type=Path)
    a=p.parse_args(); read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    result=forecast(read(a.early)) if a.cmd=='forecast' else score(read(a.locked),read(a.late))
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if a.cmd=='score' and a.plot: figure(result,a.plot)
    print(result['prediction_digest'])
