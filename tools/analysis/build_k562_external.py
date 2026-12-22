"""Run a read-only K562 evidence workbook and render the visible outputs."""

from pathlib import Path
from html import escape
import nbformat as nb
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/k562-external"


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook()
    book.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    book.cells = [
        md(
            """# K562　冻结模型的外部检验

同一组预测能否迁移到另一团队的两小时读数？先看输入与测量口径，再比较误差。独立终点、洗脱实验和原论文中的另一种平台分别计分。"""
        ),
        code(
            """import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib.pyplot as plt
def read(name):
    return pd.read_table(name+'.tsv')
s=read('samples')
g=s.groupby('group')[['new','depth']].sum()
display(g.assign(ratio=g.new/g.depth),s)
display(read('reads').query("GeneName in ['LDHA','LDHB','PKM']"))
a=read('cases')
r=read('scores')
display(r.query("panel=='all'").round(5))"""
        ),
        md(
            """## 01　只换终点，比较同一批预测

左图与中图使用相同的基因、预测值和输入重复，横轴分别是原研究和外部终点。颜色表示基因密度。右图展示目标更换后的误差变化，数值越低越好。"""
        ),
        code(
            """m=a[a.task=='source_matched'].merge(a[a.task=='nasc_matched'],on=['gene','rep'],validate='1:1')
np.testing.assert_array_equal(m.offset_x,m.offset_y)
q=m.groupby('gene')[['target_x','target_y','offset_x']].mean()
fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
for ax,key,title in zip(axes,['target_x','target_y'],['TimeLapse • original','NASC • external']):
    ax.hexbin(q[key],q.offset_x,bins='log',mincnt=1,gridsize=35,cmap='viridis',extent=(0,1,0,1))
    ax.plot([0,1],[0,1],color='#c65934',ls='--')
    ax.set(xlabel='120 min readout',ylabel='Frozen forecast',title=title,xlim=(0,1),ylim=(0,1))
x=r.query("panel=='all' and task in ['source_matched','nasc_matched']").pivot(index='method',columns='task',values='rmse')
x[['source_matched','nasc_matched']].rename(columns={'source_matched':'Original','nasc_matched':'External'}).plot.barh(ax=axes[2],color=['#24686c','#d2774d'])
axes[2].set(xlabel='RMSE',ylabel='',title='Matched genes')
axes[2].legend(frameon=False,loc='upper right',bbox_to_anchor=(1,1.01),fontsize=8)
plt.show()
d=m.target_x-m.target_y
rows=[]
for key in ['last','zero','offset']:
    e=m[key+'_x']-m.target_x
    terms=pd.DataFrame(dict(original=e**2,shift=d**2,cross=2*d*e,external=(e+d)**2)).groupby(m.gene).mean().mean()
    rows.append(dict(method=key,**terms))
display(pd.DataFrame(rows))"""
        ),
        md(
            """## 02　独立洗脱实验与同论文 NanoString

洗脱按总读数减去标记读数后所占比例建模。8 和 12 小时共用早期数据。NanoString 用每个重复自己的零时刻与外源参照物归一。d20、d100 表示分母读数门槛，包含终点深度，属于事后可用性分析。"""
        ),
        code(
            """display(r.pivot(index=['task','panel','genes'],columns='method',values='rmse').round(5))
w=read('wash')
display(w.head(),read('nano'))
for end in [8,12]:
    complete=w[['d1','d2','d4','d'+str(end)]].gt(0).all(axis=1)
    valid=complete & w[['n1','n2','n4']].gt(0).all(axis=1)
    display(pd.DataFrame([dict(hours=end,positive_depth=int(complete.sum()),scored=int(valid.sum()),excluded=int((complete & ~valid).sum()))]))"""
        ),
        md(
            """## 03　可以回查的失败案例

gain 是末值的均方误差减去带截距模型的均方误差。负值代表受损。展示每项实验两端各五个基因，完整基因、重复与分母在页末表格中。"""
        ),
        code(
            """loss=read('gains')
for key in ['nasc120','chase8','chase12','nano']:
    z=loss[loss.task==key].sort_values('gain')
    display(pd.concat([z.head(),z.tail()]))"""
        ),
        md(
            """## 04　来源与原始发布文件

包含预先约定、冻结预测、评分表、原始发布文件和检索记录。样本文件以 GEO 编号标识。未取得外部团队的完整同口径连续标记时序，不能把辅助任务视为原任务通过。"""
        ),
    ]
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(OUT)}}
    )
    import csv

    paths = [
        "../../docs/audit/k562-external" + e
        for e in [
            ".md",
            "-plan.md",
            "-transfer.md",
            "-nano.md",
            "-search.tsv",
            ".sha256",
            "-predictions.sha256",
            "-sources.tsv",
        ]
    ]
    paths += ["../../docs/math/38-k562-external.md", "../k562-kinetics/pulse.tsv"]
    paths += sorted(p.name for p in OUT.glob("*.tsv"))
    with (OUT / "../../docs/audit/k562-external-sources.tsv").open() as f:
        paths += [row["file"] for row in csv.DictReader(f, delimiter="\t")]
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>K-562 冻结预测的外部检验</title><style>body{margin:4% auto;padding:0 5%;max-width:1080px;line-height:1.7;font-family:system-ui;color:#19333c}
    h2{margin-top:48px;border-top:1px solid #b9d8d8;padding-top:20px}
    img{max-width:100%}section{overflow:auto;max-height:390px;margin:20px 0}
    table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
    td,th{border:0;text-align:right;padding:5px 10px}thead{background:#185b63;color:white;position:sticky;top:0}
    tbody tr:nth-child(odd){background:#edf5f5}a{margin:8px;color:#185b63;display:inline-block;overflow-wrap:anywhere}</style><body>"""
    ]
    for cell in book.cells:
        if cell.cell_type == "markdown":
            title, body = cell.source.split("\n\n")
            tag = "h1" if title.startswith("# ") else "h2"
            blocks.append(
                f"<{tag}>{escape(title.lstrip('# '))}</{tag}><p>{escape(body)}</p>"
            )
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "text/html" in data:
                blocks.append("<section>" + data["text/html"] + "</section>")
            if "image/png" in data:
                blocks.append(
                    f'<img alt="{escape(title)}" src="data:image/png;base64,'
                    + data["image/png"]
                    + '">'
                )
    book.cells.append(md(" · ".join(f"[{p}]({p})" for p in paths)))
    nb.write(book, OUT / "study.ipynb")
    blocks.extend(f'<a href="{p}">{p}</a>' for p in ["study.ipynb", *paths])
    (OUT / "index.html").write_text("\n".join(blocks) + "</body></html>")


if __name__ == "__main__":
    build()
