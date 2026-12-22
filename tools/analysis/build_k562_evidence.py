"""Run a read-only K562 evidence workbook and render the visible outputs."""

from pathlib import Path
from html import escape
import nbformat as nb
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/k562-evidence"


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook()
    book.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    book.cells = [
        md(
            """# K-562　同一细胞系的多层证据

人类 · CVCL_0004 · 五项数值研究。先查原始文件和出版记录，再做跨研究对齐。空白为缺测或映射失败，数值零保留原意。以下证据来自不同批次，不能组成同一个细胞的状态向量。"""
        ),
        code(
            """%matplotlib inline
import numpy as np,pandas as pd,sqlite3
import matplotlib.pyplot as plt
db=sqlite3.connect('file:audit.sqlite?mode=ro',uri=True)
def table(name):return pd.read_sql_query('SELECT * FROM '+name,db)
display(table('identity'),table('papers')[['pmid','year','title','status','links','use']])
display(table('releases'))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
blue,green,orange='#42628c','#087865','#b6602d'"""
        ),
        md(
            """## 1　足迹和 RNA 是否可比

A 为 GSE180565 空载体，B 为 GSE224662 野生型。A 的两种读出为计数，B 的两张表均标为 TPM。B 的足迹列总量仅约为 RNA 列的百分之一。B 的每列排除 36 条歧义行。跨研究仅比较相对排序。下表 matched 为按两项 RNA 的五分位分层匹配的 2,000 组通路外参照，loo 为每次删除一个基因。"""
        ),
        code(
            """display(table('samples')[['series','gsm','title','condition']])
display(table('qc').drop(columns='file'))
scores=table('agreement')
display(scores.round(4),table('sensitivity').round(4))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
g=table('genes')
keys=['A_RNA','A_RPF','B_RNA','B_RPF']
for ax,mask,title in zip(axes,[(g[keys]>0).all(axis=1),(g[keys]>0).all(axis=1)&(g.glycolysis==1)],['All common positive genes','Glycolysis / gluconeogenesis']):
    d=g[mask]
    x=(d.A_RPF/d.A_RNA).rank(pct=True)
    y=(d.B_RPF/d.B_RNA).rank(pct=True)
    ax.scatter(x,y,s=18 if len(d)<100 else 3,alpha=.8 if len(d)<100 else .16,color=green)
    ax.set(title=f'{title}   n={len(d):,}   r={x.corr(y):.3f}',xlabel='Study A footprint / RNA rank',ylabel='Study B rank')
fig.tight_layout()
plt.show()"""
        ),
        md(
            """## 2　用通路外的基因预测蛋白读出

4,993 个基因用于训练。糖酵解和糖异生中符合相同完整性条件的 33 个基因全部留出。每个模型预测 Sanger DIA 强度。对角虚线表示完美预测。B 的联合模型低估了高强度蛋白，足迹单项的平均绝对误差还略低于联合模型。"""
        ),
        code(
            """display(table('holdout').round(4))
p=table('cases')
fig,(a,b)=plt.subplots(1,2,figsize=(10.2,3.6))
h=table('holdout')
a.barh(h.model,h.rmse,color=[orange]+[blue]*3+[green]*3)
a.set_xlabel('Held-out RMSE')
b.scatter(p.protein_intensity,p.B_both,c=green)
lo,hi=p.protein_intensity.min()-.3,p.protein_intensity.max()+.8
b.plot([lo,hi],[lo,hi],ls=':',c='#48555d')
b.set(xlabel='Measured DIA intensity',ylabel='Predicted intensity',xlim=(lo,hi),ylim=(lo,hi))
for row in p.nlargest(2,'protein_intensity').itertuples():
    b.annotate(row.symbol,(row.protein_intensity,row.B_both),xytext=(-35,7 if row.symbol=='ENO1' else -14),textcoords='offset points')
fig.tight_layout()
plt.show()
display(p.assign(error=p.B_both-p.protein_intensity).sort_values('error').round(3))"""
        ),
        md(
            """## 3　乳酸反应能否拼成一条动力学证据链

KEGG 简图只画乳酸与丙酮酸。完整反应还包括 NAD⁺、NADH 和质子。蛋白信号不能区分活性比例，代谢组的不同代谢物信号不可直接相除。独立 NMR 研究的胞内提取物和培养基要分别读表。"""
        ),
        code(
            """display(table('equations').query("reaction=='R00703'"))
display(table('ldh')[['symbol','gene',*keys,'protein_intensity']])
display(table('metabolites').query("metabolite in ['lactate','NAD','NADP']"))
n=table('nmr')
display(n.groupby('table_id').caption.first().to_frame().style.set_properties(**{'text-align':'left'}))
display(n.pivot(index=['table_id','feature'],columns='condition',values='reported').fillna('—'))
display(table('metabolites'))
db.close()"""
        ),
        md(
            """## 复核原始文件与结论

表格和原始发布文件均可在下方打开。ND 是未检出，横杠表示该表没有该条件。警示记录只作隔离测试。无警示仅表示本次元数据查询未命中，无法证明记录真实。"""
        ),
    ]
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(OUT)}}
    )
    paths = [
        "../../docs/audit/k562-evidence.md",
        "../../docs/math/36-k562.md",
        "../../docs/math/k562-sources.tsv",
        "audit.sqlite",
    ]
    paths += sorted(p.name for p in OUT.glob("*.tsv"))
    paths += sorted(
        "raw/" + p.name
        for p in (OUT / "raw").iterdir()
        if p.is_file() and not p.name.endswith(".partial")
    )
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>K-562 多层证据</title><style>body{margin:4% auto;padding:0 5%;max-width:1080px;line-height:1.7;font-family:system-ui;color:#19333c}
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
