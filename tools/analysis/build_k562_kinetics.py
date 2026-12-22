"""Run a read-only K562 evidence workbook and render the visible outputs."""

from pathlib import Path
from html import escape
import nbformat as nb
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/k562-kinetics"


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook()
    book.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    book.cells = [
        md(
            """# K-562　早期观测能预测多远

真实人细胞研究。原始发布文件及指纹见页末。RNA 比例是作者处理后的均值，五个区室各两个重复。计数、蛋白强度和同位素比例保持各自单位。空白表示缺失，所有评分均按基因等权。"""
        ),
        code(
            """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
def read(name):
    return pd.read_table(name+'.tsv')
display(read('papers'),read('controls'))
cov=read('coverage')
display(cov.sum(numeric_only=True),cov)
focus=set(cov.gene)
p=read('pulse')
display(p.groupby(['compartment','rep'])[['f0','f15','f30','f60','f120']].count())
with pd.option_context('display.max_rows',None):
    display(p[p.gene.isin(focus)].sort_values(['symbol','compartment','rep']))"""
        ),
        md(
            """## 01　对齐三个研究

A 为空载体，B 为 WT，C 为 sgGal4 初始时点。先看相同基因上的秩相关，再用通路外训练的回归预测独立蛋白强度。RPF 与 RNA 之比只作读数。"""
        ),
        code(
            """r=read('ranks').query("day==0")
display(r.pivot(index=['panel','pair','n'],columns='feature',values='rho').round(3))
display(read('protein_scores'),read('protein_cases'))"""
        ),
        md(
            """## 02　前 60 分钟预测 120 分钟

same 用本重复的终点，other 用另一重复。原定主模型 first_order 固定零起点。late 和 offset 为查看主结果后增加的诊断。虚线表示预测区间，空心点表示带截距预测，黑叉是零截距预测。三个例子分别展现乳酸相关基因、带截距获益最大和受损最大的基因。"""
        ),
        code(
            """display(read('scores'))
c=read('cases').query("target=='same'")
fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
for ax,g in zip(axes,['LDHA','MINPP1','ACSS1']):
    for row,color in zip(c[c.symbol==g].itertuples(),['#166a78','#c05d2c']):
        ax.plot([0,15,30,60],[row.f0,row.f15,row.f30,row.f60],'o-',color=color,label=f'Rep {row.rep}')
        ax.plot([60,120],[row.f60,row.offset],'--',color=color)
        ax.scatter(120,row.offset,facecolors='none',edgecolors=color,s=95)
        ax.scatter(120,row.f120,color=color,s=22)
        ax.scatter(120,row.first_order,color='black',marker='x')
    ax.set(title=g,xlabel='Minutes',xticks=[0,30,60,120],xlim=(-4,130))
axes[0].set_ylabel('New RNA fraction')
axes[0].legend(frameon=False)
plt.show()
display(read('losses').query("target=='same'").sort_values('offset_gain'))"""
        ),
        md(
            """## 03　通路外复核和更强的基线

第一表只看早期读数，按基因平均两个重复的损失。正的 mse_gain 表示优于沿用第 60 分钟读数。第二表允许读取其他基因的终点，通路外按基因五折，通路整体留出。两种信息条件必须分开解读。"""
        ),
        code(
            """e=read('evaluation')
display(e.query("background=='all'").round(5))
display(read('calibration_scores').round(5))
display(e.query("target=='same' and background!='all' and method in ['first_order','offset','persistence']").round(5))
display(read('replicates').groupby('panel').difference.agg(['size',lambda x: np.sqrt((x*x).mean()/2)]).rename(columns={'<lambda_0>':'paired_scale'}))"""
        ),
        md(
            """## 04　把误差分成两项

只取两个重复都完整的基因。第一项是每个基因两个残差的平均值平方，第二项是残差差值平方的四分之一。两者恰好加成 MSE。第二项同时含有预测的不稳定性与观测变化。"""
        ),
        code(
            """a=read('additional').query("target=='same'")
rows=[]
for panel,sub in a.groupby('panel'):
    p=sub.pivot(index='gene',columns='rep',values=['f120','offset','first_order','persistence']).dropna()
    for method in ['persistence','first_order','offset']:
        err=p[method]-p.f120
        common=(err.mean(axis=1)**2).mean()
        contrast=((err[1]-err[2])**2).mean()/4
        mse=(err.to_numpy()**2).mean()
        np.testing.assert_allclose(common+contrast,mse)
        rows.append(dict(panel=panel,genes=len(p),method=method,common=common,contrast=contrast,mse=mse))
display(pd.DataFrame(rows))"""
        ),
        md(
            """## 05　区室动力学与乳酸示踪

作者全时程半衰期以分钟计，只做事后核查。低氧表达和示踪来自另两项研究。乳酸标记率差值以百分点计，无法直接给出乳酸脱氢酶净通量。"""
        ),
        code(
            """h=read('hypoxia')
display(h.reason.value_counts().to_frame(),h[h.gene.isin(focus)],read('lactate'))
a=read('rates')
with pd.option_context('display.max_rows',None):
    display(a[a.gene.isin(focus)].sort_values(['symbol','rep']))"""
        ),
        md(
            """## 06　追溯与复算

包含完整 TSV、数据库、来源指纹和本地发布文件。状态未发现标记只说明当时检索未命中。跨实验没有样本配对，不可将不同条件拼成同一细胞的时间序列。"""
        ),
    ]
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(OUT)}}
    )
    import csv

    pins = "../../docs/math/k562-kinetics-sources.tsv"
    paths = [
        "../../docs/audit/k562-kinetics.md",
        "../../docs/math/37-k562-kinetics.md",
        pins,
        "audit.sqlite",
    ]
    paths += sorted(p.name for p in OUT.glob("*.tsv"))
    with (OUT / pins).open() as stream:
        paths += [row["file"] for row in csv.DictReader(stream, delimiter="\t")]
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>K-562 早期观测能预测多远</title><style>body{margin:4% auto;padding:0 5%;max-width:1080px;line-height:1.7;font-family:system-ui;color:#19333c}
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
