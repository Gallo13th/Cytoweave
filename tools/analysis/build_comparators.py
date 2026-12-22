"""Execute and render the real-data comparator notebook."""

from pathlib import Path
from html import escape
from base64 import b64decode
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


OUT = Path(__file__).resolve().parents[2] / "local-data/comparators"


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            """# 真实留出数据上的基线对照

2026-12-18 · 同一个实验、同一批留出身份、同一个读出。H1、K562 和外部供体各回答不同问题。表中 gain 为基准损失减当前损失，正值表示改善。胜负按操作、组合或供体统计，不能用细胞数代替。"""
        ),
        code(
            """%matplotlib inline
import sqlite3, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
db=sqlite3.connect("file:comparisons.sqlite?mode=ro",uri=True)
def query(sql): return pd.read_sql_query(sql,db)
def table(task,panel,reference):
    s=query("select * from comparisons")
    keep=(s.task==task)&(s.panel==panel)&(s.reference==reference)
    cols=["model","mean","gain","win","loss","tie","delete_min","delete_max"]
    return s.loc[keep,cols].set_index("model").sort_values("mean")
def panel(tag):
    a=np.load("../phase2/arc/"+tag+"_full.npz")
    return pd.Series(dict(rows=a["n"].sum(),controls=a["n"][a["groups"]=="non-targeting"][0],genes=len(a["genes"]),operations=len(a["groups"])-1),name=tag)
display(pd.concat([panel(s) for s in ("Training","Validation","Test")],axis=1).T)
display(query("select scale,alpha,mean_scale,annotation_scale,no_overlap from frozen"))"""
        ),
        md(
            """## 01　Arc H1 的 100 个新操作

先在 150 个训练操作内留一，估计收缩系数，选择核岭强度。随后冻结预测。均值与中位数按操作等权。nearest 取相似度最高者，annotation 用 GO 生物过程及 KEGG 通路的 Jaccard 加权。以下为组计数 log₂(1+CPM) 差，主损失为全基因 MSE。另列逐操作去掉靶基因的结果。"""
        ),
        code(
            """a=table("H1","all","pooled")
b=table("H1","indirect","pooled")
display(a.round(7))
display(b.round(7))
s=query("select * from arc_scores where panel='all'")
display(s.groupby('model')[['mae','band_accuracy','sign_accuracy','spearman']].mean().round(5))
p=np.load('arc_frozen.npz')
y=np.load('arc_observed.npy')
t=p['targets']
per=s.pivot(index='perturbation',columns='model',values='mse').loc[t]
for m in per:
    np.testing.assert_allclose(per[m],((p[m]-y)**2).mean(1),atol=1e-10)
i=0
top=np.argsort(-np.abs(y[i]))[:8]
display(pd.DataFrame({m:p[m][i,top] for m in per.columns},index=p['genes'][top]).assign(observed=y[i,top]).rename_axis(t[i]).round(4))"""
        ),
        md(
            """## 02　预测与操作身份的匹配

固定每条预测，将它随机分配给其他操作或本身。match_gain 为随机匹配期望 MSE 减真实配对 MSE。p_upper 来自 9,999 次随机打乱，只描述标签可交换时的参照。常量预测不含身份信息。另列事后删去改善最大的三个操作所剩的平均增益，只检查结果是否集中。下图保留全部操作，右图的正值表示优于均值。"""
        ),
        code(
            """display(query("select * from alignment order by match_gain desc").round(7))
gain=(per.pooled-per.annotation).sort_values()
display(pd.concat([gain.head(),gain.tail()]).to_frame("MSE reduction vs pooled").round(6))
sensitivity=[]
for model in ["annotation","scaled_annotation","ridge"]:
    delta=(per.pooled-per[model]).sort_values()
    sensitivity.append(dict(model=model,median_gain=delta.median(),mean_gain=delta.mean(),
                             excluding_best_three=delta.iloc[:-3].mean(),top_three=", ".join(delta.tail(3).index)))
display(pd.DataFrame(sensitivity).round(7))
display(table("H1","all","scaled_mean").round(7))
fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
z=100*a.gain/a.loc["pooled","mean"]
z[::-1].plot.barh(ax=a1,color=np.where(z[::-1]>=0,"#087769","#ac5126"))
a1.set(xlabel="MSE reduction vs pooled (%)",ylabel="",title="All 100 H1 test operations")
a2.bar(np.arange(len(gain)),gain,color=np.where(gain>=0,"#087769","#ac5126"),width=.95)
a2.set(xlabel="Operations sorted by gain",ylabel="MSE reduction",title="Annotation mixture vs pooled")
a1.axvline(0,color="#34505b",lw=.7)
a2.axhline(0,color="#34505b",lw=.7)
for ax in (a1,a2): ax.spines[["top","right"]].set_visible(False)
plt.show()"""
        ),
        md(
            """## 03　独立核对官方均值基线

cell-eval 0.8.2 先归一化每个细胞并取 log1p，再求操作均值。官方默认均值包括对照组。表达均值先截零，raw_mae 记录截零前误差。以下只评价可由组均值计算的两项，MAE 越低越好，L1 判别越高越好。缺少生成分布，不能从均值恢复差异表达得分。"""
        ),
        code(
            """score=table("H1-cell-eval","all","official_mean")
score['L1 discrimination']=query('select * from official_scores').groupby('model').discrimination_score_l1.mean()
score['raw_mae']=query('select * from official_scores').groupby('model').raw_mae.mean()
display(score.rename(columns={'mean':'MAE'}).round(7))"""
        ),
        md(
            """## 04　Norman K562 与七个外部模型

外部模型分数取自 Ahlmann-Eltze 等的原图数据。重算单臂加性及零变化，与逐记录原值核对。每个划分在 62 个训练组合上拟合缩放系数。scaled_disjoint 进一步排除所有共享任一单臂的训练组合。五个划分的 155 条测试记录按 97 种组合等权。"""
        ),
        code(
            """display(query("select * from norman_fits"))
n=table("Norman","top1000","additive_model")
display(n.round(5))
r=query("select * from norman_pairs").set_index("perturbation")
gain=(r.additive_model-r.scaled_additive).sort_values()
display(r.loc[list(gain.head(4).index)+list(gain.tail(4).index),["additive_model","scaled_additive","geneformer","gears","scgpt"]].round(4))
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
n['mean'][::-1].plot.barh(color=["#11756a" if m.startswith("scaled") else "#45617d" for m in n.index[::-1]],ax=ax)
ax.set(xlabel="Mean L2 (lower is better)",title="K562 double perturbations",ylabel="")
lim=max(r.additive_model.max(),r.scaled_additive.max())*1.06
bx.plot([0,lim],[0,lim],color="#8795a0",lw=1)
bx.scatter(r.additive_model,r.scaled_additive,c=np.where(r.scaled_additive<r.additive_model,"#11756a","#ac5126"),s=22,alpha=.8)
bx.set(xlabel="Additive L2",ylabel="Scaled L2",title="One point per test pair",xlim=(0,lim),ylim=(0,lim))
for ax in (ax,bx): ax.spines[["top","right"]].set_visible(False)
plt.show()"""
        ),
        md(
            """## 05　IFN‑β 的外部供体

从 8 位源供体每次留一整人，训练一个跨基因通用的缩放系数。外部 5 人整批评分。先按两个类型等权平均 MSE，再对供体等权，最后开方。原面板以前已分析过。"""
        ),
        code(
            """display(query('select * from ifn_fits'))
d=query('select * from ifn_scores')
display(np.sqrt(d.groupby(['model','panel']).mse.mean().unstack()).round(5))
display(np.sqrt(d[d.panel=='reactome'].groupby(['model','cell']).mse.mean().unstack()).round(5))
display(table("IFN","reactome","pooled").round(5))
display(query("select task,panel,count(*) as losses from failures group by task,panel"))
db.close()"""
        ),
        md(
            """## 原始数据、冻结预测与失败记录

原始 H5AD 文件体积较大，建议用分块读取。SQLite 包含逐操作和组合评分、各对照的增益及失败视图。数学说明与复算脚本见工作区文档。"""
        ),
    ]
    nb.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    ExecutePreprocessor(timeout=180, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(OUT)}}
    )
    paths = [
        "comparisons.sqlite",
        "../../docs/audit/comparators.md",
        "../../docs/math/31-comparators.md",
        "../phase2/index.html",
        "../paper-support/raw/ae1.xlsx",
        "../phase2/raw/norman.h5ad",
        "../phase2/raw/adata_Training.h5ad",
        "../phase2/raw/adata_Test.h5ad",
        "../phase2/raw/pert_counts_Test.csv",
        "../phase2/arc/Test_cells.tsv.gz",
        "../phase2/arc/Test_full.npz",
    ]
    for pattern in ["*.tsv", "*.npz", "*.npy", "*.json"]:
        paths.extend(p.name for p in sorted(OUT.glob(pattern)))
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实留出数据的基线对照</title>
    <meta name="viewport" content="width=device-width,initial-scale=1"><style>
    body{font:16px/1.75 system-ui;max-width:1100px;margin:4% auto;padding:0 4%;color:#173646}
    h2{border-top:1px solid #c4dadd;padding-top:24px;margin-top:48px}
    section{overflow:auto;margin:20px 0}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
    td,th{padding:6px 10px;border:0;text-align:right}thead{background:#145865;color:white}tbody tr:nth-child(even){background:#eef5f5}
    img{max-width:100%}a{display:inline-block;margin-right:18px;color:#175e65}</style><body>"""
    ]
    figures = iter(["H1", "Norman"])
    for cell in nb.cells:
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
                k = next(figures)
                (OUT / (k + ".png")).write_bytes(b64decode(data["image/png"]))
                blocks.append(
                    f'<img alt="{k} 留出比较" src="data:image/png;base64,'
                    + data["image/png"]
                    + '">'
                )
    nb.cells.append(md(" · ".join(f"[{x}]({x})" for x in paths)))
    nbf.write(nb, OUT / "study.ipynb")
    blocks.extend(
        f'<a href="{escape(x)}">{escape(x)}</a>' for x in ["study.ipynb", *paths]
    )
    (OUT / "index.html").write_text("\n".join(blocks) + "</body></html>")


if __name__ == "__main__":
    build()
