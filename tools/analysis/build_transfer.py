"""Run the transfer analysis notebook and render its tables and figures offline."""

from pathlib import Path
from html import escape
from base64 import b64decode
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/transfer"


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            """# 跨研究扰动预测能借到多少信息？

单基因操作 · 终点组均值 · 回顾性验证。先看作者逐条分数，再固定测试集改变目标训练量和来源。L2 越低越好，降幅为正表示改善。两套数据复用部分研究，不能累加样本量。"""
        ),
        code(
            """%matplotlib inline
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]/"src"))
from cytoweave.catalog import predict_catalog
def read(name): return pd.read_table(name+'.tsv')
display(read('screens'), read('inventory'), read('parity'))
with np.load('adamson.npz') as f:
    display(pd.DataFrame(f['mean'][:6,:6],index=f['groups'][:6],columns=f['genes'][:6]).round(4))"""
        ),
        md(
            """## 01　复算论文公开测试操作

展示 Adamson 与 Replogle 两项筛选的条件均值样例和完整样本清单。先对相同操作跨种子取平均。七种方法使用论文分数，联合模型另见一个背景的响应。跨背景线性模型仅在共同有分数的操作中比较。RPE1 历史集合据公开身份和验证均值复原。"""
        ),
        code(
            """p=read('paper_summary')
display(p[p.panel.isin(['all','matched'])].pivot(index=['dataset','panel','n'],columns='method',values='l2').round(3))
q=read('paired')
display(q[q.reference.isin(['mean','paper_transfer'])].round(4))"""
        ),
        md(
            """## 02　同一测试集，逐步增加目标实测

每个背景的操作按名字散列，最后两成留出。每块先按行单位化，核岭正则强度只由训练留一误差确定。gene 用其他背景的平均响应逐基因做带截距的线性回归。虚线零点为目标训练均值。selected 仅在三个核模型之间用训练留一误差选择，属于看过结果后的探索。"""
        ),
        code(
            """a=read('atlas_summary').query("panel=='all'")
fig,axs=plt.subplots(1,4,figsize=(12,3.6),sharey=True)
colors=['#ad6329','#6b7280','#087f73','#394ab1']
for ax,(name,t) in zip(axs,a.groupby('context')):
    for color,k in zip(colors,['gene','path','source','joint']):
        s=t[t.method==k]
        ax.plot(s.n,s.gain*100,'o-',label=k,color=color,lw=2)
    ax.axhline(0,ls='--',color='grey',lw=.8)
    ax.set(xscale='log',title=name.upper(),xlabel='Target operations')
    ax.set_xticks([32,128,512],labels=['32','128','512'])
    ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Mean L2 reduction (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=[0,.12,1,1])
plt.show()
display(read('selection').round(4))
display(a.query('n==512').pivot(index='context',columns='method',values='l2').round(3))"""
        ),
        md(
            """## 03　新增研究的边际收益

sister 只使用同论文另一背景，external 只用另一论文的两个背景。右图以已有三来源模型作参照，增加 X-Atlas 两个背景。各柱使用同一批目标测试操作。来源之间覆盖和预测尺度不同。"""
        ),
        code(
            """s=read('stress')
e=read('extra_summary')
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
for ax,t,title in [(axes[0],s,'vs. target mean'),(axes[1],e.query("panel=='all'"),'Adding Orion vs. previous fit')]:
    (t.pivot(index='context',columns='model',values='gain')*100).plot.bar(ax=ax,color=colors,rot=0)
    ax.set(title=title,ylabel='Mean L2 reduction (%)',xlabel='')
    ax.axhline(0,color='#444',lw=.8)
    ax.legend(fontsize=8,frameon=False,ncol=2)
    ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
plt.show()
display(e.round(4))"""
        ),
        md(
            """## 04　从离线参数重放成功和失败

读取包含训练系数及跨核的固定目录，重放每个测试操作的 6,642 维预测。下面按均值与联合模型的 L2 差列出两端各三例。最后展示最大失败案例中预测误差最大的基因，贡献为模型内加法分解。"""
        ),
        code(
            """u=read('atlas_cases').query('n==512').pivot(index=['context','op','sources'],columns='method',values='l2').reset_index()
u['delta']=u.pooled-u.joint
display(u.sort_values('delta').iloc[[0,1,2,-3,-2,-1]].round(3))
display(u.groupby(u.sources.gt(0)).agg({'op':'size','pooled':'mean','joint':'mean','source':'mean','path':'mean'}))
from json import loads
d=Path('replogle_nadig_essential')
m=loads((d/'meta.json').read_text())
ctx,op=u.loc[u.delta.idxmin(),['context','op']]
r=predict_catalog(ctx+'_model.npz',[op],context=ctx,components=True)
i=np.flatnonzero((np.load(d/'ctx_ids.npy')==m['context_to_id'][ctx]) & (np.load(d/'pert_ids.npy')==m['pert_to_id'][op])).item()
obs=np.load(d/'delta_p.npy',mmap_mode='r')[i]
np.testing.assert_equal(r['genes'],m['genes'])
z=pd.DataFrame(dict(measured=obs,predicted=r['response'][0],intercept=r['intercept'],**{k:v[0] for k,v in r['contributions'].items()}),index=r['genes'])
np.testing.assert_allclose(np.linalg.norm(z.measured-z.predicted),u.joint[u.delta.idxmin()])
display(z.loc[(z.measured-z.predicted).abs().nlargest(8).index].round(4))"""
        ),
        md(
            """## 数据与复核

下方链接提供完整处理后细胞矩阵、上游计算的响应、测量掩码、坐标、拆分核查及逐条件成绩。其他背景没有同名操作的测试仅 40 条。尚未验证未知细胞背景、个体轨迹、单细胞分布或平台间独立重复。"""
        ),
    ]
    nb.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    ExecutePreprocessor(timeout=180, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(OUT)}}
    )
    paths = [
        "../../docs/audit/transfer-results.md",
        "../../docs/math/32-transfer.md",
        "../../docs/math/transfer-sources.tsv",
        "6154417.h5ad",
        "7458695.h5ad",
        "7458694.h5ad",
        "../paper-support/records.tsv",
        "../paper-support/matched.tsv",
    ]
    paths += [str(p.relative_to(OUT)) for p in sorted(OUT.glob("*.tsv"))]
    for key in ["replogle_nadig_essential", "x_atlas_orion"]:
        paths.extend(
            key + "/" + s
            for s in [
                "meta.json",
                "ctx_ids.npy",
                "pert_ids.npy",
                "delta_p.npy",
                "tested.npy",
            ]
        )
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>跨研究迁移的收益与限制</title>
    <meta name="viewport" content="width=device-width,initial-scale=1"><style>
    body{font:16px/1.75 system-ui;max-width:1100px;margin:4% auto;padding:0 4%;color:#173646}
    h2{border-top:1px solid #c4dadd;padding-top:24px;margin-top:48px}
    section{overflow:auto;margin:20px 0}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
    td,th{padding:6px 10px;border:0;text-align:right}thead{background:#145865;color:white}tbody tr:nth-child(even){background:#eef5f5}
    img{max-width:100%}a{display:inline-block;margin-right:18px;color:#175e65}</style><body>"""
    ]
    figures = iter(["adaptation", "sources"])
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
