"""Execute the parameter-transfer workbook and render a self-contained report."""

from pathlib import Path
from html import escape
import nbformat as nb
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/parameter-transfer"


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook()
    book.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    book.cells = [
        md(
            """# 参数共享需要哪些证据

前三项复算使用真实数据，最后一项为数学反例。曲线实测图中黑点为观测。误差越低越好，降幅为正表示改善。"""
        ),
        code(
            """%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
import sys
root=Path.cwd().parents[1]
sys.path[:0]=[str(root/'src'),str(root)]
from cytoweave.parameter_transfer import SharedGaussian, factor
def read(name): return pd.read_table(name+'.tsv')
blue,green='#4563a0','#007869'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
"""
        ),
        md(
            """## 1　细胞背景之间的缩放系数

每个目标用另一篇研究的两个细胞背景作来源。目标研究内部两个背景分别拟合截距，比较各自的斜率、合并斜率和两者中点。正值表示合并斜率改善。K562 在三档训练量下都发生负迁移。"""
        ),
        code(
            """display(read('cell_summary').round(5))
cells=read('cell_cases')
assert len(cells)==1093*3*4
display(cells.query('train==512').groupby(['context','model']).slope.mean().unstack().round(4))
s=read('cell_summary')
fig,ax=plt.subplots(figsize=(8,2.9))
for name,q in s.groupby('context'):
    ax.plot(np.arange(3),q.gain_vs_local*100,'o-',label=name.upper())
ax.set_xticks(range(3),labels=[32,128,512])
ax.set(xlabel='Target operations',ylabel='Shared vs local L2 gain (%)')
ax.axhline(0,c='black',ls=':',lw=.8)
ax.legend(frameon=False,ncol=2)
plt.tight_layout()
plt.show()"""
        ),
        md(
            """## 2　哪一个速率参数可以共用

R Puromycin 共 23 行，两个处理状态各一次实验。同时留出两个状态的整个浓度档。V 是测量尺度上的饱和幅度，K 是半饱和浓度。local 表示分组估计，shape 表示共享 K，scale 表示共享 V，pool 表示全部共享。图线连接各自的留出预测，不能当作同一次拟合得到的连续曲线。"""
        ),
        code(
            """display(pd.read_csv('puromycin.csv'),read('curve_summary').round(3))
q=read('curve_cases')
assert len(q)==23*5
fig,axes=plt.subplots(1,2,figsize=(9,3.3),sharey=True)
for ax,(name,a) in zip(axes,q.groupby('state')):
    for k,color in [('local',blue),('shape',green),('pool','#bb7128')]:
        u=a[a.mode_name==k].sort_values('conc')
        ax.plot(u.conc,u.prediction,color=color,label=k)
    ax.scatter(u.conc,u.rate,c='#20272b',s=16)
    ax.set(title=name,xlabel='Substrate (ppm)',xscale='log')
axes[0].set_ylabel('Initial rate (counts/min/min)')
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()"""
        ),
        md(
            """## 3　从已知温度预测整条未见曲线

抗坏血酸氧化的五档温度、两种初始浓度和六个时点。每折同时留出一个温度的两条曲线。每个点是剩余百分比，评分排除已知零时刻。图中同一温度的两组观测都画出。"""
        ),
        code(
            """display(pd.read_csv(root/'docs/math/ascorbate.csv'),read('thermal_summary').round(3))
q=read('thermal_cases')
assert len(q)==60
fig,axes=plt.subplots(1,5,figsize=(11,2.9),sharey=True)
for ax,(temp,a) in zip(axes,q.groupby('celsius')):
    u=a.drop_duplicates('minutes').sort_values('minutes')
    for k,color in [('nearest',blue),('arrhenius',green)]:
        ax.plot(u.minutes,u[k],color=color,label=k)
    ax.scatter(a.minutes,a.remaining,c='#20272b',s=13)
    ax.set(title=f'{temp} °C',xlabel='min',xticks=[0,150,300])
axes[0].set_ylabel('Remaining (%)')
fig.legend(*axes[-1].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.tight_layout(rect=[0,.13,1,1])
plt.show()"""
        ),
        md(
            """## 4　新增观测先改变识别性，随后改变精度

先按温度顺序吸收数据，后验方差使用演示性先验和噪声。下面再用一个抽象偏置例子演示增量、纠错和撤回。只有相对差异被观测时，单项仍无法识别。"""
        ),
        code(
            """display(read('updates').round(4))
s=SharedGaussian([0,0],np.eye(2))
trace=[]
def record(tag):
    trace.append([tag,s.rank,s.estimable([1,0]),*s.mean,s.variance([1,0])])
s.put('pair',*factor(np.eye(2),[10,12],np.eye(2),[[1],[1]]))
record('pair')
s.put('anchor',*factor([[1,0]],[3],[[1]]))
record('add')
s.put('anchor',*factor([[1,0]],[2],[[1]]),replace=True)
record('correct')
s.drop('anchor')
record('withdraw')
np.testing.assert_allclose(trace[0][3:],trace[-1][3:])
display(pd.DataFrame(trace,columns=['operation','rank','first estimable','mean 1','mean 2','variance 1']).round(4))"""
        ),
        md(
            """## 5　平衡相同仍可能有不同的时序

无量纲数学反例。两种解释有相同的半占据水平，响应时间相差十倍。未观察过的分子只有在作用位置、可用量和速率有证据约束后才支持具体时序。"""
        ),
        code(
            """t=np.linspace(0,6,300)
fig,ax=plt.subplots(figsize=(7,2.8))
for tau,color in [(1,blue),(.1,green)]:
    ax.plot(t,.5*(1-np.exp(-t/tau)),color=color,label=f'tau = {tau}')
ax.axhline(.5,color='black',lw=.7,ls=':')
ax.legend(frameon=False)
ax.set(xlabel='Dimensionless time',ylabel='Occupancy')
plt.tight_layout()
plt.show()"""
        ),
    ]
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(OUT)}}
    )
    paths = [
        "../../docs/audit/parameter-transfer.md",
        "../../docs/math/33-parameter-transfer.md",
        "../../docs/math/34-sharing.md",
        "../../docs/math/35-perturbation.md",
        "../../docs/math/ascorbate.csv",
        "puromycin.csv",
        "cell_cases.tsv",
        "curve_cases.tsv",
        "thermal_cases.tsv",
        "updates.tsv",
        "../transfer/replogle_nadig_essential/meta.json",
        "../transfer/replogle_nadig_essential/delta_p.npy",
        "../transfer/replogle_nadig_essential/tested.npy",
        "../transfer/replogle_nadig_essential/ctx_ids.npy",
        "../transfer/replogle_nadig_essential/pert_ids.npy",
    ]
    blocks = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>共享与预测</title><style>body{margin:4% auto;padding:0 5%;max-width:1080px;line-height:1.7;font-family:system-ui;color:#19333c}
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
