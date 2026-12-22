"""Execute the report in the output directory on the data host."""

import argparse
from pathlib import Path
import nbformat as nb
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter


def build(work):
    out = work.resolve() / "output"
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    book = nb.v4.new_notebook()
    book.cells = [
        md(
            """# K562　校准能迁移多少？

仅用 50 μM 两小时组训练，从其他基因学习映射。先比较同样信息下的末值，再讨论动力学优势。每个基因先平均源重复预测，再按基因等权评分。"""
        ),
        code(
            """import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
def read(name):
    return pd.read_table(name+'.tsv')
s=read('scores')
c=read('cases')
display(read('groups'),pd.crosstab(read('samples').group,read('samples').day))
display(read('params').query("fold==-1 and method=='offset'"))"""
        ),
        md(
            """## 跨条件预测

raw 为未校准。frozen 只用参考组，local 额外看本条件其他训练基因的终点。KI 为单独团队的两点外推压力测试，对照异常，不作效率锚点。"""
        ),
        code(
            """z=s.query("panel=='all'").pivot(index=['group','mode'],columns='method',values='rmse')
display(z.round(5))
fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
a=z.xs('frozen',level=1)[['mean','last','offset']].copy()
a['raw offset']=z.xs('raw',level=1).offset
a.plot.barh(ax=ax,color=['#b5c3c6','#25867b','#243e62','#c67652'])
ax.set(xlabel='RMSE',ylabel='Dose (uM) and time (min)')
ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1))
plt.show()
display(s.query("mode=='frozen' and panel!='all'").pivot(index=['panel','group','genes'],columns='method',values='rmse').round(5))"""
        ),
        md(
            """## 同日观测能否精确落在一阶曲线上

先检验点估计。再在所有细胞均检出的子集内对整列细胞重采样。两项分析的面板不同，百分位区间反映给定批次下的波动。"""
        ),
        code(
            """display(read('anchor_summary'))
a=read('anchor_cases')
display(a.query("gene=='ENSG00000134333'"))
boot=read('anchor_draws')
display(boot.head(1),boot.iloc[1:].quantile([.025,.975]))
fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
z=a[a.floor>=100]
axes[0].hexbin(z.a-z.q,z.b-z.q,mincnt=1,bins='log',cmap='viridis',gridsize=40)
for k in [1,1.5]:
    axes[0].plot([0,1/k],[0,1],ls='--',lw=1,color='#bc572b')
axes[0].set(xlabel='2 h minus control',ylabel='3 h minus control')
axes[1].hist(boot.gap.iloc[1:],bins=30,color='#25867b')
axes[1].axvline(0,color='black',ls='--')
axes[1].set(xlabel='Mean excess over upper slope',ylabel='Cell resamples')
plt.show()"""
        ),
        md(
            """## 失败案例和追溯

负增益表示带截距预测输给校准过的末值。完整读数和样本索引保存在远端。"""
        ),
        code(
            """for group in ['100_120','200_120']:
    d=c[(c.group==group)&(c['mode']=='frozen')].copy()
    d['gain']=(d['last']-d.target)**2-(d.offset-d.target)**2
    display(pd.concat([d.nsmallest(5,'gain'),d.nlargest(5,'gain')]))
display(read('samples').head(),read('ki').groupby('group')[['depth','read','diff']].sum())"""
        ),
    ]
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(out)}}
    )
    nb.write(book, out / "study.ipynb")
    exporter = HTMLExporter(template_name="lab", exclude_input=True)
    (out / "index.html").write_text(exporter.from_notebook_node(book)[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    build(cli.parse_args().work)
