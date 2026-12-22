"""Execute an offline workbook and render a self-contained summary with local tables."""

from html import escape
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from paper_support import OUT


def build():
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# 公开预测成绩能支持多大改进？\n\nAhlmann-Eltze 等（2025）与 Miller 等（2026）。以下仅复算论文公开评分。所有方法名沿用源表，增益为相对基线的损失降幅。"
        ),
        code(
            """%matplotlib inline
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
root = Path.cwd().parents[1]
sys.path[:0] = [str(root/'tools/analysis'), str(root/'src')]
from paper_support import run
data = run()
def test_l2(frame):
    return frame[(frame.subset == 'test') & (frame.loss == 'L2')]
panel = test_l2(data['comparison'])
t = test_l2(data['transfer'])
fb = data['fallback'].query("subset == 'test'").set_index('dataset')"""
        ),
        md(
            "## 1　同一批测试记录上，新增信息有多大价值？\n\n只取 test。先在同一扰动内平均不同切分，再对扰动等权。对照为论文训练均值。七种原方法逐条看完答案再挑最低损失，给出该集合的事后上限。迁移方法是用其他数据集扰动表征的线性模型。"
        ),
        code(
            """shared = t[(t.menu=='shared') & (t.method=='mean')].set_index('dataset')
transfer = t[t.method.str.endswith('PertEmb')].set_index('dataset')
chart = pd.DataFrame({'Best fixed (7)': shared.best_fixed,
                      'Hindsight per record (7)': shared.by_record,
                      'Transfer model': transfer.gain}) * 100
chart.index=['Adamson','Replogle K562','Replogle RPE1']
ax=chart.iloc[::-1].plot.barh(figsize=(9,3.7),width=.72,color=['#8798a6','#ca7935','#157566'])
ax.set_xlabel('Reduction in mean L2 distance (%) on matched test records')
ax.set_ylabel('')
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3,frameon=False)
ax.set_xlim(0,17)
ax.spines[['right','top','left']].set_visible(False)
for bars in ax.containers:
    ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
plt.tight_layout()
plt.savefig('transfer.png',dpi=165,bbox_inches='tight')
plt.show()
display(transfer[['method','identities','wins','gain','seed_wins']].round(5))"""
        ),
        md(
            "## 2　缺少迁移结果的身份如何计分？\n\n覆盖率按身份计算。假设未覆盖身份改用训练均值预测，全部身份的改善等于覆盖部分的改善乘以它占基线总损失的比例 loss_share。这是敏感性分析。"
        ),
        code(
            """display(fb.round(5))
assert (fb.gain - transfer.gain * fb.loss_share).abs().max() < 1e-10"""
        ),
        md(
            "## 3　原始 Panel A 全部测试身份\n\n单扰动用训练均值，Norman 组合用加性。macro 为等身份平均 L2。wins 是胜过基线的身份数。by_record 是允许事后逐条挑选现有方法的增益上限。"
        ),
        code(
            """cols=['dataset','method','baseline','macro','gain','wins','identities','by_record']
display(panel[cols].round(5).reset_index(drop=True))"""
        ),
        md(
            "## 4　更换指标与基线\n\nMiller 等补充表 2。按原表箭头比较显示均值。不同指标相关，计数仅用于描述。表中没有逐案例配对差。"
        ),
        code(
            """display(data['metric_counts'].query("method == 'PRESAGE'").reset_index(drop=True))
tab=data['reported']
show=tab[tab.method.isin(['PRESAGE','Additive','Dataset Mean','Tech. Dup.']) & tab.metric.isin(['MSE ↓','WMSE ↓','PDS ↑'])]
display(show.pivot(index=['dataset','method'],columns='metric',values='mean').reset_index())"""
        ),
        md(
            "## 5　技术拆半与噪声\n\n仅对普通 MSE，在独立、无偏、等噪声及相同评价尺度下，用 1 − 技术拆半 MSE / (2 × 基线 MSE) 估计理想均值的相对改善。舍入区间只反映表格精度，不提供概率保证。"
        ),
        code(
            """display(data['room'].query("variance_ratio == 1").round(5).reset_index(drop=True))"""
        ),
        md(
            "## 6　全部公开源表与复算明细\n\n原始文件为论文评分工作簿。查看逐身份、逐切分及 18 项指标请使用下方明细。"
        ),
    ]
    nb.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    ExecutePreprocessor(timeout=240, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(OUT)}}
    )
    links = [
        p.relative_to(OUT).as_posix()
        for p in sorted([*OUT.glob("*.tsv"), *(OUT / "raw").glob("*.xlsx")])
    ]
    blocks = [
        """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>公开预测成绩复核</title><style>
body{margin:4% auto;padding:0 4%;max-width:1080px;font:16px/1.75 system-ui;color:#183445}
h2{border-top:1px solid #ccdce0;padding-top:18px}img{max-width:100%}
section{overflow:auto;margin:16px 0}table{border-collapse:collapse;width:100%;border:0;font-size:14px;font-variant-numeric:tabular-nums}
td,th{border:0;padding:5px 9px;text-align:right}thead{background:#155963;color:white}tbody tr:nth-child(even){background:#eff6f5}
a{color:#11605d;margin-right:14px;display:inline-block}</style><body>"""
    ]
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            title, desc = cell.source.split("\n\n")
            tag = "h1" if title.startswith("# ") else "h2"
            blocks.append(
                f"<{tag}>{escape(title.lstrip('# '))}</{tag}><p>{escape(desc)}</p>"
            )
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                blocks.append(
                    '<img alt="三个面板的误差降幅" src="data:image/png;base64,'
                    + data["image/png"]
                    + '">'
                )
            if "text/html" in data:
                blocks.append("<section>" + data["text/html"] + "</section>")
    nb.cells.append(md(" · ".join(f"[{x}]({x})" for x in links)))
    nbf.write(nb, OUT / "study.ipynb")
    blocks.extend(
        f'<a href="{escape(x)}">{escape(x)}</a>' for x in ["study.ipynb", *links]
    )
    (OUT / "index.html").write_text(
        "\n".join(blocks) + "</body></html>", encoding="utf8"
    )
    print(OUT / "index.html")


if __name__ == "__main__":
    build()
