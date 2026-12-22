"""Build the executed offline phase-two report and its notebook."""

from pathlib import Path
from html import escape
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

OUT = Path(__file__).resolve().parents[2] / "local-data/phase2"


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            """# 哪些信号可以跨实验预测？

第二阶段 · 人外周血 IFN‑β、K562 双扰动与 H1 单扰动。跨研究、同人留时长、未见组合、未见操作分开计分。各表的数值只在同一任务和尺度内比较。文末提供原数据和逐项记录。"""
        ),
        code(
            """%matplotlib inline
from pathlib import Path
import sqlite3, numpy as np, pandas as pd
import matplotlib.pyplot as plt
db = sqlite3.connect("file:audit.sqlite?mode=ro", uri=True)
def query(sql):
    return pd.read_sql_query(sql,db)
s=pd.read_table("summary.tsv")
assert db.execute("pragma integrity_check").fetchone()==("ok",)
display(query("select * from arc_split"))
display(query("select cell,arm,count(*) as libraries,sum(n) as cells from cross_units group by cell,arm"))
display(query("select donor,time,gsm,n,raw from time_units order by donor,time"))"""
        ),
        md(
            """## 01　先读原始记录

两个独立研究按相同细胞标签配对。源研究 8 人、目标研究 5 人。第三个研究测量混合 PBMC，仅在原供体留出 12、24、36 小时。下表分别展示源读出、目标原始组计数与预测。完整矩阵保留在文件中。"""
        ),
        code(
            """display(pd.read_table("cross_source.tsv.gz",nrows=4))
display(query("select * from cross_cases where reactome=1 order by donor,cell,gene limit 6"))
display(query("select * from time_cases order by donor,time,gene limit 4"))"""
        ),
        md(
            """## 02　预测精度取决于面板

左图为 6 小时到另一个研究 21 小时的迁移，右图为同一研究的留时长预测。按供体与条件等权，先平均 MSE 再开方。横轴为相对合并均值的 RMSE 降幅，越靠右越好。固定四小时半时的 ODE 放大了响应。"""
        ),
        code(
            """fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
for ax,(study,title) in zip(axes,[("GSE306664","External study"),("GSE226572","Held-out durations")]):
    a=s[s.study==study].pivot(index="model",columns="panel",values="rmse")
    z=(1-a/a.loc["pooled"]).drop("pooled")[["all","jak","reactome"]]*100
    z.columns=["All genes","JAK-STAT","Interferon"]
    z.plot.barh(ax=ax,color=["#253f5d","#b66b29","#087f74"],width=.75,legend=False)
    ax.axvline(0,color="#65737e",lw=.8)
    ax.set(ylabel="",xlabel="RMSE reduction vs pooled mean (%)",title=title)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.18)
axes[0].legend(ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(1.05,1.24))
fig.savefig("transfer.png",dpi=145,bbox_inches="tight")
plt.show()
for study,g in s.groupby("study"):
    display(g[["study","panel","model","rmse","mae","band_accuracy","sign_accuracy","spearman","w1"]].round(4))"""
        ),
        md(
            """## 03　平均改善掩盖哪些失败？

实测绝对变化至少 0.5 时判断方向。七档保留全部基因。常数的秩相关未定义。W1 是逐基因单细胞分布距离的均值，仅测外部干扰素面板。B 与 CD14 相对零变化的结论相反。"""
        ),
        code(
            """b=query("select * from units where study='GSE306664' and panel='reactome'")
t=b.groupby(["cell","model"])[["mse","w1","sign_accuracy","band_accuracy","spearman"]].mean()
display(t.assign(rmse=np.sqrt(t.mse)).drop(columns="mse").round(4))
display(query("select donor,cell,model,baseline,metric,gain from failures where panel='reactome' and model='typed' and metric='w1' order by gain"))
display(query("select * from diagnostics where panel in ('all','reactome') and model in ('typed','last','ode')").round(4))"""
        ),
        md(
            """## 04　K562 双扰动能否由单扰动预测？

用对照均值最高的 1,000 个基因计算 L2 距离。两个单扰动均值之和减对照，作为双扰动预测。对照表反推出需排除一个组合，五次重建均与论文划分一致。每个组合可能跨切分重复出现。"""
        ),
        code(
            """r=query("select * from norman_reproduction")
assert len(r)==310
for m in ["no_change","additive_model"]:
    r[m+"_error"]=(r[m]-r[m+"_reported"]).abs()
display(r.groupby("train").agg(rows=("seed","size"),pairs=("perturbation","nunique"),zero=("no_change","mean"),additive=("additive_model","mean"),max_error_zero=("no_change_error","max"),max_error_add=("additive_model_error","max")))
display(r[r.additive_model>r.no_change].drop_duplicates("perturbation").head(6))"""
        ),
        md(
            """## 05　Arc H1 的 50 个未见操作

2025 全量为 98,927 行实测验证矩阵，抽样版为 13,104 行。对照与训练文件共享。三种预测各用每操作 400 个细胞。2026 将六项指标移用到同一 H1 样本，只验证评分程序。六项本地均分以 H1 对照预测和五次拆半校准，无法与六个新细胞背景的官方成绩比较。"""
        ),
        code(
            """for scope in ("full","sample","H1-replay"):
    d=query("select * from arc_summary where scope='"+scope+"'")
    display(d.pivot(index=["scope","metric"],columns="model",values="value").round(7))
display(query("select metric,count(value) as defined,count(*) as requested from arc where protocol='2026' and model='annotation' group by metric"))
display(query("select model,baseline,from_baseline from normalized_2025 where metric='avg_score' and scope='full'"))
display(query("select model,from_replicate as local_H1_average from local_2026 where metric='avg_score'"))
display(query("select metric,replicate,replicate_sd,n_perturbations_min,n_perturbations_max from h1_anchors"))
for m in ["control","mean","annotation"]:
    def read(t):
        return pd.read_table("arc/2025_"+t+m+"/detail.tsv",index_col="perturbation").sort_index()
    pd.testing.assert_frame_equal(read(""),read("check_"),atol=1e-6,rtol=0)"""
        ),
        md(
            """## 06　把抽样与注释信息分开

对全体训练细胞按操作汇总，用 log₂(1+CPM) 差直接加权。indirect 只去掉目标基因，仍可能含其他直接作用。下表列出通路加权相对均值的最大收益与损失。全基因七档一致率很高，三个模型在此打平。"""
        ),
        code(
            """q=query("select * from arc_panel")
display(q.groupby(["panel","model"])[["mse","mae","band_accuracy","sign_accuracy","spearman"]].mean().round(6))
a=q[q.panel=="all"].pivot(index="perturbation",columns="model",values="mse")
g=a.assign(gain=a.pooled-a.annotation).sort_values("gain")
display(pd.concat([g.head(),g.tail()]))
display(query("select name,type from sqlite_master where type in ('table','view') order by type,name"))
db.close()"""
        ),
        md(
            """## 07　数据与复算入口

原始 H5AD 和 H5 文件较大。完整下载链接指向工作区内文件。数据库含各模型逐单位分数、原文附表、负例视图及诊断。所有事后比例只解释误差，不能带回测试预测。"""
        ),
    ]
    nb.metadata["kernelspec"] = dict(
        name="python3", language="python", display_name="Python 3"
    )
    ExecutePreprocessor(timeout=240, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(OUT)}}
    )
    links = [
        "audit.sqlite",
        "transfer.png",
        "../replicate-study/GSE96583_RAW.tar",
        "../replicate-study/cells.html",
        "../paper-support/index.html",
        "../../docs/math/30-validation.md",
        "../../docs/audit/phase2-results.md",
    ]
    import os

    for pattern in (
        "*.tsv*",
        "arc/*.npz",
        "arc/*.tsv",
        "arc/*tsv.gz",
        "arc/*/local_scores.tsv",
        "arc/h1_local_bundle/manifest.json",
        "arc/*/meta.json",
        "arc/*/detail.tsv",
        "raw/*.h5ad",
        "raw/*.zip",
        "raw/*.csv",
        "raw/time/*.h5",
        "../study-screen/h5/*.h5",
        "../paper-support/raw/*.xlsx",
    ):
        links.extend(os.path.relpath(x, OUT) for x in sorted(OUT.glob(pattern)))
    blocks = [
        """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第二阶段 · 真实数据与预测</title><style>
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
                    '<img alt="跨研究与留时长的误差降幅" src="data:image/png;base64,'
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
