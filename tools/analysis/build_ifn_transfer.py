"""Execute and export the locked cross-study IFN example."""
from pathlib import Path
import sys

import nbformat
from bs4 import BeautifulSoup
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
from build_notebooks import notebook, code, markdown
from egfr_view import HEADER, write_view


def example():
    return notebook([
        markdown("""
            # 细胞类型信息能跨研究改善预测吗？
            **人类 IFN‑β · 6 h → 21 h · 8 位开发供体 → 5 位外部供体**

            [冻结协议](../../docs/math/14-study-screen.md) · [推导](../../docs/math/15-ifn-transfer.md) · [全部计数与预测](tables.html) · [源矩阵](../replicate-study/GSE96583_RAW.tar) · [目标矩阵目录](../study-screen/h5/) · [样本表](../study-screen/matrices.tsv)

            预定主比较是分类型均值对跨类型均值，要求 RMSE 降低至少 10% 且至少 4 位供体改善。
            刺激时长、供体背景、富集方式和平台都变了。此例检验联合迁移。

            ## 1 只用开发集重建预测
            在两平台共有的 17,700 个基因上计算深度。Reactome R-HSA-909733 共同可测 67 项。
            每个供体、类型、条件汇总后计算 log₂(1+CPM)，处理减对照。全平台分母另作敏感性检查。
        """),
        code("""
            from pathlib import Path
            import sys
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import display
            %matplotlib inline
            root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/"src/cytoweave").exists())
            sys.path[:0] = [str(root), str(root/"src")]
            from tools.analysis import ifn_transfer as t
            def read(name):
                return pd.read_table(t.OUT/(name+".tsv"))
            t.freeze()
            display(read("forecast").head())
        """),
        markdown("""
            ## 2 外部检验
            先核对预测摘要，再读取外部矩阵。pooled 为合并均值，typed 为分类型均值，shrink 为收缩，zero 为零变化。
            reduction 是相对 baseline 的 RMSE 降幅，wins 是供体胜数。rho 是各供体类型内 Spearman 的平均，常量预测无定义。
        """),
        code("""
            results = t.evaluate()
            display(results.query("depth=='common' or cell=='all'")[
                ["depth","cell","model","baseline","rmse","reduction","wins","rho","missing"]].round(4))
            units = read("units").query("depth=='common'")
            gain = units.query("model=='typed'").pivot(index="donor", columns="cell", values="gain")
            display(gain.round(4))
        """),
        markdown("""
            ## 3 哪些供体和基因受益？
            图左正值表示分类型均值降低了 MSE。右侧每个点是一项供体与基因组合，虚线是预测与实测相等的位置。
        """),
        code("""
            cases = read("cases").query("depth=='common'").copy()
            fig, axes = plt.subplots(1, 3, figsize=(12,4), constrained_layout=True)
            gain[["B","CD14","all"]].plot.barh(ax=axes[0], color=["#cc633c","#167b79","#475574"])
            axes[0].axvline(0,color="black",lw=.8)
            axes[0].set(xlabel="MSE reduction", title="Typed vs pooled")
            for ax,(cell,group),color in zip(axes[1:],cases.groupby("cell"),["#cc633c","#167b79"]):
                ax.scatter(group.actual,group.typed,s=12,alpha=.52,color=color)
                lim = [cases[["actual","typed"]].min().min()-.3, cases[["actual","typed"]].max().max()+.3]
                ax.plot(lim,lim,"--",color="#667080")
                ax.set(xlim=lim,ylim=lim,title=cell,xlabel="Observed change",ylabel="Typed prediction")
            fig.savefig(t.OUT/"transfer.png",dpi=155)
            plt.show()
            cases["gain"] = (cases.pooled-cases.actual)**2-(cases.typed-cases.actual)**2
            genes = cases.groupby(["gene","cell"]).gain.mean().unstack()
            genes.to_csv(t.OUT/"genes.tsv",sep="\\t")
            display(genes.loc[["SAMHD1","ISG20","ISG15","IFI6"]].round(3))
        """),
        markdown("""
            ## 4 排序和幅度为什么不同？
            将每个供体和类型的基因误差拆成均值偏移、标准差差异、中心化模式差异。三项相加等于 MSE。
            下表为事后解释，未据此调整任何预测。
        """),
        code("""
            display(units.query("cell!='all'").groupby(["cell","model"])[
                ["mse","level","spread","pattern"]].mean().round(4))
        """),
        markdown("""
            **主判据未通过。** 五位供体合计均有改善，RMSE 只下降 2.41%。B 细胞五人均退步，CD14 五人均改善。
            CD14 分类型模型的平均秩相关约 0.776，但其 RMSE 仍高于零变化。单一外部研究不能估计研究间方差。
            [全部基因增益](genes.tsv) · [供体分解](units.tsv) · [逐项预测](cases.tsv)
        """),
    ])


if __name__ == "__main__":
    out = ROOT/"local-data/ifn-transfer"
    out.mkdir(exist_ok=True)
    book = example()
    NotebookClient(book, timeout=300, kernel_name="python3").execute(cwd=str(out))
    nbformat.write(book, out/"study.ipynb")
    html, _ = HTMLExporter(exclude_input=True, embed_images=True).from_notebook_node(book)
    page = BeautifulSoup(html, "html.parser")
    for script in page.find_all("script"):
        script.decompose()
    page.title.string = "IFN‑β 跨研究预测"
    (out/"index.html").write_text(str(page))
    header = HEADER.split("</style>")[0].replace("EGFR · EV2 原始表","IFN‑β · 数据表")
    header += '</style><a href="index.html">返回报告</a><h2>IFN‑β · 来源、目标与全部预测</h2><select'+HEADER.split("<select",1)[1]
    write_view(out, "tables", ["source","target","forecast","cases","units","summary","genes"],
               header=header.replace("P00533_Y1110","SAMHD1"))
