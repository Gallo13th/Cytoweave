"""Offline notebook and standalone tables for local academic use."""
from pathlib import Path
import sys

from bs4 import BeautifulSoup
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
from build_notebooks import notebook, code, markdown
from egfr_view import HEADER, write_view


def example():
    return notebook([
        markdown("""
            # 通路覆盖改变了预测结论吗？
            **探索性分析 · 人类 IFN‑β · B 细胞与 CD14 单核细胞**

            [数学说明](../../docs/math/16-knowledge.md) · [原始评分协议](../../docs/math/14-study-screen.md) · [通路与评分浏览器](tables.html)
            · [源计数](source.tsv.gz) · [目标计数](target.tsv.gz) · [全部预测](cases.tsv.gz)

            ## 1　核对来源与结构
            [Gene Ontology](https://geneontology.org/) · [GO 本体](go-basic.obo) · [人类 GAF](goa_human.gaf.gz) · [KEGG 本地文件](kegg/) · [图结构](graphs.json.gz) · [摘要](snapshot.json)

            GO 为功能注释，保留全部关系，仅沿 is_a 和 part_of 汇总正注释。KEGG 以官方成员表评分，另核对 KGML 图。
            KEGG 数据仅供本地授权研究使用。重建数据表的命令见数学说明。
        """),
        code("""
            from pathlib import Path
            import hashlib, json, gzip
            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import display
            %matplotlib inline
            root = next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"src/cytoweave").exists())
            d = root/"local-data/knowledge"
            def read(key):
                return pd.read_table(d/(key+".tsv"))
            for name, sha in json.loads((d/"snapshot.json").read_text()).items():
                if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
                    raise ValueError(name)
            maps, terms = read("maps"), read("go_terms")
            display(terms.groupby("namespace").size().to_frame("terms"))
            display(maps[["entries","relations","reactions","graph_only","links_only"]].sum().to_frame("total"))
            display(maps[maps.path=="hsa04630"])
        """),
        markdown("""
            ## 2　逐组检查可测成员
            只在开发研究计算均值和收缩权重。按供体和类型等权，比较跨类型均值与分类型均值。
            gain 是前者 MSE 减后者 MSE。wins 表示五人中改善的人数。zero 是零变化的 RMSE。
        """),
        code("""
            expanded = read("expanded")
            original = read("scores")
            view = expanded[expanded.group.isin(original.group)]
            display(view.round(4))
            display(expanded.query("cell=='B'").groupby(expanded.group.str[:3]).measured.agg(
                ["size",lambda s: (s>0).sum()]).rename(columns={"<lambda_0>":"measurable"}))
        """),
        markdown("""
            ## 3　固定同一批预测，只改变评分集合
            左为原 Reactome 面板交集，右为全部共同可测成员。交集为空的 MAPK 不参与配对图。
            负值表示分类型均值失利。不同功能集合可以共享基因。
        """),
        code("""
            tab = original.merge(view,on=["group","cell"],suffixes=("_old","_all")).query("scored>0").copy()
            tab["added"] = tab.measured_all-tab.scored
            tab["gain_added"] = (tab.measured_all*tab.gain_all-tab.scored*tab.gain_old)/tab.added
            display(tab[["group","cell","scored","added","gain_old","gain_added","gain_all"]].round(4))
            fig, axes = plt.subplots(1,2,figsize=(11,3.7),sharex=True,constrained_layout=True)
            for ax,(cell,g) in zip(axes,tab.groupby("cell")):
                g.set_index("group")[["gain_old","gain_all"]].rename(columns={
                    "gain_old":"Intersection","gain_all":"All measured"}).plot.barh(
                    color=["#a85b38","#107577"],ax=ax,width=.75)
                ax.axvline(0,color="black",lw=.7)
                ax.set(title=cell,xlabel="MSE reduction",ylabel="")
            fig.savefig(d/"comparison.png",dpi=150)
            plt.show()
        """),
        markdown("""
            CD14 的 JAK‑STAT 从 22 项交集扩到 158 项，增益由正转负。GO:0034340 的收益也集中于原交集。
            这是同一外部研究内的覆盖敏感性分析，不能据此声称通路调控关系或动力学模型得到验证。

            ## 4　查看任意人类通路的原生关系
            修改下方 pathway 可检查各图。entry1 与 entry2 指向图节点。多成员节点和复合物不展开为所有基因两两作用。
        """),
        code("""
            pathway = "hsa04630"
            with gzip.open(d/"graphs.json.gz","rt") as f:
                graph = json.load(f)[pathway]
            print(graph["pathway"]["title"])
            display(pd.DataFrame(graph["relations"]).head(8))
            display(expanded[expanded.group==pathway].round(4))
        """),
    ])


if __name__ == "__main__":
    out = ROOT/"local-data/knowledge"
    book = example()
    NotebookClient(book, timeout=300, kernel_name="python3").execute(cwd=str(out))
    nbformat.write(book, out/"study.ipynb")
    html, _ = HTMLExporter(exclude_input=True, embed_images=True).from_notebook_node(book)
    page = BeautifulSoup(html,"html.parser")
    for s in page.find_all("script"):
        s.decompose()
    page.title.string = "GO 与 KEGG · 通路覆盖"
    (out/"index.html").write_text(str(page))
    h = HEADER.split("</style>")[0].replace("EGFR · EV2 原始表","GO 与 KEGG")
    h += '</style><a href="index.html">返回报告</a><h2>GO 与 KEGG · 人类功能注释</h2><select'+HEADER.split("<select",1)[1]
    write_view(out, "tables", ["scores","expanded","maps","go_terms","go_edges","overlap","path_members"],
               header=h.replace("P00533_Y1110","hsa04630"))
