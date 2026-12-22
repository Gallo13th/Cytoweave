"""Execute the offline JAK-STAT structural ablation and export a local report."""
from pathlib import Path
import sys

import nbformat
from bs4 import BeautifulSoup
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tools"))
from build_notebooks import notebook, code, markdown


def example():
    return notebook([
        markdown("""
            # JAK‑STAT 表达关系能改善跨研究预测吗？
            **探索性验证 · 8 名开发供体 → 5 名外部供体 · B 与 CD14**

            [数学推导](../../docs/math/17-jak.md) · [原始矩阵与观测](../ifn-transfer/index.html) · [源计数](../knowledge/source.tsv.gz) · [目标计数](../knowledge/target.tsv.gz) · [原图](../knowledge/kegg/get_hsa04630_kgml)

            只取 KGML 中明确标注 expression 的 GErel。9 个上游节点各自指向相同的 11 个下游节点。
            展开并去重后有 18 个共同可测基因。检验它们的转录响应是否适合向组内均值收缩。
            图中蛋白活性未知，未使用转录量替代激酶活性。
        """),
        code("""
            from pathlib import Path
            import sys
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import display
            %matplotlib inline
            root = next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"src/cytoweave").exists())
            sys.path[:0] = [str(root/"src"), str(root/"tools/analysis")]
            import jak_transfer as j
            s = j.run()
            cv = pd.read_table(j.OUT/"cv.tsv")
            display(cv[cv.model=="graph"])
        """),
        markdown("""
            **模型对照**　typed 为源研究分类型均值，pooled 合并两类，zero 为零变化。graph 只收缩 18 个靶基因，all 收缩全部 158 个基因。
            每个候选独立留出开发供体选权重，外部响应只用于评分。此前已查看外部结果，此分析不能作为新盲测。
            [全部预测](forecast.tsv) · [交叉验证](cv.tsv) · [逐项对照](cases.tsv) · [供体和总体评分](scores.tsv)
        """),
        code("""
            main = s[~s.model.str.startswith("random")]
            display(main.pivot(index=["group","cell"],columns="model",values="rmse").round(4))
            whole = s.query("group=='pathway' and cell=='both'").set_index("model")
            sim = whole.loc[whole.index.str.startswith("random"),"rmse"]
            print("Random groups at least as good:", (sim<=whole.loc["graph","rmse"]).sum(), "/", len(sim))
            fig, ax = plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
            tab = main.query("group=='pathway' and cell!='both'").pivot(index="model",columns="cell",values="rmse")
            tab.plot.barh(ax=ax[0], color=["#267976","#af6632"])
            ax[0].set(xlabel="External RMSE",title="All 158 measured genes",ylabel="")
            sim.plot.hist(bins=18,ax=ax[1],color="#7192a0")
            ax[1].axvline(whole.loc["graph","rmse"],color="#aa4125",lw=2,label="GErel")
            ax[1].set(xlabel="External RMSE",title="200 random target sets",ylabel="Count")
            ax[1].legend()
            fig.savefig(j.OUT/"comparison.png",dpi=150)
            plt.show()
        """),
        markdown("""
            真实靶基因分组略好于不收缩。普通全体收缩、合并均值、零变化都优于该图约束。
            随机分组仅匹配大小，未匹配基因变异度。图中频数不能当作显著性检验。
        """)
    ])


if __name__ == "__main__":
    out = ROOT/"local-data/jak-transfer"
    out.mkdir(exist_ok=True)
    b = example()
    NotebookClient(b, timeout=180, kernel_name="python3").execute(cwd=str(out))
    nbformat.write(b, out/"study.ipynb")
    html, _ = HTMLExporter(exclude_input=True, embed_images=True).from_notebook_node(b)
    doc = BeautifulSoup(html, "html.parser")
    for script in doc.find_all("script"):
        script.decompose()
    doc.title.string = "JAK-STAT · 跨研究验证"
    (out/"index.html").write_text(str(doc))
