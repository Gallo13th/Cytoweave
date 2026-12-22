"""Execute the matched-barcode example offline with the bundled fixtures."""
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
            # 删除配对键后，还知道预测优于均值吗？
            [任务定义](../../docs/math/19-task.md) · [数学证明](../../docs/math/20-identification.md) · [实测说明](../../docs/math/21-pairing.md) · [浏览全部数据](tables.html)

            **第一步　固定任务。** 对每个条形码用 RNA 计数组预测 log₂(1+CD45RA 抗体计数)，比较验证集平方损失。
            PTPRC 和 SEMA4D 分别按 0、1、至少 2 分箱。比较 PTPRC 单项与两项联合分组的训练均值。空组退回全训练均值。
            预测完成后只改变评分者能看到的配对信息。

            **第二步　记录已知数据。** [10x Genomics 1k PBMC](https://www.10xgenomics.com/datasets/1-k-pbmcs-with-surface-protein-antibodies-v-3-chemistry-3-0-0)
            · [原始 RNA 子集](../../tests/fixtures/pbmc_1k_protein_v3_gex_subset/) · [抗体子集](../../tests/fixtures/pbmc_1k_protein_v3_adt_subset/)
            · CC BY 4.0。保留源顺序前 200 个条形码，以 SHA-256 排序后各取 100 个训练和验证。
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
            import paired_information as study
            tab = pd.DataFrame(study.run())
            def read(key):
                return pd.read_table(study.OUT/(key+".tsv"))
            display(read("samples").head())
            display(read("scores").round(5))
        """),
        markdown("""
            **第三步　从可见记录推出界限。** 横轴是已知对应关系的验证样本数。浅色区间包含剩余所有匹配的最小和最大增益。
            实线为真实对应的评分，虚线为与训练均值打平。下界大于零时，所有可行配对都支持模型胜出。
        """),
        code("""
            fig, axes = plt.subplots(1,2,figsize=(11,3.7),constrained_layout=True)
            for ax,(name,g) in zip(axes,tab.groupby("model")):
                k = g.loc[g.lower>1e-9,"known"].min()
                ax.fill_between(g.known,g.lower,g.upper,color="#b2dfdd",label="Feasible range")
                ax.plot(g.known,g.actual,color="#16465c",label="Actual pairing")
                ax.axhline(0,color="#6b6b6b",ls="--")
                ax.axvline(k,color="#ad4a2b",ls=":",label=f"First positive lower bound: {k}")
                ax.set(xlabel="Known pairs out of 100", ylabel="MSE reduction", title=name)
                ax.legend(fontsize=8,loc="lower right")
            fig.savefig(study.OUT/"pairing.png",dpi=150)
            plt.show()
            display(tab[tab.known.isin([0,50,75,87,100])].round(5))
        """),
        markdown("""
            **第四步　改变恢复顺序。** 保持模型和验证样本不动，只随机打乱配对揭示的次序。
            这些阈值描述本批数据的评分稳定性。它们不能直接用作新队列的样本量要求。
            评分还可以只保留[组内计数与目标总和](moments.tsv)以及[目标平方和](second_moment.tsv)。
            脚本已用这些量重建全部三种 MSE。汇总仍需在配对键可用时生成。
            [两端的可行配对表](witnesses.tsv) · [逐步区间](bounds.tsv) · [次序复核](order.tsv)
        """),
        code("""
            display(read("order").query("trial>0").groupby("model").first_positive.describe())
        """),
    ])


if __name__ == "__main__":
    out = ROOT/"local-data/paired-information"
    out.mkdir(exist_ok=True, parents=True)
    book = example()
    NotebookClient(book, timeout=180, kernel_name="python3").execute(cwd=str(out))
    nbformat.write(book, out/"study.ipynb")
    html, _ = HTMLExporter(exclude_input=True, embed_images=True).from_notebook_node(book)
    page = BeautifulSoup(html, "html.parser")
    for tag in page.find_all("script"):
        tag.decompose()
    page.title.string = "配对信息与模型评价"
    (out/"index.html").write_text(str(page))
    header = HEADER.split("</style>")[0].replace("EGFR · EV2 原始表","配对与增益")
    header += '</style><a href="index.html">返回报告</a><h2>10x Genomics · 200 个配对条形码</h2><select'+HEADER.split("<select",1)[1]
    write_view(out, "tables", ["samples","scores","moments","second_moment","bounds","witnesses","order"],
               header=header.replace("P00533_Y1110","PTPRC"))
