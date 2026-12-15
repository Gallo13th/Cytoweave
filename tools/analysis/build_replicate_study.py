"""Build both local real-data examples, scoring tables and interactive raw views."""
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
            # 均值基线能否被超越？
            **人类单细胞 · 植物生理对照 · EGFR 误差分解**　[判据](../../docs/math/05-protocol.md) · [推导](../../docs/math/06-replicates.md)

            单细胞例按供体留出，植物例按株内浓度留出。每一行代表什么决定了哪些误差能相互比较。
            测试前记录的主判据为 RMSE 降低至少 10%，且至少 75% 的独立评分单位改善。这里只按供体或植物计数，折间训练集重叠。

            ## 1　新供体的响应是否随细胞类型改变？
            [Kang 等，GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) · [全矩阵压缩包](GSE96583_RAW.tar) · [基因表](GSE96583_batch2.genes.tsv.gz) · [样本元数据](GSE96583_batch2.total.tsne.df.tsv.gz)

            [逐细胞面板原始计数](cells.html) · [通路映射与汇总](aggregates.html) · [逐项预测](pbmc.html)

            从 Reactome R-HSA-909733 的 77 个 Entrez 编号精确映射 76 个。一个编号无唯一匹配。
            保留每位供体两种条件下均至少 25 个单细胞的类型。以每个供体同类型两组的 log₂(1+CPM) 差为目标。
        """),
        code("""
            from pathlib import Path
            import sys
            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import display
            %matplotlib inline
            root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/"src/cytoweave").is_dir())
            sys.path[:0] = [str(root/"src"), str(root/"tools/analysis")]
            import replicate_study as study
            d = root/"local-data/replicate-study"
            from contextlib import redirect_stdout
            import io
            with redirect_stdout(io.StringIO()):
                study.run(d)
            def read(name):
                return pd.read_table(d/(name+".tsv"))
            display(read("coverage"))
            display(read("pbmc_scores").round(4))
            pb = read("pbmc")
            print("Down, flat, up",np.unique(np.where(pb.actual.abs()<=.5,0,np.sign(pb.actual)),return_counts=True)[1])
        """),
        markdown("""
            pooled 对每个基因跨类型求均值。typed 保留每类各自均值。shrink 从训练供体估计可重复差异，差异较弱时向 pooled 收缩。
            zero 表示相对对照不变。wins 各列是对 pooled 的供体级严格胜数，rho 为每位供体内排序的一致性。
        """),
        code("""
            strata = read("strata")
            display(strata[strata.model.isin(["typed","shrink"])].round(4))
            unit = read("pbmc_units").pivot(index="donor",columns="model",values="mse")
            cell = pb[["pooled","shrink","typed"]].sub(pb.actual,axis=0).pow(2).groupby(pb.cell).mean().pow(.5)
            fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
            for i,(_,row) in enumerate(unit.iterrows()):
                ax[0].plot(range(3), np.sqrt(row[["pooled","typed","shrink"]]), "o-", color=plt.cm.tab10(i))
            ax[0].set(xticks=range(3),xticklabels=["Pooled","Cell type","Shrink"],ylabel="RMSE (log2)",title="One line per held-out donor")
            cell.plot.barh(ax=ax[1],color=["#526982","#008579","#d58c49"])
            ax[1].set(xlabel="RMSE (log2)",ylabel="",title="Error by cell type")
            fig.savefig(d/"donors.png",dpi=145)
            plt.show()
            display(read("gene_moments")[["signal","sampling"]].mean().to_frame("mean"))
        """),
        markdown("""
            收缩模型在八位供体上都优于 pooled，但降幅 6.7% 小于主判据。比同类型均值只改善约 0.9%。
            CD4 T 细胞的优势主要已由分类均值捕捉。按细胞类型拆分属于探索性描述。以上仅比较同一研究中的已发表标签。

            ## 2　碳同化曲线在哪些区间可预测？
            [R datasets CO2](https://stat.ethz.ch/R-manual/R-patched/RHOME/library/datasets/html/zCO2.html) · [全部 84 个测量及预测](curves.html)

            每次只遮住一株的一个浓度。peers 为同来源同处理的其他两株均值。constant 是该株其余六点均值，
            offset 只加该株相对同组的平均偏移，linear 作内插或端点保持。saturation 单株拟合饱和曲线。
            shared 在看到单株外推失败后引入，允许不同幅度和截距，共享弯曲尺度。
        """),
        code("""
            display(read("plants_scores").round(4))
            display(strata[strata.group.isin(["interior","endpoints"])].round(4))
            p = read("plants")
            fig, axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
            for plant,g in read("CO2").groupby("Plant"):
                axes[0].plot(g.conc,g.uptake,".-",lw=1)
            axes[0].set(xlabel="CO2 (source scale)",ylabel="Uptake",title="All 12 measured curves")
            sub=p[p.plant=="Qc3"]
            for k in ("actual","peers","saturation","shared"):
                axes[1].plot(sub.conc,sub[k],"o-",label=k)
            axes[1].set_yscale("symlog",linthresh=20)
            axes[1].set(xlabel="CO2 (source scale)",title="Qc3 | held-out point predictions",ylabel="Uptake (symlog)")
            axes[1].legend(frameon=False,fontsize=8)
            for key,norm in [("saturation","norm"),("shared","shared_norm")]:
                axes[2].scatter(p[norm],abs(p[key]-p.actual),alpha=.65,label=key)
            axes[2].set(xscale="log",yscale="log",xlabel="Conditional weight norm",ylabel="Absolute error",title="Extrapolation sensitivity")
            axes[2].legend(frameon=False)
            fig.savefig(d/"curves.png",dpi=145)
            plt.show()
            display(sub.round(3))
        """),
        markdown("""
            在内点，饱和模型比同组均值减少约 32% 的 RMSE。最低浓度留出时，Qc3 的独立拟合把极小的训练差别放大。
            事后共享尺度限制了外推，但端点平均仍输给同条件均值。单株六点均值随留出点反向变化，不能把它的负相关当作生物规律。

            ## 3　EGFR 的验证噪声能解释多少误差？
            [原始工作簿](../egfr-demo/EV2.xlsx) · [逐位点分解](egfr_noise.tsv)

            只用新重复的四个时间点，按独立组假设估计验证均值噪声，所有模型减去相同的项。
            raw 是四点误差，shape 去掉共同偏移，increment 是 15 减 5 分钟的变化。
        """),
        code("""
            risk = read("egfr_noise")
            display(risk.groupby(["metric","model"])[["observed","noise","corrected"]].mean().round(4))
            tab = risk[risk.metric=="shape"].pivot(index="site",columns="model",values="corrected")
            display(tab.round(4))
        """),
        markdown("""
            验证噪声修正不会改变两模型之间的平方误差差。负估计保留。每个时点只有两个验证重复，
            估计不稳定，仍含训练误差和读出偏差。无法仅凭此表分开生物异质性、技术误差和所有模型失配。
        """),
        markdown("""
            ## 4　修正方向与外推范围
            [风险恒等式](../../docs/math/07-risk.md) · [范围推导](../../docs/math/10-diagnostics.md) · [全部比较](gains.tsv) · [全部范围](bounds.tsv)

            事后分解同一批预测。alignment 是基线残差与修正的平均乘积，energy 是修正的均方。
            两倍 alignment 减 energy 就是 MSE 降幅。relative_gain 为相对降幅，负值代表变差。
            threshold 是样本中有益正权重的上限，非正时不存在有益正权重。没有据此调参。
        """),
        code("""
            import diagnose_bounds
            gains, limits = diagnose_bounds.run(d)
            display(gains.round(4))
            qc = limits.query("plant=='Qc3' and conc==95")
            display(qc.round(3))
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
            for ax, (name, group) in zip(axes, qc.groupby("method")):
                x = np.arange(len(group))
                ax.vlines(x, group.lower, group.upper, color="#287879", lw=5)
                ax.scatter(x, group.prediction, color="#19295b", label="Fit", zorder=3)
                ax.axhline(group.actual.iloc[0], color="#c44b23", ls="--", label="Observed")
                ax.set_xticks(x, [str(i) for i in group.slack])
                ax.set(title=name, xlabel="Extra training SSE", ylabel="Predicted uptake")
                ax.legend(loc="lower left")
            axes[0].set_yscale("symlog", linthresh=20)
            fig.savefig(d/"bounds.png", dpi=140)
            plt.show()
        """),
        markdown("""
            竖线连接允许范围的两个极值，内部可能有缺口。左图为对称对数轴，右图为线性轴。
            共享尺度大幅压缩范围，但 Qc3 最低浓度实测 15.1 仍在两侧模型的范围外。
            预算按训练残差平方和计，两图训练量不同。范围没有统计覆盖率保证。
        """),
        markdown("""
            ## 5　验证噪声与曲线失拟
            [数学条件](../../docs/math/12-lack-of-fit.md) · [21 项检查](egfr_checks.tsv)

            在 5 至 15 分钟增量上，分别按重复编号相同、交换编号构造两个预测残差的乘积。
            两种匹配的平均消除任意配对，独立组假设下等于扣掉验证均值噪声后的损失。
            再用五个时点的原始 log₂ 强度检验冻结曲线，允许每个位点一个未知平移。
        """),
        code("""
            checks = read("egfr_checks")
            display(checks.groupby("model")[["increment_loss","paired_signed",
                    "swapped_signed","symmetric_signed"]].mean().round(4))
            display(checks.pivot(index="site", columns="model", values="pvalue").round(4))
            print("Bonferroni threshold", round(.05/len(checks), 5))
        """),
        markdown("""
            图模型的增量损失为 0.6931，对称校正后为 0.3929。单一配对明显影响估计。
            第二张表的名义 p 值依赖独立、等方差正态误差假设。每组仅两个验证读数，
            这些假设仍待验证。21 项均未通过校正门槛，无法据此认定模型正确。
        """),
    ])


if __name__ == "__main__":
    out = ROOT/"local-data/replicate-study"
    book = example()
    NotebookClient(book, timeout=240,kernel_name="python3").execute(cwd=str(out))
    nbformat.write(book,out/"study.ipynb")
    html,_ = HTMLExporter(exclude_input=True,embed_images=True).from_notebook_node(book)
    page=BeautifulSoup(html,"html.parser")
    for script in page.find_all("script"):
        script.decompose()
    page.title.string="从重复实验到预测误差"
    (out/"index.html").write_text(str(page))
    head=HEADER.split("</style>")[0].replace("EGFR · EV2 原始表","重复实验 · 数据表")
    for name,files in {"cells":["cells_ctrl","cells_stim"],"aggregates":["mapping","coverage","counts","gene_moments"],
                       "pbmc":["pbmc","pbmc_units","pbmc_scores"],"curves":["CO2","plants","plants_units","plants_scores"]}.items():
        label="Potvin 等 · R datasets CO2" if name=="curves" else "Kang 等 · GSE96583 · Reactome R-HSA-909733"
        custom=head+'</style><a href="index.html">返回报告</a><h2>'+label+'</h2><select'+HEADER.split("<select",1)[1]
        write_view(out,name,files,header=custom.replace("P00533_Y1110","Qc3" if name=="curves" else "CD4"))
