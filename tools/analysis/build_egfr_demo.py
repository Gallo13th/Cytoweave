"""Build the local-only executed notebook and HTML report in local-data/egfr-demo."""
from pathlib import Path
import sys

import nbformat
from bs4 import BeautifulSoup
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from egfr_view import build_views

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from build_notebooks import code, markdown, notebook


def example():
    return notebook([
        markdown("""
            # 早期信号能预测 15 分钟的变化吗？
            **HeLa · EGFR · 实测时间序列**　[从观测到数学结论](../../docs/math/README.md) ·　[数学说明](../../docs/design/egfr-demo.md) · [逐项结果](predictions.tsv)

            [Chang 等的原始补充工作簿 EV2](EV2.xlsx) · [论文](https://doi.org/10.1038/s44318-026-00843-8) · [Reactome 人类 EGFR](https://reactome.org/content/detail/R-HSA-177929)

            ## 1　先看全部数据
            [R2HaPpY 全表](R2.html) · [FeIMAC 全表](Fe.html) · [九个位点的全部原始行](panel.html) · [R2 TSV](R2.tsv) · [Fe TSV](Fe.tsv)

            两个工作表保留全部原列及原行号。强度是作者发布的处理值。先检查两个方法的覆盖，再看模型。
        """),
        code("""
            import sys, json
            from pathlib import Path
            import pandas as pd
            import numpy as np
            import matplotlib.pyplot as plt
            from IPython.display import display
            root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/cytoweave").is_dir())
            d = root / "local-data/egfr-demo"
            sys.path[:0] = [str(root / "src"), str(root / "tools/analysis")]
            import egfr_demo as demo
            %matplotlib inline
            result = demo.run(d)
            frozen = json.loads((d / "forecast.json").read_text())
            display(pd.DataFrame(result["extraction"]).T[["sheet","rows","panel_rows"]])
            graph = frozen["graph"]
            sites = graph["sites"]
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for ax, method in zip(axes, demo.METHODS):
                data = demo.panel(d, method, list(demo.PANEL))
                count = np.isfinite(data).sum(2)
                ax.imshow(count, cmap="Blues", vmin=0, vmax=7, aspect="auto")
                for (i,j), n in np.ndenumerate(count):
                    ax.text(j,i,str(n),ha="center",va="center",color="white" if n>=4 else "#12243b")
                ax.set(xticks=range(5),xticklabels=demo.TIMES,yticks=range(9),yticklabels=demo.PANEL.keys(),
                       xlabel="Time (min)",title=method+" | observed replicates of 6")
            plt.show()
        """),
        markdown("""
            ## 1.1　先分清观测参照、初态和输入
            [数学审计](../../docs/audit/observation-boundaries.md) · [样本键核对](sample_audit.json) · [第 10 表肽段](total.tsv) · [观测摘要](observation_audit.json)

            未处理组定义对照。从独立收获的样本获得群体测量，重复编号没有提供单细胞纵向轨迹。
            名义刺激条件不能给出细胞表面输入轨迹，零分钟组的相对差为零也不能确定分子初态。
            FeIMAC 与 R2 属于同研究，跨方法不能当作新增独立生物重复。
        """),
        code("""
            import egfr_observations as obs
            ref_scores, alternatives = obs.run(d)
            sample_meta = json.loads((d / "sample_audit.json").read_text())
            print("Total proteome peptide rows", sample_meta["total_rows"])
            keys = pd.DataFrame(sample_meta["sample_keys"])
            display(pd.crosstab(keys.fraction, keys.label))
            print("Groups with positive peptide intensity by exact accession, out of 30")
            display(pd.Series(sample_meta["total_positive_groups"]).to_frame("groups").T)
            print("No total protein adjustment. Peptide counts do not establish occupancy.")
        """),
        markdown("""
            ## 1.2　不改变预测，只替换评分参照
            [全部参照比较](reference_sensitivity.tsv)。group_reference 是验证组相对自身未处理组的变化，
            training_reference 是验证组相对训练对照的差。二者使用相同的处理样本。原报告沿用第一种。
            wins 是原分割逐项胜数，wins_by_split 是 15 种分割中整项任务胜数。
        """),
        code("""
            display(ref_scores.round(3))
            first = alternatives[alternatives.split=="1234"].copy()
            changed = first.group_reference_win != first.training_reference_win
            display(first.loc[changed, ["site","minute","group_reference","training_reference",
                                         "baseline","graph","group_reference_win","training_reference_win"]].round(3))
            early = first[first.task=="replicate"]
            for ref in ref_scores.target.unique():
                extra = (early.graph-early[ref])**2 - (early.baseline-early[ref])**2
                print(ref, "1 min share of excess SSE", round(extra[early.minute==1].sum()/extra.sum(),4))
            fig, axes = plt.subplots(1,2,figsize=(10,3.6),layout="constrained",sharey=True)
            for ax, ref in zip(axes, ref_scores.target.unique()):
                tab = first.assign(residual=first.graph-first[ref]).pivot(index="site",columns="minute",values="residual").loc[sites]
                im = ax.imshow(tab, vmin=-3,vmax=3,cmap="RdBu_r",aspect="auto")
                ax.set(yticks=range(len(sites)),yticklabels=sites,xticks=range(4),xticklabels=tab.columns,
                       xlabel="Time (min)",title=ref)
            fig.colorbar(im,ax=axes,label="Prediction minus target (log2)")
            plt.show()
        """),
        markdown("""
            参照改变了八个案例的胜负，原分割两种参照下完整模型的整体误差都高于基线。
            下文按原口径回顾。组内共享的零分钟误差会同时平移同一位点的多个时点，不能把四个残差看作四次独立验证。
        """),
        markdown("""
            ## 2　真实通路怎样进入预测？
            只用人类 EGFR 下五个直接子通路。共享子通路的位点在拟合时被轻度拉近。
            这条约束来自蛋白成员关系，不能用来判断位点间存在直接调控。MAPK1 和 MAPK3 保留在上图，未通过本次成员筛选。
        """),
        code("""
            membership = pd.DataFrame(graph["matrix"], index=sites, columns=graph["children"])
            display(membership)
            for path in graph["children"]:
                print(path, graph["names"][path])
        """),
        markdown(r"""
            ## 3　按位点比较观测与预测
            每样本取同位点最大正强度，组内取对数均值再减去本组零分钟均值。训练只用 R2 的前四个重复和 0、1、3、5 分钟。
            固定形状为 yᵢ(t) = bᵢ(1 − exp(−t))，时间以分钟计。虚线在 5 分钟处分隔校准期和外推期。图上原点是共同参照下的自差零，仅作绘图锚点。
        """),
        code("""
            r2 = demo.panel(d, "R2", sites)
            observed = [demo.contrast(r2, reps, slice(1,5)) for reps in (slice(4),slice(4,6))]
            pred = frozen["predictions"]
            fig, axes = plt.subplots(2,4,figsize=(13,6),sharex=True,sharey=True,layout="constrained")
            for i, site in enumerate(sites):
                ax = axes.flat[i]
                for key, color in [("graph","#00796b"),("unpooled","#7458a6"),("persistence","#b56819")]:
                    ax.plot(demo.TIMES, [0]+pred[key][i], color=color, label=key)
                for a, marker, name in zip(observed, ("o","x"), ("rep 1–4","rep 5–6")):
                    ax.plot(demo.TIMES[1:], a[i], marker, color="#182436", ms=6, label=name)
                ax.axvline(5, ls=":", lw=1, color="gray")
                ax.set(title=site, xticks=[0,1,3,5,15])
            axes.flat[-1].axis("off")
            axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), frameon=False,loc="center")
            fig.supxlabel("Time (min)")
            fig.supylabel("Relative signal (log2)")
            plt.show()
        """),
        markdown("""
            ## 4　哪些能力有证据？
            replicate 是新重复的 1、3、5 分钟，future 是前四个重复的 15 分钟，both 是新重复的 15 分钟。
            transfer 对应同研究 FeIMAC。各项只用本方法、本组的零时点作参照。空值表示无法评分。
        """),
        code("""
            scores = pd.DataFrame({(task,k):v for task,a in result["scores"].items() for k,v in a.items()}).T
            display(scores.round(3))
            frame = pd.DataFrame(result["rows"])
            frame["error"] = frame["graph"] - frame["actual"]
            frame["class"] = np.where(frame.actual.isna(), "NA", np.where(frame.actual>.5,"up",np.where(frame.actual<-.5,"down","flat")))
            display(pd.crosstab(frame.task, frame["class"]))
            with pd.option_context("display.max_rows",None,"display.max_columns",None):
                display(frame.round(3))
        """),
        markdown("""
            **误差最大的双重留出项**　PLCG1 Y783 在新重复的 15 分钟实测为 2.23，保持 5 分钟值给出 3.84，
            不共享信息的曲线给出 4.37，通路约束曲线给出 4.79。共同成员关系让该位点的预测进一步偏高。

            **结论**　在本节四种方法中，同时间训练均值或保持 5 分钟水平的基线在三项可评分任务上误差最小。
            所有可评分目标都上升，方向全对无法说明能识别下降。七个位点在 FeIMAC 都没有可用的零分钟参照。
            这组历史数据只支持相对信号回顾比较，不能推断绝对浓度、速率、因果或独立队列的表现。
        """),
        markdown("""
            ## 5　哪里赢，为什么输？
            [全部 35 项](cases.tsv) · [15 种分割明细](splits.tsv) · [汇总](summary.tsv)

            左图给出基线绝对误差减去通路模型绝对误差，正数代表模型更准。中图显示每个案例在 15 种分割中胜过基线的次数。
            右图把对手换成去掉共享的曲线，单独检验共享。前三列为新重复，T15 是原重复外推，B15 是新重复外推。
        """),
        code("""
            import egfr_cases
            cases, summary = egfr_cases.run(d)
            display(summary[["n","wins","mean_wins","share_wins","joint_wins","split_wins",
                             "baseline","early_mean","curve","smooth","graph"]].round(3))
            grid = cases.assign(label=np.where(cases.task=="replicate","R",np.where(cases.task=="future","T","B"))+cases.minute.astype(str))
            fig, axes = plt.subplots(1,3, figsize=(13,4.4), layout="constrained", sharey=True)
            for ax, key, title in zip(axes, ("saving","wins15","share15"),
                    ("Absolute error saved (log2)", "Wins vs baseline / 15", "Wins vs curve / 15")):
                tab = grid.pivot(index="site",columns="label",values=key).loc[sites,["R1","R3","R5","T15","B15"]]
                limits = (-2.5,2.5) if key=="saving" else (0,15)
                ax.imshow(tab, cmap="BrBG", vmin=limits[0], vmax=limits[1],aspect="auto")
                ax.set(xticks=range(5),xticklabels=tab.columns,yticks=range(7),yticklabels=sites,title=title)
                for (i,j),val in np.ndenumerate(tab.values):
                    fraction = (val-limits[0])/(limits[1]-limits[0])
                    text = f"{val:+.2f}" if key=="saving" else str(int(val))
                    ax.text(j,i,text,ha="center",va="center",color="white" if abs(fraction-.5)>.31 else "#182436")
            plt.show()
        """),
        markdown("""
            **两个可复查的优势案例**　EGFR Y1110、Y1172 的 T15 各胜 15 次，B15 分别胜 13 和 15 次。
            但右图 T15 均为 0，优势来自曲线向上修正。GAB1 Y659 和 CBL Y674 的 T15 刚好相反，共享每次都有帮助，仍每次落后于保持基线。

            **为何输给均值**　baseline 在早期取同时间训练均值，15 分钟保持 5 分钟值。early_mean 取该位点三个早期训练均值的平均。
            curve 仅加曲线，smooth 仅加共享，graph 两者都加。wins、mean_wins、share_wins 分别比较 graph 和 baseline、early_mean、curve。
            joint_wins 要求同时胜过 baseline 和 curve。split_wins 按整项任务 MSE 计胜。15 种分割共享样本，仅作敏感性检查。

            下表按时间给出有符号偏差与 MSE 增量。shape、sharing 按先加曲线再加共享计算，smooth_effect、shape_after 反向计算。
            两种顺序合计均为 excess。负值表示改善。
        """),
        code("""
            detail = cases.assign(bias=cases.graph-cases.actual).groupby(["task","minute"],sort=False)
            display(detail[["bias","shape","sharing","smooth_effect","shape_after","excess"]].mean().round(3))
            z = np.array(frozen["train"])
            print("1/5 min ratio of log contrasts | model", round(np.expm1(-1)/np.expm1(-5),3))
            print("Observed training ratios", np.round(z[:,0]/z[:,2],3))
            display(cases.loc[cases.win, ["site","task","minute","actual","baseline","curve","graph","saving","wins15","joint15"]].round(3))
        """),
        markdown("""
            固定形状强制 1 分钟相对信号为 5 分钟的 63.6%，七个位点的训练值均超过 88%。
            按各组自身对照，原分割新重复的 1 分钟全部被低估，贡献了新重复任务约 77% 的超额平方误差。
            15 分钟相对 5 分钟训练均值，模型对七个位点均上调，同组实测仅两个上升。后者正是两个 EGFR 位点。
            此处的升降参考点是 5 分钟，与上节相对 0 分钟的方向不同。以上是回顾诊断，不能按获胜名单选择下一批模型。
        """),
        markdown("""
            ## 6　先证明可以估计，再讨论模型输赢
            [数学基础与证明](../../docs/math/README.md) · [逐项对比](contrast_cases.tsv) · [全部分割](contrast_summary.tsv)

            以未处理、1、3、5、15 分钟的五个对数中心为未知量。每个读出只保留一个处理中心减去未处理中心。
            weights 给出可以复算目标的四个权重。witness 给出不改变任何读出却能让目标增加 1 的变化方向。
        """),
        code("""
            from cytoweave.estimability import certify, binary_couplings
            from fractions import Fraction
            design = np.column_stack((-np.ones(4, dtype=int), np.eye(4, dtype=int)))
            for label, target in [("15 minus 5",[0,0,0,-1,1]), ("15 level",[0,0,0,0,1])]:
                proof = certify(design, target)
                print(label, "weights" if proof.weights else "witness", list(map(str, proof.weights or proof.witness)))
            print("Can we separate log protein from log occupancy?", certify([[1,1]], [1,0]))
            print("Binary example only, two marginals each 1/2")
            for a in binary_couplings(Fraction(1,2), Fraction(1,2)):
                print("Different states at endpoints:", a[0][1]+a[1][0])
        """),
        markdown("""
            ### 6.1　偏移和时间变化分开计分
            以下只用新重复，每个位点四个时点来自同一验证分组。每种方法都用自身的 15 分钟预测减自身的 5 分钟预测。
            比较的是预测曲线上的两个点，未向模型提供验证组的 5 分钟实测值。去均值后只能评价形状，不再评价整体偏高或偏低。
        """),
        code("""
            import egfr_contrasts
            pairs, by_split = egfr_contrasts.run(d)
            metrics = np.sqrt(by_split.loc["1234"]).rename(columns=lambda c: c.replace("_mse","_rmse"))
            display(metrics.round(4))
            g = pairs[(pairs.model=="graph") & (pairs.split=="1234")].set_index("site").loc[sites]
            fig, axes = plt.subplots(1, 2, figsize=(11,4), layout="constrained")
            y = np.arange(len(g))
            axes[0].barh(y-.17,g.measured_change,.32,color="#00796b",label="Observed")
            axes[0].barh(y+.17,g.predicted_change,.32,color="#af532e",label="Model")
            axes[0].axvline(0,color="#1f3548",lw=.7)
            axes[0].set(yticks=y,yticklabels=sites,title="New replicates | 15 minus 5 min",xlabel="Change in log2 signal")
            axes[0].invert_yaxis()
            axes[0].legend(frameon=False)
            for k, color in [("baseline","#315276"),("graph","#af532e")]:
                col = np.sqrt(by_split.xs(k,level="model").centered_mse)
                axes[1].plot(range(1,16),col,"o",color=color,label=k)
            axes[1].set(xticks=[1,5,10,15],xlabel="Split index",ylabel="Centered RMSE (log2)",title="Shape error over four times",ylim=(0,None))
            axes[1].legend(frameon=False)
            fig.savefig(d/"contrast.png",dpi=150,bbox_inches="tight")
            plt.show()
            display(g[["measured_change","predicted_change","change_error"]].round(4))
            for metric in ("centered_mse","change_mse"):
                table = by_split[metric].unstack()
                print(metric, "graph wins vs baseline", int((table.graph < table.baseline-1e-12).sum()), "/ 15")
        """),
        markdown("""
            原分割的两个 EGFR 位点，模型给出了很小的正增量，仍有大部分幅度未解释。
            把模型与零增量比较可以判断误差有没有改善，不能证明恢复了真实时间尺度。对照选择引起的共同偏移在相减时消失，
            随时间改变的混杂仍然保留。此处是事后数学诊断，没有重新选择模型。
        """),
    ])


if __name__ == "__main__":
    out = ROOT / "local-data/egfr-demo"
    import egfr_observations
    if not (out / "sample_audit.json").exists() or not (out / "total.tsv").exists():
        egfr_observations.samples(out)
    nb = example()
    NotebookClient(nb, timeout=180, kernel_name="python3").execute(cwd=str(out))
    nbformat.write(nb, out / "egfr.ipynb")
    html, _ = HTMLExporter(exclude_input=True, embed_images=True, require_js_url="", mathjax_url="").from_notebook_node(nb)
    page = BeautifulSoup(html, "html.parser")
    for script in page.find_all("script"):
        script.decompose()
    page.title.string = "EGFR · 真实时间序列预测"
    (out / "index.html").write_text(str(page))
    build_views(out)
