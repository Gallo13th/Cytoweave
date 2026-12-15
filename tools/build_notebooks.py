"""Build or validate Cytoweave's executable example notebooks.

Run from the repository root:
    python tools/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
    python tools/build_notebooks.py --check
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PREVIEWS = ROOT / "artifacts" / "notebook_previews"


def clean(source: str) -> str:
    """Dedent indented continuation lines even when the first line is flush left."""
    lines = source.strip().splitlines()
    if len(lines) > 1 and lines[0] and not lines[0][0].isspace():
        return "\n".join((lines[0], dedent("\n".join(lines[1:]))))
    return dedent("\n".join(lines)).strip()


def markdown(source: str):
    return new_markdown_cell(clean(source))


def code(source: str):
    return new_code_cell(clean(source))


def notebook(cells: list) -> nbformat.NotebookNode:
    result = new_notebook(cells=cells)
    result.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        }
    )
    return result


SETUP = """
    from pathlib import Path
    import sys

    # Works both with a repository-root kernel and a notebooks/-directory kernel.
    cwd = Path.cwd().resolve()
    ROOT = next(
        (path for path in (cwd, *cwd.parents) if (path / "src" / "cytoweave").is_dir()),
        None,
    )
    if ROOT is None:
        raise RuntimeError("Run this notebook inside the Cytoweave repository.")
    sys.path.insert(0, str(ROOT / "src"))

    import numpy as np
    import matplotlib.pyplot as plt
    import cytoweave as cw

    %matplotlib inline
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    print("Cytoweave", cw.__version__)
"""


def self_repressing_gene() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
            # 自抑制基因：声明、模拟、干预与观测

            本 Notebook 使用 Cytoweave 阶段 A 的公共接口，展示一个两状态、四通道的可组装反应系统。
            所有参数与轨迹均为**合成演示数据**，不代表实验测量或已完成参数推断。

            - ODE：由反应计量矩阵与倾向函数导出的确定性反应速率方程；
            - SSA：保持整数计数的精确随机跳跃模拟；
            - CLE：显式 Euler–Maruyama 的 Itô 扩散近似；
            - 结构干预：生成新的模型规格，不原地修改父模型；
            - 观测：对已模拟的潜在整数状态施加独立的 Binomial thinning。
            """
        ),
        code(SETUP),
        markdown(
            r"""
            ## 1. 数学声明

            状态顺序固定为 $(M,P)$，分别表示 mRNA 与蛋白分子数。四个通道为

            \[
            \begin{aligned}
            R_1 &: \varnothing \to M,
            & a_1 &= k_m \frac{K^n}{K^n+P^n},\\
            R_2 &: M \to \varnothing,
            & a_2 &= \gamma_m M,\\
            R_3 &: \varnothing \to P,
            & a_3 &= k_p M,\\
            R_4 &: P \to \varnothing,
            & a_4 &= \gamma_p P.
            \end{aligned}
            \]

            Hill 项的无量纲振幅固定为 $V=1$，因此 $k_m$ 只提供一次倾向率单位。
            下面的矩阵列顺序为 $(R_1,R_2,R_3,R_4)$。
            """
        ),
        code(
            """
            grid = np.linspace(0.0, 5.0, 101)
            initial = cw.StateInitial({"M": 5, "P": 2})
            model = cw.self_repressing_gene_model()
            problem = cw.self_repressing_gene_problem(
                initial=initial,
                time_span=(0.0, 5.0),
                output_grid=grid,
                model=model,
            )
            stoichiometry = cw.state_change_matrix(model)
            theta = dict(problem.parameter_bindings)
            initial_propensities = cw.propensities(
                model, np.array([5.0, 2.0]), theta, 0.0,
                context=problem.context, u=problem.inputs, continuous=False,
            )

            print("State order:  ", model.state_order)
            print("Channel order:", model.channel_order)
            print("State-change matrix [state, channel]:\\n", stoichiometry)
            print("Parameters:", theta)
            print("Initial propensities:", dict(zip(model.channel_order, initial_propensities)))
            print("Model digest:", model.model_digest)
            """
        ),
        markdown(
            r"""
            ## 2. ODE、单条 SSA 与单条 CLE 对照

            三者回答的问题不同：ODE 是确定性极限方程，SSA 是一条精确随机实现，CLE 是一条连续扩散近似。
            特别地，**非线性系统的 ODE 轨迹不是随机系统的精确均值**。

            CLE 使用固定步长 $dt=0.005$；输出网格与步长对齐。若首次进入声明域之外，后端返回
            `IncompleteResult`，下图只画其有效前缀，绝不裁剪负值或把提前终止伪装成成功。
            """
        ),
        code(
            """
            ode = cw.simulate(cw.compile(problem, "ODE"), rng=20261203)
            ssa = cw.simulate(cw.compile(problem, "SSA"), rng=20261203)
            cle = cw.simulate(
                cw.compile(problem, "CLE", {"method": "euler_maruyama", "dt": 0.005}),
                rng=20261203,
            )
            assert isinstance(ode, cw.SimulationResult)
            assert isinstance(ssa, cw.SimulationResult)
            assert isinstance(cle, (cw.SimulationResult, cw.IncompleteResult))

            fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
            for index, (axis, name) in enumerate(zip(axes, model.state_order)):
                axis.plot(ode.time, ode.states[:, index], color="black", lw=2, label="ODE (RRE)")
                axis.step(ssa.time, ssa.states[:, index], where="post", alpha=0.8, label="SSA (exact path)")
                axis.plot(cle.time, cle.states[:, index], lw=1.2, alpha=0.85, label="CLE (Itô EM)")
                axis.set(title=f"{name} dynamics", xlabel="time (s)", ylabel="molecule count")
                axis.legend(frameon=False)
            if isinstance(cle, cw.IncompleteResult):
                fig.suptitle("CLE stopped at the first domain exit; valid prefix only, no clipping", color="darkred")
            else:
                fig.suptitle("All three runs reached the requested horizon")
            fig.tight_layout()
            plt.show()

            print("ODE points:", len(ode.time), "| SSA points:", len(ssa.time), "| CLE valid points:", len(cle.time))
            if isinstance(cle, cw.IncompleteResult):
                print("CLE termination:", cle.reason)
                print("Diagnostics:", [(item.code, item.path) for item in cle.diagnostics])
            """
        ),
        markdown(
            r"""
            ## 3. SSA 集合均值与涨落

            使用 200 个由 `SeedSequence` 派生的独立子流。实线与阴影分别为经验均值和 $\pm 1$ 个经验标准差；
            黑色虚线仅作为确定性 ODE 参照，并非精确均值的替代品。有限集合不要求与理论量逐点相等。
            """
        ),
        code(
            """
            ensemble = cw.simulate(
                cw.compile(problem, "SSA"), rng=20261204, ensemble_size=200,
            )
            assert isinstance(ensemble, cw.EnsembleResult)
            ensemble_mean = ensemble.states.mean(axis=0)
            ensemble_sd = ensemble.states.std(axis=0, ddof=1)

            fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
            for index, (axis, name) in enumerate(zip(axes, model.state_order)):
                mean = ensemble_mean[:, index]
                sd = ensemble_sd[:, index]
                axis.plot(ensemble.time, mean, lw=2, label="SSA ensemble mean")
                axis.fill_between(ensemble.time, mean - sd, mean + sd, alpha=0.25, label="mean ± 1 sample SD")
                axis.plot(ode.time, ode.states[:, index], "k--", lw=1.5, label="ODE reference (not exact mean)")
                axis.set(title=f"{name}: stochastic ensemble", xlabel="time (s)", ylabel="molecule count")
                axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            print("Ensemble array [member, time, state]:", ensemble.states.shape)
            for index, name in enumerate(model.state_order):
                print(
                    f"{name} at t={ensemble.time[-1]:.1f}: "
                    f"mean={ensemble_mean[-1, index]:.3f}, sample SD={ensemble_sd[-1, index]:.3f}"
                )
            """
        ),
        markdown(
            r"""
            ## 4. 对 $R_1$ 的转录缩放干预

            指令把 $R_1$ 的倾向率缩放为原来的 $0.25$。这是绑定问题之前的**结构干预**：
            返回新的 `ModelSpec` 与新的模型摘要，父模型及其余通道保持不变。
            """
        ),
        code(
            """
            directive = cw.InterventionDirective(
                stage="structure",
                spec_ref="notebook-r1-knockdown",
                resolved_targets=(("channel", "R1"),),
                operator="scale_rate",
                value=0.25,
                unit="1",
            )
            knockdown_model = cw.apply_structural_intervention(model, directive)
            knockdown_problem = cw.self_repressing_gene_problem(
                initial=initial,
                time_span=(0.0, 5.0),
                output_grid=grid,
                model=knockdown_model,
            )
            knockdown_ode = cw.simulate(cw.compile(knockdown_problem, "ODE"), rng=20261203)
            assert isinstance(knockdown_ode, cw.SimulationResult)
            assert knockdown_model.model_digest != model.model_digest
            assert knockdown_model.channels[1:] == model.channels[1:]

            base_a = cw.propensities(model, np.array([5.0, 2.0]), theta, 0.0, continuous=False)
            knockdown_a = cw.propensities(
                knockdown_model, np.array([5.0, 2.0]), dict(knockdown_problem.parameter_bindings), 0.0,
                continuous=False,
            )
            print("R1 propensity ratio at the initial state:", knockdown_a[0] / base_a[0])
            print("Parent model digest:    ", model.model_digest)
            print("Intervened model digest:", knockdown_model.model_digest)

            fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
            for index, (axis, name) in enumerate(zip(axes, model.state_order)):
                axis.plot(ode.time, ode.states[:, index], lw=2, label="baseline ODE")
                axis.plot(
                    knockdown_ode.time, knockdown_ode.states[:, index], lw=2,
                    label="R1 × 0.25 ODE",
                )
                axis.set(title=f"{name} after structural intervention", xlabel="time (s)", ylabel="molecule count")
                axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            """
        ),
        markdown(
            r"""
            ## 5. Binomial thinning 观测

            对单条 SSA 的 mRNA 潜在计数施加

            \[
            Y_M(t)\mid M(t) \sim \operatorname{Binomial}(M(t),q),\qquad q=0.35.
            \]

            观测核注册到模型不会改写反应通道；观测使用独立随机流。散点是观测计数，
            阶梯线是真实模拟状态，虚线是条件均值 $qM(t)$，不是对潜在状态的平滑或修正。
            """
        ),
        code(
            """
            kernel = cw.binomial_thinning_kernel(
                "mRNA_capture", ("M",), 0.35, observed_axes=("time",),
            )
            observed_model = cw.bind_observation(model, kernel)
            observed_problem = problem.updated(model=observed_model)
            observed_ssa = cw.simulate(cw.compile(observed_problem, "SSA"), rng=20261203)
            assert isinstance(observed_ssa, cw.SimulationResult)
            sample = cw.observe(kernel, observed_ssa, observation_context=None, rng=20261205)
            likelihood = cw.log_prob(kernel, sample, observed_ssa)
            assert observed_model.channels == model.channels
            assert np.all(sample.values <= observed_ssa.states[:, 0])

            fig, axis = plt.subplots(figsize=(10, 4.5))
            axis.step(
                observed_ssa.time, observed_ssa.states[:, 0], where="post",
                lw=2, label="latent mRNA M(t)",
            )
            axis.plot(
                observed_ssa.time, 0.35 * observed_ssa.states[:, 0], "--",
                lw=1.4, label="conditional mean q·M(t)",
            )
            axis.scatter(
                observed_ssa.time, sample.values, s=15, alpha=0.65,
                label="observed Y(t), q=0.35",
            )
            axis.set(
                title="Observation is separate from reaction dynamics",
                xlabel="time (s)", ylabel="mRNA count",
            )
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            print("Observed axes:", sample.axes, "| shape:", sample.values.shape)
            print("Independent observation stream:", sample.rng_record["derivation"])
            print("Conditional binomial log probability:", likelihood.total)
            """
        ),
        markdown(
            """
            ## 小结

            本例中的模型、问题、编译结果与随机流均可追溯；结构干预保留父模型，观测不改变动力学。
            本例未使用延迟、代数初值、Fokker–Planck、空间场或参数估计后端；其单独能力以各自实例为准。
            """
        ),
    ]
    return notebook(cells)


def birth_death() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
            # 出生–死亡过程：随机集合与解析分布

            本 Notebook 以固定初值的线性出生–死亡过程验证 Cytoweave 的 SSA 集合接口。
            所有结果均为合成模拟；经验统计是有限样本估计，不与解析公式强行视作逐点相等。
            """
        ),
        code(SETUP),
        markdown(
            r"""
            ## 1. 模型与解析公式

            令 $X_0=x_0$ 为固定整数，反应为

            \[
            \varnothing \xrightarrow{k} X,\qquad X \xrightarrow{\gamma}\varnothing,
            \qquad S=\begin{bmatrix}1&-1\end{bmatrix}.
            \]

            记 $p(t)=e^{-\gamma t}$、$\lambda=k/\gamma$。每个初始个体独立存活，后来迁入的个体数服从
             filtered Poisson 过程，因此

            \[
            \mu(t)=x_0p(t)+\lambda(1-p(t)),
            \]

            \[
            \operatorname{Var}X(t)=x_0p(t)(1-p(t))+\lambda(1-p(t)).
            \]

            终态精确分布是 $\operatorname{Binomial}(x_0,p(t))$ 与
            $\operatorname{Poisson}(\lambda(1-p(t)))$ 的卷积；稳态为 $\operatorname{Poisson}(\lambda)$。
            """
        ),
        code(
            """
            from scipy.stats import binom, poisson

            seed = 20261210
            x0 = 12
            birth_rate = 8.0
            death_rate = 2.0
            grid = np.linspace(0.0, 4.0, 161)
            problem = cw.birth_death_problem(
                k_birth=birth_rate,
                k_death=death_rate,
                x0=x0,
                time_span=(0.0, 4.0),
                output_grid=grid,
            )
            ensemble = cw.simulate(
                cw.compile(problem, "SSA"), rng=seed, ensemble_size=400,
            )
            assert isinstance(ensemble, cw.EnsembleResult)
            counts = ensemble.states[:, :, 0]
            empirical_mean = counts.mean(axis=0)
            empirical_variance = counts.var(axis=0, ddof=1)

            survival = np.exp(-death_rate * grid)
            stationary_mean = birth_rate / death_rate
            exact_mean = x0 * survival + stationary_mean * (1.0 - survival)
            exact_variance = (
                x0 * survival * (1.0 - survival)
                + stationary_mean * (1.0 - survival)
            )

            print("State order:", problem.model.state_order)
            print("State-change matrix:\\n", cw.state_change_matrix(problem.model))
            print("Ensemble shape [member, time, state]:", ensemble.states.shape)
            print("Seed:", seed, "| members:", len(ensemble.members))
            print("Stationary mean k/gamma:", stationary_mean)
            """
        ),
        markdown(
            """
            ## 2. 样本轨迹

            每条轨迹保持非负整数计数；淡色线为前 12 个成员，粗线为 400 个成员的经验均值。
            """
        ),
        code(
            """
            fig, axis = plt.subplots(figsize=(10, 4.5))
            for member in range(12):
                axis.step(grid, counts[member], where="post", alpha=0.28, lw=0.9)
            axis.plot(grid, empirical_mean, color="black", lw=2.2, label="400-member empirical mean")
            axis.axhline(stationary_mean, color="tab:red", ls="--", label="stationary mean k/γ")
            axis.set(
                title="Birth–death SSA sample paths",
                xlabel="time (s)", ylabel="X(t), molecule count",
            )
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 3. 均值与方差对照

            蓝线为解析结果，黑色虚线为 SSA 经验估计。方差公式同时包含初始个体的二项存活涨落和
            后续出生个体的 Poisson 涨落，不能只保留其中一项。
            """
        ),
        code(
            """
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
            axes[0].plot(grid, exact_mean, lw=2.3, label="analytical mean")
            axes[0].plot(grid, empirical_mean, "k--", lw=1.5, label="SSA empirical mean")
            axes[0].set(title="Mean", xlabel="time (s)", ylabel="E[X(t)]")
            axes[1].plot(grid, exact_variance, lw=2.3, label="analytical variance")
            axes[1].plot(grid, empirical_variance, "k--", lw=1.5, label="SSA empirical variance")
            axes[1].set(title="Variance", xlabel="time (s)", ylabel="Var[X(t)]")
            for axis in axes:
                axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            for index in (0, 80, 160):
                print(
                    f"t={grid[index]:.2f}: mean empirical/exact = "
                    f"{empirical_mean[index]:.3f}/{exact_mean[index]:.3f}; "
                    f"variance empirical/exact = {empirical_variance[index]:.3f}/{exact_variance[index]:.3f}"
                )
            """
        ),
        markdown(
            r"""
            ## 4. 终态分布与稳态 Poisson 对照

            终态直方图使用离散整数柱。橙色阶梯线是由初始个体存活分布与新个体 Poisson 分布卷积得到的
            **有限时间精确分布**；绿色虚线是稳态 $\operatorname{Poisson}(k/\gamma)$。
            本例 $t=4$ 已接近稳态，但两条曲线在概念上并不混同。
            """
        ),
        code(
            """
            terminal = counts[:, -1]
            support = np.arange(0, max(25, int(terminal.max()) + 3))
            p_final = float(survival[-1])
            immigration_mean = stationary_mean * (1.0 - p_final)
            survivors_pmf = binom.pmf(np.arange(x0 + 1), x0, p_final)
            immigration_pmf = poisson.pmf(support, immigration_mean)
            finite_time_pmf = np.convolve(immigration_pmf, survivors_pmf)[: len(support)]
            stationary_pmf = poisson.pmf(support, stationary_mean)
            empirical_pmf = np.bincount(terminal, minlength=len(support))[: len(support)] / len(terminal)

            fig, axis = plt.subplots(figsize=(10, 4.8))
            axis.bar(support, empirical_pmf, width=0.82, alpha=0.45, label="SSA terminal histogram (t=4)")
            axis.step(support, finite_time_pmf, where="mid", lw=2.2, label="exact finite-time distribution")
            axis.plot(support, stationary_pmf, "g--o", ms=3.5, lw=1.5, label="stationary Poisson(k/γ)")
            axis.set(
                title="Terminal count distribution",
                xlabel="X(4)", ylabel="probability", xticks=support[::2],
            )
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            exact_terminal_mean = float(np.sum(support * finite_time_pmf))
            exact_terminal_variance = float(np.sum((support - exact_mean[-1]) ** 2 * finite_time_pmf))
            print(f"Terminal empirical mean/variance: {terminal.mean():.4f} / {terminal.var(ddof=1):.4f}")
            print(f"Terminal exact mean/variance:     {exact_terminal_mean:.4f} / {exact_terminal_variance:.4f}")
            print(f"Stationary Poisson mean/variance: {stationary_mean:.4f} / {stationary_mean:.4f}")
            print(f"Initial-survival probability at t=4: {p_final:.8f}")
            """
        ),
        markdown(
            """
            ## 小结

            该线性实例同时检查反应计量方向、SSA 整数轨迹、集合轴顺序、固定随机种子和解析统计。
            它不构成对非线性系统、连续近似或其他尚未声明后端的验证。
            """
        ),
    ]
    return notebook(cells)


def stage_b_inference() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
            # 阶段 B：合成计数回拟合、预测检验与跨尺度报告

            本 Notebook 展示 Cytoweave **阶段 B 的首个可运行纵向切片**。全部数据由固定种子的合成模型生成，
            不是实验测量。当前拟合范围严格限定为：无计划事件的 ODE、Poisson／负二项条件计数观测、
            解析前向灵敏度与 L-BFGS-B。SOFT 约束求导、事件跳变求导、SSA 路径求导和 Bayesian 后验不在本切片内。
            """
        ),
        code(SETUP),
        markdown(
            r"""
            ## 1. 合成系统与条件观测

            对线性出生–死亡系统，确定性扩展为

            \[
            \dot x=k-\gamma x,\qquad x(0)=12,
            \]

            真实合成参数为 $k=8,\gamma=2$。观测核只作用于已经模拟的状态：

            \[
            Y(t_i)\mid x(t_i)\sim\operatorname{Poisson}(\mu_i),\qquad \mu_i=20x(t_i).
            \]

            这里的 Poisson 是给定 ODE 潜在均值后的**条件观测模型**，不是精确 CME 边际分布。
            两个参数显式标记为 `trainable`；其声明未给优化器单独设置 bounds，拟合器从 `nonnegative`
            定义域推导下界。初始猜测为 $k=4,\gamma=1$。
            """
        ),
        code(
            """
            grid = np.linspace(0.0, 3.0, 31)
            base = cw.birth_death_problem(
                k_birth=8.0, k_death=2.0, x0=12,
                time_span=(0.0, 3.0), output_grid=grid,
            )
            parameters = tuple(
                item.updated(trainable=True, bounds=None)
                for item in base.model.parameters
            )
            model = base.model.updated(parameters=parameters)
            kernel = cw.poisson_count_kernel(
                "synthetic_counts", ("X",), scale=20.0, observed_axes=("time",),
            )
            model = cw.bind_observation(model, kernel)
            truth_problem = base.updated(model=model)
            truth = cw.simulate(cw.compile(truth_problem, "ODE"), rng=20261202)
            sample = cw.observe(kernel, truth, None, 20261203)
            data = {
                "kernel_ref": kernel.id,
                "values": sample.values,
                "axes": sample.axes,
                "unit": sample.unit,
                "missing_mask": sample.missing_mask,
                "times": tuple(truth_problem.output_grid),
            }
            initial_problem = truth_problem.updated(
                parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
            )
            initial = cw.simulate(cw.compile(initial_problem, "ODE"), rng=20261202)

            print("Observed array:", sample.values.shape, sample.axes)
            print("True parameters:", dict(truth_problem.parameter_bindings))
            print("Initial guess:", dict(initial_problem.parameter_bindings))
            print("Observation semantics:", kernel.design_requirements["semantics"])
            """
        ),
        markdown(
            r"""
            ## 2. 前向灵敏度与模拟回拟合

            对参数顺序 $\vartheta=(k,\gamma)$，后端联立积分

            \[
            \dot x=b(x,\vartheta),\qquad
            \dot J=b_xJ+b_\vartheta,\qquad J(0)=0,
            \]

            其中 $J=\partial x/\partial\vartheta$ 的轴固定为 `[time, state, parameter]`。
            目标为条件计数负对数似然，梯度由同一条增广 ODE 给出。每次候选参数都生成新的不可变
            `ProblemSpec` 和编译产物，不改写输入问题。
            """
        ),
        code(
            """
            fit_result = cw.fit(
                initial_problem,
                data,
                ("k_birth", "k_death"),
                {"backend": "ODE", "optimizer": "L-BFGS-B", "maxiter": 150},
            )
            assert fit_result.converged, fit_result.convergence
            assert initial_problem.parameter_bindings["k_birth"] == 4.0
            assert initial_problem.parameter_bindings["k_death"] == 1.0

            fitted = fit_result.simulation
            fig, axis = plt.subplots(figsize=(10, 4.8))
            axis.scatter(grid, sample.values, s=22, alpha=0.6, label="synthetic Poisson counts")
            axis.plot(grid, 20.0 * truth.states[:, 0], "k--", lw=1.8, label="20 × true ODE state")
            axis.plot(grid, 20.0 * initial.states[:, 0], lw=1.5, label="20 × initial ODE state")
            axis.plot(grid, 20.0 * fitted.states[:, 0], lw=2.2, label="20 × fitted ODE state")
            axis.set(
                title="Synthetic count refit by forward-sensitivity gradients",
                xlabel="time (s)", ylabel="conditional observation mean / count",
            )
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            print("Convergence:", dict(fit_result.convergence))
            print("Fitted parameters:", dict(fit_result.fitted_parameters))
            print("Initial/final objective:", fit_result.convergence["initial_objective"], fit_result.objective.total)
            print("Input problem digest preserved:", fit_result.input_problem_digest == initial_problem.problem_digest)
            """
        ),
        code(
            """
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
            for index, axis in enumerate(axes):
                axis.plot(
                    fitted.time, fitted.sensitivities[:, 0, index], lw=2.2,
                    label=f"∂X/∂{fitted.parameter_axis[index]}",
                )
                axis.axhline(0.0, color="black", lw=0.7)
                axis.set(xlabel="time (s)", ylabel="state per parameter unit")
                axis.legend(frameon=False)
            fig.suptitle("Forward sensitivities at the fitted candidate")
            fig.tight_layout()
            plt.show()

            print("Sensitivity axes:", fitted.sensitivity_axes)
            print("Parameter axis:", fitted.parameter_axis)
            print("Local Fisher rank:", fit_result.identifiability["local_rank"], "of 2")
            print("Singular values:", fit_result.identifiability["singular_values"])
            print("Scope:", fit_result.identifiability["scope"])
            print("Disabled claims:", fit_result.disabled_claims)
            """
        ),
        markdown(
            r"""
            ## 3. 参数自助法预测检验

            在拟合参数处独立复制条件计数观测，并比较预注册的均值、方差和零比例。该过程是
            **parametric bootstrap**，不是从 Bayesian 后验抽样；区间是观测复制统计量的经验区间，
            不是潜在均值的置信带。局部 Fisher 满秩也不证明全局结构可识别性或参数唯一恢复。
            """
        ),
        code(
            """
            check_spec = {
                "statistics": ("mean", "variance", "zero_proportion"),
                "replicates": 200,
                "seed": 20261204,
                "alpha": 0.01,
                "interval": 0.95,
            }
            predictive = cw.posterior_predictive_check(fit_result, check_spec)
            replay = cw.posterior_predictive_check(fit_result, check_spec)
            np.testing.assert_array_equal(predictive.replicates, replay.replicates)

            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
            for axis, check in zip(axes, predictive.checks):
                if check.statistic == "mean":
                    replicated = predictive.replicates.mean(axis=1)
                elif check.statistic == "variance":
                    replicated = predictive.replicates.var(axis=1, ddof=1)
                else:
                    replicated = (predictive.replicates == 0).mean(axis=1)
                axis.hist(replicated, bins=18, alpha=0.65, color="tab:blue")
                axis.axvline(check.observed, color="tab:red", lw=2, label="observed")
                axis.axvline(check.replicate_mean, color="black", ls="--", lw=1.3, label="replicate mean")
                axis.set(title=check.statistic, xlabel="replicate statistic", ylabel="frequency")
                axis.legend(frameon=False, fontsize=8)
            fig.suptitle(f"Parametric-bootstrap predictive checks: {predictive.status.value}")
            fig.tight_layout()
            plt.show()

            for check in predictive.checks:
                print(check)
            print("Sampling semantics:", predictive.sampling_semantics)
            """
        ),
        code(
            """
            lower, median, upper = np.quantile(
                predictive.replicates, [0.025, 0.5, 0.975], axis=0,
            )
            fig, axis = plt.subplots(figsize=(10, 4.6))
            axis.fill_between(grid, lower, upper, alpha=0.25, label="95% observation-replicate interval")
            axis.plot(grid, median, lw=1.8, label="replicate median")
            axis.scatter(grid, sample.values, s=20, color="tab:red", alpha=0.65, label="observed synthetic counts")
            axis.plot(grid, 20.0 * fitted.states[:, 0], "k--", lw=1.5, label="fitted conditional mean")
            axis.set(
                title="Count predictive replicates at the fitted candidate",
                xlabel="time (s)", ylabel="observed count",
            )
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            """
        ),
        markdown(
            r"""
            ## 4. SSA／CLE／ODE 跨尺度弱统计报告

            另一个线性出生–死亡实例在 $\Omega=(8,16,32)$ 上比较终时刻弱统计。质量作用常数按
            $c_\Omega=c\Omega^{1-m}$ 映射，SSA 的计数统计转换为 $X/\Omega$。报告检查集合均值相对 ODE
            的预注册容差，以及 $\log(\operatorname{Var})\sim\log(\Omega)$ 的斜率是否接近 $-1$。
            这是独立采样的有限时间弱统计对照，不是路径耦合、强误差或唯一性证明。
            """
        ),
        code(
            """
            cross_problem = cw.birth_death_problem(
                k_birth=4.0, k_death=0.25, x0=16,
                time_span=(0.0, 0.5), output_grid=(0.0, 0.5),
            )
            cross_spec = {
                "problem": cross_problem,
                "initial_concentration": {"X": 16.0},
                "ensemble_size": 96,
                "seed": 20261203,
                "cle_dt": 0.01,
                "mean_closed": True,
                "slope_atol": 0.8,
                "mean_z": 4.0,
                "slope_z": 2.0,
            }
            consistency = cw.cross_scale_check(
                cross_problem.model, (8.0, 16.0, 32.0), cross_spec,
            )
            assert consistency.status is cw.TestStatus.PASS, consistency.diagnostics

            omega = consistency.omega_grid
            ssa_variance = np.array([point.ssa_variance[0] for point in consistency.points])
            cle_variance = np.array([point.cle_variance[0] for point in consistency.points])
            ssa_mean = np.array([point.ssa_mean[0] for point in consistency.points])
            cle_mean = np.array([point.cle_mean[0] for point in consistency.points])
            ssa_se = np.array([point.ssa_mean_se[0] for point in consistency.points])
            cle_se = np.array([point.cle_mean_se[0] for point in consistency.points])
            ode_mean = np.array([point.ode_mean[0] for point in consistency.points])

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
            axes[0].loglog(omega, ssa_variance, "o-", label="SSA Var(X/Ω)")
            axes[0].loglog(omega, cle_variance, "s-", label="CLE terminal variance")
            axes[0].loglog(
                omega, ssa_variance[0] * omega[0] / omega, "k--",
                label="reference slope −1",
            )
            axes[0].set(title="Normalized fluctuation scaling", xlabel="Ω", ylabel="terminal variance")
            axes[1].errorbar(omega, ssa_mean, yerr=ssa_se, fmt="o-", capsize=3, label="SSA mean ± 1 SE")
            axes[1].errorbar(omega, cle_mean, yerr=cle_se, fmt="s-", capsize=3, label="CLE mean ± 1 SE")
            axes[1].plot(omega, ode_mean, "k--", label="ODE reference")
            axes[1].set(title="Terminal weak means", xlabel="Ω", ylabel="X/Ω at t=0.5")
            for axis in axes:
                axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            plt.show()

            print("Cross-scale status:", consistency.status.value)
            print("SSA variance slopes:", consistency.ssa_variance_slope)
            print("CLE variance slopes:", consistency.cle_variance_slope)
            print("SSA/CLE slope statuses:", consistency.ssa_slope_status, consistency.cle_slope_status)
            print("Scope:", consistency.scope)
            for limitation in consistency.limitations:
                print("Limitation:", limitation)
            """
        ),
        markdown(
            """
            ## 验收边界

            本例完成了合成 ODE＋Poisson 数据回拟合、解析灵敏度、局部 Fisher 秩诊断、固定种子参数自助法
            预测检验，以及线性系统的跨尺度弱统计报告。它不构成 SOFT 残差求导、事件灵敏度、
            Bayesian 后验不确定性、全局可识别性或实验有效性的证据。
            """
        ),
    ]
    return notebook(cells)


def stage_c_dde_stability() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
            # 阶段 C：固定时延与局部定性分析

            本 Notebook 展示 Cytoweave **阶段 C 的首个可运行纵向切片**：固定离散时延的速率自变量、
            纯数据常数历史、自治 ODE 平衡点搜索、解析 Jacobian 与局部特征值分类。所有数值均为合成解析例。
            本切片不实现 DAE、时延谱、分岔延拓、DDE 集合或灵敏度。
            """
        ),
        code(SETUP),
        markdown(
            r"""
            ## 1. 常数历史下的延迟衰减

            对单状态通道使用
            \[
            \dot x(t)=-\gamma x(t-\tau),\qquad x(s)=x_0,\quad s\in[-\tau,0],
            \]
            取 $x_0=4,\gamma=0.25,\tau=0.5$。`delay` 在此明确表示**速率自变量延迟**，不是完成时延事件队列。
            分段法每段至多推进最小正时延，过去状态来自常数历史或已完成段的密集解。

            第一段 $0\le t\le\tau$ 为 $x=x_0-\gamma x_0t$；第二段 $\tau\le t\le2\tau$ 为
            \[
            x=x_0(1-\gamma\tau)-\gamma x_0\left[(t-\tau)-\frac12\gamma(t-\tau)^2\right].
            \]
            """
        ),
        code(
            """
            delay_grid = np.linspace(0.0, 1.0, 201)
            delay_problem = cw.delayed_decay_problem(
                gamma=0.25, tau=0.5, x0=4.0,
                time_span=(0.0, 1.0), output_grid=delay_grid,
            )
            delay_result = cw.simulate(
                cw.compile(delay_problem, "DDE", {"rtol": 1e-10, "atol": 1e-12}),
                rng=20261203,
            )
            assert isinstance(delay_result, cw.SimulationResult)

            exact = np.empty_like(delay_grid)
            first = delay_grid <= 0.5
            exact[first] = 4.0 - 0.25 * 4.0 * delay_grid[first]
            shifted = delay_grid[~first] - 0.5
            exact[~first] = 4.0 * (1.0 - 0.25 * 0.5) - 0.25 * 4.0 * (
                shifted - 0.5 * 0.25 * shifted**2
            )
            delay_error = float(np.max(np.abs(delay_result.states[:, 0] - exact)))
            assert delay_error < 2e-10

            fig, axis = plt.subplots(figsize=(10, 4.6))
            axis.plot([-0.5, 0.0], [4.0, 4.0], lw=2.2, label="constant history φ(t)")
            axis.plot(delay_result.time, delay_result.states[:, 0], lw=2.2, label="DDE method of steps")
            axis.plot(delay_grid, exact, "k--", lw=1.3, label="two-step analytical solution")
            axis.axvline(0.0, color="grey", lw=0.8)
            axis.set(title="Fixed delay in the rate argument", xlabel="time", ylabel="X(t)")
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            print("Maximum absolute two-step analytical error:", delay_error)
            print("History:", dict(delay_problem.initial.phi))
            print("Delay semantics: a(x(t−τ),t); empty event memory:", dict(delay_problem.initial.event_memory0))
            """
        ),
        markdown(
            r"""
            ## 2. 多初猜平衡搜索与解析 Jacobian

            采用一维正反馈
            \[
            \dot x=\alpha\frac{1+x^2}{\rho+x^2}-kx,
            \qquad \alpha=10,\ \rho=20,\ k=1.
            \]
            生产项和降解项都由同一个 `RateDAG` 反应核心求值。下面的根只表示由四个给定初猜
            收敛到并按绝对容差去重的结果；**没有据此声称一般模型的根完备或唯一**。
            """
        ),
        code(
            """
            feedback = cw.positive_feedback_problem()
            compiled_feedback = cw.compile(feedback, "ODE")
            root_set = cw.equilibria(
                compiled_feedback, None,
                ({"X": 0.1}, {"X": 1.0}, {"X": 3.0}, {"X": 12.0}),
            )
            assert len(root_set) == 3
            reports = [cw.stability(compiled_feedback, point) for point in root_set]
            assert [item.classification for item in reports] == ["stable", "unstable", "stable"]

            x_curve = np.linspace(0.0, 10.0, 601)
            theta = dict(feedback.parameter_bindings)
            production = theta["alpha"] * (1.0 + x_curve**2) / (theta["rho"] + x_curve**2)
            degradation = theta["k"] * x_curve
            colors = {"stable": "tab:green", "unstable": "tab:red", "undetermined": "tab:orange"}

            fig, axis = plt.subplots(figsize=(10, 4.8))
            axis.plot(x_curve, production, lw=2.1, label="production")
            axis.plot(x_curve, degradation, lw=2.1, label="degradation")
            for point, report in zip(root_set, reports):
                value = point.values[0]
                axis.scatter(value, theta["k"] * value, s=55, color=colors[report.classification], zorder=3)
                axis.axvline(value, color=colors[report.classification], lw=0.9, alpha=0.6)
            axis.set(title="Three roots reached from the registered initial guesses", xlabel="X", ylabel="rate")
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()

            print("Root residual tolerance:", root_set.residual_atol)
            print("X | residual inf-norm | Jacobian | eigenvalue | local class")
            for point, report in zip(root_set, reports):
                print(
                    f"{point.values[0]:.12f} | {point.residual_norm:.3e} | "
                    f"{report.jacobian[0, 0]: .9f} | {report.eigenvalues[0]: .9f} | {report.classification}"
                )
            print("Disabled claims:", root_set.disabled_claims)
            """
        ),
        markdown(
            r"""
            ## 3. 局部双稳现象，而非完整分岔结论

            三条不同初态的 ODE 轨迹分别趋向低、低、高平衡根。该图只展示本参数点的局部双稳现象；
            它没有扫描参数轴，也没有给出分岔点、完整双稳参数区或全局吸引域。
            """
        ),
        code(
            """
            trajectory_grid = np.linspace(0.0, 30.0, 601)
            fig, axis = plt.subplots(figsize=(10, 4.8))
            for initial in (0, 1, 3):
                problem = cw.positive_feedback_problem(
                    x0=initial, time_span=(0.0, 30.0), output_grid=trajectory_grid,
                )
                trajectory = cw.simulate(cw.compile(problem, "ODE"), rng=20261203)
                assert isinstance(trajectory, cw.SimulationResult)
                axis.plot(trajectory.time, trajectory.states[:, 0], lw=2.0, label=f"X(0)={initial}")
            for point, report in zip(root_set, reports):
                axis.axhline(
                    point.values[0], color=colors[report.classification], ls="--", lw=1.0,
                    label=f"{report.classification}: X*={point.values[0]:.3f}",
                )
            axis.set(title="Local bistable behaviour at one fixed parameter point", xlabel="time", ylabel="X(t)")
            axis.legend(frameon=False, ncol=2, fontsize=8)
            fig.tight_layout()
            plt.show()
            print("Compiled digest:", compiled_feedback.digest)
            print("Scope:", root_set.scope)
            """
        ),
        markdown(
            """
            ## 验收边界

            本例验证了常数历史下的两段延迟衰减解析解、平衡根残差、解析 Jacobian 和局部稳定性分类。
            非双曲点返回未决；时延后端不会进入 SSA／CLE。DAE、完整时延特征谱、分岔扫描、事件时延队列、
            DDE 集合与灵敏度仍属于未实现范围。
            """
        ),
    ]
    return notebook(cells)


def stage_c_dae_bifurcation() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # 阶段 C：DAE、振荡与有限网格分岔扫描

            本 Notebook 用四个**合成解析／定性实例**验收半显式指数一 DAE、Brusselator、延迟负反馈和参数扫描。
            参数扫描只展示给定初猜所能到达的根，以及相邻参数样本之间的根数／局部稳定性变化区间；
            它不枚举完整分支，也不计算精确分岔点。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 半显式指数一 DAE 的闭式解对照

            采用 $x'=k-z$、$0=z-\gamma x-\beta$，且初始 $z_0=\gamma x_0+\beta$。
            消去代数变量后 $x'=k-\beta-\gamma x$，因此
            $x(t)=x_\ast+(x_0-x_\ast)e^{-\gamma t}$，$x_\ast=(k-\beta)/\gamma$。
            后端逐步求解 $g(x,z)=0$，不会把不一致的 $z_0$ 静默投影到代数流形。
        """),
        code("""
            problem = cw.linear_dae_problem()
            compiled = cw.compile(problem, "DAE", {"rtol": 1e-10, "atol": 1e-12})
            result = cw.simulate(compiled, rng=20261203)
            assert isinstance(result, cw.DAEResult)
            steady = (2.0 - 0.5) / 0.5
            exact = steady * (1.0 - np.exp(-0.5 * result.time))
            error = float(np.max(np.abs(result.states[:, 0] - exact)))
            assert error < 5e-10
            assert cw.evaluate_constraints(compiled, result).valid

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            axes[0].plot(result.time, result.states[:, 0], lw=2.2, label="DAE dynamic X")
            axes[0].plot(result.time, exact, "k--", lw=1.2, label="closed-form X")
            axes[0].set(title="Dynamic state", xlabel="time (s)", ylabel="X")
            axes[1].plot(result.time, result.algebraic_states[:, 0], lw=2.2, color="tab:orange", label="solved algebraic Z")
            axes[1].plot(result.time, 0.5 * exact + 0.5, "k--", lw=1.2, label="closed-form Z")
            axes[1].set(title="Algebraic state on a separate axis", xlabel="time (s)", ylabel="Z (1/s)")
            for axis in axes:
                axis.legend(frameon=False)
            fig.suptitle(f"Index-one DAE; maximum dynamic error = {error:.2e}")
            fig.tight_layout()
            plt.show()
            print("Algebraic residual inf-norm:", np.max(np.abs(result.algebraic_residuals)))
            print("Algebraic axis:", result.algebraic_axis)
        """),
        markdown(r"""
            ## 2. 正反馈模型的显式参数网格

            对 $\dot x=\alpha(1+x^2)/(\rho+x^2)-kx$ 扫描 $\rho$。每一点重新生成并编译不可变问题；
            除三个预注册初猜外，还把上一点到达的根作为延续初猜。灰色带只表示**观测到签名变化的样本区间**。
        """),
        code("""
            feedback = cw.positive_feedback_problem()
            base = cw.compile(feedback, "ODE")
            scan = cw.bifurcation_scan(
                base, "rho",
                {"values": np.linspace(10.0, 30.0, 21),
                 "initial_guesses": ({"X": 0.1}, {"X": 2.0}, {"X": 8.0})},
            )
            colors = {"stable": "tab:green", "unstable": "tab:red", "undetermined": "tab:orange"}
            fig, axis = plt.subplots(figsize=(10.5, 4.8))
            for point in scan.points:
                for equilibrium, report in zip(point.equilibria, point.stability_reports):
                    axis.scatter(point.parameter_value, equilibrium.values[0], s=30,
                                 color=colors[report.classification], alpha=0.8)
            for interval in scan.change_intervals:
                axis.axvspan(interval.lower, interval.upper, color="grey", alpha=0.15)
            axis.set(title="Roots reached on an explicit finite parameter grid",
                     xlabel="rho", ylabel="equilibrium X")
            fig.tight_layout()
            plt.show()
            for point in scan.points:
                print(f"rho={point.parameter_value:4.1f}: {dict(point.signature)}")
            print("Change intervals:", [(item.lower, item.upper) for item in scan.change_intervals])
            print("Scope:", scan.scope)
        """),
        markdown(r"""
            ## 3. Brusselator 与延迟负反馈

            Brusselator 满足 $X'=A-(B+1)X+X^2Y$、$Y'=BX-X^2Y$；默认 $B>1+A^2$。
            延迟例满足 $X'=\beta/[1+X(t-\tau)^n]-\gamma X$，仅作为造血负反馈的数学 caricature，
            未做实验校准。图中非平稳尾段是有限时窗的数值观察，不是周期轨道唯一性或临床结论。
        """),
        code("""
            brusselator = cw.brusselator_problem()
            oscillation = cw.simulate(cw.compile(brusselator, "ODE"), rng=20261203)
            assert isinstance(oscillation, cw.SimulationResult)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
            tail = oscillation.time >= 25.0
            axes[0].plot(oscillation.time[tail], oscillation.states[tail, 0], label="X")
            axes[0].plot(oscillation.time[tail], oscillation.states[tail, 1], label="Y")
            axes[0].set(title="Brusselator tail on the demonstrated horizon", xlabel="time", ylabel="state")
            axes[1].plot(oscillation.states[tail, 0], oscillation.states[tail, 1], lw=1.5)
            axes[1].set(title="Tail phase projection", xlabel="X", ylabel="Y")
            axes[0].legend(frameon=False)
            fig.tight_layout()
            plt.show()
            print("Tail X range:", np.ptp(oscillation.states[tail, 0]))
        """),
        code("""
            delayed = cw.delayed_hematopoietic_feedback_problem()
            delayed_result = cw.simulate(cw.compile(delayed, "DDE"), rng=20261203)
            assert isinstance(delayed_result, cw.SimulationResult)
            fig, axis = plt.subplots(figsize=(10.5, 4.5))
            axis.plot([-2.0, 0.0], [0.5, 0.5], "k--", label="constant history")
            axis.plot(delayed_result.time, delayed_result.states[:, 0], lw=1.8, label="delayed DDE trajectory")
            axis.set(title="Synthetic delayed negative feedback; no experimental calibration",
                     xlabel="time", ylabel="X")
            axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            print("Final-quarter range:", np.ptp(delayed_result.states[-400:, 0]))
            print("Disabled scan claims:", scan.disabled_claims)
        """),
    ]
    return notebook(cells)


def stage_d_spatial_population_reduction() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # 阶段 D：空间、群体与降维

            本 Notebook 验收一维有限体积反应–扩散、显式边界通量、带源分裂算子和版本化线性／图解码器。
            所有数值均为合成实例。空间扩散系数 $D_{sp}$ 是 PDE 的 length²/time 参数，
            与随机系统的单位时间协方差 $D_{qv}=GG^\top$ 不混用；未归一化数密度与概率密度分别记录。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 纯扩散模态与三类边界

            零通量 Neumann 例使用 $u=2+\cos(\pi x/L)e^{-D\pi^2t/L^2}$，总质量应保持不变。
            零 Dirichlet 例使用 $u=\sin(\pi x/L)e^{-D\pi^2t/L^2}$，正外向通量使总质量下降。
            周期例的左右端是配对界面，不存在虚构的“零外边界通量”轴。
        """),
        code("""
            profiles = ("neumann_cosine", "dirichlet_sine", "periodic_sine")
            results = {}
            for profile in profiles:
                problem = cw.diffusion_field_problem(profile=profile)
                result = cw.simulate(cw.compile(problem, "RD_PDE", {"rtol": 1e-10, "atol": 1e-12}), rng=20261203)
                assert isinstance(result, cw.RDResult)
                assert np.max(np.abs(result.mass_balance_residual)) < 1e-9
                results[profile] = result

            fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
            for axis, profile in zip(axes, profiles):
                result = results[profile]
                axis.plot(result.space, result.states[0, :, 0], "k--", lw=1.2, label="initial")
                axis.plot(result.space, result.states[-1, :, 0], lw=2.0, label="finite volume, final")
                axis.set(title=profile, xlabel="space (μm)", ylabel="U")
                axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            plt.show()
            for profile, result in results.items():
                print(profile, "mass initial/final:", result.mass[0, 0], result.mass[-1, 0],
                      "boundary axis:", result.boundary_axis)
        """),
        markdown(r"""
            ## 2. 局部反应与总质量平衡

            反应–扩散例为 $U_t=k-\gamma U+D_{sp}U_{xx}$，两端零通量。局部反应仍由同一反应核心求值。
            总质量应满足 $M'=kL-\gamma M$；残差定义为
            $M'-M'_{reaction}+J_{left}^{out}+J_{right}^{out}$。
        """),
        code("""
            rd_problem = cw.reaction_diffusion_problem()
            rd_model = cw.add_constraint(rd_problem.model, cw.boundary_flux("boundary_mass", hardness="HARD"))
            rd_problem = rd_problem.updated(model=rd_model)
            rd_compiled = cw.compile(rd_problem, "RD_PDE", {"rtol": 1e-10, "atol": 1e-12})
            rd = cw.simulate(rd_compiled, rng=20261203)
            assert isinstance(rd, cw.RDResult)
            assert cw.evaluate_constraints(rd_compiled, rd).valid
            expected_mass = rd.mass[0, 0] * np.exp(-0.4 * rd.time) + 0.3 / 0.4 * (1 - np.exp(-0.4 * rd.time))

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            for index in (0, 10, 25, 50):
                axes[0].plot(rd.space, rd.states[index, :, 0], label=f"t={rd.time[index]:.2f}")
            axes[0].set(title="Reaction–diffusion field", xlabel="space (μm)", ylabel="U")
            axes[1].plot(rd.time, rd.mass[:, 0], lw=2.2, label="finite-volume mass")
            axes[1].plot(rd.time, expected_mass, "k--", lw=1.2, label="integrated mass ODE")
            axes[1].set(title="Zero-flux total mass", xlabel="time (s)", ylabel="mass")
            for axis in axes:
                axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            plt.show()
            print("Maximum mass-balance residual:", np.max(np.abs(rd.mass_balance_residual)))
            print("Spatial semantics:", rd.discretization)
        """),
        markdown(r"""
            ## 3. 分裂核与离散加权伴随

            采用 $Ln=-(b+d)n+K_w^\top(bn)+sn$ 和
            $L^\ast\phi=b(\sum_yw_yK_{xy}\phi_y-\phi_x)-d\phi+s\phi$。
            验收等式为 $\langle\phi,Ln\rangle_w=\langle L^\ast\phi,n\rangle_w$。
            每个母细胞的期望女儿数由 $\sum_yw_yK_{xy}$ 给出，不默认等于一。
        """),
        code("""
            support = np.linspace(0, 1, 5)
            weights = np.full(5, 0.25)
            division = np.zeros((5, 5))
            for index in range(5):
                division[index, index - 1 if index > 0 else index + 1] = 4.0
                division[index, index] = 4.0
            kernel = cw.PopulationKernel(
                support, weights, np.linspace(0.1, 0.3, 5), np.linspace(0.02, 0.06, 5),
                division, local_net_source=np.linspace(-0.01, 0.02, 5),
            )
            number_density = np.linspace(0.5, 1.5, 5)
            test_function = np.linspace(-0.2, 0.8, 5)
            rate = cw.nonlocal_generator_apply(number_density, kernel)
            pairing = cw.weighted_adjoint_pairing(number_density, test_function, kernel)
            probability = cw.normalize_population_density(number_density, kernel)
            assert abs(pairing) < 1e-13
            assert abs(probability.mass - 1.0) < 1e-14

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
            axes[0].plot(support, number_density, "o-", label="number density n")
            axes[0].plot(support, rate.values, "s-", label="generator Ln")
            axes[0].set(title="Source and division operator", xlabel="support", ylabel="density or rate")
            axes[1].bar(support, kernel.daughters_per_division, width=0.12, label="daughters per division")
            axes[1].set(title="Weighted daughter mass", xlabel="parent support", ylabel="expected daughters", ylim=(0, 2.5))
            for axis in axes:
                axis.legend(frameon=False)
            fig.tight_layout()
            plt.show()
            print("Weighted adjoint residual:", pairing)
            print("Number-density mass:", np.sum(weights * number_density), "normalized probability mass:", probability.mass)
        """),
        markdown(r"""
            ## 4. FPE 残差与版本化图解码器

            低维 FPE 残差显式接收密度、时间导数、drift、单位时间 diffusion 和源项，不直接求万维精确密度。
            图特征向量只定义表示映射；没有独立物理时间校准时，潜坐标距离不能解释为物理时间。
        """),
        code("""
            grid = np.linspace(-1, 1, 41)
            density = np.repeat((1 + grid**2)[None, :], 2, axis=0)
            zeros = np.zeros_like(density)
            fpe_evidence = {
                "density": density, "grid": grid, "time_derivatives": np.full_like(density, 2.0),
                "drift": zeros, "diffusion": np.full_like(density, 2.0),
                "source_rate": zeros, "nonlocal_rate": zeros, "measure": "number_density",
            }
            base = cw.birth_death_problem()
            fpe_model = cw.add_constraint(base.model, cw.fpe_number_density_residual("fpe_n", hardness="TEST"))
            fpe_report = cw.evaluate_constraints(base.updated(model=fpe_model), fpe_evidence)
            assert fpe_report.status is cw.TestStatus.PASS

            adjacency = np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]], dtype=float)
            decoder = cw.graph_spectral_decoder(
                adjacency, node_axis=("a","b","c","d"), latent_axis=("z1","z2"),
                decoder_id="path-graph", version="1.0.0",
            )
            tangent = cw.project_tangent(decoder, np.array([0.5, -0.2]))
            covariance = cw.transform_covariance(decoder, np.eye(2))

            fig, axis = plt.subplots(figsize=(8, 4.8))
            xy = decoder.matrix
            for i in range(3):
                axis.plot(xy[i:i+2, 0], xy[i:i+2, 1], color="grey", lw=1.2)
            axis.scatter(xy[:, 0], xy[:, 1], s=70)
            for index, name in enumerate(decoder.physical_axis):
                axis.annotate(name, (xy[index, 0], xy[index, 1]), xytext=(6, 5), textcoords="offset points")
            axis.set(title="Graph-spectral representation; coordinates are not physical time", xlabel="z1", ylabel="z2")
            fig.tight_layout()
            plt.show()
            print("FPE status / residual norm:", fpe_report.status.value, np.max(np.abs(fpe_report.residuals[0].values)))
            print("Projected tangent:", tangent)
            print("Transformed covariance:\\n", covariance)
            print("Decoder scope:", decoder.metadata["scope"])
        """),
    ]
    return notebook(cells)


def omics_data_ingestion() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
            # 组学数据接入：原始计数、坐标与语义边界

            本 Notebook 展示 Cytoweave **组学数据接入的首个可运行纵向切片**。矩阵由固定种子生成，
            明确属于**合成 UMI 计数**，不是实验测量。首版数据入口只接受不含 pickle／object 数组的 NPZ，
            并核验文件 SHA-256、整数支持域、显式轴、坐标、布尔缺测掩码、缺测原因和时间角色。

            通过检查只表示 **observation binding ready**。它不表示模拟或 ODE 拟合已就绪，
            更不表示唯一动力学反演、个体轨迹或实验生物学结论已经成立。
            """
        ),
        code(SETUP),
        markdown(
            r"""
            ## 1. 构造可寻址的合成计数文件

            数组轴固定为 `[state_ref, cell]`，三个 `state_ref` 坐标依次是三个合成基因。
            这里故意不按数组长度猜测基因轴，也不自动转置为 `[cell, gene]`。三个被遮蔽元素保留原计数，
            另由布尔掩码和逐元素原因排除；零不会被当成缺测标记。
            """
        ),
        code(
            """
            import hashlib

            data_directory = ROOT / "artifacts" / "synthetic_omics"
            data_directory.mkdir(parents=True, exist_ok=True)
            data_path = data_directory / "synthetic_scrna_counts.npz"

            rng = np.random.default_rng(20261203)
            genes = ("G1", "G2", "G3")
            cells = tuple(f"synthetic_cell_{index:02d}" for index in range(48))
            means = np.asarray([2.0, 8.0, 20.0])[:, None]
            counts = rng.poisson(means, size=(3, len(cells))).astype(np.int64)
            missing = np.zeros(counts.shape, dtype=bool)
            missing[0, 1] = True
            missing[1, 5] = True
            missing[2, 7] = True
            reasons = np.full(counts.shape, "", dtype="<U32")
            reasons[missing] = "synthetic QC exclusion"

            np.savez(
                data_path,
                values=counts,
                axes=np.asarray(["state_ref", "cell"]),
                missing_mask=missing,
                missing_reason=reasons,
                unit=np.asarray("molecule"),
                semantics=np.asarray("UMI_count"),
                coordinate__state_ref=np.asarray(genes),
                coordinate__cell=np.asarray(cells),
            )
            file_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
            print("Synthetic file:", data_path.relative_to(ROOT))
            print("SHA-256:", file_digest)
            print("Array [state_ref, cell]:", counts.shape, counts.dtype)
            print("Explicit missing entries:", int(missing.sum()))
            """
        ),
        markdown(
            r"""
            ## 2. 绑定 ObservationSpec 并加载

            `ObservationKernel` 仍负责无数据抽样；`ObservationSpec` 是独立的数据接入记录。
            下面的绑定引用同一个内核，并声明 `untimed` 单快照、样本清单、捕获模型及不可识别项。
            加载器计算实际文件字节摘要，然后逐轴核对状态顺序和细胞 ID；输入规格不被修改。
            """
        ),
        code(
            """
            model = cw.ModelSpec(
                entities=(cw.EntitySpec("cell", "cell_type"),),
                variables=tuple(
                    cw.VariableSpec(
                        gene, "cell", "state", "core", (), (), "molecule", "nonnegative_integer",
                    )
                    for gene in genes
                ),
                parameters=(cw.ParameterSpec("q", "1", "unit_interval", bounds=(0, 1)),),
                channels=(
                    cw.ReactionSpec("birth_G1", {}, {"G1": 1}, {"type": "registered", "version": "1"}),
                ),
                state_order=genes,
                channel_order=("birth_G1",),
            )
            kernel = cw.binomial_thinning_kernel(
                "synthetic_scrna", genes, "q", observed_axes=("cell",),
            )
            model = cw.bind_observation(model, kernel)
            problem = cw.ProblemSpec(
                model=model,
                parameter_bindings={"q": 0.25},
                initial=cw.StateInitial({gene: 20 for gene in genes}),
                time_span=(0.0, 1.0),
                boundary={},
                inputs={},
                context={},
                scheduled_events=(),
                approximations=(),
                output_grid=(0.0, 1.0),
            )
            spec = cw.ObservationSpec(
                spec_version="1.0.0",
                observation_id="synthetic_scrna",
                modality="scrna_seq",
                dataset_ref={
                    "uri": data_path.resolve().as_uri(),
                    "sha256": file_digest,
                    "media_type": "application/x-npz",
                },
                entity_map={
                    "map_version": "synthetic-genes-v1",
                    "entities": tuple(
                        {
                            "entity_id": gene, "entity_type": "gene",
                            "compartment": None, "external_ids": {},
                        }
                        for gene in genes
                    ),
                },
                observed_variables=(
                    {
                        "name": "Y", "values_ref": "values", "data_type": "integer",
                        "support": "nonnegative_integer", "unit": "molecule",
                        "semantics": "UMI_count", "axes": ("cell",),
                    },
                ),
                state={
                    "dynamic_layers": ("CME",),
                    "variables": tuple(
                        {
                            "state_id": gene, "entity_id": "cell",
                            "semantics": "molecule_count", "unit": "molecule",
                            "support": "nonnegative_integer", "volume_ref": None,
                        }
                        for gene in genes
                    ),
                    "physical_decoder_ref": None,
                },
                coordinates={
                    "cell_key": "cell", "sample_key": "sample", "entity_axis": "state_ref",
                    "time": {"kind": "untimed", "values_ref": None, "unit": None, "origin": None},
                },
                design={
                    "context_key": "context", "batch_key": "batch",
                    "sample_manifest_ref": "synthetic-manifest-v1",
                },
                observation_operator={
                    "kernel_ref": "synthetic_scrna", "operator_type": "thinning",
                    "expression_ref": "binomial_thinning:1.0",
                    "parameters": {"capture_efficiency": "q"},
                    "map_from_state_to_observation": "identity_before_thinning",
                },
                likelihood={
                    "family": "binomial", "support": "nonnegative_integer",
                    "dispersion_semantics": "technical_capture",
                    "parameter_refs": {"q": "q"},
                    "independence_assumptions": ("state_element",),
                },
                intended_claims=("distribution_fit",),
                identifiability={
                    "assumptions": ("known_q", "synthetic_data_only"),
                    "identifiable_parameter_refs": (),
                    "nonidentifiable_claims": (
                        "unique_dynamics", "individual_trajectory", "absolute_molecule_number",
                    ),
                },
                validation={
                    "compile_policy_ref": "synthetic-policy", "runtime_tests": (),
                    "random_seed_policy": {"algorithm": "PCG64"},
                    "model_digest": model.model_digest,
                },
            )
            binding = cw.attach_observation_data(problem, spec)
            model_digest_before = model.model_digest
            problem_digest_before = problem.problem_digest
            spec_digest_before = binding.observation_spec_digest
            dataset = cw.load_count_data(binding, data_path)
            assert cw.validate_count_data(binding, data_path).ok
            assert model.model_digest == model_digest_before
            assert problem.problem_digest == problem_digest_before
            assert binding.observation_spec_digest == spec_digest_before
            assert not dataset.values.flags.writeable
            assert not dataset.missing_mask.flags.writeable

            print("Observation:", dataset.observation_id)
            print("Axes / shape:", dataset.axes, dataset.shape)
            print("State order:", dataset.coordinates["state_ref"])
            print("Time role:", dict(dataset.time))
            print("Valid / missing:", dataset.n_valid, dataset.n_missing)
            print("Readiness:", dataset.readiness)
            """
        ),
        markdown(
            r"""
            ## 3. 原始计数分布

            直方图使用未遮蔽的原始整数计数，未做归一化、回归校正或潜空间变换。
            这些图只描述合成样本，不是 Poisson／NB 拟合优度检验，也不是后验预测检查。
            """
        ),
        code(
            """
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
            for index, (axis, gene) in enumerate(zip(axes, genes)):
                observed = dataset.values[index][~dataset.missing_mask[index]]
                support = np.arange(0, int(observed.max()) + 2)
                axis.hist(
                    observed, bins=np.arange(-0.5, int(observed.max()) + 1.5, 1),
                    color="tab:blue", alpha=0.72,
                )
                axis.axvline(observed.mean(), color="tab:red", lw=1.8, label="valid-count mean")
                axis.set(title=f"{gene}: raw synthetic UMI", xlabel="count", xticks=support[::4])
                axis.legend(frameon=False, fontsize=8)
            axes[0].set_ylabel("number of cells")
            fig.suptitle("Uncorrected integer counts; explicit mask applied only to displayed statistics")
            fig.tight_layout()
            plt.show()
            """
        ),
        markdown(
            r"""
            ## 4. 均值—方差与零比例：仅作描述

            每个基因的均值和方差只在其有效细胞上计算，方差采用总体定义（`ddof=0`）。
            虚线 $\operatorname{Var}(Y)=\mathbb E[Y]$ 只是描述性参照，不能据此宣布计数核或动力学模型通过验收。
            """
        ),
        code(
            """
            gene_means = np.asarray([
                dataset.values[index][~dataset.missing_mask[index]].mean()
                for index in range(len(genes))
            ])
            gene_variances = np.asarray([
                dataset.values[index][~dataset.missing_mask[index]].var()
                for index in range(len(genes))
            ])
            zero_proportions = np.asarray([
                (dataset.values[index][~dataset.missing_mask[index]] == 0).mean()
                for index in range(len(genes))
            ])

            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            reference = np.linspace(0.0, max(gene_means.max(), gene_variances.max()) * 1.05, 100)
            axes[0].plot(reference, reference, "k--", lw=1.2, label="variance = mean (reference only)")
            axes[0].scatter(gene_means, gene_variances, s=60, color="tab:blue")
            for gene, mean, variance in zip(genes, gene_means, gene_variances):
                axes[0].annotate(gene, (mean, variance), xytext=(6, 5), textcoords="offset points")
            axes[0].set(title="Per-gene descriptive moments", xlabel="mean count", ylabel="variance")
            axes[0].legend(frameon=False, fontsize=8)
            axes[1].bar(genes, zero_proportions, color="tab:orange", alpha=0.75)
            axes[1].set(title="Observed zero proportion", xlabel="gene", ylabel="fraction of valid cells", ylim=(0, 1))
            fig.tight_layout()
            plt.show()

            for gene, mean, variance, zero in zip(genes, gene_means, gene_variances, zero_proportions):
                print(f"{gene}: mean={mean:.4f}, variance={variance:.4f}, zero proportion={zero:.4f}")
            print("Evidence scope:", dataset.descriptive_statistics["evidence_scope"])
            print("Disabled claims:", dataset.readiness.disabled_claims)
            """
        ),
        markdown(
            """
            ## 验收边界

            本例完成了合成 NPZ 的内容摘要、原始计数、轴顺序、状态坐标、缺测和时间语义验收。
            真实组学矩阵尚未提供；描述统计不构成 FPE 反演、参数拟合、结构可识别性或实验有效性的证据。
            后续接入真实数据时，仍需样本清单和具体动力学设计，不能把本数据对象直接伪装成 ODE 的时间序列输入。
            """
        ),
    ]
    return notebook(cells)


def omics_constraint_injection() -> nbformat.NotebookNode:
    # Reuse only the already validated synthetic-file and binding cells; the
    # ingestion notebook itself remains an independent, unchanged example.
    ingestion_cells = omics_data_ingestion().cells[:6]
    cells = [
        markdown(r"""
            # 组学约束注入：统计残差与单次条件似然

            本 Notebook 沿用固定种子生成的**合成 UMI 计数**，展示组学统计如何作为独立约束注入。
            原始计数只通过既有 `log_prob` 进入数据目标一次；均值、方差和零比例使用独立残差块。
            注入不产生新的反应通道，也不把单快照细胞轴转换成 ODE 或 FPE 的物理时间轴。
        """),
        *ingestion_cells[1:],
        markdown(r"""
            ## 3. 注入三个独立统计块与一个时间门禁示例

            每个 `omics_statistics` 声明保存观察值、有效掩码、统计轴、坐标、尺度、权重和数据摘要。
            方差采用 `ddof=0`。下面另外声明一个 TEST 级 FPE 残差，用来说明：即使它已加入问题，
            `untimed` 数据角色仍会把它门控为 `NOT_TESTABLE`，而不是用细胞排序伪造时间导数。
        """),
        code("""
            bundle = cw.inject_omics_constraints(
                binding,
                dataset,
                statistics=("mean", "variance", "zero_proportion"),
                weights={"mean": 1.0, "variance": 0.5, "zero_proportion": 2.0},
                scales={"mean": 2.0, "variance": 10.0, "zero_proportion": 0.2},
                fpe_constraint=cw.fpe_number_density_residual("snapshot_fpe", hardness="TEST"),
            )
            assert binding.problem.problem_digest == problem_digest_before
            assert binding.problem.model.model_digest == model_digest_before
            assert bundle.problem.model.channels == model.channels
            assert len(bundle.problem.model.constraints) == 4

            print("Added constraints:", bundle.constraint_ids)
            print("Original problem:", bundle.summary["source_problem_digest"])
            print("Derived problem: ", bundle.summary["problem_digest"])
            print("Likelihood route:", bundle.summary["likelihood_route"])
            print("Fit ready / differentiable SOFT fit:", bundle.summary["fit_ready"],
                  bundle.summary["soft_differentiable_fit_ready"])
        """),
        markdown(r"""
            ## 4. 对齐预测计数与目标分解

            预测计数必须显式匹配数据的轴、形状和坐标；缺失预测不能使用零值补齐。这里把三个基因的
            合成预测分别平移 1、2、0 个计数，以产生非零统计残差。条件似然则另由**潜在整数状态**
            和原始观测计算，不使用上述预测观测计数替代潜在轨迹。
        """),
        code("""
            import math

            shifted_counts = dataset.values + np.asarray([1, 2, 0])[:, None]
            prediction = {
                "counts": {
                    "values": shifted_counts,
                    "axes": dataset.axes,
                    "coordinates": dict(dataset.coordinates),
                    "missing_mask": dataset.missing_mask,
                }
            }
            latent_counts = np.maximum(dataset.values, 20)
            latent_simulation = {
                "states": {gene: latent_counts[index] for index, gene in enumerate(genes)},
                "axes": ("cell",),
                "units": {gene: "molecule" for gene in genes},
                "parameter_bindings": {"q": 0.25},
            }
            evaluated = cw.evaluate_omics_constraints(
                bundle, prediction, simulation=latent_simulation,
            )
            expected_total = math.fsum(evaluated.objective.soft_terms.values()) - evaluated.likelihood.total
            assert math.isclose(evaluated.objective.total, expected_total, rel_tol=1e-13, abs_tol=1e-13)
            assert evaluated.summary["likelihood_evaluation_count"] == 1
            assert evaluated.summary["likelihood_route_count_in_objective"] == 1
            assert evaluated.report.by_id("snapshot_fpe").status is cw.TestStatus.NOT_TESTABLE

            blocks = {block.metadata["statistic"]: block for block in evaluated.report.residuals[:3]}
            for name, block in blocks.items():
                print(name, block.status.value, "residual:", np.asarray(block.values))
            print("FPE gate:", evaluated.report.by_id("snapshot_fpe").metadata["reason"])
            print("Conditional log probability:", evaluated.likelihood.total)
            print("SOFT terms:", dict(evaluated.objective.soft_terms))
            print("Total objective:", evaluated.objective.total)
        """),
        code("""
            observed = cw.observed_omics_statistics(dataset)
            labels = ("mean", "variance", "zero_proportion")
            titles = ("Mean count", "Variance (ddof=0)", "Zero proportion")
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
            x = np.arange(len(genes))
            for axis, name, title in zip(axes, labels, titles):
                reference = np.asarray(observed["statistics"][name], dtype=float)
                predicted = np.asarray(blocks[name].metadata["predicted"], dtype=float)
                axis.bar(x - 0.18, reference, width=0.36, label="observed synthetic data")
                axis.bar(x + 0.18, predicted, width=0.36, label="aligned prediction")
                axis.set(title=title, xticks=x, xticklabels=genes)
                axis.legend(frameon=False, fontsize=8)
            fig.suptitle("Independent distribution-level statistic residuals")
            fig.tight_layout()
            plt.show()
        """),
        code("""
            statistic_ids = bundle.summary["statistic_constraint_ids"]
            soft_values = [evaluated.objective.soft_terms[name] for name in statistic_ids]
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": (1, 2)})
            axes[0].bar(("conditional -log_prob", "total"),
                        (evaluated.objective.likelihood_term, evaluated.objective.total),
                        color=("black", "tab:red"), alpha=0.78)
            axes[0].set(title="Data objective and total", ylabel="objective contribution")
            axes[0].tick_params(axis="x", rotation=15)
            axes[1].bar(statistic_ids, soft_values, color=("tab:blue", "tab:orange", "tab:green"), alpha=0.78)
            axes[1].set(title="SOFT residuals on their own scale", ylabel="weighted squared residual")
            axes[1].tick_params(axis="x", rotation=18)
            fig.suptitle("The conditional likelihood enters exactly once")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            ## 5. 缺预测和时间证据的显式边界

            没有预测时，三个 SOFT 块不会变成零残差，也不会进入标量目标；FPE 同样不可检验。
            当前 `fit` 仍只支持既有 ODE＋条件计数似然切片，并拒绝 SOFT 约束参数梯度。
            因而本 Notebook 验收的是**约束注入、残差评估和目标聚合**，不是组学参数拟合、
            动力学唯一反演或实验生物学验证。
        """),
        code("""
            absent = cw.evaluate_omics_constraints(bundle)
            assert all(block.status is cw.TestStatus.NOT_TESTABLE for block in absent.report.residuals)
            assert absent.objective.soft_terms == {}
            assert absent.objective.likelihood_term == 0.0
            print("Statuses without prediction:", [block.status.value for block in absent.report.residuals])
            print("Excluded contributions:", absent.objective.excluded)
            print("Readiness scope:", dataset.readiness.scope)
            print("Disabled claims:", bundle.summary["disabled_claims"])
        """),
    ]
    return notebook(cells)


def stage_e0_module_contracts() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage E0：可插拔模块的声明、校验与计划门禁

            本 Notebook 展示 `PathwayModuleSpec → AssemblyPlan → AssemblyReport` 的纯声明流程。
            两个模块和全部数值均为**合成契约材料**，不来自真实通路数据库。E0 只判断声明是否完整、
            端口是否兼容以及情境证据是否足够，**不会编译模型，也不会开启模拟、拟合或识别**。

            示例链：E0 → [E1 通路组装与解耦](stage_e1_pathway_assembly.ipynb) →
            [E2 Reactome 适配](stage_e2_reactome_adapter.ipynb) →
            [E3 三模态联合观测](stage_e3_joint_omics.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 自包含模块与确定性组装计划

            每个模块保存版本化模型、端口、实体映射、证据和验证元数据。计划另外保存细胞情境、
            研究范围、模块选择、端口绑定和约束处置。相同声明必须重放为相同规范 JSON 与摘要；
            改变情境会改变计划摘要，但不会向速率函数插入隐藏的细胞类型分支。
        """),
        code("""
            plan = cw.expression_metabolic_plan()
            modules = {module.module_id: module for module in plan.modules}
            module_reports = {
                module_id: cw.validate_pathway_module(module)
                for module_id, module in modules.items()
            }
            plan_report = cw.build_assembly_report(plan)

            assert all(report.ok for report in module_reports.values())
            assert cw.validate_assembly(plan).ok
            assert plan_report.model_digest is None
            assert plan_report.readiness["plan_ready"]
            assert not plan_report.readiness["model_ready"]
            assert not plan_report.simulate_ready
            assert set(plan_report.open_ports) == {
                "metabolic_conversion@1.0.0:A_exchange",
                "metabolic_conversion@1.0.0:B_exchange",
            }

            replayed = cw.expression_metabolic_plan()
            assert cw.canonical_json(replayed) == cw.canonical_json(plan)
            assert replayed.plan_digest == plan.plan_digest
            alternative_context = plan.updated(
                context=plan.context.updated(tissue_ref={"id": "synthetic_tissue_b"}),
            )
            assert cw.validate_assembly(alternative_context).ok
            assert alternative_context.plan_digest != plan.plan_digest
            assert alternative_context.modules == plan.modules
            assert alternative_context.selections == plan.selections

            for module_id, module in modules.items():
                print(
                    module_id, module.module_version,
                    "| states:", module.model.state_order,
                    "| channels:", module.model.channel_order,
                    "| ports:", tuple(port.port_id for port in module.ports),
                    "| digest:", module.module_digest,
                )
            print("Plan digest:", plan.plan_digest)
            print("Alternative-context digest:", alternative_context.plan_digest)
            print("Constraint dispositions:", [
                (item.constraint_id, item.status.value, item.hardness.value)
                for item in plan.constraint_dispositions
            ])
            print("E0 readiness:", dict(plan_report.readiness))
        """),
        markdown(r"""
            ## 2. 端口耦合共享状态，但不复制状态所有权

            `gene_expression:E_out` 与 `metabolic_conversion:E_accept` 都使用 `mM`、
            非负实数、物理时间和同一 well-mixed 区室。箭头表示显式读取关系；
            `E` 的唯一所有者仍是表达模块。开放交换端口和所需闭合都是计划的一部分，而非隐藏参数。
        """),
        code("""
            from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

            fig, axis = plt.subplots(figsize=(12.5, 4.8))
            axis.set_axis_off()
            boxes = (
                (0.04, "gene_expression\\nversion 1.0.0\\n\\nstates: M, E\\nchannels: 4\\nE_out [mM]", "#dbeafe"),
                (0.59, "metabolic_conversion\\nversion 1.0.0\\n\\nstates: A, B\\nchannels: 3\\nE_accept [mM]", "#dcfce7"),
            )
            for x, text, color in boxes:
                axis.add_patch(FancyBboxPatch(
                    (x, 0.24), 0.37, 0.56,
                    boxstyle="round,pad=0.02", transform=axis.transAxes,
                    facecolor=color, edgecolor="black", linewidth=1.2,
                ))
                axis.text(x + 0.185, 0.52, text, transform=axis.transAxes,
                          ha="center", va="center", fontsize=11)
            axis.add_patch(FancyArrowPatch(
                (0.42, 0.54), (0.58, 0.54), transform=axis.transAxes,
                arrowstyle="-|>", mutation_scale=18, linewidth=1.8, color="tab:blue",
            ))
            axis.text(0.50, 0.64, "explicit state binding", transform=axis.transAxes,
                      ha="center", color="tab:blue", fontsize=10)
            axis.text(0.50, 0.43, "single owner: gene_expression:E", transform=axis.transAxes,
                      ha="center", fontsize=10)
            axis.text(0.50, 0.10,
                      "A_exchange and B_exchange remain explicit optional flux ports",
                      transform=axis.transAxes, ha="center", fontsize=10)
            axis.set_title("E0 module and port contract (declaration only, no compiled model)")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            ## 3. 错误、警告和未知证据保持不同语义

            下面构造三个负例：缺模块证据元数据、端口单位不相容、细胞类型未知。
            前两类产生阻断错误；未知细胞类型在有显式 `unknown` 原因时保留为警告，但相关断言被阻断，
            `plan_ready=False`，绝不默认为已满足。另附未闭合必需端口和擅自降低约束硬度的检查。
        """),
        code("""
            incomplete_module = modules["gene_expression"].updated(
                evidence=(), entity_map_ref={}, validation=None,
            )
            incomplete_report = cw.validate_pathway_module(incomplete_module)
            assert {"/evidence", "/entity_map_ref", "/validation"}.issubset(
                {item.path for item in incomplete_report.errors}
            )

            metabolism = modules["metabolic_conversion"]
            incompatible_metabolism = metabolism.updated(
                model=metabolism.model.updated(variables=tuple(
                    variable.updated(unit="uM") if variable.id == "E_in" else variable
                    for variable in metabolism.model.variables
                )),
                ports=tuple(
                    port.updated(unit="uM") if port.port_id == "E_accept" else port
                    for port in metabolism.ports
                ),
            )
            incompatible_plan = plan.updated(
                modules=(modules["gene_expression"], incompatible_metabolism),
            )
            incompatible_report = cw.validate_assembly(incompatible_plan)
            assert "E-UNIT-002" in {item.code for item in incompatible_report.errors}

            requirement = cw.RequirementSpec(
                "known-cell", "context", "cell_type_ref", {"id": "synthetic_cell"},
                (modules["gene_expression"].evidence[0].evidence_id,),
            )
            expression_with_requirement = modules["gene_expression"].updated(
                requirements=(requirement,),
            )
            unknown_plan = cw.plan_assembly(
                modules=(expression_with_requirement, metabolism),
                context=plan.context.updated(
                    cell_type_ref=cw.unknown_ref("cell annotation is not available in this synthetic case"),
                ),
                focus=plan.focus,
                selections=plan.selections,
                port_bindings=plan.port_bindings,
                plan_id="synthetic-unknown-cell-context",
            )
            unknown_report = cw.validate_assembly(unknown_plan)
            unknown_summary = cw.build_assembly_report(unknown_plan)
            assert unknown_report.ok
            assert "W-CONTEXT-001" in {item.code for item in unknown_report.warnings}
            assert unknown_plan.requirement_evaluations[0].status is cw.RequirementStatus.UNKNOWN
            assert not unknown_summary.readiness["plan_ready"]
            assert unknown_summary.affected_claims == plan.focus.intended_claims

            unbound_report = cw.validate_assembly(plan.updated(port_bindings=()))
            assert not unbound_report.ok
            softened = plan.constraint_dispositions[0].updated(hardness="SOFT")
            softened_report = cw.validate_assembly(plan.updated(
                constraint_dispositions=(softened,) + plan.constraint_dispositions[1:],
            ))
            assert "E-SCHEMA-001" in {item.code for item in softened_report.errors}

            print("Missing metadata:", [(item.code, item.path) for item in incomplete_report.errors])
            print("Unit mismatch:", [(item.code, item.path) for item in incompatible_report.errors])
            print("Unknown context warnings:", [(item.code, item.path) for item in unknown_report.warnings])
            print("Unknown context affected claims:", unknown_summary.affected_claims)
            print("Unbound required port:", [(item.code, item.path) for item in unbound_report.errors])
            print("Hardness change rejected:", [item.code for item in softened_report.errors])
        """),
        code("""
            scenario_names = ("valid plan", "missing metadata", "unit mismatch", "unknown context")
            validation_reports = (
                plan_report.validation, incomplete_report, incompatible_report, unknown_report,
            )
            error_counts = [len(report.errors) for report in validation_reports]
            warning_counts = [len(report.warnings) for report in validation_reports]
            plan_ready = (
                plan_report.readiness["plan_ready"],
                False,
                cw.build_assembly_report(incompatible_plan).readiness["plan_ready"],
                unknown_summary.readiness["plan_ready"],
            )

            positions = np.arange(len(scenario_names))
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), gridspec_kw={"width_ratios": (1.5, 1)})
            axes[0].bar(positions - 0.18, error_counts, width=0.36, color="tab:red", label="blocking errors")
            axes[0].bar(positions + 0.18, warning_counts, width=0.36, color="tab:orange", label="warnings")
            axes[0].set(
                title="Validation diagnostics remain explicit",
                ylabel="diagnostic count", xticks=positions, xticklabels=scenario_names,
            )
            axes[0].tick_params(axis="x", rotation=18)
            axes[0].legend(frameon=False)
            axes[1].bar(
                scenario_names, [int(value) for value in plan_ready],
                color=["tab:green" if value else "0.75" for value in plan_ready],
            )
            axes[1].set(
                title="Plan readiness is not model readiness",
                yticks=(0, 1), yticklabels=("False", "True"),
            )
            axes[1].tick_params(axis="x", rotation=25)
            fig.suptitle("E0 validation and evidence gates")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **E0 验收边界：**此时只有可重放的模块与计划声明。`model_digest=None`，因此没有模拟输入、
            轨迹、参数推断或识别结论。下一步由 E1 对合法计划执行显式编译和结构证书重验。
        """),
    ]
    return notebook(cells)


def stage_e1_pathway_assembly() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage E1：表达—代谢模块的组装、变体与解耦

            本 Notebook 将 [E0 模块契约](stage_e0_module_contracts.ipynb) 编译为明确的连续浓度
            `ModelSpec`，再以纯函数派生无交换变体和边界驱动模型。所有模块、参数和数值均为合成教学例。

            验收对象是状态轴、反应通道、反应漂移、父子谱系和证书重验；**没有绑定完整问题或运行轨迹模拟**。
            后续见 [E2 Reactome 适配](stage_e2_reactome_adapter.ipynb) 与
            [E3 三模态联合观测](stage_e3_joint_omics.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 完整耦合模型

            \[
            \begin{aligned}
            M'&=k_m-\gamma_mM, & E'&=k_pM-\gamma_eE,\\
            A'&=u_A-v, & B'&=v-u_B,\\
            v&=k_{cat}E\frac{A}{K_m+A}.
            \end{aligned}
            \]

            两个模块合并后只有一个酶状态 `gene_expression:E`。代谢模块的 `E_in` 速率节点被重写为
            对该状态的读取，不形成第二所有者。组装器还会重新检查 `A→B` 催化通道的局部线性守恒；
            正性属于运行时轨迹证据，没有结构证明时保持 `NOT_TESTABLE`。
        """),
        code("""
            parent = cw.expression_metabolic_plan()
            parent_json = cw.canonical_json(parent)
            full = cw.assemble_pathways(parent)
            replayed = cw.assemble_pathways(cw.expression_metabolic_plan())

            expected_states = (
                "gene_expression:M", "gene_expression:E",
                "metabolic_conversion:A", "metabolic_conversion:B",
            )
            assert full.model.state_order == expected_states
            assert len(full.model.channel_order) == 7
            assert cw.validate_model(full.model).ok
            assert full.model.model_digest == replayed.model.model_digest
            assert cw.canonical_json(full.model) == cw.canonical_json(replayed.model)
            assert full.report.state_ownership["gene_expression:E"] == "gene_expression:expression_core"
            assert "metabolic_conversion:E_in" not in full.model.state_order
            assert full.report.readiness["model_ready"]
            assert not full.report.simulate_ready

            catalysis = next(
                channel for channel in full.model.channels
                if channel.id == "metabolic_conversion:catalysis"
            )
            enzyme_node = next(node for node in catalysis.rate_dag.nodes if node.id == "E_in")
            assert enzyme_node.op == "state"
            assert enzyme_node.params["name"] == "gene_expression:E"
            full_drift = cw.reaction_drift(
                full.model, (0.5, 2.0, 3.0, 1.0), cw.full_parameters(), 0.0,
            )
            np.testing.assert_allclose(full_drift, (0.35, 0.0, 0.34, 0.16), atol=1e-14)

            print("States:", full.model.state_order)
            print("Channels:", full.model.channel_order)
            print("Model digest:", full.model.model_digest)
            print("Full drift [M, E, A, B]:", full_drift)
            print("Certificates:", {
                key: value.value for key, value in full.report.certificate_statuses.items()
            })
            print("Readiness:", dict(full.report.readiness))
        """),
        markdown(r"""
            ## 2. 两种显式派生：删除交换项或让上游模块退出

            无交换变体只保留五个通道，`A+B` 在剩余唯一催化通道上守恒。边界驱动派生则删除整个表达模块，
            将酶端口闭合为外源输入 `E_ext`。两种派生都生成新计划和新模型摘要，并保留父摘要与近似记录；
            父计划的规范 JSON 不变。外源酶输入不能被称为转录／翻译动态模拟。
        """),
        code("""
            no_exchange_plan = cw.derive_assembly(
                parent,
                selection_delta={"variants": {"metabolic_conversion": "closed_no_exchange"}},
                approximation_delta=(cw.ApproximationRecord(
                    id="closed-no-exchange",
                    source_model="metabolic_conversion:1.0.0",
                    source_level="open ODE",
                    target_level="catalysis-only ODE",
                    assumptions=("exchange processes are removed for the declared synthetic variant",),
                    dropped_terms=("u_A", "u_B"),
                    validity_domain="synthetic contract only",
                    tolerance="not estimated",
                ),),
            )
            no_exchange = cw.assemble_pathways(no_exchange_plan, parent_plan=parent)
            boundary_plan = cw.boundary_driven_plan(parent)
            boundary = cw.assemble_pathways(boundary_plan, parent_plan=parent)

            assert cw.canonical_json(parent) == parent_json
            assert no_exchange_plan.parent_plan_digest == parent.plan_digest
            assert boundary_plan.parent_plan_digest == parent.plan_digest
            assert no_exchange.model.model_digest != full.model.model_digest
            assert boundary.model.model_digest != full.model.model_digest
            assert len(no_exchange.model.channel_order) == 5
            assert boundary.model.state_order == expected_states[2:]
            assert len(boundary.model.channel_order) == 3
            assert "external-enzyme-boundary" in boundary.report.approximations
            assert "gene_expression:E" in boundary.report.removed["variables"]
            assert "metabolic_conversion:uptake_A" in no_exchange.report.removed["channels"]
            assert "metabolic_conversion:clearance_B" in no_exchange.report.removed["channels"]

            boundary_enzyme = next(
                node for node in boundary.model.channels[0].rate_dag.nodes if node.id == "E_in"
            )
            assert boundary_enzyme.op == "input"
            assert boundary_enzyme.params["name"] == "E_ext"
            variant_drift = cw.reaction_drift(
                no_exchange.model, (0.5, 2.0, 3.0, 1.0), cw.full_parameters(), 0.0,
            )
            boundary_drift = cw.reaction_drift(
                boundary.model, (3.0, 1.0), cw.boundary_parameters(), 0.0,
                u={"E_ext": 1.5},
            )
            np.testing.assert_allclose(variant_drift, (0.35, 0.0, -0.36, 0.36), atol=1e-14)
            np.testing.assert_allclose(boundary_drift, (0.43, 0.07), atol=1e-14)

            print("No-exchange channels:", no_exchange.model.channel_order)
            print("Boundary states:", boundary.model.state_order)
            print("Boundary approximations:", boundary.report.approximations)
            print("Variant drift [M, E, A, B]:", variant_drift)
            print("Boundary drift [A, B] with E_ext=1.5:", boundary_drift)
        """),
        code("""
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
            positions = np.arange(4)
            axes[0].bar(positions - 0.18, full_drift, width=0.36, label="full open model", color="tab:blue")
            axes[0].bar(positions + 0.18, variant_drift, width=0.36, label="closed no-exchange variant", color="tab:green")
            axes[0].set(
                title="Removing exchange changes A and B drift",
                ylabel="reaction drift (mM/s)", xticks=positions, xticklabels=("M", "E", "A", "B"),
            )
            axes[0].axhline(0.0, color="black", lw=0.8)
            axes[0].legend(frameon=False, fontsize=9)

            positions_ab = np.arange(2)
            axes[1].bar(positions_ab - 0.18, full_drift[2:], width=0.36,
                        label="full model, E=2", color="tab:blue")
            axes[1].bar(positions_ab + 0.18, boundary_drift, width=0.36,
                        label="boundary model, E_ext=1.5", color="tab:orange")
            axes[1].set(
                title="Boundary-driven metabolic response",
                ylabel="reaction drift (mM/s)", xticks=positions_ab, xticklabels=("A", "B"),
            )
            axes[1].axhline(0.0, color="black", lw=0.8)
            axes[1].legend(frameon=False, fontsize=9)
            fig.suptitle("Explicit structural interventions, evaluated at declared states")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            ## 3. 结构变化后必须重验证书

            保守性证书只对声明的通道作用域有效。下面把催化的产物从 `B` 改为 `2B`，
            旧的 `A→B` 守恒证书不得被复用，组装必须以 `E-CONSERV-001` 阻断。
            相反，完整模型、无交换变体和边界模型的合法版本分别重新计算证书状态。
        """),
        code("""
            metabolism = next(
                module for module in parent.modules if module.module_id == "metabolic_conversion"
            )
            invalid_catalysis = metabolism.model.channels[0].updated(products={"B": 2})
            invalid_metabolism = metabolism.updated(model=metabolism.model.updated(
                channels=(invalid_catalysis,) + metabolism.model.channels[1:],
            ))
            invalid_plan = parent.updated(modules=tuple(
                invalid_metabolism if module.module_id == metabolism.module_id else module
                for module in parent.modules
            ))
            try:
                cw.assemble_pathways(invalid_plan)
            except cw.ContractError as error:
                conservation_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("Changed stoichiometry must not reuse the old conservation certificate")
            assert "E-CONSERV-001" in conservation_codes

            models = (full, no_exchange, boundary)
            model_names = ("full", "no exchange", "boundary")
            certificate_ids = tuple(sorted(full.report.certificate_statuses))
            for result in models:
                assert result.report.readiness["model_ready"]
                assert not result.report.simulate_ready
                assert result.report.certificate_statuses[
                    "metabolic_conversion:catalytic_conservation"
                ] is cw.TestStatus.PASS
            print("Changed-stoichiometry rejection:", sorted(conservation_codes))
            for name, result in zip(model_names, models):
                print(name, {
                    key: value.value for key, value in result.report.certificate_statuses.items()
                })
        """),
        code("""
            fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": (1, 1.45)})
            positions = np.arange(3)
            axes[0].bar(positions - 0.18, [len(result.model.state_order) for result in models],
                        width=0.36, color="tab:blue", label="states")
            axes[0].bar(positions + 0.18, [len(result.model.channel_order) for result in models],
                        width=0.36, color="tab:orange", label="channels")
            axes[0].set(
                title="Derived model structure", ylabel="declared item count",
                xticks=positions, xticklabels=model_names,
            )
            axes[0].legend(frameon=False)

            status_colors = {cw.TestStatus.PASS: "tab:green", cw.TestStatus.NOT_TESTABLE: "0.65"}
            for row, constraint_id in enumerate(certificate_ids):
                for column, result in enumerate(models):
                    status = result.report.certificate_statuses.get(constraint_id)
                    if status is None:
                        axes[1].text(column, row, "absent", ha="center", va="center", color="0.55")
                    else:
                        axes[1].scatter(column, row, s=150, color=status_colors[status])
                        axes[1].text(column, row + 0.20, status.value, ha="center", va="bottom", fontsize=8)
            axes[1].set(
                title="Certificates are recomputed per derived model",
                xlim=(-0.6, 2.6), ylim=(len(certificate_ids) - 0.4, -0.6),
                xticks=positions, xticklabels=model_names,
                yticks=np.arange(len(certificate_ids)), yticklabels=certificate_ids,
            )
            fig.suptitle("E1 lineage and structural evidence")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            ## 4. 多实例模块：同一模块库实例化两次

            同一个 `gene_expression` 与 `metabolic_conversion` 模块版本被实例化两次，分别命名为
            `gene_alpha / gene_beta` 与 `pathway_alpha / pathway_beta`。每个实例拥有独立的全局 ID 命名空间，
            状态、参数、通道、约束和块都按实例重写；两个实例只通过带 `instance_id` 的端口绑定相连，
            不因同名而合并，也不共享状态所有者。

            缺少 `instance_id` 的端口引用在模块被多次实例化时不可解析，组装按契约拒绝；
            移除一个实例只丢弃引用它的绑定，其伙伴实例若留下未闭合的必需端口同样被拒绝。
        """),
        code("""
            two = cw.two_instance_plan()
            instances = cw.assemble_pathways(two)
            replayed_instances = cw.assemble_pathways(cw.two_instance_plan())

            assert instances.model.state_order == (
                "gene_alpha:M", "gene_alpha:E", "gene_beta:M", "gene_beta:E",
                "pathway_alpha:A", "pathway_alpha:B", "pathway_beta:A", "pathway_beta:B",
            )
            assert len(set(instances.model.state_order)) == 8
            assert instances.model.model_digest == replayed_instances.model.model_digest
            assert instances.report.state_ownership["pathway_beta:A"] == "pathway_beta:metabolic_core"
            assert instances.report.certificate_statuses["pathway_alpha:catalytic_conservation"] is cw.TestStatus.PASS
            assert instances.report.certificate_statuses["pathway_beta:catalytic_conservation"] is cw.TestStatus.PASS
            assert not instances.report.simulate_ready

            provider_of = {}
            for channel in instances.model.channels:
                if channel.id.endswith(":catalysis"):
                    node = next(item for item in channel.rate_dag.nodes if item.id == "E_in")
                    provider_of[channel.id] = node.params["name"]
            assert provider_of == {
                "pathway_alpha:catalysis": "gene_alpha:E",
                "pathway_beta:catalysis": "gene_beta:E",
            }

            instance_drift = cw.reaction_drift(
                instances.model,
                (0.5, 2.0, 0.5, 2.0, 3.0, 1.0, 3.0, 1.0),
                cw.two_instance_parameters(), 0.0,
            )
            np.testing.assert_allclose(
                instance_drift,
                (0.35, 0.0, 0.35, 0.0, 0.34, 0.16, 0.34, 0.16), atol=1e-14,
            )

            without_beta = cw.derive_assembly(
                two, selection_delta={"remove": ("metabolic_conversion#pathway_beta",)},
            )
            reduced = cw.assemble_pathways(without_beta, parent_plan=two)
            assert "gene_beta:M" in reduced.model.state_order
            assert "pathway_beta:A" not in reduced.model.state_order
            assert [item.binding_id for item in without_beta.port_bindings] == [
                "bind-enzyme-gene_alpha-pathway_alpha"
            ]
            try:
                cw.derive_assembly(two, selection_delta={"remove": ("gene_expression#gene_beta",)})
            except cw.ContractError as error:
                open_port_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("A partner instance with an unclosed required port must be rejected")
            assert "E-REF-001" in open_port_codes

            print("Instance states:", instances.model.state_order)
            print("Instance provider wiring:", provider_of)
            print("Instance drift:", instance_drift)
            print("Open ports:", instances.report.open_ports)
            print("Unclosed partner rejection:", sorted(open_port_codes))
        """),
        code("""
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
            instance_positions = np.arange(len(instances.model.state_order))
            axes[0].bar(instance_positions, instance_drift, width=0.6, color="tab:blue")
            axes[0].axhline(0.0, color="black", lw=0.8)
            axes[0].set(
                title="Two instances evaluate independently",
                ylabel="reaction drift (mM/s)", xticks=instance_positions,
                xticklabels=[item.split(":")[1] for item in instances.model.state_order],
            )
            for boundary_index in (3.5,):
                axes[0].axvline(boundary_index, color="0.7", lw=0.8, ls="--")

            instance_certificate_ids = tuple(sorted(instances.report.certificate_statuses))
            instance_status_colors = {
                cw.TestStatus.PASS: "tab:green", cw.TestStatus.NOT_TESTABLE: "0.65",
            }
            for row, constraint_id in enumerate(instance_certificate_ids):
                status = instances.report.certificate_statuses[constraint_id]
                axes[1].scatter(0, row, s=150, color=instance_status_colors[status])
                axes[1].text(0, row + 0.20, status.value, ha="center", va="bottom", fontsize=8)
            axes[1].set(
                title="Certificates are revalidated per instance",
                xlim=(-0.6, 0.6), ylim=(len(instance_certificate_ids) - 0.4, -0.6),
                xticks=(0,), xticklabels=("two instances",),
                yticks=np.arange(len(instance_certificate_ids)), yticklabels=instance_certificate_ids,
            )
            fig.suptitle("Instance namespaces, providers and certificates")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **E1 验收边界：**`model_ready=True` 只表示结构模型和计划门禁有效。由于尚未绑定初值、
            完整参数、外源输入轨迹和时间网格，`simulate_ready / fit_ready / identify_ready` 仍均为 `False`。
        """),
    ]
    return notebook(cells)


def stage_e2_reactome_adapter() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage E2：固定 Reactome 快照的结构适配与冲突阻断

            本 Notebook 使用仓库内固定的 Reactome release 98 快照，适配真实记录
            `R-HSA-141409.4`（Mad1 binds kinetochore）。来源字节摘要、反应版本和实体映射均被显式核对。

            **只有反应方向、参与者、计量、区室和文献证据来自 Reactome。**二阶质量作用速率是独立的
            合成动力学覆盖，`k_bind=0.1` 仅用于数值契约检查，不是数据库参数或实验测量。
            示例链承接 [E1 组装接口](stage_e1_pathway_assembly.ipynb)，后续观测见
            [E3 三模态联合观测](stage_e3_joint_omics.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 固定来源字节，再分离结构与动力学证据

            `load_reactome_snapshot` 要求预期 release 与快照 SHA-256 同时匹配。适配器还要求版本化
            精确实体映射和独立 `KineticOverlay`；任何阻断冲突存在时都不生成 `PathwayModuleSpec`。
            合法结果可以重放为相同模块摘要，但仍不代表可模拟问题。
        """),
        code("""
            import hashlib
            import json

            snapshot_path = ROOT / "tests" / "fixtures" / "reactome_mad1_release98.json"
            snapshot = cw.load_mad1_snapshot(snapshot_path)
            adapted = cw.adapt_mad1_example(snapshot_path)
            replayed = cw.adapt_mad1_example(snapshot_path)
            module = adapted.module

            assert snapshot.release == "98"
            assert snapshot.records[0]["stIdVersion"] == "R-HSA-141409.4"
            assert len(snapshot.snapshot_digest) == 64
            assert module is not None
            assert adapted.report.validation.ok
            assert adapted.report.module_ready
            assert adapted.report.readiness["assembly_ready"]
            assert not adapted.report.readiness["simulate_ready"]
            assert adapted.report.conflicts == ()
            assert module.module_digest == replayed.module.module_digest
            assert cw.canonical_json(module) == cw.canonical_json(replayed.module)
            assert not module.validation["database_kinetics_claimed"]

            reaction = module.model.channels[0]
            overlay = cw.mad1_kinetic_overlay()
            assert reaction.evidence["structure_source"] == "Reactome"
            assert reaction.evidence["kinetic_evidence"].evidence_level == "synthetic_kinetic_assumption"
            assert reaction.evidence["literature"][0]["pubmed"] == 11181178
            assert module.model.parameters[0].id == "k_bind"
            assert module.model.parameters[0].trainable

            print("Source:", snapshot.source_url)
            print("Release / digest:", snapshot.release, snapshot.snapshot_digest)
            print("Reaction:", snapshot.records[0]["displayName"], snapshot.records[0]["stIdVersion"])
            print("Module digest:", module.module_digest)
            print("State order:", module.model.state_order)
            print("Reactants / products:", reaction.reactants, reaction.products)
            print("Entity map:", [
                (entry.source_id, entry.source_version, entry.canonical_id, entry.relation)
                for entry in adapted.entity_map.entries
            ])
            print("Kinetic overlay:", overlay.overlay_id, "| evidence:", overlay.evidence.evidence_level)
            print("Readiness:", dict(adapted.report.readiness))
        """),
        markdown(r"""
            ## 2. 真实反应结构与合成速率假设分别留痕

            图中实线反应拓扑来自固定 Reactome 记录；底部单独列出质量作用覆盖的证据级别。
            这种分离避免把“数据库收录了一个结合反应”错误升级为“数据库给出了连续质量作用参数”。
        """),
        code("""
            from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

            record = snapshot.records[0]
            labels = {
                "R-HSA-141433": "MAD1L1\\nR-HSA-141433.1",
                "R-HSA-375305": "Kinetochore\\nR-HSA-375305.3",
                "R-HSA-141441": "Mad1:kinetochore complex\\nR-HSA-141441.2",
            }
            fig, axis = plt.subplots(figsize=(13, 5.2))
            axis.set_axis_off()
            nodes = (
                (0.03, 0.59, 0.27, 0.22, labels["R-HSA-141433"], "#dbeafe"),
                (0.03, 0.18, 0.27, 0.22, labels["R-HSA-375305"], "#dbeafe"),
                (0.39, 0.37, 0.22, 0.24, "Mad1 binds kinetochore\\nR-HSA-141409.4", "#fef3c7"),
                (0.70, 0.34, 0.28, 0.30, labels["R-HSA-141441"], "#dcfce7"),
            )
            for x, y, width, height, text, color in nodes:
                axis.add_patch(FancyBboxPatch(
                    (x, y), width, height, boxstyle="round,pad=0.015",
                    transform=axis.transAxes, facecolor=color, edgecolor="black", linewidth=1.1,
                ))
                axis.text(x + width / 2, y + height / 2, text, transform=axis.transAxes,
                          ha="center", va="center", fontsize=10)
            for start in ((0.30, 0.70), (0.30, 0.29)):
                axis.add_patch(FancyArrowPatch(
                    start, (0.39, 0.49), transform=axis.transAxes,
                    arrowstyle="-|>", mutation_scale=16, linewidth=1.5,
                ))
            axis.add_patch(FancyArrowPatch(
                (0.61, 0.49), (0.70, 0.49), transform=axis.transAxes,
                arrowstyle="-|>", mutation_scale=16, linewidth=1.5,
            ))
            axis.text(0.5, 0.93, "Reactome release 98 structure", transform=axis.transAxes,
                      ha="center", fontsize=14, weight="bold")
            axis.text(0.5, 0.06,
                      "Independent synthetic overlay: second-order mass action; k_bind has no measured value",
                      transform=axis.transAxes, ha="center", color="darkred", fontsize=10)
            fig.tight_layout()
            plt.show()

            assert record["displayName"] == "Mad1 binds kinetochore"
            assert reaction.reactants == {"R-HSA-141433": 1, "R-HSA-375305": 1}
            assert reaction.products == {"R-HSA-141441": 1}
        """),
        markdown(r"""
            ## 3. 适配模块只能经由 `PathwayModuleSpec` 进入 E1

            下面为单模块声明一个显式合成情境和研究范围，再调用同一 `plan_assembly / assemble_pathways`。
            状态顺序按稳定 ID 排序。以 `x=(2,0,3)` 和演示参数 `k_bind=0.1` 计算时，
            两个反应物各减少 `0.6`，产物增加 `0.6`。这只是速率方程求值，不是时间轨迹。
        """),
        code("""
            context = cw.ContextProfile(
                "reactome-e2-synthetic-context",
                {"id": "Homo sapiens"},
                {"id": "synthetic_cell"},
                tissue_ref=cw.unknown_ref("tissue is outside this adapter contract"),
                developmental_stage_ref=cw.unknown_ref("developmental stage is outside this adapter contract"),
                disease_state_ref=cw.unknown_ref("disease state is outside this adapter contract"),
                culture_condition_ref=cw.unknown_ref("culture conditions are outside this adapter contract"),
                evidence_refs=({"id": module.evidence[0].evidence_id},),
            )
            focus = cw.FocusSpec(
                "mad1-binding-response",
                pathway_refs=({"id": module.module_id},),
                dynamic_layers=("ODE",),
                time_regime="transient",
                space_regime="well_mixed",
            )
            plan = cw.plan_assembly(
                modules=(module,), context=context, focus=focus,
                selections=(cw.ModuleSelection(module.module_id, module.module_version),),
            )
            assembled = cw.assemble_pathways(plan)
            drift = cw.reaction_drift(
                assembled.model, (2.0, 0.0, 3.0),
                {"mad1_kinetochore_binding:k_bind": 0.1}, 0.0,
            )
            np.testing.assert_allclose(drift, (-0.6, 0.6, -0.6), atol=1e-14)
            assert assembled.report.readiness["model_ready"]
            assert not assembled.report.simulate_ready

            display_labels = ("MAD1L1", "Mad1:kinetochore", "Kinetochore")
            fig, axis = plt.subplots(figsize=(9.5, 4.4))
            axis.bar(display_labels, drift, color=("tab:blue", "tab:green", "tab:orange"), alpha=0.8)
            axis.axhline(0.0, color="black", lw=0.8)
            axis.set(
                title="Adapted module evaluated through the E1 reaction core",
                ylabel="reaction drift (mM/s)",
            )
            axis.tick_params(axis="x", rotation=12)
            for patch in axis.patches:
                height = patch.get_height()
                axis.annotate(
                    f"{height:.2f}", (patch.get_x() + patch.get_width() / 2, height),
                    ha="center", va="bottom" if height >= 0 else "top",
                )
            fig.tight_layout()
            plt.show()
            print("E1 model digest:", assembled.model.model_digest)
            print("Drift in stable state order:", dict(zip(assembled.model.state_order, drift)))
            print("E1 readiness:", dict(assembled.report.readiness))
        """),
        markdown(r"""
            ## 4. 去重、一对多映射与阻断冲突

            完全相同的重复记录折叠为一次适配，但重复参与者仍表示计量而非记录去重。实体映射允许保留
            一对多精确身份，且输入顺序不影响摘要。相反，同稳定反应 ID 的内容冲突、缺失动力学、
            缺失实体映射或错误快照摘要都不能由输入顺序或默认参数静默解决。
        """),
        code("""
            output_directory = ROOT / "artifacts" / "stage_e2_reactome_adapter"
            output_directory.mkdir(parents=True, exist_ok=True)

            def snapshot_with_records(records):
                payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
                payload["records"] = records
                raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()
                path = output_directory / f"snapshot-{digest[:12]}.json"
                path.write_bytes(raw)
                return cw.load_reactome_snapshot(
                    path, expected_release="98", expected_digest=digest,
                )

            def adapt_snapshot(source, *, entity_map=None, overlays=None):
                return cw.adapt_reactome_snapshot(
                    source,
                    module_id="mad1_kinetochore_binding",
                    module_version="1.0.0",
                    entity_map=cw.mad1_entity_map() if entity_map is None else entity_map,
                    kinetic_overlays=(cw.mad1_kinetic_overlay(),) if overlays is None else overlays,
                    variable_unit="mM",
                    owner="mad1_binding_core",
                )

            plain_record = json.loads(cw.canonical_json(snapshot.records[0]))
            duplicate = adapt_snapshot(snapshot_with_records((plain_record, plain_record)))
            assert duplicate.module is not None
            assert duplicate.report.records_read == 2
            assert duplicate.report.records_adapted == 1
            assert duplicate.report.exact_duplicate_records == 1
            assert duplicate.report.blocking_conflicts == ()

            changed_record = json.loads(cw.canonical_json(snapshot.records[0]))
            changed_record["stIdVersion"] = "R-HSA-141409.5"
            version_conflict = adapt_snapshot(snapshot_with_records((plain_record, changed_record)))
            missing_kinetics = adapt_snapshot(snapshot, overlays=())
            incomplete_map = cw.mad1_entity_map()
            missing_mapping = adapt_snapshot(
                snapshot, entity_map=incomplete_map.updated(entries=incomplete_map.entries[1:]),
            )
            for result, code in (
                (version_conflict, "E-SOURCE-003"),
                (missing_kinetics, "E-KINETICS-001"),
                (missing_mapping, "E-SOURCE-004"),
            ):
                assert result.module is None
                assert not result.report.module_ready
                assert code in {item.code for item in result.report.blocking_conflicts}

            first_entry = cw.mad1_entity_map().entries[0]
            extended_map = cw.mad1_entity_map().updated(entries=cw.mad1_entity_map().entries + (
                first_entry.updated(canonical_id="example:second-MAD1-identity"),
            ))
            one_to_many = adapt_snapshot(snapshot, entity_map=extended_map)
            reversed_map = adapt_snapshot(
                snapshot, entity_map=extended_map.updated(entries=tuple(reversed(extended_map.entries))),
            )
            assert one_to_many.module is not None
            assert one_to_many.module.module_digest == reversed_map.module.module_digest
            mad1_entity = next(
                entity for entity in one_to_many.module.model.entities if entity.id == "R-HSA-141433"
            )
            assert mad1_entity.metadata["external_ids"]["canonical"] == (
                "example:second-MAD1-identity", "reactome:R-HSA-141433",
            )

            try:
                cw.load_reactome_snapshot(
                    snapshot_path, expected_release="98", expected_digest="0" * 64,
                )
            except cw.ContractError as error:
                digest_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("A wrong source-byte digest must be rejected")
            assert "E-SOURCE-001" in digest_codes

            adaptation_cases = (adapted, duplicate, missing_kinetics, version_conflict, missing_mapping)
            case_names = ("valid", "exact duplicate", "missing kinetics", "version conflict", "missing map")
            print("Digest rejection:", sorted(digest_codes))
            for name, result in zip(case_names, adaptation_cases):
                print(
                    name,
                    "| records:", result.report.records_read,
                    "| adapted:", result.report.records_adapted,
                    "| module ready:", result.report.module_ready,
                    "| conflicts:", [item.code for item in result.report.blocking_conflicts],
                )
            print("One-to-many canonical IDs:", mad1_entity.metadata["external_ids"]["canonical"])
        """),
        code("""
            positions = np.arange(len(case_names))
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": (1.35, 1)})
            axes[0].bar(positions - 0.18, [result.report.records_read for result in adaptation_cases],
                        width=0.36, color="tab:blue", label="records read")
            axes[0].bar(positions + 0.18, [result.report.records_adapted for result in adaptation_cases],
                        width=0.36, color="tab:green", label="records adapted")
            axes[0].set(
                title="Exact duplicates enter once", ylabel="reaction record count",
                xticks=positions, xticklabels=case_names,
            )
            axes[0].tick_params(axis="x", rotation=20)
            axes[0].legend(frameon=False)
            conflict_counts = [len(result.report.blocking_conflicts) for result in adaptation_cases]
            axes[1].bar(
                positions, conflict_counts,
                color=["tab:green" if result.report.module_ready else "tab:red" for result in adaptation_cases],
                alpha=0.8,
            )
            axes[1].set(
                title="Blocking conflicts prevent module generation",
                ylabel="blocking conflict count", xticks=positions, xticklabels=case_names,
            )
            axes[1].tick_params(axis="x", rotation=20)
            fig.suptitle("E2 provenance and conflict gates")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **E2 验收边界：**当前适配器只支持单区室、显式 `Reaction` 记录和独立动力学覆盖。
            未处理调控、多区室转运、跨 release 覆盖和缺失映射均阻断或拒绝。即使结构模型已生成，
            `simulate_ready / fit_ready` 仍为 `False`；真实组学注入属于 E3 的独立观测契约。
        """),
    ]
    return notebook(cells)


def stage_e3_joint_omics() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage E3：三模态联合观测、校准与证据门禁

            本 Notebook 在同一个合成 E1 表达—代谢潜在系统上接入三种独立观测：
            转录组 UMI 计数、蛋白组谱计数和代谢组离子计数。所有数值均为**固定种子的合成契约数据**，
            不是真实组学测量，也不用于声称动力学识别或生物学验证。

            展示重点是：显式单位校准、逐模态统计残差、三个条件似然各进入目标一次，
            以及缺失预测和时间角色不足时的 `NOT_TESTABLE` 门禁。

            完整示例链：[E0 模块契约](stage_e0_module_contracts.ipynb) →
            [E1 通路组装与解耦](stage_e1_pathway_assembly.ipynb) →
            [E2 Reactome 适配](stage_e2_reactome_adapter.ipynb) → E3。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 一个潜在反应核心，三个独立观测路由

            转录组映射到 `gene_expression:M`，蛋白组映射到 `gene_expression:E`，
            代谢组映射到 `metabolic_conversion:A/B`。联合注入只追加约束，不改变状态轴、反应通道或基础问题。
            模态在联合摘要中按字典序稳定排列；下图仍按转录组、蛋白组、代谢组的生物学叙述顺序展示。
        """),
        code("""
            case = cw.synthetic_joint_omics_case(ROOT / "artifacts" / "stage_e3_joint_omics")
            bundle = case.bundle
            source = bundle.source_problem
            display_order = ("transcriptomics", "proteomics", "metabolomics")

            assert bundle.modality_order == ("metabolomics", "proteomics", "transcriptomics")
            assert bundle.problem.model.state_order == source.model.state_order
            assert bundle.problem.model.channels == source.model.channels
            assert bundle.summary["reaction_channels_unchanged"]
            assert len(bundle.constraint_ids) == 9

            print("State order:", bundle.problem.model.state_order)
            print("Reaction channels unchanged:", bundle.problem.model.channels == source.model.channels)
            print("Source problem:", source.problem_digest)
            print("Joint problem: ", bundle.problem.problem_digest)
            print("Added statistic constraints:", len(bundle.constraint_ids))
            for modality in display_order:
                modality_bundle = bundle.bundles[modality]
                data_summary = bundle.summary["data_summaries"][modality]
                print(
                    modality,
                    "| kernel:", modality_bundle.binding.kernel.id,
                    "| states:", data_summary["state_refs"],
                    "| semantics:", data_summary["data_semantics"],
                    "| shape:", data_summary["data_shape"],
                    "| response:", dict(bundle.calibrations[modality].response_scales),
                )
            print("Readiness:", {
                key: bundle.summary[key]
                for key in ("simulation_ready", "fit_ready", "identify_ready", "soft_differentiable_fit_ready")
            })
        """),
        markdown(r"""
            ## 2. 从潜在浓度到条件计数均值

            每个状态都先经过显式校准 $\mu_{m,s}=\rho_{m,s}x_s$。这里 $\rho$ 的单位为
            `molecule/mM`，因此连续浓度不会被静默当成整数计数。实线是校准后的条件均值，
            散点是实际合成的 Poisson 或 negative-binomial 观测；二者不要求逐点相等。
        """),
        code("""
            state_labels = {
                "transcriptomics": (("gene_expression:M", "M", "tab:blue"),),
                "proteomics": (("gene_expression:E", "E", "tab:orange"),),
                "metabolomics": (
                    ("metabolic_conversion:A", "A", "tab:green"),
                    ("metabolic_conversion:B", "B", "tab:red"),
                ),
            }
            calibrated_views = {}
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
            for axis, modality in zip(axes, display_order):
                modality_bundle = bundle.bundles[modality]
                kernel = modality_bundle.binding.kernel
                calibration = bundle.calibrations[modality]
                calibrated = cw.calibrate_observation_simulation(
                    calibration, kernel, case.simulations[modality],
                )
                calibrated_views[modality] = calibrated
                observed = np.asarray(modality_bundle.dataset.values)
                for state_index, (ref, label, color) in enumerate(state_labels[modality]):
                    concentration = np.asarray(case.simulations[modality]["states"][ref])[:, 0]
                    mean = np.asarray(calibrated["states"][ref])[:, 0]
                    counts = observed if len(kernel.state_refs) == 1 else observed[state_index]
                    counts = np.asarray(counts)[:, 0]
                    response = calibration.response_scales[ref]
                    axis.plot(concentration, mean, color=color, lw=2, label=f"{label}: mu = {response:g} x")
                    axis.scatter(concentration, counts, color=color, s=38, alpha=0.75,
                                 edgecolor="white", linewidth=0.5, label=f"{label}: observed")
                family = kernel.likelihood_ref["family"]
                axis.set(
                    title=f"{modality} | {family}",
                    xlabel="latent concentration (mM)",
                    ylabel="count / count mean (molecule)",
                )
                axis.legend(frameon=False, fontsize=8)
            fig.suptitle("Explicit observation calibration before the conditional count kernel")
            fig.tight_layout()
            plt.show()

            for modality in display_order:
                assert calibrated_views[modality]["units"] == {
                    ref: "molecule" for ref in bundle.bundles[modality].binding.kernel.state_refs
                }
                assert "latent_simulation_digest" in calibrated_views[modality]
        """),
        markdown(r"""
            ## 3. 精确对齐预测与联合目标分解

            统计预测与原始观测严格对齐时，九个 SOFT 统计项均为零。另一方面，条件似然仍分别由
            **校准后的潜在模拟**和原始计数计算，不能拿预测观测计数替代潜在模拟。联合标量目标为

            \[
            J=\sum_i J_{\mathrm{SOFT},i}-\sum_m\log p(Y_m\mid X_m)+\sum_r J_{\mathrm{reg},r}.
            \]

            本例没有正则项；三个模态的 `-log_prob` 各进入一次。
        """),
        code("""
            import math

            exact = cw.evaluate_joint_omics_constraints(
                case.bundle, case.predictions, simulations=case.simulations,
            )
            assert exact.summary["likelihood_evaluation_count"] == 3
            assert exact.summary["likelihood_route_count"] == 3
            assert set(exact.likelihoods) == set(display_order)
            assert len(exact.report.residuals) == 9
            assert len(exact.objective.soft_terms) == 9
            assert all(block.status is cw.TestStatus.PASS for block in exact.report.residuals)
            assert all(value == 0.0 for value in exact.objective.soft_terms.values())

            expected_likelihood = math.fsum(-record.total for record in exact.likelihoods.values())
            expected_total = math.fsum((
                exact.objective.likelihood_term,
                *exact.objective.soft_terms.values(),
                *exact.objective.regularizer_terms.values(),
            ))
            assert math.isclose(exact.objective.likelihood_term, expected_likelihood, rel_tol=1e-13, abs_tol=1e-13)
            assert math.isclose(exact.objective.total, expected_total, rel_tol=1e-13, abs_tol=1e-13)

            print("Likelihood contribution IDs:", exact.summary["likelihood_contribution_ids"])
            for modality in display_order:
                print(modality, "negative log probability:", exact.summary["likelihood_terms"][modality])
            print("SOFT sum:", math.fsum(exact.objective.soft_terms.values()))
            print("Likelihood term:", exact.objective.likelihood_term)
            print("Total objective:", exact.objective.total)
            print("Evaluation digest:", exact.evaluation_digest)
        """),
        code("""
            likelihood_values = [exact.summary["likelihood_terms"][modality] for modality in display_order]
            soft_sum = math.fsum(exact.objective.soft_terms.values())
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"width_ratios": (1.35, 1)})
            axes[0].bar(display_order, likelihood_values, color=("tab:blue", "tab:orange", "tab:green"), alpha=0.8)
            axes[0].set(title="Independent conditional likelihoods", ylabel="-log_prob")
            axes[0].tick_params(axis="x", rotation=15)
            axes[1].bar(
                ("joint likelihood", "SOFT sum", "total"),
                (exact.objective.likelihood_term, soft_sum, exact.objective.total),
                color=("black", "tab:purple", "tab:red"), alpha=0.78,
            )
            axes[1].set(title="Each route enters the objective once", ylabel="objective contribution")
            axes[1].tick_params(axis="x", rotation=15)
            for axis in axes:
                for patch in axis.patches:
                    axis.annotate(
                        f"{patch.get_height():.3f}",
                        (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                        ha="center", va="bottom", fontsize=9,
                    )
            fig.suptitle("Joint objective decomposition on the exact synthetic prediction")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            ## 4. 非零统计残差仍与似然路由解耦

            下面只平移**统计预测计数**：转录组整体加 1，蛋白组整体加 2，代谢组仅 A 加 1、B 不变。
            坐标、轴和缺失掩码保持原样。由此产生的均值、方差或零比例残差分别聚合；零比例等统计量
            可以恰好仍为零。这里不重新计算条件似然，以清楚显示 SOFT 项自身的尺度。
        """),
        code("""
            import copy

            shifted_predictions = copy.deepcopy(case.predictions)
            shifted_predictions["transcriptomics"]["counts"]["values"] = (
                np.asarray(case.predictions["transcriptomics"]["counts"]["values"]) + 1
            )
            shifted_predictions["proteomics"]["counts"]["values"] = (
                np.asarray(case.predictions["proteomics"]["counts"]["values"]) + 2
            )
            metabolite_prediction = np.array(case.predictions["metabolomics"]["counts"]["values"], copy=True)
            metabolite_prediction[0] += 1
            shifted_predictions["metabolomics"]["counts"]["values"] = metabolite_prediction

            shifted = cw.evaluate_joint_omics_constraints(case.bundle, shifted_predictions)
            assert len(shifted.objective.soft_terms) == 9
            assert shifted.objective.likelihood_term == 0.0
            assert any(value > 0.0 for value in shifted.objective.soft_terms.values())
            assert math.isclose(
                shifted.objective.total,
                math.fsum(shifted.objective.soft_terms.values()),
                rel_tol=1e-13, abs_tol=1e-13,
            )

            colors = {"transcriptomics": "tab:blue", "proteomics": "tab:orange", "metabolomics": "tab:green"}
            labels, values, bar_colors = [], [], []
            for modality in display_order:
                for block in shifted.modality_evaluations[modality].report.residuals:
                    labels.append(f"{modality}\\n{block.metadata['statistic']}")
                    values.append(shifted.objective.soft_terms[block.contribution_id])
                    bar_colors.append(colors[modality])
            fig, axis = plt.subplots(figsize=(15, 4.8))
            positions = np.arange(len(labels))
            axis.bar(positions, values, color=bar_colors, alpha=0.8)
            axis.set(
                title="Nine independently scaled SOFT statistic contributions",
                ylabel="weighted squared residual",
                xticks=positions,
                xticklabels=labels,
            )
            axis.tick_params(axis="x", rotation=28)
            axis.axhline(0.0, color="black", lw=0.8)
            fig.tight_layout()
            plt.show()

            for label, value in zip(labels, values):
                print(label.replace("\\n", " | "), ":", value)
            print("Total without a likelihood route:", shifted.objective.total)
        """),
        markdown(r"""
            ## 5. 缺预测与时间证据不足不能被数值补齐

            删除蛋白组预测后，该模态的三个统计块必须全部为 `NOT_TESTABLE`，而不是以零残差进入目标。
            另外，即使提供数组完整的 FPE 结果，单个物理时间快照和伪时序仍不能提供物理时间导数；
            数据角色门禁优先于数组形状检查。
        """),
        code("""
            missing_predictions = dict(case.predictions)
            missing_predictions.pop("proteomics")
            missing = cw.evaluate_joint_omics_constraints(case.bundle, missing_predictions)
            proteomics_blocks = missing.modality_evaluations["proteomics"].report.residuals
            assert len(proteomics_blocks) == 3
            assert all(block.status is cw.TestStatus.NOT_TESTABLE for block in proteomics_blocks)
            assert all(block.contribution_id not in missing.objective.soft_terms for block in proteomics_blocks)
            print("Missing proteomics:", [block.status.value for block in proteomics_blocks])
            print("Excluded proteomics IDs:", [block.contribution_id for block in proteomics_blocks])

            for time_kind, n_samples, expected_reason in (
                ("physical", 1, "one physical-time snapshot"),
                ("pseudotime", 4, "pseudotime coordinates"),
            ):
                gated_case = cw.synthetic_joint_omics_case(
                    ROOT / "artifacts" / "stage_e3_joint_omics" / f"gate_{time_kind}",
                    time_kind=time_kind,
                    n_samples=n_samples,
                    fpe_for_transcriptome=True,
                )
                gated = cw.evaluate_joint_omics_constraints(
                    gated_case.bundle,
                    gated_case.predictions,
                    results={"transcriptomics": cw.synthetic_fpe_evidence()},
                )
                fpe = gated.report.by_id("transcriptome_snapshot_fpe")
                statistic_blocks = [
                    block for block in gated.modality_evaluations["transcriptomics"].report.residuals
                    if block.kind == "omics_statistics"
                ]
                assert fpe.status is cw.TestStatus.NOT_TESTABLE
                assert expected_reason in fpe.metadata["reason"]
                assert all(block.status is cw.TestStatus.PASS for block in statistic_blocks)
                assert not gated.summary["fit_ready"]
                assert not gated.summary["identify_ready"]
                print(f"{time_kind}: {fpe.status.value} | {fpe.metadata['reason']}")

            print("Fit / identify remain closed; ion counts are not reaction fluxes.")
        """),
        markdown(r"""
            **验收边界：**本例只验证合成观测、显式校准、统计残差、条件似然分解和时间门禁。
            它不开启拟合或识别门禁，不从离子计数推断反应通量，也不代表真实组学数据已经接入。
        """),
    ]
    return notebook(cells)


def stage_f0_real_transcriptome() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage F0：真实转录组快照的来源校验、面板适配与观测绑定

            本 Notebook 使用仓库内固定的 **真实** 10x Genomics 数据子集：`1k PBMCs from a healthy donor
            (v3 chemistry)`，Cell Ranger 3.0.0，GRCh38，许可 **CC BY 4.0**。子集取源文件顺序的前 200 个
            barcode 与 8 个声明基因，计数逐项复制，**不做归一化、过滤或转置**。

            验收对象是来源字节、版本化基因实体映射、原始 UMI 计数面板、观测绑定与门禁状态。
            **没有拟合、没有模拟、没有识别**：绝对分子数、绝对速率、唯一动力学、个体轨迹与捕获效率
            都保持不可识别。示例链承接 [E3 三模态联合观测](stage_e3_joint_omics.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 固定来源字节与子集规则

            `load_10x_snapshot` 强制核对三个文件的 SHA-256 与 `snapshot.json` 中记录的摘要，
            并要求显式的来源、许可、化学版本、参考版本与子集规则。缺少任何一项即拒绝。
        """),
        code("""
            FIXTURE = ROOT / "tests" / "fixtures" / "pbmc_1k_v3_subset"
            WORKDIR = ROOT / "artifacts" / "stage_f0_real_transcriptome"
            WORKDIR.mkdir(parents=True, exist_ok=True)

            snapshot = cw.load_10x_snapshot(FIXTURE)
            assert snapshot.snapshot_id == "10x-pbmc-1k-v3-subset"
            assert snapshot.license == "CC BY 4.0"
            assert snapshot.cellranger_version == "3.0.0"
            assert snapshot.assembly == "GRCh38"
            assert snapshot.dimensions == {"features": 8, "barcodes": 200, "nnz": 763}
            assert set(snapshot.file_digests) == {"matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"}

            print("Source:", snapshot.provider, "|", snapshot.dataset_name)
            print("Licence:", snapshot.license, "| chemistry:", snapshot.chemistry)
            print("Reference:", snapshot.assembly, "| Cell Ranger", snapshot.cellranger_version)
            print("Dimensions:", dict(snapshot.dimensions))
            print("Subset rule:", dict(snapshot.subset_rule))
            print("File digests:", dict(snapshot.file_digests))
        """),
        markdown(r"""
            ## 2. 版本化实体映射与原始计数面板

            面板基因以 Ensembl 基因 ID 作为状态 ID 与实体 ID；符号只作为可读标签，并且必须与快照一致。
            适配器不改写任何计数，零是观测到的零，源文件没有缺测标记。
        """),
        code("""
            matrix = cw.read_10x_matrix(FIXTURE, snapshot)
            entity_map = cw.pbmc_entity_map()
            panel = cw.adapt_10x_snapshot(matrix, entity_map, cw.PBMC_PANEL_GENES)

            assert panel.shape == (8, 200)
            assert panel.state_refs == cw.PBMC_PANEL_GENES
            assert panel.symbols == cw.PBMC_PANEL_SYMBOLS
            assert panel.barcodes == matrix.barcodes
            assert panel.values.dtype == np.int64
            assert np.all(panel.values >= 0)
            assert panel.panel_digest == cw.adapt_10x_snapshot(
                matrix, entity_map, cw.PBMC_PANEL_GENES
            ).panel_digest

            print("Entity map version:", entity_map.map_version)
            print("Panel shape (states, cells):", panel.shape)
            print("Selection rule:", panel.cell_selection_rule)
            print("Panel digest:", panel.panel_digest)
            print("Per-gene totals:", dict(zip(panel.symbols, panel.values.sum(axis=1).tolist())))
        """),
        markdown(r"""
            ## 3. 真实观测绑定与关闭的门禁

            绑定声明 `scrna_seq` 模态、`UMI_count` 语义、`molecule` 单位与二项 thinning 捕获算子。
            潜状态是**整数分子数**；捕获效率 `q` 是声明的假设参数，不是由同一计数数据识别得到的量。
            适配器入口强制：只允许 `distribution_fit`，六项必禁断言必须声明，`untimed` 且
            `values_ref=None`，`batch_key` 与 `context_key` 不同。
        """),
        code("""
            example = cw.real_transcriptome_case(FIXTURE, WORKDIR)
            dataset = example.dataset

            assert dataset.axes == ("state_ref", "cell", "gene")
            assert dataset.shape == (8, 200, 1)
            assert dataset.semantics == "UMI_count"
            assert dataset.n_missing == 0
            assert not np.any(dataset.missing_mask)
            assert dataset.descriptive_statistics["zero_proportion"] > 0.0
            assert dataset.descriptive_statistics["evidence_scope"] == "descriptive_only_not_dynamics_validation"

            readiness = example.readiness
            assert readiness["observation_binding_ready"]
            assert not readiness["simulation_ready"]
            assert not readiness["fit_ready"]
            assert not readiness["identify_ready"]
            assert readiness["time_kind"] == "untimed"
            assert readiness["n_time_slices"] == 1

            spec = example.binding.observation_spec
            assert spec.observation_operator["operator_type"] == "thinning"
            assert spec.observation_operator["parameters"]["capture_efficiency"] == "q"
            assert "capture_efficiency" in spec.identifiability["nonidentifiable_claims"]
            assert spec.identifiability["identifiable_parameter_refs"] == ()

            try:
                cw.real_transcriptome_case(
                    FIXTURE, WORKDIR, intended_claims=("absolute_molecule_number",),
                )
            except cw.ContractError as error:
                overreach_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("An absolute molecule-number claim must be rejected")
            assert "E-CLAIM-001" in overreach_codes

            print("Axes:", dataset.axes, "| shape:", dataset.shape)
            print("Readiness:", dict(readiness))
            print("Descriptive statistics:", dict(dataset.descriptive_statistics))
            print("Non-identifiable:", spec.identifiability["nonidentifiable_claims"])
            print("Overreaching claim rejection:", sorted(overreach_codes))
        """),
        code("""
            means = dataset.values[:, :, 0].mean(axis=1)
            zero_fraction = (dataset.values[:, :, 0] == 0).mean(axis=1)

            fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
            positions = np.arange(len(panel.symbols))
            axes[0].bar(positions, means, width=0.62, color="tab:blue")
            axes[0].set(
                title="Raw UMI counts per declared gene",
                ylabel="mean raw count per cell", xticks=positions,
                xticklabels=panel.symbols, xlabel="declared gene panel",
            )
            axes[1].bar(positions, zero_fraction, width=0.62, color="tab:orange")
            axes[1].set(
                title="Observed zeros stay observed zeros",
                ylabel="zero fraction", xticks=positions,
                xticklabels=panel.symbols, xlabel="declared gene panel",
            )
            axes[1].set_ylim(0.0, 1.0)
            fig.suptitle("Real 10x PBMC 1k subset: raw counts, no normalization")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **F0 验收边界：**本例只验证真实来源字节、原始计数语义、版本化实体映射、观测绑定与门禁。
            计数层统计量可以直接计算，但在没有预测与比较规则时不形成残差；`simulate / fit / identify`
            保持关闭。零计数不区分为生物不表达或捕获失败，捕获效率不由同一数据识别，
            单快照不提供任何物理时间导数、速率或个体轨迹。
        """),
    ]
    return notebook(cells)


def stage_f1_real_intensity() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage F1：真实蛋白组与代谢组强度观测核

            本 Notebook 使用两份**真实**公开强度数据的固定子集：PRIDE **PXD006847** 的 MaxQuant LFQ
            蛋白强度（HeLa 10/40/140 细胞）与 PLOS Biology 2024 补充材料的 LC-MS 代谢物峰面积。
            计数与强度是不同观测语义：这里注册的是连续强度算子 `lognormal_intensity_response`。

            验收对象是来源字节、版本化分析物映射、原始强度面板、检测限左删失、仪器响应似然与门禁状态。
            **没有拟合、没有模拟、没有识别**：绝对浓度、仪器响应、蛋白活性、反应通量与唯一动力学都不可识别。
            示例链承接 [F0 真实转录组接入](stage_f0_real_transcriptome.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 固定来源、量化约定与检测限声明

            蛋白组来源声明 MaxQuant LFQ 强度，`0` 表示该样本未定量，并显式给出检测限与 MNAR 缺失机制；
            代谢组来源声明峰面积仅为相对强度，没有检测限。检测限在清单中必须声明
            `identified_from_model=false`。
        """),
        code("""
            PROTEOME = ROOT / "tests" / "fixtures" / "pxd006847_proteome_subset"
            METABOLOME = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_subset"
            WORKDIR = ROOT / "artifacts" / "stage_f1_real_intensity"
            WORKDIR.mkdir(parents=True, exist_ok=True)

            proteome_snapshot = cw.load_intensity_table_snapshot(PROTEOME)
            metabolome_snapshot = cw.load_intensity_table_snapshot(METABOLOME)

            assert proteome_snapshot.license == "EBI Terms of Use"
            assert proteome_snapshot.declared_detection_limit == 29783.0
            assert "MNAR" in proteome_snapshot.missing_mechanism
            assert metabolome_snapshot.license == "CC BY 4.0"
            assert metabolome_snapshot.declared_detection_limit is None
            assert len(proteome_snapshot.panel) == 8

            print("Proteome:", proteome_snapshot.provider, "|", proteome_snapshot.assay)
            print("  dimensions:", dict(proteome_snapshot.dimensions), "| limit:", proteome_snapshot.declared_detection_limit)
            print("  missing mechanism:", proteome_snapshot.missing_mechanism)
            print("Metabolome:", metabolome_snapshot.provider, "|", metabolome_snapshot.assay)
            print("  dimensions:", dict(metabolome_snapshot.dimensions), "| limit:", metabolome_snapshot.declared_detection_limit)
            print("  quantification:", metabolome_snapshot.quantification)
        """),
        markdown(r"""
            ## 2. 原始强度面板：源值逐项保留，删失显式声明

            `read_intensity_table` 不做归一化、插补或批次校正。未定量值在声明检测限时标记为
            `below_detection_limit`；没有检测限的来源不会静默删失。
        """),
        code("""
            proteome_table = cw.read_intensity_table(PROTEOME, proteome_snapshot)
            metabolome_table = cw.read_intensity_table(METABOLOME, metabolome_snapshot)

            assert proteome_table.shape == (8, 9)
            assert int(np.count_nonzero(proteome_table.missing_mask)) == 18
            assert set(proteome_table.reasons[proteome_table.missing_mask].tolist()) == {"below_detection_limit"}
            assert not np.any(metabolome_table.missing_mask)
            assert np.all(metabolome_table.values > 0.0)

            print("Proteome analytes:", proteome_table.analyte_names)
            print("Proteome samples:", proteome_table.sample_ids[:3], "...")
            print("Proteome censored elements:", int(np.count_nonzero(proteome_table.missing_mask)))
            print("Metabolome analytes:", metabolome_table.analyte_names)
            print("Metabolome samples:", metabolome_table.sample_ids)
        """),
        markdown(r"""
            ## 3. 仪器响应核、删失似然与关闭的门禁

            观测模型为 $I=r\,C\,e^{\varepsilon}$，$\varepsilon\sim\mathcal{N}(0,\sigma^{2})$。
            $r$、$\sigma$ 与检测限都是声明值，不由同一强度数据识别；蛋白组另加
            `protein_abundance_from_mrna` 与 `protein_activity` 必禁断言，代谢组另加
            `flux_from_static_concentration`。
        """),
        code("""
            proteome = cw.real_proteome_case(PROTEOME, WORKDIR)
            metabolome = cw.real_metabolome_case(METABOLOME, WORKDIR)

            for example, semantics, modality in (
                (proteome, "protein_intensity", "proteomics"),
                (metabolome, "metabolite_relative_intensity", "metabolomics"),
            ):
                dataset = example.dataset
                assert dataset.axes == ("state_ref", "sample", "analyte")
                assert dataset.semantics == semantics
                assert example.binding.observation_spec.modality == modality
                assert example.binding.observation_spec.likelihood["family"] == "lognormal"
                assert example.binding.observation_spec.identifiability["identifiable_parameter_refs"] == ()
                readiness = example.readiness
                assert readiness["observation_binding_ready"]
                assert not readiness["simulation_ready"]
                assert not readiness["fit_ready"]
                assert not readiness["identify_ready"]
                assert readiness["time_kind"] == "untimed"

            assert proteome.dataset.n_missing == 18
            assert proteome.dataset.missing_reasons == ("below_detection_limit",)
            assert metabolome.dataset.n_missing == 0
            assert proteome.kernel.operator_ref["detection_limit"] == 29783.0
            assert metabolome.kernel.operator_ref["detection_limit"] is None

            try:
                cw.real_proteome_case(PROTEOME, WORKDIR, intended_claims=("absolute_concentration",))
            except cw.ContractError as error:
                overreach_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("An absolute concentration claim must be rejected")
            assert "E-CLAIM-001" in overreach_codes

            print("Proteome readiness:", dict(proteome.readiness))
            print("Proteome statistics:", dict(proteome.dataset.descriptive_statistics))
            print("Metabolome readiness:", dict(metabolome.readiness))
            print("Proteome non-identifiable:", proteome.binding.observation_spec.identifiability["nonidentifiable_claims"])
            print("Metabolome non-identifiable:", metabolome.binding.observation_spec.identifiability["nonidentifiable_claims"])
            print("Overreaching claim rejection:", sorted(overreach_codes))
        """),
        code("""
            fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))

            proteome_values = proteome.dataset.values[:, :, 0]
            proteome_observed = np.where(proteome.dataset.missing_mask[:, :, 0], np.nan, proteome_values)
            axes[0].imshow(np.log10(proteome_observed), aspect="auto", cmap="viridis")
            axes[0].set(
                title="Proteome log10 LFQ intensity (blank = below detection limit)",
                xlabel="sample", ylabel="declared protein",
                xticks=np.arange(len(proteome.panel.sample_ids)),
                xticklabels=[item.split("_")[0] for item in proteome.panel.sample_ids],
                yticks=np.arange(len(proteome.panel.analyte_names)),
                yticklabels=proteome.panel.analyte_names,
            )

            metabolome_values = metabolome.dataset.values[:, :, 0]
            axes[1].imshow(np.log10(metabolome_values), aspect="auto", cmap="magma")
            axes[1].set(
                title="Metabolome log10 peak area (relative intensity)",
                xlabel="sample", ylabel="declared metabolite",
                xticks=np.arange(len(metabolome.panel.sample_ids)),
                xticklabels=[item.replace("_Rep ", "_R") for item in metabolome.panel.sample_ids],
                yticks=np.arange(len(metabolome.panel.analyte_names)),
                yticklabels=metabolome.panel.analyte_names,
            )
            fig.suptitle("Real intensity panels: source values, no normalization")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **F1 验收边界：**本例只验证真实来源字节、强度语义、版本化分析物映射、仪器响应核、
            检测限左删失与门禁。强度层统计量可直接计算，但在没有预测与比较规则时不形成残差；
            `simulate / fit / identify` 保持关闭。相对强度不声称绝对浓度，蛋白丰度不等于蛋白活性，
            静态代谢物浓度不给出通量，响应因子与噪声不由同一强度数据识别。
        """),
    ]
    return notebook(cells)


def stage_e_real_omics_demo() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # Stage E 真实组学接入演示

            本 Notebook 把**真实**组学数据经由 `PathwayModuleSpec` 接入 Stage E：固定 Reactome 快照由 E2
            适配为真实模块，与显式声明的模块一起通过 E0 校验与 E1 组装；真实数据作为观测绑定到组装后的
            模型，并通过支持计数与强度混合模态的联合观测路线评价。

            三个声明上下文彼此独立：人 PBMC（同细胞基因表达 + 表面蛋白 ADT 计数，**同上下文联合**）、
            人 HeLa（PRIDE PXD006847 蛋白 LFQ 强度）、按蚊胚胎（PLOS Biology 代谢物峰面积，**Anopheles gambiae**，
            NCBI taxon 7165，dsGFP 对照样本）。**跨上下文联合必须被拒绝**；所有响应因子、噪声、检测限与初值都是声明值，
            `simulate / fit / identify` 保持关闭。
            **物种来源说明：** 该 PLOS Biology 代谢组来自按蚊胚胎，不是果蝇；本演示只把它绑定到声明的代谢物模块，
            不绑定 Rhea/Reactome 的果蝇结构。Rhea/UniProt 的 *Drosophila melanogaster*（taxon 7227）证据是独立的跨物种
            结构来源，不是本演示的验证。这里只有 dsGFP 对照样本，不含处理比较，因此不做处理效应分析。
            **已保存执行输出（provenance）：** 本 Notebook 的已保存输出由修正前的旧运行产生，其中
            `Drosophila states:` / `Drosophila:` 等打印标签是旧版错误物种标签；这些输出仅作运行 provenance
            保留并已标记 superseded，物种以本 cell 的 **Anopheles gambiae** 声明为准，重新执行会显示修正后的标签。
            示例链承接
            [F0 真实转录组](stage_f0_real_transcriptome.ipynb) 与 [F1 真实强度](stage_f1_real_intensity.ipynb)。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 真实 Reactome 模块与声明模块的组装

            真实模块的结构、参与者、计量、单区室与文献证据来自固定 release、固定字节摘要的快照；
            动力学覆盖是独立声明的合成假设。声明模块只提供数据库无法提供的层（mRNA 状态、代谢物状态），
            其证据等级为 `declared_contract_structure`。
        """),
        code("""
            WORKDIR = ROOT / "artifacts" / "stage_e_real_omics_demo"
            WORKDIR.mkdir(parents=True, exist_ok=True)

            pbmc = cw.pbmc_assembly()
            hela = cw.hela_assembly()
            anopheles = cw.anopheles_assembly()

            for assembly in (pbmc, hela, anopheles):
                statuses = {check.check_id: check.status.value for check in assembly.report.checks}
                assert set(statuses.values()) == {"PASS"}, statuses
                assert assembly.report.readiness["model_ready"]
                assert not assembly.report.readiness["simulate_ready"]
                assert not assembly.report.readiness["fit_ready"]
                assert not assembly.report.readiness["identify_ready"]

            print("PBMC states:", pbmc.model.state_order)
            print("HeLa states:", hela.model.state_order)
            print("Anopheles gambiae (declared metabolite module) states:", anopheles.model.state_order)
            print("PBMC checks:", {check.check_id: check.status.value for check in pbmc.report.checks})
        """),
        markdown(r"""
            ## 2. 同细胞、同上下文的真实联合观测（PBMC）

            转录组 UMI 计数与表面蛋白 ADT 计数来自同一批细胞，因此可以联合注入同一基础问题。
            计数模态使用显式声明的校准（`ObservationCalibration`，未校准），统计约束在无预测时保持
            `NOT_TESTABLE`。
        """),
        code("""
            pbmc_case = cw.pbmc_joint_case(WORKDIR)

            assert pbmc_case.context_id == cw.PBMC_CONTEXT_ID
            assert pbmc_case.bundle.modality_order == ("surface_proteomics", "transcriptomics")
            assert len(pbmc_case.bundle.constraint_ids) == 6
            assert all(
                residual.status is cw.TestStatus.NOT_TESTABLE
                for residual in pbmc_case.evaluation.report.residuals
            )

            transcriptome = pbmc_case.datasets["transcriptomics"]
            surface = pbmc_case.datasets["surface_proteomics"]
            assert transcriptome.axes == ("state_ref", "cell", "gene")
            assert transcriptome.shape == (2, 200, 1)
            assert surface.axes == ("cell", "analyte")
            assert surface.shape == (200, 1)
            assert surface.semantics == "ADT_count"

            print("Modalities:", pbmc_case.bundle.modality_order)
            print("Constraints:", pbmc_case.bundle.constraint_ids)
            print("Transcriptome:", transcriptome.axes, transcriptome.shape, transcriptome.semantics)
            print("Surface protein:", surface.axes, surface.shape, surface.semantics)
            print("Readiness:", dict(pbmc_case.readiness))
        """),
        markdown(r"""
            ## 3. 声明潜变量路线：每个条件似然只进入一次

            `declared_latent_simulations` 为每个模态给出**声明的**潜变量（不是拟合结果），
            用于展示条件似然分解可执行；门禁仍为关闭。
        """),
        code("""
            latent_evaluation = cw.evaluate_declared_latents(pbmc_case)

            assert latent_evaluation.summary["likelihood_route_count"] == 2
            contribution_ids = latent_evaluation.summary["likelihood_contribution_ids"]
            assert len(set(contribution_ids)) == 2
            assert not latent_evaluation.summary["fit_ready"]
            assert not latent_evaluation.summary["identify_ready"]
            assert not latent_evaluation.summary["simulation_ready"]

            print("Likelihood contribution IDs:", contribution_ids)
            print("Likelihood terms:", dict(latent_evaluation.summary["likelihood_terms"]))
            print("Objective total:", latent_evaluation.summary["objective_total"])
            print("Gates:", {
                key: latent_evaluation.summary[key]
                for key in ("simulation_ready", "fit_ready", "identify_ready")
            })
        """),
        markdown(r"""
            ## 4. 真实强度模态：HeLa 蛋白组与按蚊代谢组

            HeLa 上下文使用两个真实 Reactome 模块与真实 LFQ 强度（含真实的未定量删失）；
            按蚊（**Anopheles gambiae**）上下文使用声明的代谢物模块与真实峰面积（仅相对强度，dsGFP 对照）。
            该代谢组不是果蝇数据；Rhea/UniProt 的果蝇（*Drosophila melanogaster*, taxon 7227）结构证据是独立的
            跨物种来源，既不参与此处的观测绑定，也不作为本演示的验证。
        """),
        code("""
            hela_case = cw.hela_proteome_case(WORKDIR)
            anopheles_case = cw.anopheles_metabolome_case(WORKDIR)

            hela_dataset = hela_case.datasets["proteomics"]
            assert hela_dataset.semantics == "protein_intensity"
            assert hela_dataset.n_missing == 10
            assert hela_dataset.missing_reasons == ("below_detection_limit",)
            assert not hela_case.readiness["fit_ready"]

            anopheles_dataset = anopheles_case.datasets["metabolomics"]
            assert anopheles_dataset.semantics == "metabolite_relative_intensity"
            assert anopheles_dataset.n_missing == 0
            assert not anopheles_case.readiness["identify_ready"]

            print("HeLa:", hela_dataset.axes, hela_dataset.shape,
                  "| censored:", hela_dataset.n_missing, hela_dataset.missing_reasons)
            print("Anopheles gambiae metabolome:", anopheles_dataset.axes, anopheles_dataset.shape,
                  "| semantics:", anopheles_dataset.semantics)
        """),
        markdown(r"""
            ## 5. 跨上下文联合必须被拒绝

            人 PBMC 与人 HeLa 是不同的生物学上下文；联合注入必须以 `E-CONTEXT-001` 拒绝，
            不得把不同上下文的观测合并为一个潜在问题。
        """),
        code("""
            pbmc_input, hela_input = cw.cross_context_inputs(WORKDIR)
            assert pbmc_input.context_id != hela_input.context_id
            try:
                cw.inject_real_joint_omics_constraints((pbmc_input, hela_input))
            except cw.ContractError as error:
                codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("Modalities from different contexts must not be joined")
            assert "E-CONTEXT-001" in codes
            print("Cross-context refusal:", sorted(codes))
        """),
        code("""
            fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

            transcript_values = transcriptome.values[:, :, 0]
            axes[0].imshow(np.log1p(transcript_values), aspect="auto", cmap="viridis")
            axes[0].set(
                title="PBMC transcriptome (log1p raw UMI)",
                xlabel="cell", ylabel="declared gene",
                yticks=np.arange(len(cw.PBMC_GENES)),
                yticklabels=[symbol for _gene, symbol in cw.PBMC_GENES],
            )

            surface_values = surface.values if surface.values.ndim == 2 else surface.values[:, :, 0]
            axes[1].hist(surface_values[:, 0], bins=30, color="tab:orange")
            axes[1].set(title="PBMC surface protein (raw ADT counts)", xlabel="count", ylabel="cells")

            hela_observed = np.where(hela_dataset.missing_mask[:, :, 0], np.nan, hela_dataset.values[:, :, 0])
            axes[2].imshow(np.log10(hela_observed), aspect="auto", cmap="magma")
            axes[2].set(
                title="HeLa LFQ intensity (blank = below limit)",
                xlabel="sample", ylabel="declared protein",
                yticks=np.arange(len(hela_case.inputs[0].binding.kernel.state_refs)),
                yticklabels=["SKP1", "ABCF1"],
            )
            fig.suptitle("Real data attached to real pathway modules; no fitting, no identification")
            fig.tight_layout()
            plt.show()
        """),
        markdown(r"""
            **验收边界：**本演示只证明真实数据可以经由 `PathwayModuleSpec` 进入 Stage E 并被真实观测评价。
            声明的动力学、响应因子、噪声、检测限与初值都不是已识别量；统计残差在没有预测时保持
            `NOT_TESTABLE`；跨上下文联合被拒绝；`simulate / fit / identify` 保持关闭。
        """),
    ]
    return notebook(cells)


def real_metabolome_time_series() -> nbformat.NotebookNode:
    cells = [
        markdown(r"""
            # 真实代谢组时间序列与 Rhea 通路：6h／24h／38h

            本 Notebook 使用 PLOS Biology 2024 补充材料 `10.1371/journal.pbio.3002960.s009` 的固定真实源表。
            **来源物种是 Anopheles gambiae（按蚊，NCBI taxon 7165）的胚胎 dsGFP 对照样本，不是果蝇。**
            子集选取 8 个 `Level 1 ID` 代谢物与 `dsGFP Rep 1` 在 6、24、38 小时的三个**独立横截面样本**，
            源峰面积逐项复制，不做归一化、插补或批次校正。另接入 Rhea 2026_04 真实反应结构与 UniProt 酶注释；
            该 Rhea/UniProt 层属于 **Drosophila melanogaster（果蝇，taxon 7227）**，是**独立**的结构证据，
            不是按蚊实验证据，也不构成同物种验证或机制映射。本子集只有 dsGFP 对照，不含处理比较，因此不做处理效应分析。

            这是阶段 3 的时间门禁与真实通路演示：物理时间坐标可以被显式记录，但不等于同一个体的纵向轨迹；
            真实反应结构也不自动提供速率、通量或唯一动力学。`simulate / fit / identify` 继续保持关闭。
        """),
        code(SETUP),
        markdown(r"""
            ## 1. 固定来源、声明样本与原始值

            `tools/data/make_metabolome_time_subset.py` 从固定 SHA-256 的工作簿重建子集；
            `tools/verify/verify_real_data_snapshots.py` 统一核验所有真实计数、强度、Reactome 与 Rhea 夹具。
            时间轴只来自清单中的显式 `physical` 声明和数值小时坐标，不能由列名临时猜测。
        """),
        code("""
            FIXTURE = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_time_subset"
            EXPECTED = {"intensities.tsv": "84c3781f7b5789e6fcde9f6c58aca20ffdc45c273218192716624ab73dce0725"}
            snapshot = cw.load_intensity_table_snapshot(FIXTURE, expected_digests=EXPECTED)
            table = cw.read_intensity_table(FIXTURE, snapshot)
            declaration = snapshot.subset_rule["time"]

            assert table.shape == (8, 3)
            assert declaration["kind"] == "physical"
            assert declaration["unit"] == "h"
            assert tuple(declaration["values"]) == (6.0, 24.0, 38.0)
            assert tuple(declaration["sample_ids"]) == table.sample_ids
            assert "not an individual trajectory" in declaration["design"]
            assert not np.any(table.missing_mask)

            print("Source:", snapshot.provider, snapshot.dataset_url)
            print("Source SHA-256:", snapshot.source_files["plos_biology_s009.xlsx"]["sha256"])
            print("Samples:", table.sample_ids)
            print("Physical times (h):", declaration["values"])
            print("Design:", declaration["design"])
            print("Analytes:", table.analyte_names)
        """),
        markdown(r"""
            ## 2. 物理时间绑定通过，拟合与识别门禁仍关闭

            NPZ 的 `time` 坐标为有限、严格递增的浮点数。观测绑定只声明 `distribution_fit`；
            响应因子和噪声是声明假设，强度仍是相对峰面积，不是绝对浓度。
        """),
        code("""
            WORKDIR = ROOT / "artifacts" / "real_metabolome_time_series"
            example = cw.real_metabolome_time_case(FIXTURE, WORKDIR, expected_digests=EXPECTED)
            dataset = example.dataset

            assert dataset.axes == ("state_ref", "time", "analyte")
            assert dataset.shape == (8, 3, 1)
            assert dataset.coordinates["time"] == (6.0, 24.0, 38.0)
            np.testing.assert_array_equal(dataset.values[:, :, 0], table.values)
            assert example.readiness["time_kind"] == "physical"
            assert example.readiness["n_time_slices"] == 3
            assert example.readiness["observation_binding_ready"]
            for gate in ("simulation_ready", "fit_ready", "identify_ready"):
                assert not example.readiness[gate]

            try:
                cw.real_metabolome_time_case(FIXTURE, WORKDIR, intended_claims=("absolute_rate",))
            except cw.ContractError as error:
                rejection_codes = {item.code for item in error.report.errors}
            else:
                raise AssertionError("A physical-time axis must not authorize an absolute-rate claim")
            assert "E-CLAIM-001" in rejection_codes

            print("Readiness:", dict(example.readiness))
            print("Source sample IDs:", example.binding.observation_spec.design["source_sample_ids"])
            print("Descriptive statistics:", dict(dataset.descriptive_statistics))
            print("Dynamic claim rejection:", sorted(rejection_codes))
            print("Deterministic NPZ SHA-256:", example.dataset_ref["sha256"])
        """),
        markdown(r"""
            ## 3. 数据约束、连续预测与 38h 留出验证

            为明确参数来自哪些数据约束，采用一个**观测层现象学趋势**，而不是机制动力学反演：

            $$\log \widehat I_i(t)=a_i+b_i t.$$

            每个代谢物只使用 **6h、24h 两个真实峰面积**求解 $a_i$ 和 $b_i$；**38h 不进入参数求解**，
            只用于留出验证。因此 6h／24h 的吻合是约束内结果，38h 的误差才用于评价这次前向预测。
            $b_i$ 的单位是 `log(intensity)/h`，只是峰面积趋势，不是绝对反应速率。

            留出误差采用倍数误差 $\max(\widehat I/I,\ I/\widehat I)$：值为 1 表示完全一致，
            不大于 2 表示预测与实验值相差在 2 倍以内。这个阈值是演示性报告标准，不是经过外部验证的质量认证。
        """),
        code("""
            times = np.asarray(dataset.coordinates["time"], dtype=float)
            observed = np.asarray(dataset.values[:, :, 0], dtype=float)
            analyte_names = tuple(example.panel.analyte_names)
            constraint_times = times[:2]
            holdout_time = times[2]

            # Two source observations determine two observation-space coefficients.
            constraint_design = np.column_stack((np.ones(2), constraint_times))
            coefficients = np.linalg.solve(constraint_design, np.log(observed[:, :2]).T)
            intercept = coefficients[0]
            log_trend = coefficients[1]

            def constrained_prediction(time):
                time = np.asarray(time, dtype=float)
                return np.exp(intercept[:, None] + log_trend[:, None] * time[None, :])

            time_grid = np.linspace(0.0, 42.0, 300)
            predicted_curves = constrained_prediction(time_grid)
            predicted_nodes = constrained_prediction(times)
            holdout_predicted = predicted_nodes[:, 2]
            holdout_observed = observed[:, 2]
            fold_error = np.maximum(
                holdout_predicted / holdout_observed,
                holdout_observed / holdout_predicted,
            )
            percentage_error = np.abs(holdout_predicted - holdout_observed) / holdout_observed * 100.0
            within_two_fold = fold_error <= 2.0

            assert tuple(constraint_times) == (6.0, 24.0)
            assert holdout_time == 38.0
            assert predicted_curves.shape == (8, time_grid.size)
            assert predicted_nodes.shape == observed.shape == (8, 3)
            assert np.all(np.isfinite(predicted_curves)) and np.all(predicted_curves > 0.0)
            np.testing.assert_allclose(predicted_nodes[:, :2], observed[:, :2], rtol=1.0e-10, atol=0.0)
            for gate in ("simulation_ready", "fit_ready", "identify_ready"):
                assert not example.readiness[gate]

            print("Parameter constraints: real experimental peak areas at 6h and 24h only")
            print("Held-out evaluation: 38h; excluded from every coefficient calculation")
            print("Model: log(predicted intensity) = intercept + log_trend * time")
            print("Analyte       Intercept   Trend(1/h)   38h fold error   38h error(%)   Within 2x")
            for index, name in enumerate(analyte_names):
                print(
                    f"{name:12s} {intercept[index]:10.4f} {log_trend[index]:12.6f}"
                    f" {fold_error[index]:16.3f} {percentage_error[index]:14.3f}"
                    f" {str(bool(within_two_fold[index])):>12s}"
                )
            print("Held-out within 2x:", f"{int(np.sum(within_two_fold))}/{len(analyte_names)}")
            print("Held-out median fold error:", float(np.median(fold_error)))
            print("Held-out median absolute percentage error:", float(np.median(percentage_error)))
            print("Constraint-node agreement is exact by construction and is not predictive evidence.")
        """),
        code("""
            fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.4), sharex=True)
            for index, (axis, name) in enumerate(zip(axes.flat, analyte_names)):
                axis.plot(
                    time_grid, predicted_curves[index], color="#175CD3", linewidth=1.8,
                    label="Trend constrained by 6/24 h", zorder=2,
                )
                axis.scatter(
                    constraint_times, predicted_nodes[index, :2], marker="D", s=62,
                    facecolors="none", edgecolors="#175CD3", linewidths=1.8,
                    label="Constraint-node predictions", zorder=3,
                )
                axis.scatter(
                    [holdout_time], [holdout_predicted[index]], marker="D", s=68,
                    color="#7A5AF8", label="Held-out 38 h prediction", zorder=4,
                )
                axis.scatter(
                    times, observed[index], marker="o", s=52, color="#D92D20",
                    label="Experimental observation", zorder=5,
                )
                result = "within 2x" if within_two_fold[index] else "outside 2x"
                axis.set(
                    title=f"{name}\\n38h error: {fold_error[index]:.2f}x ({result})",
                    yscale="log", xticks=times, xlim=(0.0, 42.0),
                )
                axis.grid(alpha=0.2, which="both")
                if index >= 4:
                    axis.set_xlabel("source-reported time (h)")
                if index % 4 == 0:
                    axis.set_ylabel("relative intensity (log scale)")

            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.suptitle("Observation-space trend: 6/24 h constraints, 38 h holdout", fontsize=15)
            fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.04))
            fig.text(
                0.5, 0.008,
                "Experimental markers are not connected; the slope is a log-intensity trend, not a mechanistic rate.",
                ha="center", fontsize=10,
            )
            fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.94))
            plt.show()
        """),
        markdown(r"""
            ## 4. 当前规格实际声明的通路拓扑

            下图直接读取 `example.problem.model.channels`，不是手工绘制一条看似合理的代谢通路。
            当前规格只有每个代谢物的生成与降解通道，没有声明代谢物间转化，也没有可数值求值的机制速率。
            红色 `I(t)` 表示真实峰面积通过观测核连接到相应潜状态。
        """),
        code(r"""
            from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

            model = example.problem.model
            states = tuple(model.state_order)
            production = {}
            degradation = {}
            for channel in model.channels:
                if not channel.reactants and len(channel.products) == 1:
                    state, stoichiometry = next(iter(channel.products.items()))
                    assert stoichiometry == 1 and state not in production
                    production[state] = channel.id
                elif not channel.products and len(channel.reactants) == 1:
                    state, stoichiometry = next(iter(channel.reactants.items()))
                    assert stoichiometry == 1 and state not in degradation
                    degradation[state] = channel.id
                else:
                    raise AssertionError(f"Unsupported undeclared topology: {channel.id}")
            assert set(production) == set(degradation) == set(states)
            assert len(model.channels) == 16

            fig, axis = plt.subplots(figsize=(15.0, 7.0))
            axis.set_axis_off()
            for index, state in enumerate(states):
                column, row = index % 4, index // 4
                center_x = 0.13 + 0.25 * column
                center_y = 0.66 - 0.39 * row
                source_x, sink_x = center_x - 0.085, center_x + 0.085
                boxes = (
                    (source_x, center_y, 0.05, 0.11, "∅", "#F2F4F7"),
                    (center_x, center_y, 0.11, 0.13, state, "#DCFAE6"),
                    (sink_x, center_y, 0.05, 0.11, "∅", "#F2F4F7"),
                )
                for x, y, width, height, text, color in boxes:
                    axis.add_patch(FancyBboxPatch(
                        (x - width / 2, y - height / 2), width, height,
                        boxstyle="round,pad=0.008", transform=axis.transAxes,
                        facecolor=color, edgecolor="#344054", linewidth=1.1,
                    ))
                    axis.text(x, y, text, transform=axis.transAxes, ha="center", va="center", fontsize=9)
                for start, end in ((source_x + 0.025, center_x - 0.055), (center_x + 0.055, sink_x - 0.025)):
                    axis.add_patch(FancyArrowPatch(
                        (start, center_y), (end, center_y), transform=axis.transAxes,
                        arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color="#175CD3",
                    ))
                axis.plot(
                    [center_x, center_x], [center_y - 0.065, center_y - 0.115],
                    transform=axis.transAxes, color="#D92D20", linestyle="--", linewidth=1.1,
                )
                axis.text(
                    center_x, center_y - 0.14, "I(t)", transform=axis.transAxes,
                    ha="center", va="center", color="#D92D20", fontsize=10, weight="bold",
                )
                axis.text(
                    center_x, center_y + 0.105, f"channels {2 * index + 1}, {2 * index + 2}",
                    transform=axis.transAxes, ha="center", fontsize=8, color="#667085",
                )

            axis.text(0.5, 0.96, "Declared reaction topology — not a curated metabolic pathway",
                      transform=axis.transAxes, ha="center", fontsize=16, weight="bold")
            axis.text(0.5, 0.90, "8 observed metabolites | 8 production + 8 degradation channels | 0 declared interconversions",
                      transform=axis.transAxes, ha="center", fontsize=11, color="#475467")
            axis.text(0.5, 0.035, "Rates remain registered but numerically unbound; topology does not authorize mechanism simulation.",
                      transform=axis.transAxes, ha="center", fontsize=10, color="#667085")
            plt.show()

            print("Model digest:", model.model_digest)
            print("Production channels:", production)
            print("Degradation channels:", degradation)
            print("Declared interconversion edges: 0")
        """),
        markdown(r"""
            ## 5. 接入 Rhea 真实反应通路与果蝇酶证据

            这一层读取固定 Rhea 2026_04 快照和 UniProt 2026_04 果蝇注释，不使用 KEGG 派生反应图。
            快照保留 3 条定向反应、ChEBI 参与者、化学计量、原始来源 URL、许可和逐文件 SHA-256。
            许可页只剔除每次请求变化的 Cloudflare 挑战脚本，CC BY 4.0 正文缺失会阻断；该规则登记在来源记录中。
            绿色节点是实测且被该快照连接的代谢物，灰色文字是未测辅因子，橙色节点在当前选定快照中没有真实反应边。
            酶条目的审阅状态和证据代码原样保留；未审阅注释不等于实验测得的动力学参数。

            **物种边界：** 这里的反应结构和酶注释都来自 *Drosophila melanogaster*（果蝇，taxon 7227），
            与上面的 *Anopheles gambiae*（按蚊，taxon 7165）观测数据属于不同物种。该投影只用于展示独立的结构/证据层，
            不把按蚊数据绑定到果蝇模型，不据此宣称同物种验证、机制映射或通路解释；跨物种绑定按 `E-CONTEXT-001` 拒绝。
        """),
        code(r"""
            RHEA_FIXTURE = ROOT / "tests" / "fixtures" / "rhea_dme_metabolite_pathways" / "snapshot.json"
            RHEA_DIGEST = "71bcbe8b6aca12ac4d6a8596251dcfecfb02061d4070acfc030ef6196e70c000"
            rhea_snapshot = cw.load_rhea_snapshot(
                RHEA_FIXTURE, expected_release="2026_04", expected_digest=RHEA_DIGEST,
            )
            rhea_pathway = cw.adapt_rhea_snapshot(
                rhea_snapshot, observed_analytes=analyte_names, context_taxon_id=7227,
            )
            assert rhea_pathway.mapped_analytes == ("UMP", "UDP- glucose", "UTP", "UDP")
            assert rhea_pathway.unmapped_analytes == ("GABA", "β-Alanine", "Xanthine", "Valine")
            assert len(rhea_pathway.reactions) == len(rhea_snapshot.source_documents) - 3 == 3
            assert rhea_pathway.readiness["structure_ready"]
            assert rhea_pathway.readiness["observation_mapping_ready"]
            for gate in ("simulation_ready", "fit_ready", "identify_ready"):
                assert not rhea_pathway.readiness[gate]

            # Derive each displayed edge and its cofactors from the adapted reaction records.
            reaction_views = []
            for reaction in rhea_pathway.reactions:
                left = [p for p in reaction.reactants if p.chebi_id in rhea_pathway.canonical_by_chebi]
                right = [p for p in reaction.products if p.chebi_id in rhea_pathway.canonical_by_chebi]
                assert len(left) == len(right) == 1
                source = rhea_pathway.canonical_by_chebi[left[0].chebi_id]
                target = rhea_pathway.canonical_by_chebi[right[0].chebi_id]
                other_left = [p.name for p in reaction.reactants if p not in left]
                other_right = [p.name for p in reaction.products if p not in right]
                enzyme = reaction.enzymes[0]
                reaction_views.append({
                    "reaction": reaction, "source": source, "target": target,
                    "cofactors": " + ".join(other_left) + "  →  " + " + ".join(other_right),
                    "enzyme_label": f"{enzyme.gene} / {enzyme.accession}",
                })
            assert {(item["source"], item["target"]) for item in reaction_views} == {
                ("UMP", "UDP"), ("UDP", "UTP"), ("UTP", "UDP- glucose"),
            }

            node_positions = {"UMP": 0.11, "UDP": 0.37, "UTP": 0.63, "UDP- glucose": 0.89}
            display_names = {"UMP": "UMP", "UDP": "UDP", "UTP": "UTP", "UDP- glucose": "UDP-glucose"}
            fig = plt.figure(figsize=(16.0, 10.0))
            grid = fig.add_gridspec(2, 1, height_ratios=(1.45, 1.0), hspace=0.12)
            axis = fig.add_subplot(grid[0, 0])
            axis.set_axis_off()
            for name, x in node_positions.items():
                axis.add_patch(FancyBboxPatch(
                    (x - 0.072, 0.59), 0.144, 0.16, boxstyle="round,pad=0.012",
                    transform=axis.transAxes, facecolor="#DCFAE6", edgecolor="#067647", linewidth=1.7,
                ))
                axis.text(x, 0.67, display_names[name], transform=axis.transAxes,
                          ha="center", va="center", fontsize=12, weight="bold", color="#05603A")
                axis.text(x, 0.545, "measured · exact ChEBI map", transform=axis.transAxes,
                          ha="center", fontsize=8, color="#475467")
            for view in reaction_views:
                reaction = view["reaction"]
                left_x = node_positions[view["source"]]
                right_x = node_positions[view["target"]]
                center = (left_x + right_x) / 2
                axis.add_patch(FancyArrowPatch(
                    (left_x + 0.074, 0.67), (right_x - 0.074, 0.67), transform=axis.transAxes,
                    arrowstyle="-|>", mutation_scale=18, linewidth=2.0, color="#175CD3",
                ))
                axis.text(center, 0.795, f"{reaction.reaction_id}  ·  {view['enzyme_label']}",
                          transform=axis.transAxes, ha="center", fontsize=9, color="#175CD3", weight="bold")
                axis.text(center, 0.445, view["cofactors"], transform=axis.transAxes,
                          ha="center", fontsize=8.5, color="#667085")
            axis.text(0.5, 0.94, "Rhea reaction structure linked to Drosophila enzyme annotations",
                      transform=axis.transAxes, ha="center", fontsize=16, weight="bold")
            axis.text(0.5, 0.875, "Directed left-to-right projections · all source participants retained",
                      transform=axis.transAxes, ha="center", fontsize=10.5, color="#475467")

            unmapped_x = np.linspace(0.16, 0.84, len(rhea_pathway.unmapped_analytes))
            for x, name in zip(unmapped_x, rhea_pathway.unmapped_analytes):
                axis.add_patch(FancyBboxPatch(
                    (x - 0.072, 0.13), 0.144, 0.12, boxstyle="round,pad=0.01",
                    transform=axis.transAxes, facecolor="#FFFAEB", edgecolor="#DC6803",
                    linewidth=1.2, linestyle="--",
                ))
                axis.text(x, 0.19, name, transform=axis.transAxes, ha="center", va="center",
                          fontsize=10, color="#93370D")
            axis.text(0.5, 0.055, "Measured but no edge in this selected Rhea snapshot — no invented connections",
                      transform=axis.transAxes, ha="center", fontsize=9.5, color="#93370D")

            evidence_axis = fig.add_subplot(grid[1, 0])
            evidence_axis.set_axis_off()
            evidence_axis.set_title("Source equations and enzyme evidence (rendered from the same fixed records)",
                                    fontsize=12, pad=8)
            for y, reaction in zip((0.76, 0.44, 0.12), rhea_pathway.reactions):
                enzyme = reaction.enzymes[0]
                direction_evidence = enzyme.physiological_reaction_id or "master reaction only"
                evidence_axis.add_patch(FancyBboxPatch(
                    (0.012, y - 0.17), 0.976, 0.255, boxstyle="round,pad=0.006",
                    transform=evidence_axis.transAxes, facecolor="#F9FAFB", edgecolor="#D0D5DD",
                ))
                evidence_axis.text(
                    0.025, y,
                    f"{reaction.reaction_id} / {reaction.master_id}   |   {enzyme.gene} / {enzyme.accession} "
                    f"(entry v{enzyme.entry_version})   |   {enzyme.review_status}   |   "
                    f"evidence {', '.join(dict.fromkeys(enzyme.evidence_codes))}   |   direction {direction_evidence}",
                    transform=evidence_axis.transAxes, fontsize=9.2, weight="bold", color="#344054",
                )
                evidence_axis.text(
                    0.025, y - 0.105, reaction.equation, transform=evidence_axis.transAxes,
                    fontsize=10.2, family="monospace", color="#101828",
                )
            fig.text(0.5, 0.012,
                     f"Rhea {rhea_snapshot.release} · UniProt {rhea_snapshot.uniprot_release} · CC BY 4.0 · "
                     f"snapshot SHA-256 {rhea_snapshot.snapshot_digest}",
                     ha="center", fontsize=8.5, color="#667085")
            plt.show()

            print("Rhea snapshot:", RHEA_FIXTURE.relative_to(ROOT))
            print("Rhea / UniProt releases:", rhea_snapshot.release, rhea_snapshot.uniprot_release)
            print("License:", rhea_snapshot.license)
            print("Raw source documents:", dict(rhea_snapshot.source_documents))
            print("Mapped measured analytes:", rhea_pathway.mapped_analytes)
            print("Unmapped measured analytes:", rhea_pathway.unmapped_analytes)
            print("Projection digest:", rhea_pathway.projection_digest)
            print("Readiness:", dict(rhea_pathway.readiness))
        """),
        markdown(r"""
            ## 6. 从真实反应自动渲染化学计量约束

            上半部分直接显示 Rhea 源方程（**独立果蝇结构证据**）；下半部分由参与者两侧及系数计算实测节点的结构矩阵
            $S_{\mathrm{obs}}$，自动渲染 $\dot x_{\mathrm{obs}}=S_{\mathrm{obs}}v$。
            这些方程约束“若给反应独立速率，状态变化必须满足的化学计量关系”，但快照没有提供 $v(t)$、
            米氏常数、初值或边界通量，所以这里不数值积分这些机制方程。该结构矩阵属于果蝇证据层，
            不与按蚊观测数据绑定，也不构成跨物种机制映射。观测层的 6h／24h 约束与 38h 留出保持不变。
        """),
        code(r"""
            pathway_states = ("UMP", "UDP", "UTP", "UDP- glucose")
            pathway_labels = {"UMP": "UMP", "UDP": "UDP", "UTP": "UTP", "UDP- glucose": r"UDP\!-\!glucose"}
            reaction_order = tuple(item.reaction_id for item in rhea_pathway.reactions)
            stoichiometry = np.zeros((len(pathway_states), len(reaction_order)), dtype=int)
            for column, reaction in enumerate(rhea_pathway.reactions):
                for sign, participants in ((-1, reaction.reactants), (1, reaction.products)):
                    for participant in participants:
                        canonical = rhea_pathway.canonical_by_chebi.get(participant.chebi_id)
                        if canonical in pathway_states:
                            stoichiometry[pathway_states.index(canonical), column] += sign * participant.coefficient
            np.testing.assert_array_equal(stoichiometry, np.array([
                [0, -1, 0], [0, 1, -1], [-1, 0, 1], [1, 0, 0],
            ]))

            structural_equations = []
            for row, state in enumerate(pathway_states):
                terms = []
                for column, reaction_id in enumerate(reaction_order):
                    coefficient = int(stoichiometry[row, column])
                    if coefficient:
                        number = reaction_id.split(":")[1]
                        magnitude = "" if abs(coefficient) == 1 else str(abs(coefficient))
                        terms.append(("+" if coefficient > 0 else "-", magnitude + "v_{" + number + "}"))
                expression = " ".join(
                    (sign if index else (sign if sign == "-" else "")) + term
                    for index, (sign, term) in enumerate(terms)
                )
                structural_equations.append(rf"$\dot{{x}}_{{\mathrm{{{pathway_labels[state]}}}}}={expression}$")

            fig = plt.figure(figsize=(16.0, 9.0))
            fig.add_axes([0.0, 0.0, 1.0, 1.0]).set_axis_off()
            fig.text(0.5, 0.955, "Rhea-derived stoichiometric constraints and unchanged observation design",
                     ha="center", fontsize=16, weight="bold")
            fig.text(0.055, 0.885, "A. Source reactions (Rhea directed records)", fontsize=13, weight="bold")
            y = 0.825
            for reaction in rhea_pathway.reactions:
                fig.text(0.065, y, f"{reaction.reaction_id}  {reaction.equation}", fontsize=11.5, family="monospace")
                y -= 0.068
            fig.text(0.055, 0.605, "B. Automatically computed observed-state stoichiometry", fontsize=13, weight="bold")
            y = 0.535
            for equation in structural_equations:
                fig.text(0.075, y, equation, fontsize=16)
                y -= 0.09
            fig.text(0.065, 0.16, "S_obs shape: " + str(stoichiometry.shape) +
                     " | reaction order: " + ", ".join(reaction_order), fontsize=9.5, color="#667085")
            fig.text(0.065, 0.105, "Rhea supplies participants and S, not numerical propensities v(t).",
                     fontsize=11, color="#B42318", weight="bold")

            fig.text(0.56, 0.605, "C. Data constraints and capability gates", fontsize=13, weight="bold")
            constraint_lines = [
                r"$a_i+6b_i=\log I_i(6),\qquad a_i+24b_i=\log I_i(24)$",
                r"$\widehat I_i(t)=\exp(a_i+b_it),\qquad t=38\ \mathrm{h}\ \mathrm{held\ out}$",
                r"$I_i\mid x_i\sim\mathrm{LogNormal}(\log(sx_i),\sigma^2)$",
                r"$t\in\{6,24,38\}\ \mathrm{h};\quad$ independent cross sections",
                "Only 6 h and 24 h intensities constrain a and b.",
                "38 h remains excluded from every coefficient calculation.",
                "Structure-ready: True | Observation mapping: True",
                "Simulation / fit / identify: False",
            ]
            y = 0.535
            for line in constraint_lines:
                fig.text(0.57, y, line, fontsize=11.5,
                         color="#B42318" if "False" in line else "#101828")
                y -= 0.067
            fig.text(0.055, 0.045, f"Rhea snapshot SHA-256: {rhea_snapshot.snapshot_digest}",
                     fontsize=9, color="#667085")
            fig.text(0.56, 0.045, f"Projection digest: {rhea_pathway.projection_digest}",
                     fontsize=9, color="#667085")
            plt.show()
            print("Observed-state stoichiometric matrix [state, Rhea reaction]:\n", stoichiometry)
            print("Matrix is structural only; no numerical mechanism trajectory is generated.")
        """),
        markdown(r"""
            ## 7. 从实际规格自动渲染原模型与观测约束方程

            左侧由状态与反应通道的净化学计量生成漂移方程；右侧读取观测核的响应因子、噪声、
            物理时间坐标以及本次留出实验设计。此图保留原模型作为对照，不把新增 Rhea 结构层偷偷写进原模型摘要。
        """),
        code(r"""
            operator = example.kernel.operator_ref
            response_scale = float(operator["response_scale"])
            sigma = float(operator["sigma"])
            assert operator["detection_limit"] is None
            assert example.kernel.support == "positive_real"
            assert tuple(dataset.coordinates["time"]) == (6.0, 24.0, 38.0)

            drift_equations = []
            for state in states:
                assert production[state] == f"production_{state}"
                assert degradation[state] == f"degradation_{state}"
                drift_equations.append(
                    rf"$\dot{{x}}_{{{state}}}=v^{{+}}_{{{state}}}-v^{{-}}_{{{state}}}$"
                )

            observation_equations = [
                r"$I_i\mid x_i\sim\mathrm{LogNormal}(\log(sx_i),\sigma^2)$",
                rf"$s={response_scale:.1e}\ \mathrm{{mM}}^{{-1}},\quad \sigma={sigma:.1f}$",
                r"$x_i\geq 0,\qquad I_i>0$",
                rf"$t\in\{{{times[0]:.0f},{times[1]:.0f},{times[2]:.0f}\}}\ \mathrm{{h}}$",
                rf"$a_i+{times[0]:.0f}b_i=\log I_i({times[0]:.0f}),\quad a_i+{times[1]:.0f}b_i=\log I_i({times[1]:.0f})$",
                r"$\widehat I_i(t)=\exp(a_i+b_it),\qquad t=38\ \mathrm{h}\ \mathrm{held\ out}$",
                r"$e_i=\max(\widehat I_i/I_i,\ I_i/\widehat I_i),\qquad e_i\leq2$",
            ]

            fig = plt.figure(figsize=(15.0, 9.0))
            fig.add_axes([0.0, 0.0, 1.0, 1.0]).set_axis_off()
            fig.text(0.5, 0.95, "Constraints rendered from model, observation kernel and evaluation design",
                     ha="center", fontsize=16, weight="bold")
            fig.text(0.06, 0.88, "A. Stoichiometric drift structure (rates unbound)", fontsize=13, weight="bold")
            y = 0.81
            for equation in drift_equations:
                fig.text(0.07, y, equation, fontsize=14)
                y -= 0.078
            fig.text(0.07, 0.15, "Registered rate DAGs only; no numerical propensity or kinetic identification.",
                     fontsize=10, color="#667085")

            fig.text(0.54, 0.88, "B. Observation and holdout constraints", fontsize=13, weight="bold")
            y = 0.81
            for equation in observation_equations:
                fig.text(0.55, y, equation, fontsize=13)
                y -= 0.09
            fig.text(0.55, 0.15, "Core gates: simulation_ready=False | fit_ready=False | identify_ready=False",
                     fontsize=10, color="#B42318")
            fig.text(0.06, 0.065, f"Model digest: {model.model_digest}", fontsize=9, color="#667085")
            fig.text(0.06, 0.035, f"Observation NPZ SHA-256: {example.dataset_ref['sha256']}", fontsize=9, color="#667085")
            plt.show()
        """),
        markdown(r"""
            ## 8. 全景动力学、真实通路覆盖与留出诊断

            左图把 8 条观测层预测轨迹放在同一时间轴，散点为真实实验值；实线表示有本次 Rhea 边覆盖的代谢物，
            点线表示当前快照未连接的代谢物。中图展示完整的 `analyte × time` 预测矩阵并标记 Rhea 覆盖；
            右图把 38h 留出误差与 2 倍参考线放在一起。所有曲线仍只是观测层趋势，不是 Rhea 网络的时间积分。

            标记中的 Rhea 覆盖是**独立果蝇（taxon 7227）结构注释**在按蚊（taxon 7165）同源分析物标签上的展示，
            不代表物种匹配、机制映射或对按蚊观测的解释力；两组物种证据在 provenance 上保持分离。
        """),
        code(r"""
            colors = plt.get_cmap("tab10").colors
            fig = plt.figure(figsize=(18.0, 6.4))
            grid = fig.add_gridspec(1, 3, width_ratios=(1.35, 1.1, 1.0), wspace=0.32)
            trajectory_axis = fig.add_subplot(grid[0, 0])
            matrix_axis = fig.add_subplot(grid[0, 1])
            error_axis = fig.add_subplot(grid[0, 2])

            for index, state in enumerate(states):
                color = colors[index % len(colors)]
                covered = state in rhea_pathway.mapped_analytes
                trajectory_axis.plot(
                    time_grid, predicted_curves[index], color=color, linewidth=1.8,
                    linestyle="-" if covered else ":", label=state + (" · Rhea" if covered else ""),
                )
                trajectory_axis.scatter(times, observed[index], color=color, s=25, edgecolor="white", linewidth=0.4)
            trajectory_axis.set(
                title="A. All-analyte observation-space predictions", xlabel="time (h)",
                ylabel="relative intensity (log scale)", yscale="log", xlim=(0.0, 42.0),
            )
            trajectory_axis.grid(alpha=0.2, which="both")
            trajectory_axis.legend(fontsize=8, ncol=2)

            image = matrix_axis.imshow(
                np.log10(predicted_curves), aspect="auto", origin="lower",
                extent=(time_grid[0], time_grid[-1], -0.5, len(states) - 0.5), cmap="viridis",
            )
            matrix_labels = tuple(("Rhea | " if state in rhea_pathway.mapped_analytes else "") + state for state in states)
            matrix_axis.set(
                title="B. Full analyte × time prediction matrix", xlabel="time (h)",
                yticks=np.arange(len(states)), yticklabels=matrix_labels,
            )
            for time, label in zip(times, ("constraint", "constraint", "holdout")):
                matrix_axis.axvline(time, color="white", linestyle="--", linewidth=1.0, alpha=0.85)
                matrix_axis.text(time, len(states) - 0.25, label, rotation=90,
                                 color="white", ha="right", va="top", fontsize=8)
            colorbar = fig.colorbar(image, ax=matrix_axis, pad=0.02)
            colorbar.set_label("log10(predicted intensity)")

            bar_colors = ["#12B76A" if passed else "#F04438" for passed in within_two_fold]
            bars = error_axis.bar(np.arange(len(states)), fold_error, color=bar_colors)
            error_axis.axhline(2.0, color="#344054", linestyle="--", linewidth=1.2, label="2x reference")
            short_labels = ("GABA", "β-Ala", "Xan", "Val", "UMP", "UDP-glc", "UTP", "UDP")
            assert len(short_labels) == len(states)
            error_axis.set(
                title="C. Held-out 38 h diagnosis", ylabel="fold error (log scale)", yscale="log",
                xticks=np.arange(len(states)), xticklabels=short_labels,
            )
            plt.setp(error_axis.get_xticklabels(), rotation=30, ha="right", fontsize=8)
            error_axis.grid(axis="y", alpha=0.2, which="both")
            for bar, value in zip(bars, fold_error):
                error_axis.text(bar.get_x() + bar.get_width() / 2, value * 1.08, f"{value:.1f}x",
                                ha="center", va="bottom", fontsize=8)
            error_axis.legend(fontsize=8)

            fig.suptitle("Panoramic observation dynamics with Rhea structural coverage", fontsize=16)
            fig.text(0.5, 0.925,
                     "Solid / ‘Rhea’ = covered by 3 fixed reactions; dotted = no selected Rhea edge. No mechanism integration is claimed.",
                     ha="center", fontsize=9.5, color="#475467")
            fig.subplots_adjust(left=0.045, right=0.985, bottom=0.17, top=0.83, wspace=0.32)
            plt.show()

            print("Prediction tensor (analyte, time):", predicted_curves.shape)
            print("Experimental tensor (analyte, source time):", observed.shape)
            print("Rhea-covered analytes:", rhea_pathway.mapped_analytes)
            print("Rhea reaction IDs:", tuple(item.reaction_id for item in rhea_pathway.reactions))
            print("Constraint times:", constraint_times, "| holdout:", holdout_time)
            print("Held-out within 2x:", f"{int(np.sum(within_two_fold))}/{len(states)}")
        """),
        markdown(r"""
            **回顾性结论（含 provenance 修正）：**Notebook 把按蚊（*Anopheles gambiae*, taxon 7165）观测数据与
            独立果蝇（*Drosophila melanogaster*, taxon 7227）Rhea 结构证据分成两条 provenance 分别记录，
            同时展示原模型拓扑、3 条 Rhea 真实反应、果蝇酶证据、自动渲染的化学计量与观测约束，
            以及 8 个代谢物的全景观测层趋势。**这两类证据不是同物种证据链，也不构成互相验证。**
            Rhea 边连接 UMP→UDP→UTP→UDP-glucose，其余 4 个代谢物没有被强行连边。
            每个趋势参数都能追溯到 6h、24h 的真实观测，38h 保留为独立诊断；只有 3／8 个分析物满足 2 倍误差标准，整体预测不能称为良好。
            Rhea 提供结构而非速率；原拓扑中的生成／降解速率也没有数值绑定；按蚊观测数据没有被绑定到果蝇模型（跨物种绑定按 `E-CONTEXT-001` 拒绝）。
            观测层趋势校准不等于 Cytoweave 潜变量模型拟合，不提供唯一机制、绝对速率或反应通量。
            三个时刻仍是独立横截面样本，核心案例与 Rhea 投影的 `simulate / fit / identify` 均继续关闭。
        """),
    ]
    return notebook(cells)


def reference_cell() -> nbformat.NotebookNode:
    return notebook([
        markdown(r"""
            # 一个分子池能解释什么？
            **P1.1 · 无神经网络的合成参考模型**　[数学说明](../docs/design/reference-cell.md) · [可执行模块](../src/cytoweave/reference_cell.py)

            固定每个模拟细胞的初值 $X_0=12$。从 $t=0$ 起把出生强度从每秒 8 降到 4，
            单分子死亡率保持 $0.5\,\mathrm{s}^{-1}$。一秒后，平均能捕获多少个分子？

            先检验潜在过程，再评估观测。下列所有结果都来自一次 `run("quick")`。
        """),
        code(SETUP),
        code("""
            from cytoweave import reference_cell as ref
            report = ref.run("quick")
            assert report["status"] == "PASS", report["checks"]
            print("Checks:", ", ".join(k for k, ok in report["checks"].items() if ok))
            print("Seed:", report["seed"], "| independent SSA paths per arm:", report["ssa_members_per_group"])
            print("Intervention changed the problem:", report["problem_digests"][0] != report["problem_digests"][1])
        """),
        markdown(r"""
            ## 1 · 从反应到均值与涨落

            $\varnothing\xrightarrow{b}X$，$X\xrightarrow{\mu X}\varnothing$。死亡倾向在零处消失。
            令 $p=e^{-\mu t}$，则 $m=12p+(b/\mu)(1-p)$，$v=12p(1-p)+(b/\mu)(1-p)$。

            下图的曲线是解析值。空心圆来自 ODE；实心点来自对照组 SSA。方差用相对于**已知均值**的平方偏差估计。
        """),
        code("""
            teal, orange, navy = "#007C78", "#C85625", "#213B56"
            t = np.linspace(0, 1, 201)
            grid = np.array(report["time_s"])
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
            for i, (b, color) in enumerate([(8, teal), (4, orange)]):
                ax[0].plot(t, ref.moments(t, b)[0], color=color, label=f"Exact, b = {b}")
                ax[0].scatter(grid, report["ode"][i], facecolor="white", edgecolor=color,
                              zorder=3, s=60, label="ODE" if i == 0 else None)
            ax[1].plot(t, ref.moments(t)[1], color=teal, label="Exact, b = 8")
            for j, title in enumerate(["A   Mean count", "B   Count variance"]):
                ax[j].scatter(grid[1:], report["ssa"]["observed"][j], color=navy, label="SSA, b = 8", zorder=4)
                ax[j].set(xlabel="Time (s)", ylabel=["Molecules", "Molecules²"][j])
                ax[j].set_title(title, loc="left", fontweight="bold")
                ax[j].legend(frameon=False, fontsize=8)
                ax[j].grid(axis="y", alpha=.18)
            plt.show()
            print("Max ODE absolute error:", f"{report['ode_max_error']:.3g}")
            print("Simultaneous SSA tolerances (mean, squared deviation):")
            print(np.round(report["ssa"]["radius"], 3))
        """),
        markdown(r"""
            ## 2 · 分开检查步长和模型近似

            CLE 的两个独立噪声项是 $\sqrt b\,dW_1-\sqrt{\mu X}\,dW_2$。粗网格增量由细网格求和。
            RMS 比较同一布朗路径上的相邻离散解。若任一路径越域，涉及该层的全样本统计量留空。

            即便步长趋零，连续扩散也不会恢复离散跳跃的全部统计量。下面的三阶矩差是忽略边界项的形式结果。
        """),
        code("""
            print("Steps | exits | formal EM mean | formal EM variance | RMS vs coarser")
            for row in report["cle"]:
                rms = row["rms_vs_coarser"]
                print(f"{row['steps']:5} | {row['exits']:5} | {row['formal_mean']:14.5f} |"
                      f" {row['formal_variance']:18.5f} |", "—" if rms is None else round(rms, 5))
            print("Formal third central moment gap:", round(report["formal_third_gap"], 4))
            print("Native CLE agrees with independent fine path:", report["checks"]["native_cle"])
        """),
        markdown(r"""
            ## 3 · 只用对照组校准，再预测干预组

            $Y\mid X\sim\mathrm{Binomial}(X,q)$。合成对照组提供配对的 $X,Y$，
            用 $\hat q=\sum Y/\sum X$ 估计捕获率。两个预测共用这个估计；基线继续沿用原出生强度。
            先固定预测，再生成独立干预组。图中误差棒只表示留出组均值的一个标准误。
        """),
        code("""
            f = report["forecast"]
            values = [f["unchanged_baseline"], f["treated_prediction"], report["observed_mean"]]
            fig, ax = plt.subplots(figsize=(8.6, 2.8), layout="constrained")
            ax.axvline(values[2], color=navy, alpha=.25, linestyle="--")
            for j, (value, color) in enumerate(zip(values, [orange, teal, navy])):
                ax.errorbar(value, j, xerr=report["observed_se"] if j == 2 else None,
                            fmt="o", color=color, capsize=5, ms=8)
                ax.text(value + .35, j, f"{value:.3f}", va="center", color=color, fontweight="bold")
            ax.set(yticks=range(3), yticklabels=["Unchanged baseline", "Intervention prediction", "Held-out mean"],
                   xlabel="Captured molecules at 1 s", xlim=(5.5, 10), ylim=(2.5, -.5))
            ax.set_title("One capture estimate, two predictions", loc="left", fontweight="bold")
            plt.show()
            print(f"Estimated capture: {f['q_hat']:.4f}")
            print(f"Absolute errors: model {report['prediction_error']:.3f}, baseline {report['baseline_error']:.3f}")
        """),
        markdown(r"""
            ## 4 · 均值闭合的反例

            自抑制基因的合成速率为 $f(P)=10/(1+(P/20)^2)$。当蛋白数以相同概率取 0 或 40，
            $E[f(P)]=6$，而 $f(E[P])=5$。出生–死亡模型的均值结论依赖线性速率。
            本例只能检验已声明的合成机制和数值实现，无法推断真实细胞的因果关系。
        """),
        code("""
            print(report["nonlinear"])
            print("Causal claim refused:", report["causal_refusal"])
            assert report["causal_refusal"] == "E-CLAIM-001"
        """),
    ])


def pathway_reference() -> nbformat.NotebookNode:
    return notebook([
        markdown(r"""
            # 通路的收支和反馈能否独立核对？
            **P1.2**　[数学说明](../docs/design/pathway-reference.md) · [可执行模块](../src/cytoweave/pathway_reference.py)

            H 用固定结构和合成速率检验浓度收支。O-3b 用合成输入检验 ERK 的无量纲稳态。
            两者独立运行，共享验收报告，没有跨通路的物质传递。
        """),
        code(SETUP),
        code("""
            from cytoweave import pathway_reference as ref
            report = ref.run(ROOT / "tests" / "fixtures")
            assert report["status"] == "PASS"
            h, erk = report["h"], report["erk"]
            print(h["checks"], erk["checks"], sep="\\n")
        """),
        markdown(r"""
            ## 1 · 开边界的总量变化去了哪里？
            令 $S=\sum_i x_i$。移除两个端口后 $S$ 守恒。开放时应有
            $S(t)-S(0)=\int_0^t(j-kx_4)\,ds$。
            右图圆点用全网格梯形积分得到，每十点显示一个。下方三档间隔只改变积分采样。
        """),
        code("""
            t = np.array(h["time_s"])
            x, closed = np.array(h["open_mM"]), np.array(h["closed_mM"])
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
            for name, values in zip(h["states"], x.T):
                axes[0].plot(t, values, label=name)
            axes[0].set(title="Open pathway", xlabel="Time (s)", ylabel="Pool (mM)")
            axes[1].plot(t, x.sum(1)-x[0].sum(), label="Open total change")
            axes[1].plot(t, h["net_integral_mM"], "o", ms=4, mfc="none", label="Integrated net flux")
            axes[1].plot(t, closed.sum(1)-closed[0].sum(), "--", label="Closed total change")
            axes[1].set(title="Balance", xlabel="Time (s)", ylabel="Change (mM)")
            for ax in axes:
                ax.legend(frameon=False)
            plt.show()
            for dt, err in zip(h["dt_s"], h["open_errors"]):
                print(f"{dt:.1f} s   max error {err:.3e} mM")
        """),
        markdown(r"""
            ## 2 · 同样的剂量，阻断哪个节点？
            在这组输入中，RAF 下游还有 0.2 的独立 MEK 驱动。直接抑制 MEK 会同时削弱这部分。
            曲线取 $g=0.5$，纵轴为相对零剂量的 ERK 活性差。零剂量和 $10^{12}$ 倍探针单独核验。
        """),
        code("""
            fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
            for target in ("RAF", "MEK"):
                rows = [r for r in erk["probes"] if r["target"] == target and r["gain"] == .5]
                assert rows[0]["delta"] == rows[0]["vector_delta"] == 0
                mid = rows[1:-1]
                ratios = [r["dose_ratio"] for r in mid]
                line, = ax.semilogx(ratios, [r["delta"] for r in mid], label=target+" solver")
                ax.plot(ratios, [r["vector_delta"] for r in mid], "o", mfc="none",
                        color=line.get_color(), label=target+" vectorised")
                print(target, "near saturation", round(rows[-1]["delta"], 6))
            ax.set(xlabel="Dose / K", ylabel="ERK change", title="Steady state at feedback gain 0.5")
            ax.legend(frameon=False)
            plt.show()
            print("Max probe error", max(r["error"] for r in erk["probes"]))
            print("Synthetic holdout per arm", erk["holdout_per_arm"], erk["errors"])
            print("Invalid edge", erk["edge_rejection"], "Invalid gain", erk["refusals"])
        """),
        markdown(r"""
            解析解、逐节点和向量化结果的一致性只检验实现。留出部分比较两条预测路径的差异，
            没有据此估计真实药效或判定参数可辨识性。
        """),
    ])


def build(only: str | None = None) -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    targets = {
        "self_repressing_gene.ipynb": self_repressing_gene(),
        "reference_cell.ipynb": reference_cell(),
        "pathway_reference.ipynb": pathway_reference(),
        "birth_death.ipynb": birth_death(),
        "stage_b_inference.ipynb": stage_b_inference(),
        "stage_c_dde_stability.ipynb": stage_c_dde_stability(),
        "stage_c_dae_bifurcation.ipynb": stage_c_dae_bifurcation(),
        "stage_d_spatial_population_reduction.ipynb": stage_d_spatial_population_reduction(),
        "omics_data_ingestion.ipynb": omics_data_ingestion(),
        "omics_constraint_injection.ipynb": omics_constraint_injection(),
        "stage_e0_module_contracts.ipynb": stage_e0_module_contracts(),
        "stage_e1_pathway_assembly.ipynb": stage_e1_pathway_assembly(),
        "stage_e2_reactome_adapter.ipynb": stage_e2_reactome_adapter(),
        "stage_e3_joint_omics.ipynb": stage_e3_joint_omics(),
        "stage_f0_real_transcriptome.ipynb": stage_f0_real_transcriptome(),
        "stage_f1_real_intensity.ipynb": stage_f1_real_intensity(),
        "stage_e_real_omics_demo.ipynb": stage_e_real_omics_demo(),
        "real_metabolome_time_series.ipynb": real_metabolome_time_series(),
    }
    if only is not None and only not in targets:
        raise ValueError(f"Unknown notebook {only}; choose one of {sorted(targets)}")
    for name, document in targets.items():
        if only is not None and name != only:
            continue
        nbformat.validate(document)
        path = NOTEBOOKS / name
        nbformat.write(document, path)
        print(f"Wrote {path.relative_to(ROOT)}")


def check() -> None:
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    for old in PREVIEWS.glob("*.png"):
        old.unlink()
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        document = nbformat.read(path, as_version=4)
        nbformat.validate(document)
        errors = []
        figures = 0
        executed_cells = 0
        for cell_index, cell in enumerate(document.cells):
            if cell.cell_type != "code":
                continue
            if cell.source.strip():
                executed_cells += 1
                if cell.execution_count is None:
                    raise AssertionError(f"{path.name} cell {cell_index} was not executed")
            for output in cell.get("outputs", []):
                if output.output_type == "error":
                    errors.append((cell_index, output.ename, output.evalue))
                if output.output_type in {"display_data", "execute_result"}:
                    png = output.get("data", {}).get("image/png")
                    if png is not None:
                        figures += 1
                        target = PREVIEWS / f"{path.stem}_{figures:02d}.png"
                        target.write_bytes(base64.b64decode(png))
        if errors:
            raise AssertionError(f"{path.name} has execution errors: {errors}")
        if figures == 0:
            raise AssertionError(f"{path.name} has no PNG figures")
        print(
            f"Validated {path.relative_to(ROOT)}: "
            f"{executed_cells} executed code cells, {figures} PNG figures, no errors"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate executed notebooks and extract figure previews")
    parser.add_argument("--only", help="rebuild only the named .ipynb file")
    arguments = parser.parse_args()
    if arguments.check:
        check()
    else:
        build(arguments.only)
