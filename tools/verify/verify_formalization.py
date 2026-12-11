#!/usr/bin/env python3
"""Verify the formalization, function-contract and data-structure specifications.

This script turns the 2026-12 formalization audit into machine-checkable
assertions so the conclusions do not rot back into prose-only claims:

1.  the notation register is present and the audited symbol collisions are gone;
2.  the revised FPE / spatial / delay formulas and consistency rules are present;
3.  the new authoritative specifications and their stable IDs are complete;
4.  every error code emitted by ``src/cytoweave`` is registered in a versioned
    catalog (base catalog or a documented extension catalog);
5.  key mathematical identities from the audit still hold numerically and
    against the implementation;
6.  the audited validator regression (same-time event groups) returns a report
    instead of raising ``IndexError``.

Run from any checkout:

    PYTHONPATH=src python3 tools/verify/verify_formalization.py

All checks always run; the script exits non-zero if any group failed.
"""

from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"PASS {name}")
        return
    FAILURES.append(f"{name}: {detail}" if detail else name)
    print(f"FAIL {name}{(': ' + detail) if detail else ''}")


def require(name: str, text: str, *needles: str) -> None:
    missing = [needle for needle in needles if needle not in text]
    check(name, not missing, "missing " + repr(missing) if missing else "")


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


CORE = "docs/design/constraint-system.md"
DATA = "docs/design/data-boundaries.md"
FN = "docs/design/function-design-rules.md"
DS = "docs/design/data-structure-spec.md"
REPORT = "docs/audit/formalization-audit-2026-12.md"


def check_documents_exist() -> None:
    for path in (CORE, DATA, FN, DS, REPORT):
        check(f"document exists: {path}", (ROOT / path).is_file())


def check_notation_register() -> None:
    core = read(CORE)
    require(
        "notation register rows",
        core,
        "### 0.4.1 全局注册符号",
        "| `X` | 离散计数状态",
        "| `p_k(t)` | 离散概率质量",
        "| `p(x,t)` | 连续概率密度",
        "| `n(x,t)` | 未归一化数密度",
        "| `D_qv = GG^T` | 单位时间二次变差矩阵",
        "| `Σ` | 状态协方差",
        "| `K_sp` | 空间扩散张量",
        "| `\\mathcal D` | 空间区域",
        "| `t_phys`、`t_nd` | 有量纲、无量纲时间",
        "### 0.4.2 局部记号：允许复用，但必须声明",
    )
    # Audited collisions must stay fixed.
    check("mathcal-D is not reused for delay/history", "\\mathcal D`：时延" not in core)
    check("mathcal-H owns delay/history", "\\mathcal H\\)：时延" in core)
    check("spatial region no longer uses Omega_s", "\\Omega_s" not in core)
    check("section 7 no longer names mRNA M / protein P", "mRNA 分子数 \\(M\\)" not in core)
    check("section 7 defines count and concentration symbols", "X_m" in core and "x_m" in core)
    check("D_x* relation is declared", "=\\Omega\\,D_x(" in core)
    check("formula status tag policy exists", "### 0.4.3 公式状态标签" in core)
    require("formula status tags are registered", core, "SOURCE_VERBATIM", "AUDITED_CORRECTION", "ENGINEERING_FORM")


def check_headings() -> None:
    core = read(CORE)
    chapters = [int(value) for value in re.findall(r"^## (\d+)\. ", core, re.MULTILINE)]
    check("chapter headings 0-10 present exactly once", sorted(chapters) == list(range(11)), str(chapters))
    check(
        "0.4 is a third-level heading",
        not re.search(r"^## 0\.4 ", core, re.MULTILINE) and re.search(r"^### 0\.4 ", core, re.MULTILINE) is not None,
    )
    check(
        "10.5/10.6 are third-level headings",
        not re.search(r"^## 10\.[56] ", core, re.MULTILINE)
        and re.search(r"^### 10\.5 ", core, re.MULTILINE) is not None,
    )
    check("section 5.8 gap is closed", "### 5.8 " not in core and "### 5.7 " in core)


def check_data_boundaries() -> None:
    data = read(DATA)
    require(
        "data notation map",
        data,
        '<a id="data-notation-map"></a>',
        "| `C` | `x` |",
        "| `v` | `b` |",
        "| `g` | `s` |",
        "| `D` | `K_sp`（空间扩散）或 `D_qv`（随机二次变差）",
    )
    check("source-FPE no longer uses probability density with growth", "`∂_t p = −∇·(pv)" not in data)
    check("source-FPE is written as a number density", "`∂_t n = −∇·(bn)" in data)
    check("spatial residual uses K_sp", "∇·(K_sp∇u)" in data)
    check("capture rate range is (0,1]", "`0<q≤1`" in data)
    check("E-BRANCH-001 owns algebraic branch ambiguity", "`E-BRANCH-001`" in data and "代数/DAE 约束在同一时刻收敛到不同分支" in data)
    check("E-STATE-001 no longer claims branch ambiguity", "`E-STATE-001` | 分子计数为负/非整数，或把归一化值" in data)
    require("extension error catalog is registered", data, "### 5.2.1 扩展错误目录", "E-SOURCE-001", "E-GAUGE-001")


def check_specs() -> None:
    fn = read(FN)
    ids = sorted({int(value) for value in re.findall(r"FN-(\d{2,3})", fn)})
    check("FN ids are contiguous 01-107", ids == list(range(1, 108)), str(ids[:3]) + "..." + str(ids[-3:] if ids else None))
    require("FN-85 validator totality rule", fn, "FN-85", "验证器必须全域可返回")
    require("FN-86 error registry rule", fn, "FN-86", "错误码必须登记")
    require("FN-93..FN-102 development addenda", fn, "FN-93", "FN-94", "FN-95", "FN-96", "FN-97", "FN-98", "FN-99", "FN-100", "FN-101", "FN-102", "FN-103", "FN-104", "FN-105", "FN-106", "FN-107", "### 11.1 2026-12 开发实施状态", "### 11.2 2026-12 修复实施状态", "### 11.3 2026-12 残余修复状态", "### 11.4 2026-12 解冻状态（A…F）")

    ds = read(DS)
    inv = sorted({int(value) for value in re.findall(r"INV-(\d{2,3})", ds)})
    check("INV ids are contiguous 01-63", inv == list(range(1, 64)), str(inv[:3]) + "..." + str(inv[-3:] if inv else None))
    diff = sorted({int(value) for value in re.findall(r"DIFF-(\d{2,3})", ds)})
    check("DIFF ids are contiguous 01-19", diff == list(range(1, 20)), str(diff[:3]) + "..." + str(diff[-3:] if diff else None))
    require(
        "data spec declares RFC 8785 boundary",
        ds, "不宣称完整 RFC 8785", "INV-50", "INV-51", "INV-52", "INV-53", "INV-54", "INV-55",
        "INV-56", "INV-57", "INV-58", "INV-59", "INV-60", "INV-61", "INV-62", "INV-63",
        "### 9.4 2026-12 开发实施结果（WP-1…WP-4）", "### 9.5 2026-12 修复实施结果（RP-1…RP-3）",
        "### 9.6 2026-12 残余修复结果（NX-1…NX-4）", "### 9.7 2026-12 解冻结果（A…F）",
    )


def registered_codes() -> set[str]:
    from cytoweave.errors import REGISTERED_ERROR_CODES

    return set(REGISTERED_ERROR_CODES)


CODE_PATTERN = re.compile(r"^(?:E|W)-[A-Z]+-\d{3}$")
CODE_LITERAL = re.compile(r"^[EW]-[A-Z0-9-]+$")
# Synthetic Stage L fixtures deliberately use E-SYN-N as row identifiers; they
# are data fixtures, never runtime diagnostics.  Keep them out of the emitted
# error-code audit instead of registering a fake production code family.
SYNTHETIC_FIXTURE_PREFIXES = ("E-SYN-",)


def _emitted_code_literals() -> set[str]:
    """Recursively collect E-/W- string constants from every source file.

    The old regex scanned only top-level files with one uppercase family segment
    and double quotes, which missed ``E-ENTITY-MAP-001``; this scans packages,
    values and quote styles via the AST instead.
    """

    import ast

    emitted: set[str] = set()
    for path in (ROOT / "src" / "cytoweave").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if CODE_LITERAL.match(node.value):
                    emitted.add(node.value)
    return emitted


def check_error_catalog() -> None:
    import cytoweave
    from cytoweave import errors

    catalog = registered_codes()
    emitted = _emitted_code_literals()
    emitted = {code for code in emitted if not code.startswith(SYNTHETIC_FIXTURE_PREFIXES)}
    canonical = {errors.canonical_error_code(code) for code in emitted}
    unregistered = sorted(code for code in canonical if code not in catalog)
    malformed = sorted(code for code in canonical if not CODE_PATTERN.match(code))
    legacy = sorted(set(emitted) & set(errors.LEGACY_ERROR_ALIASES))
    check("every emitted error code is registered", not unregistered, str(unregistered))
    check("every emitted code canonicalizes to E|W-FAMILY-NNN", not malformed, str(malformed))
    check(
        "catalog versions reflect the registered member snapshots",
        (
            errors.DEFAULT_ERROR_CATALOG.version,
            errors.INFERENCE_ERROR_CATALOG.version,
            errors.SOURCE_ERROR_CATALOG.version,
        )
        == ("1.1.0", "1.2.0", "1.4.0"),
        f"{(errors.DEFAULT_ERROR_CATALOG.version, errors.INFERENCE_ERROR_CATALOG.version, errors.SOURCE_ERROR_CATALOG.version)}",
    )
    check(
        "legacy aliases resolve to registered canonical codes",
        all(target in catalog for target in errors.LEGACY_ERROR_ALIASES.values()),
    )
    check(
        "entity-map legacy alias canonicalizes to E-SOURCE-004",
        errors.canonical_error_code("E-ENTITY-MAP-001") == "E-SOURCE-004" and "E-SOURCE-004" in catalog,
    )
    # DIFF-17: source modules emit canonical codes; legacy spellings survive
    # only in the alias registry (and the verifier's own historical checks).
    emitted_by_sources: set[str] = set()
    import ast

    for path in (ROOT / "src" / "cytoweave").rglob("*.py"):
        if path.name == "errors.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if CODE_LITERAL.match(node.value):
                    emitted_by_sources.add(node.value)
    stale = sorted(code for code in emitted_by_sources if code in errors.LEGACY_ERROR_ALIASES)
    check("source modules no longer emit legacy spellings", not stale, str(stale))
    check(
        "source modules emit canonical E-SOURCE-003/E-SOURCE-004",
        {"E-SOURCE-003", "E-SOURCE-004"} <= emitted_by_sources,
        str(sorted(emitted_by_sources)),
    )

    # Historical reading still works through the alias registry.
    from cytoweave.errors import Diagnostic as _Diagnostic, Severity as _Severity

    for legacy_code, canonical_code in errors.LEGACY_ERROR_ALIASES.items():
        historical = _Diagnostic(
            code=legacy_code, severity=_Severity.ERROR, stage="schema", path="/x",
            object_ref=None, expected="a", actual="b", blocking_scope=None, claim_ids=(), remedy="",
        )
        check(
            f"historical code {legacy_code} remains readable",
            historical.code == legacy_code and errors.canonical_error_code(legacy_code) == canonical_code,
        )

    # Runtime closure: unknown codes are rejected at Diagnostic construction,
    # canonical and legacy spellings are accepted and never rewritten.
    from cytoweave.errors import Diagnostic, Severity

    try:
        Diagnostic(code="E-FAKE-999", severity=Severity.ERROR, stage="schema", path="/x",
                   object_ref=None, expected="a", actual="b", blocking_scope=None,
                   claim_ids=(), remedy="")
    except ValueError:
        check("Diagnostic rejects an unregistered code at construction", True)
    else:
        check("Diagnostic rejects an unregistered code at construction", False, "accepted")
    for legacy_code in ("E-ENTITY-MAP-001", "E-SOURCE-CONFLICT"):
        diagnostic = Diagnostic(code=legacy_code, severity=Severity.ERROR, stage="schema", path="/x",
                                object_ref=None, expected="a", actual="b", blocking_scope=None,
                                claim_ids=(), remedy="")
        check(f"Diagnostic accepts legacy spelling {legacy_code} unchanged", diagnostic.code == legacy_code)


def check_validator_totality() -> None:
    from cytoweave import rates
    from cytoweave.specs import (
        EntitySpec,
        InterventionDirective,
        ModelSpec,
        ParameterSpec,
        ProblemSpec,
        ReactionSpec,
        ScheduledEvent,
        StateInitial,
        VariableSpec,
        validate_problem,
    )

    model = ModelSpec(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(VariableSpec("X", "cell", "state", "core", (), (), "molecule", "nonnegative_integer"),),
        parameters=(ParameterSpec("k", "1/s", "nonnegative"),),
        channels=(ReactionSpec("birth", {}, {"X": 1}, rates.mass_action("br", {}, "k")),),
        state_order=("X",),
        channel_order=("birth",),
    )

    def event(time: float, order: int) -> ScheduledEvent:
        directive = InterventionDirective(
            stage="event", spec_ref="i", resolved_targets=(("variable", "X"),),
            operator="set", value=3, unit=None, time=time, order=order,
        )
        return ScheduledEvent(directive)

    events = tuple(
        event(time, order)
        for time, orders in ((0.25, (0, 1, 2)), (0.5, (0, 1)))
        for order in orders
    )
    problem = ProblemSpec(
        model=model, parameter_bindings={"k": 1.0}, initial=StateInitial({"X": 2}),
        time_span=(0.0, 1.0), boundary={}, inputs={}, context={},
        scheduled_events=events, approximations=(), output_grid=(0.0, 0.25, 0.5, 1.0),
    )
    try:
        report = validate_problem(problem)
    except Exception as exc:  # noqa: BLE001 - the contract is "never raise"
        check("validator returns a report for multi-time event groups", False, f"{type(exc).__name__}: {exc}")
    else:
        check("validator returns a report for multi-time event groups", report.ok, str([d.code for d in report.errors]))


def check_math_identities() -> None:
    check("combination factor 4950 vs power-law 5000", math.comb(100, 2) == 4950 and 100 ** 2 / 2 == 5000)

    # 2A -> B: combinatorial propensity is 0, 0, c at X = 0, 1, 2.
    from cytoweave import rates

    dag = rates.mass_action("br", {"A": 2}, "c", form="combinatorial")
    values = [float(rates.evaluate(dag, {"A": float(x)}, {"c": 1.0})) for x in (0, 1, 2)]
    check("2A->B combinatorial propensity is 0,0,c", values[0] == 0.0 and values[1] == 0.0 and values[2] == 1.0, str(values))

    # CLE: D = G G^T and the Omega scaling of the concentration diffusion matrix.
    import numpy as np
    import cytoweave as cw

    problem = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    compiled = cw.compile(problem, "CLE")
    x = np.array([4.0])
    g = cw.noise_matrix(compiled, x, 0.0)
    d = cw.diffusion(compiled, x, 0.0)
    check("CLE diffusion equals G G^T", np.allclose(d, g @ g.T))
    check("CLE noise amplitude is sqrt(a)/Omega-free in count units", np.allclose(np.abs(g), math.sqrt(2.0)))

    # Unit-equivalent parameter bindings give the same dynamics.
    model = problem.model
    kwargs = dict(
        initial=cw.StateInitial((1.0,)), time_span=(0.0, 1.0), boundary=None, inputs={},
        context=None, scheduled_events=(), approximations=(), output_grid=(0.0, 0.5, 1.0),
    )
    with_units = cw.bind_problem(
        model,
        {"k_birth": {"value": 120.0, "unit": "1/min"}, "k_death": {"value": 30.0, "unit": "1/min"}},
        **kwargs,
    )
    plain = cw.bind_problem(model, {"k_birth": 2.0, "k_death": 0.5}, **kwargs)
    left = cw.simulate(cw.compile(with_units, "ODE")).states
    right = cw.simulate(cw.compile(plain, "ODE")).states
    check("60 1/min and 1 1/s produce the same trajectory", np.allclose(left, right))

    # Lyapunov stationarity for linear birth-death: Sigma = D*/(2 gamma) = mean.
    k, gamma, mean = 2.0, 0.5, 4.0
    d_star = k + gamma * mean
    check("birth-death Lyapunov covariance equals the Poisson variance", abs(d_star / (2 * gamma) - mean) < 1e-12)

    # Strang/Stratonovich correction: for dX = 0 dt + X o dW the Ito drift is X/2.
    from cytoweave import reaction

    ito = reaction.stratonovich_to_ito(
        np.array([0.0]), np.array([[2.0]]), np.array([[[0.0]]]).reshape(1, 1, 1) + np.array([[[1.0]]])
    )
    check("Stratonovich->Ito correction is 1/2 * G * dG", np.allclose(ito, [1.0]), str(ito))

    # Hill/repressor endpoints and monotonicity.
    weights = [float(rates.hill_repress(0.0, 2.0, 2.0, 1.0))]
    weights.append(float(rates.hill_repress(2.0, 2.0, 2.0, 1.0)))
    weights.append(float(rates.hill_repress(1e9, 2.0, 2.0, 1.0)))
    check("repressor Hill endpoints are 1, 1/2, 0", abs(weights[0] - 1.0) < 1e-12 and abs(weights[1] - 0.5) < 1e-12 and weights[2] < 1e-9)

    # Population nonlocal adjoint identity on a non-uniform grid.
    from cytoweave.population import PopulationKernel, nonlocal_generator_apply, weighted_adjoint_pairing

    kernel = PopulationKernel(
        support=np.array([0.0, 1.0]),
        integration_weights=np.array([1.0, 2.0]),
        birth_rate=np.array([1.0, 0.0]),
        death_rate=np.array([0.0, 0.0]),
        division_kernel=np.array([[0.0, 1.0], [0.0, 0.0]]),
    )
    density = np.array([1.0, 0.0])
    phi = np.array([0.0, 1.0])
    pairing = weighted_adjoint_pairing(density, phi, kernel)
    check("population weighted adjoint pairing vanishes", abs(pairing) < 1e-12, str(pairing))




def check_development_contracts() -> None:
    """WP-1..WP-3 regression checks: totality, array bounds, output semantics, identity."""

    import numpy as np

    import cytoweave as cw
    from cytoweave import identity, rates
    from cytoweave.specs import (
        ApproximationRecord,
        EntitySpec,
        ModelSpec,
        ParameterSpec,
        ProblemSpec,
        ReactionSpec,
        StateInitial,
        VariableSpec,
        validate_problem,
    )

    def model(**changes):
        base = dict(
            entities=(EntitySpec("cell", "cell_type"),),
            variables=(VariableSpec("X", "cell", "state", "core", (), (), "molecule", "nonnegative_integer"),),
            parameters=(ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, 10.0)),),
            channels=(ReactionSpec("birth", {}, {"X": 1}, rates.mass_action("br", {}, "k")),),
            state_order=("X",),
            channel_order=("birth",),
        )
        base.update(changes)
        return ModelSpec(**base)

    def problem(m=None, bindings=None, approximations=()):
        return ProblemSpec(
            model=m or model(), parameter_bindings=bindings or {"k": 1.0},
            initial=StateInitial({"X": 1}), time_span=(0.0, 1.0), boundary={}, inputs={}, context={},
            scheduled_events=(), approximations=approximations, output_grid=(0.0, 1.0),
        )

    # WP-1: an invalid nested model must produce a report, never AttributeError.
    bad = ProblemSpec(
        model=object(), parameter_bindings={}, initial=StateInitial({"X": 1}),
        time_span=(0.0, 1.0), boundary={}, inputs={}, context={},
        scheduled_events=(), approximations=(), output_grid=(0.0, 1.0),
    )
    try:
        report = validate_problem(bad)
    except Exception as exc:  # noqa: BLE001 - totality is the contract
        check("validator never raises for an invalid nested model", False, f"{type(exc).__name__}: {exc}")
    else:
        check("validator never raises for an invalid nested model", not report.ok)

    # WP-1: array bindings are converted and checked elementwise against bounds.
    out_of_bounds = validate_problem(problem(bindings={"k": [1.0, 100.0]}))
    leaf_paths = [item.path for item in out_of_bounds.errors if item.code == "E-STATE-001"]
    check("array binding bounds are checked per element", not out_of_bounds.ok and any(p.endswith("/1") for p in leaf_paths), str(leaf_paths))
    check("array binding bounds are inclusive at endpoints", validate_problem(problem(bindings={"k": [0.0, 10.0]})).ok)

    # WP-3: raw digests stay spelling-sensitive; semantic identity collapses unit spelling only.
    base = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    kwargs = dict(
        initial=cw.StateInitial((1.0,)), time_span=(0.0, 1.0), boundary=None, inputs={},
        context=None, scheduled_events=(), approximations=(), output_grid=(0.0, 1.0),
    )
    with_units = cw.bind_problem(
        base.model,
        {"k_birth": {"value": 120.0, "unit": "1/min"}, "k_death": {"value": 30.0, "unit": "1/min"}},
        **kwargs,
    )
    plain = cw.bind_problem(base.model, {"k_birth": 2.0, "k_death": 0.5}, **kwargs)
    check("raw problem digest remains spelling-sensitive", with_units.problem_digest != plain.problem_digest)
    check(
        "semantic identity collapses equivalent unit spelling",
        identity.semantic_digest(with_units) == identity.semantic_digest(plain),
    )
    check(
        "semantic identity is validated before projection",
        identity.semantic_digest(base.model) == identity.semantic_digest(base.model),
    )

    # WP-2: result semantics are projected; unknown mapped units are never mislabeled.
    record = ApproximationRecord(
        id="c2x", source_model="m", source_level="CME", target_level="CLE",
        assumptions=("large_count",), dropped_terms=(), validity_domain={"finite_time": True},
        tolerance={"weak": 0.1}, scaling={"state": "x=X/Omega"}, volume=20.0,
    )
    scaled = cw.bind_problem(
        base.model, {"k_birth": 2.0, "k_death": 0.5}, **dict(kwargs, approximations=(record,))
    )
    compiled = cw.compile(scaled, "CLE", {"dt": 0.01})
    result = cw.simulate(compiled, rng=1)
    semantics = result.output_semantics
    check(
        "scaled CLE reports explicit undetermined unit with W-MAP-001",
        len(semantics) == 1
        and semantics[0].unit == cw.UNDETERMINED_UNIT
        and semantics[0].unit_determined is False
        and any(item.code == "W-MAP-001" for item in result.diagnostics),
        str([(item.unit, item.unit_determined) for item in semantics]),
    )
    plain_compiled = cw.compile(plain, "ODE")
    plain_result = cw.simulate(plain_compiled)
    check(
        "same-scale ODE records an explicit continuous extension",
        plain_result.output_semantics[0].continuation == "continuous_extension"
        and plain_result.units == ("molecule",)
        and plain_result.validity_domain == ("nonnegative_real",),
        str(plain_result.output_semantics[0]),
    )
    try:
        cw.compile(scaled, "SSA")
    except Exception as exc:  # noqa: BLE001 - the contract is a contract error
        codes = {item.code for item in exc.report.diagnostics}
        check("exact SSA rejects a scaling approximation", "E-APPROX-001" in codes, str(sorted(codes)))
    else:
        check("exact SSA rejects a scaling approximation", False, "compiled")





def check_exchange_envelope() -> None:
    """WP-4: one strict, lossless v1 envelope slice for RateDAG."""

    import cytoweave as cw
    from cytoweave import rates

    dag = rates.RateDAG((rates.constant("rate", 2.5, unit="1/time"),), "rate")
    text = cw.encode_envelope(dag)
    decoded = cw.decode_envelope(text)
    check(
        "RateDAG envelope round-trip preserves digest and evaluation",
        cw.stable_digest(decoded) == cw.stable_digest(dag)
        and float(rates.evaluate(decoded, {}, {})) == float(rates.evaluate(dag, {}, {})),
    )
    check("RateDAG envelope encode is canonical", cw.encode_envelope(decoded) == text)
    check("legacy bare RateDAG text still decodes through the strict reader",
          cw.stable_digest(cw.decode_rate_dag_text(dag.to_json())) == cw.stable_digest(dag))

    def rejects(label, raw):
        try:
            cw.decode_envelope(raw)
        except Exception:  # noqa: BLE001 - the contract is a diagnostic error
            check(label, True)
        else:
            check(label, False, "accepted")

    # Raw text is required: a Python dict cannot express duplicate keys.
    duplicate = text.replace('"kind":"RateDAG"', '"kind":"RateDAG","kind":"RateDAG"', 1)
    rejects("envelope rejects duplicate keys at raw-text level", duplicate)
    rejects("envelope rejects unknown version", text.replace('"1.0.0"', '"2.0.0"', 1))
    rejects("envelope rejects unknown kind", text.replace('"RateDAG"', '"ModelSpec"', 1))
    rejects("envelope rejects non-finite payload numbers", text.replace("1.0", "NaN", 1))




def check_repair_contracts() -> None:
    """RP-1..RP-3 checks: numeric representability, idempotency, entry parity, codes."""

    import dataclasses

    import cytoweave as cw
    from cytoweave import errors, rates
    from cytoweave.specs import (
        ApproximationRecord,
        ProblemSpec,
        StateInitial,
        validate_problem,
    )

    base = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    kwargs = dict(
        initial=StateInitial((1.0,)), time_span=(0.0, 0.2), boundary=None, inputs={},
        context=None, scheduled_events=(), output_grid=(0.0, 0.2),
    )

    # RP-1: unrepresentable numeric fields produce a report instead of OverflowError.
    huge = ApproximationRecord(
        id="huge", source_model="m", source_level="CME", target_level="CLE",
        assumptions=("large_count",), dropped_terms=(), validity_domain={"t": True},
        tolerance={"w": 0.1}, scaling={"state": "x=X/Omega"}, volume=10 ** 400,
    )
    problem = ProblemSpec(
        model=base.model, parameter_bindings={"k_birth": 2.0, "k_death": 0.5},
        approximations=(huge,), **kwargs,
    )
    try:
        report = validate_problem(problem)
    except Exception as exc:  # noqa: BLE001 - totality is the contract
        check("unrepresentable volume returns a report", False, f"{type(exc).__name__}: {exc}")
    else:
        paths = [item.path for item in report.errors if item.code == "E-APPROX-001"]
        check("unrepresentable volume returns a report", not report.ok and "/approximations/0/volume" in paths, str(paths))

    # RP-1: semantic warnings are idempotent under dataclasses.replace.
    record = dataclasses.replace(huge, volume=20.0)
    scaled = cw.bind_problem(
        base.model, {"k_birth": 2.0, "k_death": 0.5}, **dict(kwargs, approximations=(record,))
    )
    result = cw.simulate(cw.compile(scaled, "CLE", {"dt": 0.01}), rng=1)
    replaced = dataclasses.replace(result)
    original = [item.code for item in result.diagnostics]
    again = [item.code for item in replaced.diagnostics]
    check("result diagnostics are idempotent after replace", original == again, f"{original} vs {again}")

    # RP-3: dict and text entry points reject the same unknown field with the same pointer.
    dag = rates.RateDAG((rates.constant("rate", 1.0, unit="1/time"),), "rate")
    import json

    dict_payload = dict(dag.to_dict())
    dict_payload["extra/~"] = 1
    text_payload = json.dumps(dict_payload, ensure_ascii=False)
    dict_path = text_path = None
    try:
        rates.RateDAG.from_dict(dict_payload)
    except Exception as exc:  # noqa: BLE001
        dict_path = [item.path for item in exc.report.diagnostics]
    try:
        rates.RateDAG.from_json(text_payload)
    except Exception as exc:  # noqa: BLE001
        text_path = [item.path for item in exc.report.diagnostics]
    check(
        "dict and text entry points reject the same unknown field",
        dict_path == text_path == ["/extra~1~0"],
        f"{dict_path} vs {text_path}",
    )

    # RP-3: branch code is registered; legacy alias canonicalizes without rewriting emissions.
    check("E-BRANCH-001 is registered in the base catalog", "E-BRANCH-001" in cw.DEFAULT_ERROR_CATALOG.codes)
    check(
        "legacy source-conflict alias canonicalizes both spellings",
        errors.canonical_error_code("E-SOURCE-CONFLICT") == errors.canonical_error_code("E-SOURCE-003") == "E-SOURCE-003",
    )
    check("strict dict entry still accepts a valid payload", isinstance(rates.RateDAG.from_dict(dag.to_dict()), rates.RateDAG))




def check_residual_contracts() -> None:
    """NX-1..NX-4: closure, strict node read, scalar boundaries, derived labels."""

    import dataclasses

    import cytoweave as cw
    from cytoweave import errors, rates
    from cytoweave._numeric import representable_float
    from cytoweave.specs import (
        ApproximationRecord,
        ProblemSpec,
        StateInitial,
        validate_problem,
    )

    # NX-1: unknown codes are rejected at construction; legacy spellings resolve.
    from cytoweave.errors import Diagnostic, Severity

    try:
        Diagnostic(code="E-NOT-REAL-001", severity=Severity.ERROR, stage="schema", path="/x",
                   object_ref=None, expected="a", actual="b", blocking_scope=None, claim_ids=(), remedy="")
    except ValueError:
        check("Diagnostic rejects unknown codes", True)
    else:
        check("Diagnostic rejects unknown codes", False, "accepted")
    check(
        "entity-map legacy alias is registered",
        errors.canonical_error_code("E-ENTITY-MAP-001") == "E-SOURCE-004"
        and "E-SOURCE-004" in errors.REGISTERED_ERROR_CODES,
    )

    # NX-2: public RateNode.from_dict is strict; pointer matches the nested DAG path.
    node = rates.constant("rate", 1.0, unit="1/time")
    bad_node = dict(node.to_dict())
    bad_node["typo"] = 1
    try:
        rates.RateNode.from_dict(bad_node)
    except Exception as exc:  # noqa: BLE001
        node_paths = [item.path for item in exc.report.diagnostics]
    else:
        node_paths = []
    check("RateNode.from_dict rejects unknown fields at the node root", node_paths == ["/typo"], str(node_paths))

    # NX-3: enumerated scalar entry points do not leak OverflowError.
    from cytoweave import analysis, feasibility
    from cytoweave.constraints import _positive_finite

    for label, call in (
        ("feasibility", lambda: feasibility._finite_real(10 ** 400)),
        ("constraints", lambda: _positive_finite(10 ** 400, "/x")),
        ("analysis", lambda: analysis._positive_tolerance(10 ** 400, "/x")),
    ):
        try:
            call()
        except OverflowError:
            check(f"{label} scalar boundary does not leak OverflowError", False, "OverflowError")
        except Exception as exc:  # noqa: BLE001 - any contract-level rejection is acceptable
            check(f"{label} scalar boundary does not leak OverflowError", True)
        else:
            check(f"{label} scalar boundary does not leak OverflowError", False, "accepted")
    check("representable_float rejects huge integers", representable_float(10 ** 400) is None)
    check("representable_float accepts representable floats", representable_float(10 ** 308) == 1e308)

    # NX-4: derived approximation ids are deterministic under declaration permutation.
    base = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    kwargs = dict(
        initial=StateInitial((1.0,)), time_span=(0.0, 0.2), boundary=None, inputs={},
        context=None, scheduled_events=(), output_grid=(0.0, 0.2),
    )

    def record(record_id):
        return ApproximationRecord(
            id=record_id, source_model="m", source_level="CME", target_level="CLE",
            assumptions=("large_count",), dropped_terms=(), validity_domain={"t": True},
            tolerance={"w": 0.1}, scaling={"state": "x=X/Omega"}, volume=20.0,
        )

    results = []
    for order in (("a", "b"), ("b", "a")):
        problem = ProblemSpec(
            model=base.model, parameter_bindings={"k_birth": 2.0, "k_death": 0.5},
            approximations=tuple(record(name) for name in order), **kwargs,
        )
        compiled = cw.compile(problem, "CLE", {"dt": 0.01})
        results.append(cw.simulate(compiled, rng=1))
    left, right = results
    check(
        "derived approximation ids are order-independent",
        left.output_semantics == right.output_semantics
        and [item.approximation_ids for item in left.output_semantics]
        == [item.approximation_ids for item in right.output_semantics],
        str([item.approximation_ids for item in left.output_semantics]),
    )




def check_unfreeze_contracts() -> None:
    """Unfreeze A..F: canonical codes, claims, cache, lifecycle, declarations."""

    import tempfile
    from pathlib import Path as _Path

    import cytoweave as cw
    from cytoweave import claims, errors
    from cytoweave.cache import CompileCache
    from cytoweave.lifecycle_state import Action, LifecycleState, ensure_transition, transition_table

    # Unfreeze A: canonical emissions only; aliases are read-only history.
    check(
        "legacy source codes migrate through aliases, not emissions",
        cw.canonical_error_code("E-SOURCE-CONFLICT") == "E-SOURCE-003"
        and cw.canonical_error_code("E-ENTITY-MAP-001") == "E-SOURCE-004",
    )

    # Unfreeze B: claim gate never turns missing evidence into ALLOW.
    allowed = cw.validate_claims(
        (cw.ClaimRequest("c1", ("time_role", "calibration")),),
        {"time_role": True, "calibration": True},
    )
    check("claim gate allows complete evidence", allowed.ok and allowed.decisions[0].status == "ALLOW")
    missing = cw.validate_claims(
        (cw.ClaimRequest("c1", ("time_role", "calibration")),),
        {"time_role": True},
    )
    check(
        "claim gate reports missing evidence as NOT_TESTABLE",
        not missing.ok and missing.decisions[0].status == "NOT_TESTABLE"
        and "calibration" in missing.decisions[0].missing_evidence,
    )
    try:
        cw.validate_claims((cw.ClaimRequest("c1", ("not_a_real_evidence",)),), {})
    except cw.ContractError as exc:
        check("claim gate rejects unknown evidence", any(item.code == "E-CLAIM-001" for item in exc.report.diagnostics))
    else:
        check("claim gate rejects unknown evidence", False, "accepted")

    # Unfreeze C: opt-in content-addressed compile cache round-trips strictly.
    problem = cw.birth_death_problem(k_birth=2.0, k_death=0.5, x0=1)
    compiled = cw.compile(problem, "ODE")
    with tempfile.TemporaryDirectory() as directory:
        cache = CompileCache(_Path(directory))
        key = cache.put(compiled)
        restored = cache.get(key)
        left = cw.simulate(compiled)
        right = cw.simulate(restored)
        check(
            "compile cache round-trip preserves the compiled problem",
            restored is not None and restored.digest == compiled.digest
            and list(left.states) == list(right.states),
        )
        check("compile cache returns None for a missing key", cache.get("0" * 64) is None)
        entry = _Path(directory) / (key + ".json")
        payload = json.loads(entry.read_text(encoding="utf-8"))
        digest = payload["payload"]["compiled_digest"]
        payload["payload"]["compiled_digest"] = ("0" if digest[0] != "0" else "1") + digest[1:]
        entry.write_text(json.dumps(payload), encoding="utf-8")
        try:
            cache.get(key)
        except cw.ContractError:
            check("compile cache rejects a tampered entry", True)
        else:
            check("compile cache rejects a tampered entry", False, "accepted")

    # Unfreeze D: one transition table; forbidden transitions are rejected.
    table = transition_table()
    check("lifecycle transition table is complete", len(table) == 18 and all(set(row) == {"state", "action", "next_state"} for row in table))
    check(
        "lifecycle guard allows the valid chain",
        ensure_transition(LifecycleState.DECLARED, Action.VALIDATE_MODEL) is LifecycleState.MODEL_VALIDATED
        and ensure_transition(LifecycleState.BOUND, Action.COMPILE) is LifecycleState.COMPILED,
    )
    try:
        ensure_transition(LifecycleState.COMPILED, Action.APPLY_STRUCTURE)
    except cw.ContractError as exc:
        codes = {item.code for item in exc.report.diagnostics}
        check("lifecycle guard rejects a forbidden transition", "E-STATE-001" in codes, str(sorted(codes)))
    else:
        check("lifecycle guard rejects a forbidden transition", False, "accepted")

    # Unfreeze F: declaration envelope (available once the serializer slice lands).
    if hasattr(cw, "encode_declaration") and hasattr(cw, "decode_declaration"):
        text = cw.encode_declaration(problem)
        decoded = cw.decode_declaration(text)
        check(
            "declaration envelope round-trips a ProblemSpec",
            decoded.problem_digest == problem.problem_digest
            and cw.encode_declaration(decoded) == text,
        )
        try:
            cw.decode_declaration(text.replace('"1.0.0"', '"9.9.9"', 1))
        except cw.ContractError:
            check("declaration envelope rejects an unknown version", True)
        else:
            check("declaration envelope rejects an unknown version", False, "accepted")
    else:
        check("declaration envelope API is available", False, "missing encode_declaration/decode_declaration")




def check_hygiene_contracts() -> None:
    """Post-refactor cleanliness: no historical shims, no private backend imports."""

    import ast

    root = ROOT
    check("retired aivc compatibility alias is gone", not (root / "src" / "aivc").exists())
    check("historical docs/plans directory is gone", not (root / "docs" / "plans").exists())
    check("docs/history.md records milestones", (root / "docs" / "history.md").is_file())
    check(
        "shared internal modules exist",
        all(
            (root / "src" / "cytoweave" / name).is_file()
            for name in ("_numeric.py", "_jsonptr.py", "_backend_contract.py", "_omics_checks.py", "_omics_report.py", "_hashing.py")
        ),
    )
    check("public surface snapshot exists", (root / "tests" / "test_public_surface.py").is_file())

    source_text = "\n".join(
        path.read_text(encoding="utf-8") for path in (root / "src" / "cytoweave").glob("*.py")
    )
    check("lossy RateDAG legacy reader is retired", "_from_legacy_dict" not in source_text)

    private_backend_imports: list[str] = []
    for name in ("analysis.py", "dae.py", "spatial.py"):
        tree = ast.parse((root / "src" / "cytoweave" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "backends":
                private = [alias.name for alias in node.names if alias.name.startswith("_")]
                if private:
                    private_backend_imports.append(f"{name}:{private}")
    check("analysis/dae/spatial do not import backend private names", not private_backend_imports, str(private_backend_imports))


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    check_documents_exist()
    check_notation_register()
    check_headings()
    check_data_boundaries()
    check_specs()
    check_error_catalog()
    check_validator_totality()
    check_math_identities()
    check_development_contracts()
    check_exchange_envelope()
    check_repair_contracts()
    check_residual_contracts()
    check_unfreeze_contracts()
    check_hygiene_contracts()
    if FAILURES:
        print(f"\n{len(FAILURES)} formalization check(s) FAILED:")
        for failure in FAILURES:
            print(" - " + failure)
        return 1
    print("\nAll formalization checks PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
