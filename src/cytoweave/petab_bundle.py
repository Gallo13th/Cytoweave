"""Exact exchange profile for first-order, single-compartment amount models."""

import json
import hashlib
import re
from pathlib import Path
from .specs import ObservationKernel, StateInitial, ProblemSpec
from .serialization import encode_declaration, decode_declaration
from .crn_evidence import applicable
from .rates import mass_action

import math


def tables(problem, rows):
    def num(x):
        if type(x) not in (int, float):
            raise ValueError("invalid number")
        try:
            y = float(x)
        except Exception:
            raise ValueError("invalid number")
        if not math.isfinite(y):
            raise ValueError("nonfinite number")
        return y

    def fmt(x):
        return format(num(x), ".17g")

    obs = problem.model.observations
    by_id = {}
    obs_lines = [
        "observableId\tobservableFormula\tobservableTransformation\t"
        "noiseFormula\tnoiseDistribution"
    ]

    for k in obs:
        if not (
            k.operator_ref == "identity"
            and k.support == "real"
            and k.observed_unit == "mole"
            and k.observed_axes == ()
            and len(k.state_refs) == 1
            and k.design_requirements == ()
        ):
            raise ValueError("unsupported observation kernel")
        lr = k.likelihood_ref
        if set(lr) != {"family", "sigma"} or lr["family"] != "normal":
            raise ValueError("unsupported likelihood")
        sigma = num(lr["sigma"])
        if sigma <= 0:
            raise ValueError("invalid sigma")
        by_id[k.id] = k
        obs_lines.append(
            "\t".join(
                [
                    k.id,
                    str(k.state_refs[0]),
                    "lin",
                    fmt(sigma),
                    "normal",
                ]
            )
        )

    lo, hi = num(problem.time_span[0]), num(problem.time_span[1])
    meas_lines = ["observableId\tsimulationConditionId\tmeasurement\ttime"]
    mask_lines = ["index\tobservableId\ttime\tmissing"]
    observed_count = 0

    for i, (oid, t, v) in enumerate(rows):
        if oid not in by_id:
            raise ValueError("unknown observable")
        tt = num(t)
        if tt < lo or tt > hi:
            raise ValueError("time outside time_span")
        missing = v is None
        if not missing:
            vv = num(v)
            observed_count += 1
            meas_lines.append("\t".join([oid, "c0", fmt(vv), fmt(tt)]))
        mask_lines.append("\t".join([str(i), oid, fmt(tt), "1" if missing else "0"]))

    if observed_count == 0:
        raise ValueError("no observed measurements")

    param_lines = [
        "parameterId\tparameterScale\tlowerBound\tupperBound\t" "nominalValue\testimate"
    ]
    bindings = problem.parameter_bindings
    for p in problem.model.parameters:
        if not p.bounds:
            raise ValueError("bounds required")
        lower, upper = map(num, p.bounds)
        if not (0 < lower < upper):
            raise ValueError("invalid bounds")
        nominal = num(bindings[p.id])
        if not lower <= nominal <= upper:
            raise ValueError("nominal outside bounds")
        param_lines.append(
            "\t".join(
                [
                    p.id,
                    "lin",
                    fmt(lower),
                    fmt(upper),
                    fmt(nominal),
                    "1" if p.trainable else "0",
                ]
            )
        )

    return {
        "observables.tsv": "\n".join(obs_lines) + "\n",
        "measurements.tsv": "\n".join(meas_lines) + "\n",
        "parameters.tsv": "\n".join(param_lines) + "\n",
        "conditions.tsv": "conditionId\nc0\n",
        "missing_mask.tsv": "\n".join(mask_lines) + "\n",
    }


YAML = """format_version: 1
parameter_file: parameters.tsv
problems:
  - observable_files: [observables.tsv]
    condition_files: [conditions.tsv]
    measurement_files: [measurements.tsv]
    sbml_files: [model.xml]
"""


def _require(condition):
    if not condition:
        raise ValueError("outside the first-order SBML/PEtab profile")


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x) and x >= 0)
    return float(x)


def _sid(name):
    import libsbml as l

    a = l.ASTNode(l.AST_NAME)
    _require(a.setName(name) == 0)
    return a


def from_ast(ast, states, parameters):
    import libsbml as l

    _require(ast.getType() == l.AST_TIMES and ast.getNumChildren() == 2)
    k, x = ast.getChild(0), ast.getChild(1)
    _require(all(n.getType() == l.AST_NAME and n.getNumChildren() == 0 for n in (k, x)))
    _require(k.getName() in parameters and x.getName() in states)
    return mass_action(
        "decoded_flux" if x.getName() != "decoded_flux" else "flux2",
        {x.getName(): 1},
        k.getName(),
        form="power_law",
    )


def _xml(problem):
    import libsbml as l

    model = problem.model
    _require(applicable(model) and isinstance(problem.initial, StateInitial))
    _require(
        not (
            problem.approximations
            or problem.inputs
            or problem.context
            or problem.boundary
        )
    )
    _require(
        problem.time_span[0] == 0 and set(problem.initial.x0) == set(model.state_order)
    )
    _require(all(isinstance(o, ObservationKernel) for o in model.observations))
    ids = [
        i.id
        for group in (
            model.channels,
            model.parameters,
            model.variables,
            model.observations,
        )
        for i in group
    ] + ["cell", "per_second", "c0", "transport"]
    _require(
        len(set(ids)) == len(ids)
        and all(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", i) for i in ids)
    )
    _require(
        {v.id for v in model.variables} == set(model.state_order)
        and all(
            v.unit == "mole" and v.role == "state" and v.domain == "nonnegative"
            for v in model.variables
        )
    )
    _require(all(e.compartment in (None, "cell") for e in model.entities))
    _require(set(problem.parameter_bindings) == {p.id for p in model.parameters})
    doc = l.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("transport")
    m.setSubstanceUnits("mole")
    m.setExtentUnits("mole")
    m.setTimeUnits("second")
    c = m.createCompartment()
    c.setId("cell")
    c.setSpatialDimensions(3)
    c.setSize(1.0)
    c.setUnits("litre")
    c.setConstant(True)
    ud = m.createUnitDefinition()
    ud.setId("per_second")
    u = ud.createUnit()
    u.setKind(l.UNIT_KIND_SECOND)
    u.setExponent(-1)
    u.setScale(0)
    u.setMultiplier(1.0)
    for x in model.state_order:
        s = m.createSpecies()
        s.setId(x)
        s.setCompartment("cell")
        s.setInitialAmount(_number(problem.initial.x0[x]))
        s.setHasOnlySubstanceUnits(True)
        s.setSubstanceUnits("mole")
        s.setConstant(False)
        s.setBoundaryCondition(False)
    for par in model.parameters:
        _require(
            par.unit == "1/s"
            and par.prior is None
            and par.context_dependence is None
            and par.domain == "positive"
        )
        p = m.createParameter()
        p.setId(par.id)
        p.setConstant(True)
        p.setUnits("per_second")
        p.setValue(_number(problem.parameter_bindings[par.id]))
    by_id = {r.id: r for r in model.channels}
    for rid in model.channel_order:
        r = by_id[rid]
        _require(r.compartment in (None, "cell") and sum(r.reactants.values()) == 1)
        q = m.createReaction()
        q.setId(rid)
        q.setReversible(False)
        for side, create in [
            (r.reactants, q.createReactant),
            (r.products, q.createProduct),
        ]:
            for name, v in sorted(side.items()):
                ref = create()
                ref.setSpecies(name)
                ref.setStoichiometry(float(v))
                ref.setConstant(True)
        out = next(n for n in r.rate_dag.nodes if n.id == r.rate_dag.output)
        k = out.params["rate_constant"]
        ast = l.ASTNode(l.AST_TIMES)
        for name in (k, next(iter(r.reactants))):
            _require(ast.addChild(_sid(name)) == 0)
        _require(q.createKineticLaw().setMath(ast) == 0)
    seen = set()
    for event in problem.scheduled_events:
        directive = event.directive
        _require(
            directive.stage.value == "event"
            and directive.operator == "set"
            and directive.unit == "mole"
            and len(directive.resolved_targets) == 1
        )
        kind, target = directive.resolved_targets[0]
        _require(
            kind == "variable"
            and target in model.state_order
            and event.time == directive.time
            and event.order == directive.order
        )
        t = _number(event.time)
        _require(t > 0 and t not in seen)
        seen.add(t)
        e = m.createEvent()
        e.setUseValuesFromTriggerTime(True)
        tr = e.createTrigger()
        tr.setPersistent(True)
        tr.setInitialValue(False)
        _require(tr.setMath(l.parseL3Formula(f"time >= {t!r} second")) == 0)
        assign = e.createEventAssignment()
        assign.setVariable(target)
        _require(
            assign.setMath(l.parseL3Formula(f"{_number(directive.value)!r} mole")) == 0
        )
    text = l.writeSBMLToString(doc)
    verified = l.readSBMLFromString(text)
    verified.checkConsistency()
    _require(
        all(
            verified.getError(i).getSeverity() < l.LIBSBML_SEV_ERROR
            for i in range(verified.getNumErrors())
        )
    )
    parsed = verified.getModel()
    for rid in model.channel_order:
        dag = from_ast(
            parsed.getReaction(rid).getKineticLaw().getMath(),
            model.state_order,
            problem.parameter_bindings,
        )
        out = next(
            n for n in by_id[rid].rate_dag.nodes if n.id == by_id[rid].rate_dag.output
        )
        _require(dag.nodes[-1].params == out.params)
    for x in model.state_order:
        _require(parsed.getSpecies(x).getInitialAmount() == problem.initial.x0[x])
    for k, v in problem.parameter_bindings.items():
        _require(parsed.getParameter(k).getValue() == v)
    for i, event in enumerate(problem.scheduled_events):
        e = parsed.getEvent(i)
        _require(
            e.getTrigger().getMath().getChild(1).getValue() == event.time
            and e.getEventAssignment(0).getMath().getValue() == event.directive.value
        )
    return text


def _files(problem, rows):
    _require(isinstance(problem, ProblemSpec))
    declaration = encode_declaration(problem)
    _require(decode_declaration(declaration).problem_digest == problem.problem_digest)
    return {
        "model.xml": _xml(problem),
        "problem.yaml": YAML,
        "declaration.json": declaration,
        "rows.json": json.dumps(rows, allow_nan=False),
        **tables(problem, rows),
    }


def export_bundle(problem, rows, dest):
    files = _files(problem, tuple(rows))
    path = Path(dest)
    path.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        (path / name).write_bytes(text.encode())
    return {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()
    }


def import_bundle(path, digests):
    path = Path(path)
    problem = decode_declaration((path / "declaration.json").read_text())
    rows = tuple(tuple(row) for row in json.loads((path / "rows.json").read_text()))
    files = _files(problem, rows)
    _require(set(files) == set(digests) == {f.name for f in path.iterdir()})
    for name, text in files.items():
        _require(
            (path / name).read_bytes() == text.encode()
            and hashlib.sha256(text.encode()).hexdigest() == digests[name]
        )
    from petab.v1 import Problem, lint_problem

    _require(not lint_problem(Problem.from_yaml(str(path / "problem.yaml"))))
    return problem, rows
