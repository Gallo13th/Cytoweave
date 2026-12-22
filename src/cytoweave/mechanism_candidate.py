"""Typed hypotheses for first-order transfer and explicitly open drains."""

from dataclasses import dataclass
from .channel_edit import Edit, AuditRecord, apply_edit, replay
from .crn_evidence import applicable, from_source
from .crn_projection import project
from .mechanism_screen import screen
from .specs import ReactionSpec, stable_digest, validate_model
from .rates import mass_action
from .units import Unit


@dataclass(frozen=True)
class Prediction:
    observable: str
    time: float
    reference: str
    direction: int

    def __post_init__(self):
        import math

        if (
            not all(
                isinstance(x, str) and x.strip()
                for x in (self.observable, self.reference)
            )
            or type(self.direction) is not int
            or self.direction not in (-1, 1)
            or type(self.time) not in (float, int)
            or not math.isfinite(self.time)
            or self.time <= 0
        ):
            raise ValueError("testable prediction required")


@dataclass(frozen=True)
class Hypothesis:
    id: str
    context: str
    source: str
    target: str | None
    parameter: str
    evidence_id: str
    prediction: Prediction

    def __post_init__(self):
        if (
            not all(
                isinstance(x, str) and x.strip()
                for x in (
                    self.id,
                    self.context,
                    self.source,
                    self.parameter,
                    self.evidence_id,
                )
            )
            or (
                self.target is not None
                and (
                    not isinstance(self.target, str)
                    or not self.target.strip()
                    or self.target == self.source
                )
            )
            or not isinstance(self.prediction, Prediction)
        ):
            raise ValueError("incomplete hypothesis")


def compile_candidate(model, h, evidence, *, context, drains=(), action="add"):
    """Require an explicit kinetic hypothesis. A citation alone never supplies kinetics."""
    source = from_source(model, evidence)
    if (
        h.context != context
        or source.predicate != h.evidence_id
        or h.prediction.observable not in model.state_order
        or h.parameter not in {x.id for x in model.parameters}
    ):
        raise ValueError("unbound context, prediction, parameter or evidence")
    before = next((r for r in model.channels if r.id == h.id), None)
    reactants = {h.source: 1}
    after = ReactionSpec(
        h.id,
        reactants,
        {} if h.target is None else {h.target: 1},
        mass_action("rate_" + h.id, reactants, h.parameter, form="power_law"),
        evidence=h.evidence_id,
        provenance=(stable_digest(h), source.artifact),
    )
    if action == "delete":
        if (
            before is None
            or before.reactants != after.reactants
            or before.products != after.products
            or before.rate_dag != after.rate_dag
        ):
            raise ValueError("wrong deletion target")
        after = None
    edit = Edit(action, h.id, before, after)
    child = apply_edit(model, edit)
    record = AuditRecord(model.model_digest, child.model_digest, edit)
    replay(model, record)
    projection = project(child)
    boundary = set(drains)

    def balance():
        if not boundary <= set(projection.channels):
            return False
        return all(
            sum(a) == 1 and sum(b) == (0 if rid in boundary else 1)
            for rid, a, b in zip(
                projection.channels, projection.sources, projection.targets, strict=True
            )
        )

    def dimensions():
        vs = {v.id: v for v in child.variables}
        if not set(child.state_order) <= vs.keys():
            return None
        pairs = [(vs[k].unit, "mole") for k in child.state_order] + [
            (p.unit, "1/s") for p in child.parameters
        ]
        units = [(Unit.parse(u), v) for u, v in pairs]
        if any(not u.compatible_with(v) for u, v in units):
            return False
        if any(u.conversion_factor_to(v) != 1 for u, v in units):
            return None
        return True

    checks = screen(
        {
            "schema": lambda: validate_model(child).ok,
            "balance": balance,
            "dimensions": dimensions,
            "power_law": lambda: True if applicable(child) else None,
        }
    )
    return (
        child,
        record,
        dict(
            hypothesis=stable_digest(h),
            source=source.cache_key,
            binding=stable_digest((h, source, record, sorted(boundary))),
            screen=checks,
            allowed_claim=(
                "candidate_hypothesis" if checks["passed"] else "not_testable"
            ),
        ),
    )
