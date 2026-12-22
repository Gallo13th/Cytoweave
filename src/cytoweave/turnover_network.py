"""Versioned hypothesis edges. These records never authorize a reaction law."""

from copy import deepcopy
from .specs import stable_digest

SCOPE = "human K562 / GSE207924 pulse strata / GSE268768 ActD / 6 h group contrast"
KEYS = ("direction", "null", "half", "full", "absolute_degradation")


def initial():
    return dict(
        version=0,
        parent=None,
        scope=SCOPE,
        edges=[
            dict(
                source="early_turnover_stratum",
                target="relative_RNA_loss",
                claim=k,
                status="unresolved",
            )
            for k in KEYS
        ],
        evidence=None,
    )


def update(previous, observed, hashes):
    if previous != initial() or set(observed["points"]) != set(KEYS[1:4]):
        raise ValueError("unexpected prior or candidate set")
    if set(hashes) != {"prediction", "outcomes", "result", "protocol"} or not all(
        isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
        for v in hashes.values()
    ):
        raise ValueError("missing evidence binding")
    states = dict(
        observed["points"],
        direction=observed["direction"],
        absolute_degradation="unresolved",
    )
    if (
        not set(states.values()) <= {"unresolved", "supported", "contradicted"}
        or list(observed["points"].values()).count("supported") > 1
    ):
        raise ValueError("invalid evidence states")
    new = deepcopy(previous)
    for e in new["edges"]:
        e["status"] = states[e["claim"]]
    new.update(
        version=1,
        parent=stable_digest(previous),
        evidence=dict(hashes),
        level="retrospective_independent_experiment",
    )
    return new


def revoke(new, prior, reason):
    if (
        not reason.strip()
        or prior != initial()
        or new.get("version") != 1
        or new.get("parent") != stable_digest(prior)
    ):
        raise ValueError("missing predecessor or rationale")
    return dict(
        deepcopy(prior),
        version=2,
        parent=stable_digest(new),
        reason=reason,
        restored=stable_digest(prior),
    )
