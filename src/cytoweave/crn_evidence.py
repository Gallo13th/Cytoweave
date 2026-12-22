"""Pinned, local trusted toolchain. Only a fresh kernel replay may admit a theorem."""

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import subprocess
import json
import math

from .claims import ClaimDecision, ClaimGateReport, STATUS_ALLOW, STATUS_NOT_TESTABLE
from .crn_projection import project
from .crn_lean import certify, generate
from .crn_value import parse19
from .rates import RateDAG
from .specs import stable_digest, validate_model

REV = "7386777488a41efd92e6abc2bccf889fb611660e"
LEAN = "293d5d0c0c3f3dded4688b3ccd6a33939ac5102b"
MATHLIB = "5ed2965256430c3649e86755f9576b54eca72435"
BINARY = "dc3de77df05c494307bc6edaec34af706157ff0a10ad83a9679765ba5e7d4b4d"


@dataclass(frozen=True)
class EvidenceRecord:
    kind: str
    model_digest: str
    structural_digest: str
    predicate: str
    truth: bool | None
    status: str
    artifact: str
    axioms: tuple[str, ...] = ()
    backend: tuple[str, ...] = ()

    @property
    def cache_key(self):
        return stable_digest(self)


def from_source(model, record):
    from .pathway import EvidenceRecord as Pathway
    from .stage_l_evidence import EvidenceRecord as Catalog
    from .stage_o_graph import EvidenceRecord as Graph

    if type(record) not in (Pathway, Catalog, Graph):
        raise TypeError("unknown source")
    return EvidenceRecord(
        "source",
        model.model_digest,
        "",
        record.evidence_id,
        None,
        "declared",
        stable_digest((type(record).__module__, record)),
    )


def applicable(model):
    """Syntactic eligibility only. Positive initial conditions still require a problem."""
    try:
        project(model)
    except ValueError:
        return False
    if model.blocks or model.port_bindings or model.interventions or model.constraints:
        return False
    if any(v.domain not in ("nonnegative", "positive") for v in model.variables):
        return False
    params = {p.id: p for p in model.parameters}
    if len(params) != len(model.parameters):
        return False
    for r in model.channels:
        dag = r.rate_dag
        if not isinstance(dag, RateDAG) or r.delay is not None:
            return False
        nodes = {v.id: v for v in dag.nodes}
        out = nodes.pop(dag.output)
        if out.op != "mass_action" or out.params["form"] != "power_law":
            return False
        if dict(out.params["reactants"]) != dict(r.reactants) or set(nodes) != set(
            r.reactants
        ):
            return False
        if any(
            v.op != "state"
            or v.params["name"] != v.id
            or v.params["domain"] != "nonnegative"
            for v in nodes.values()
        ):
            return False
        k = params.get(out.params["rate_constant"])
        if k is None or k.context_dependence is not None or k.domain != "positive":
            return False
    return True


def _check(root, timeout):
    def read(*args):
        return subprocess.run(
            args, cwd=root, capture_output=True, text=True, check=True, timeout=timeout
        ).stdout.strip()

    for folder, rev in ((".", REV), (".lake/packages/mathlib", MATHLIB)):
        if read("git", "-C", folder, "rev-parse", "HEAD") != rev or read(
            "git", "-C", folder, "status", "--porcelain", "-uno"
        ):
            raise ValueError("revision mismatch")
    if LEAN not in read("lake", "env", "lean", "--version"):
        raise ValueError("Lean mismatch")


def evaluate(model, root, timeout=60):
    """Native value path, independent of the certificate path."""
    p = project(model)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout")
    binary = Path(root).resolve() / ".lake/build/bin/analyze"
    with binary.open("rb") as f:
        import hashlib

        if hashlib.file_digest(f, "sha256").hexdigest() != BINARY:
            raise ValueError("unreviewed binary")
    raw = subprocess.run(
        [str(binary)],
        input=json.dumps(p.network()),
        timeout=timeout,
        check=True,
        capture_output=True,
        text=True,
    )
    return parse19(json.loads(raw.stdout), p)


def prove(model, predicate, truth, root, timeout=60):
    p = project(model)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout")
    source, _ = generate(p, predicate, truth)
    axioms = ()
    try:
        _check(root, timeout)
        status, axioms = certify(p, predicate, truth, root, timeout)
    except subprocess.TimeoutExpired:
        status = "timeout"
    except OSError:
        status = "missing"
    except (subprocess.CalledProcessError, ValueError):
        status = "toolchain_mismatch"
    return EvidenceRecord(
        "kernel",
        p.model_digest,
        p.structural_digest,
        predicate,
        truth,
        status,
        sha256(source.encode()).hexdigest(),
        axioms,
        (REV, MATHLIB, LEAN),
    )


def admit(model, record, predicate, truth, root, timeout=60):
    """Never trust a serialized success flag. Bind to the requested polarity and replay."""
    ok = False
    reason = "unsupported predicate or evidence"
    if (
        predicate in ("weakly_reversible", "deficiency_zero")
        and type(truth) is bool
        and (predicate != "deficiency_zero" or truth)
    ):
        if (
            type(record) is EvidenceRecord
            and record.kind == "kernel"
            and record.status == "proved"
            and record.truth is truth
            and record.predicate == predicate
            and validate_model(model).ok
            and record.model_digest == model.model_digest
        ):
            replay = prove(model, predicate, truth, root, timeout)
            ok = replay.status == "proved" and replay.cache_key == record.cache_key
            reason = "fresh kernel replay" if ok else "replay failed or record differs"
    elif not applicable(model):
        reason = "unsupported dynamics"
    key = f"{predicate}={truth}"
    decision = ClaimDecision(
        key, STATUS_ALLOW if ok else STATUS_NOT_TESTABLE, (reason,)
    )
    return ClaimGateReport((decision,), ok, () if ok else (key,))
