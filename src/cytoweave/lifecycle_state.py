"""Central lifecycle state machine for AIVC declarations and compiled artifacts.

This module is the single authority for the ordering rules of
``docs/design/constraint-system.md`` §3.5.1.  The lifecycle is::

    compose / validate ModelSpec
      -> apply stage=structure directives -> validate ModelSpec
      -> bind_problem -> ProblemSpec
      -> apply stage=override directives -> validate ProblemSpec
      -> validate_claims (claim-gated builds)
      -> compile -> CompiledProblem
      -> simulate only precompiled events

Consequently the following transitions are forbidden and are reported as
``ContractError`` with code ``E-STATE-001`` at path ``/lifecycle``:

* ``APPLY_STRUCTURE`` after a problem has been bound (a bound ``ProblemSpec``
  must be re-bound instead of structurally edited);
* ``APPLY_OVERRIDE`` after compilation (a compiled artifact is immutable);
* ``COMPILE`` before the model has been validated and a problem bound;
* ``SIMULATE`` before compilation;
* any transition out of the terminal ``SIMULATED`` / ``REJECTED`` states.

The table is a *precondition* guard only: it never rewrites signatures, return
values, digests, or the diagnostics emitted by the validators that already own
them.  Entry points that receive an artifact whose lifecycle state is not
encoded in its type (a ``ModelSpec`` may be freshly declared or already
validated; a ``ProblemSpec`` may be bound or already overridden) guard with the
most conservative state that still permits the action, so existing valid call
sequences keep working unchanged.

Wiring scope: :func:`cytoweave.lifecycle.compose`,
:func:`cytoweave.lifecycle.bind_problem`,
:func:`cytoweave.interventions.apply_structural_intervention` and
:func:`cytoweave.interventions.apply_problem_override` call
:func:`ensure_transition` as a precondition guard.  Compilation, simulation and
the claim-gated build path are deliberately not rewired here, so no backend
behavior, digest or cache key changes.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, NoReturn

from .errors import (
    BlockingScope,
    DiagnosticStage,
    contract_error,
)


class LifecycleState(str, Enum):
    """Ordered lifecycle states of a declaration/compilation artifact.

    The declaration order is the canonical ordering used by
    :func:`transition_table` and :func:`reachable_states`, so serialized
    reports are deterministic.
    """

    DECLARED = "declared"
    MODEL_VALIDATED = "model_validated"
    BOUND = "bound"
    OVERRIDE_APPLIED = "override_applied"
    COMPILED = "compiled"
    SIMULATED = "simulated"
    REJECTED = "rejected"


class Action(str, Enum):
    """Lifecycle actions that may drive a transition.

    Declaration order is the canonical ordering used by
    :func:`transition_table`.
    """

    COMPOSE = "compose"
    VALIDATE_MODEL = "validate_model"
    APPLY_STRUCTURE = "apply_structure"
    BIND_PROBLEM = "bind_problem"
    APPLY_OVERRIDE = "apply_override"
    VALIDATE_PROBLEM = "validate_problem"
    COMPILE = "compile"
    SIMULATE = "simulate"
    REJECT = "reject"


#: Complete transition table: ``state -> {action: next_state}``.
#:
#: A missing action is a forbidden transition, never a silent no-op.
#: ``SIMULATED`` and ``REJECTED`` are terminal (empty mappings).
TRANSITIONS: dict[LifecycleState, dict[Action, LifecycleState]] = {
    LifecycleState.DECLARED: {
        Action.COMPOSE: LifecycleState.DECLARED,
        Action.VALIDATE_MODEL: LifecycleState.MODEL_VALIDATED,
        Action.APPLY_STRUCTURE: LifecycleState.MODEL_VALIDATED,
        Action.REJECT: LifecycleState.REJECTED,
    },
    LifecycleState.MODEL_VALIDATED: {
        Action.VALIDATE_MODEL: LifecycleState.MODEL_VALIDATED,
        Action.APPLY_STRUCTURE: LifecycleState.MODEL_VALIDATED,
        Action.BIND_PROBLEM: LifecycleState.BOUND,
        Action.REJECT: LifecycleState.REJECTED,
    },
    LifecycleState.BOUND: {
        Action.VALIDATE_PROBLEM: LifecycleState.BOUND,
        Action.APPLY_OVERRIDE: LifecycleState.OVERRIDE_APPLIED,
        Action.COMPILE: LifecycleState.COMPILED,
        Action.REJECT: LifecycleState.REJECTED,
    },
    LifecycleState.OVERRIDE_APPLIED: {
        Action.VALIDATE_PROBLEM: LifecycleState.OVERRIDE_APPLIED,
        Action.APPLY_OVERRIDE: LifecycleState.OVERRIDE_APPLIED,
        Action.COMPILE: LifecycleState.COMPILED,
        Action.REJECT: LifecycleState.REJECTED,
    },
    LifecycleState.COMPILED: {
        Action.SIMULATE: LifecycleState.SIMULATED,
        Action.REJECT: LifecycleState.REJECTED,
    },
    LifecycleState.SIMULATED: {},
    LifecycleState.REJECTED: {},
}


#: Diagnostic stage/blocking scope owned by each lifecycle state.  A guard
#: failure is attributed to the stage at which the forbidden action was
#: attempted, mirroring the stage the existing validators use.
_STAGE_FOR_STATE: dict[LifecycleState, DiagnosticStage] = {
    LifecycleState.DECLARED: DiagnosticStage.MODEL,
    LifecycleState.MODEL_VALIDATED: DiagnosticStage.MODEL,
    LifecycleState.BOUND: DiagnosticStage.PROBLEM,
    LifecycleState.OVERRIDE_APPLIED: DiagnosticStage.PROBLEM,
    LifecycleState.COMPILED: DiagnosticStage.COMPILE,
    LifecycleState.SIMULATED: DiagnosticStage.RUN,
    LifecycleState.REJECTED: DiagnosticStage.COMPILE,
}

#: Actionable remedies for the known illegal transitions from §3.5.1.
_REMEDIES: dict[tuple[LifecycleState, Action], str] = {
    (LifecycleState.DECLARED, Action.BIND_PROBLEM):
        "Validate the model (and apply any stage=structure directives) before binding a problem.",
    (LifecycleState.DECLARED, Action.APPLY_OVERRIDE):
        "Bind and validate a ProblemSpec before applying stage=override directives.",
    (LifecycleState.DECLARED, Action.VALIDATE_PROBLEM):
        "Bind a ProblemSpec before validating problem-level declarations.",
    (LifecycleState.DECLARED, Action.COMPILE):
        "Validate a ModelSpec, bind a ProblemSpec, then compile.",
    (LifecycleState.DECLARED, Action.SIMULATE):
        "Compile a bound ProblemSpec before simulating; simulate accepts only precompiled events.",
    (LifecycleState.MODEL_VALIDATED, Action.APPLY_OVERRIDE):
        "Bind and validate a ProblemSpec before applying stage=override directives.",
    (LifecycleState.MODEL_VALIDATED, Action.VALIDATE_PROBLEM):
        "Bind a ProblemSpec before validating problem-level declarations.",
    (LifecycleState.MODEL_VALIDATED, Action.COMPILE):
        "Bind a ProblemSpec (and validate it) before compiling.",
    (LifecycleState.MODEL_VALIDATED, Action.SIMULATE):
        "Bind, compile, then simulate; simulate accepts only precompiled events.",
    (LifecycleState.BOUND, Action.APPLY_STRUCTURE):
        "Apply stage=structure directives to a ModelSpec before binding; a bound "
        "ProblemSpec must be re-bound instead of structurally edited.",
    (LifecycleState.BOUND, Action.BIND_PROBLEM):
        "A problem is already bound; apply stage=override directives or re-bind from a fresh ModelSpec.",
    (LifecycleState.BOUND, Action.SIMULATE):
        "Compile the bound ProblemSpec before simulating; simulate accepts only precompiled events.",
    (LifecycleState.OVERRIDE_APPLIED, Action.APPLY_STRUCTURE):
        "Apply stage=structure directives before binding; a problem override cannot change model structure.",
    (LifecycleState.OVERRIDE_APPLIED, Action.BIND_PROBLEM):
        "A problem is already bound; compile it or re-bind from a fresh ModelSpec.",
    (LifecycleState.OVERRIDE_APPLIED, Action.SIMULATE):
        "Compile the overridden ProblemSpec before simulating; simulate accepts only precompiled events.",
    (LifecycleState.COMPILED, Action.APPLY_STRUCTURE):
        "A compiled artifact is immutable; apply stage=structure directives before binding and recompile.",
    (LifecycleState.COMPILED, Action.APPLY_OVERRIDE):
        "A compiled artifact is immutable; apply stage=override directives before compiling.",
    (LifecycleState.COMPILED, Action.COMPILE):
        "The lifecycle is already compiled; rebuild from a fresh ProblemSpec if needed.",
    (LifecycleState.COMPILED, Action.VALIDATE_MODEL):
        "The model was validated before binding and compilation; validation cannot run after compile.",
    (LifecycleState.COMPILED, Action.VALIDATE_PROBLEM):
        "The problem was validated before compilation; validation cannot run after compile.",
}

_FALLBACK_REMEDY = (
    "Follow the documented lifecycle order: compose -> validate model -> apply "
    "structure -> bind problem -> apply override -> validate problem -> compile -> simulate."
)


def _fail_guard(
    path: str,
    expected: Any,
    actual: Any,
    remedy: str,
    *,
    stage: DiagnosticStage = DiagnosticStage.SCHEMA,
) -> NoReturn:
    raise contract_error(
        "E-STATE-001",
        path,
        expected,
        actual,
        stage=stage,
        blocking_scope=stage,
        remedy=remedy,
    )


def ensure_transition(state: LifecycleState, action: Action) -> LifecycleState:
    """Return the next state for ``action`` in ``state`` or raise ``ContractError``.

    Allowed transitions are returned as :class:`LifecycleState` members.  A
    forbidden transition raises a one-diagnostic ``ContractError`` whose code is
    ``E-STATE-001``, path is ``/lifecycle``, and whose ``expected`` (the actions
    permitted from ``state``), ``actual`` (the requested action) and ``remedy``
    are populated; the guard never mutates its inputs.
    """

    if not isinstance(state, LifecycleState):
        _fail_guard(
            "/lifecycle/state",
            "a LifecycleState member",
            state,
            "Pass a LifecycleState member from cytoweave.lifecycle_state.",
        )
    if not isinstance(action, Action):
        _fail_guard(
            "/lifecycle/action",
            "an Action member",
            action,
            "Pass an Action member from cytoweave.lifecycle_state.",
        )
    transitions = TRANSITIONS[state]
    next_state = transitions.get(action)
    if next_state is not None:
        return next_state
    allowed = tuple(item.value for item in transitions)
    expected = (
        f"no transitions from the terminal state {state.value!r}"
        if not allowed
        else f"one of the actions {allowed}"
    )
    remedy = _REMEDIES.get((state, action), _FALLBACK_REMEDY)
    if not allowed:
        remedy = (
            f"The {state.value!r} state is terminal; start a new lifecycle "
            "from a fresh declaration instead of continuing this one."
        )
    _fail_guard(
        "/lifecycle",
        expected,
        action.value,
        remedy,
        stage=_STAGE_FOR_STATE[state],
    )


def transition_table() -> tuple[dict[str, str], ...]:
    """Return the canonical, deterministic, JSON-serializable transition table.

    Rows are ordered by :class:`LifecycleState` declaration order and then by
    :class:`Action` declaration order; each row has exactly the string keys
    ``state``, ``action`` and ``next_state``.  Forbidden transitions are absent
    rows (test them with :func:`ensure_transition`).  Calling this function
    twice returns equal tuples.
    """

    rows: list[dict[str, str]] = []
    for state in LifecycleState:
        for action in Action:
            next_state = TRANSITIONS[state].get(action)
            if next_state is None:
                continue
            rows.append(
                {
                    "state": state.value,
                    "action": action.value,
                    "next_state": next_state.value,
                }
            )
    return tuple(rows)


def describe() -> tuple[dict[str, str], ...]:
    """Alias for :func:`transition_table` used by reports and verification tools."""

    return transition_table()


def reachable_states(state: LifecycleState) -> tuple[LifecycleState, ...]:
    """Return every state reachable from ``state`` in canonical order.

    The result includes ``state`` itself (the zero-length path) and is ordered
    by :class:`LifecycleState` declaration order, so it is deterministic.
    """

    if not isinstance(state, LifecycleState):
        _fail_guard(
            "/lifecycle/state",
            "a LifecycleState member",
            state,
            "Pass a LifecycleState member from cytoweave.lifecycle_state.",
        )
    seen = {state}
    pending = [state]
    while pending:
        current = pending.pop(0)
        for next_state in TRANSITIONS[current].values():
            if next_state not in seen:
                seen.add(next_state)
                pending.append(next_state)
    return tuple(item for item in LifecycleState if item in seen)


__all__ = [
    "Action",
    "LifecycleState",
    "TRANSITIONS",
    "describe",
    "ensure_transition",
    "reachable_states",
    "transition_table",
]
