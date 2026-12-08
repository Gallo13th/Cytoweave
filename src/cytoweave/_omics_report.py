"""Shared report views for the count, intensity and joint omics routes.

The omics modules keep deliberately separate datasets, constraint semantics and
evaluation records.  Only the two final read-only views over an already-built
record are identical, so only those are shared here:

* :class:`ConstraintIdMixin` exposes the deterministic constraint-ID order an
  owning module recorded under ``summary["added_constraint_ids"]``;
* :class:`ReportMixin` exposes the aggregated ``ConstraintReport`` an evaluation
  record already carries.

The mixins add no state, no validation and no ordering of their own: every
owning module keeps its public class name, fields, diagnostics and return type,
and the ordering stays exactly the order in which the constraints were added.
The module imports nothing from the omics routes, so it stays import-cycle free
for all of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .constraints import ConstraintReport


class ConstraintIdMixin:
    """Expose the recorded constraint-ID tuple in its deterministic order."""

    summary: Mapping[str, Any]

    @property
    def constraint_ids(self) -> tuple[str, ...]:
        return tuple(self.summary["added_constraint_ids"])


class ReportMixin:
    """Expose the constraint report an evaluation record already aggregated."""

    constraint_report: "ConstraintReport"

    @property
    def report(self) -> "ConstraintReport":
        return self.constraint_report
