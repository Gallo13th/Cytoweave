"""Pure numeric-conversion boundaries for user-supplied scalars and arrays.

A validator must report a diagnostic at the offending input path instead of
leaking a raw Python conversion error, so every user-numeric entry point funnels
its conversion through this module.  It has no CytoWeave dependencies, which
keeps it importable from any layer (including ``specs``) without creating a
cycle; NumPy is only used by the array helpers.

The conversion is deliberately exact about *acceptance*, not about rounding:

* :func:`representable_float` is the strict scalar kernel: ``bool`` is rejected
  even though it subclasses ``int``; a boolean switch is never a numeric
  parameter.  Non-``numbers.Real`` values (complex, Decimal, strings, arrays)
  are rejected; each entry point decides separately whether it has a wider
  legacy whitelist.
* :func:`float_or_none` keeps the legacy ``float()`` whitelist (bools and
  numeric strings convert, exactly as they did before the audit) and only
  reports unrepresentable or non-finite values as ``None``.
* :func:`representable_array` is the array-capable kernel.  It returns a
  same-shape boolean mask (or ``None`` for a scalar), so a validator can
  classify every element *before* an overflowing ``np.asarray(..., dtype=float)``
  runs.  ``bool`` elements are accepted as ``0``/``1`` by default (their legacy
  NumPy conversion) unless ``reject_bool=True``; ``allow_non_finite=True``
  defers NaN/Inf to the caller's existing finite-value diagnostic.
* ``float(10**400)`` raises ``OverflowError`` and some ``numbers.Real``
  implementations raise ``ValueError``; both mean "cannot represent as a finite
  float here".  Huge integers are never truncated to the largest float.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import numbers
from typing import Any

import numpy as np


def representable_float(value: Any) -> float | None:
    """Return ``value`` as a finite ``float``, or ``None`` when it cannot be one.

    This is the single explicit conversion boundary for strict numeric validator
    inputs.  It catches ``OverflowError``/``ValueError`` from ``float()`` and
    rejects non-finite results, so callers can route an accepted type whose
    value is not representable into their existing rejection path with the
    original path/field pointer.
    """

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def float_or_none(value: Any) -> float | None:
    """Return ``value`` through the legacy ``float()`` whitelist, or ``None``.

    Entries that historically called ``float(value)`` directly (for example a
    tolerance parser that also accepts numeric strings or booleans) must keep
    that type whitelist.  Only an unrepresentable or non-finite result becomes
    ``None`` so the caller can take its pre-existing rejection path instead of
    leaking ``OverflowError``.
    """

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


#: Sentinel for an element the legacy ``float()`` conversion rejects.
_UNCONVERTIBLE = object()


def _converted(value: Any, *, reject_bool: bool) -> Any:
    """Convert one array element, returning ``_UNCONVERTIBLE`` on failure.

    The result may still be non-finite; the caller decides how to treat that.
    """

    if isinstance(value, np.generic):
        value = value.item()
    if reject_bool:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return _UNCONVERTIBLE
        try:
            return float(value)
        except (OverflowError, ValueError):
            return _UNCONVERTIBLE
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return _UNCONVERTIBLE


def _mask_predicate(value: Any, *, reject_bool: bool, allow_non_finite: bool) -> bool:
    converted = _converted(value, reject_bool=reject_bool)
    if converted is _UNCONVERTIBLE:
        return False
    return allow_non_finite or math.isfinite(converted)


def representable_array(
    values: Any, *, reject_bool: bool = False, allow_non_finite: bool = False,
) -> np.ndarray | None:
    """Return a same-shape boolean mask of representable elements, or ``None``.

    ``None`` means ``values`` is not array-like (it is a scalar, string, or
    mapping), so the caller should keep its scalar path.  For array-like input
    every element is classified without changing dtype or order:

    * numeric integer/unsigned arrays are finite floats by construction;
    * float arrays use ``np.isfinite`` (or accept everything when
      ``allow_non_finite`` is true);
    * boolean arrays convert to ``0``/``1`` unless ``reject_bool`` is true;
    * object/string/other arrays are checked elementwise through the same
      conversion whitelist the legacy code used.

    An array-like value whose nested shape cannot be inspected (for example a
    ragged sequence) yields an all-``False`` scalar mask, so the caller routes it
    through its normal conversion-error path.
    """

    if isinstance(values, (str, bytes, bytearray, Mapping)):
        return None
    if isinstance(values, numbers.Real):
        return None
    if not isinstance(values, Iterable):
        return None
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        return np.asarray(False, dtype=bool)
    if array.ndim == 0:
        return None
    kind = array.dtype.kind
    if kind == "b":
        return np.full(array.shape, not reject_bool, dtype=bool)
    if kind in "iu":
        return np.ones(array.shape, dtype=bool)
    if kind == "f":
        return np.ones(array.shape, dtype=bool) if allow_non_finite else np.isfinite(array)
    if kind == "c":
        # ``float(complex)`` never converts: complex is not a real parameter.
        return np.zeros(array.shape, dtype=bool)
    return np.asarray(
        [
            _mask_predicate(item, reject_bool=reject_bool, allow_non_finite=allow_non_finite)
            for item in array.flat
        ],
        dtype=bool,
    ).reshape(array.shape)


def representable_scalar_or_array(
    value: Any, *, reject_bool: bool = False, allow_non_finite: bool = False,
) -> bool | np.ndarray:
    """Return a scalar ``bool`` or an elementwise mask for one numeric field.

    Array-like input returns the :func:`representable_array` mask; a scalar
    returns whether its conversion is representable (and finite unless
    ``allow_non_finite``).
    """

    mask = representable_array(
        value, reject_bool=reject_bool, allow_non_finite=allow_non_finite,
    )
    if mask is not None:
        return mask
    return _mask_predicate(value, reject_bool=reject_bool, allow_non_finite=allow_non_finite)


def readonly_array(values: Any, dtype: Any = float) -> np.ndarray:
    """Return an independent, write-protected copy of ``values``.

    Result containers expose arrays that callers must not mutate in place, so
    every module used to define the same two-line ``np.array(..., copy=True)``
    + ``setflags(write=False)`` helper.  This is that helper once.  The copy is
    always made (even when the input already has ``dtype``) and the returned
    array's write flag is cleared; nothing else about the input is changed.
    """

    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


__all__ = [
    "float_or_none",
    "readonly_array",
    "representable_array",
    "representable_float",
    "representable_scalar_or_array",
]
