# cytoweave/mechanism_screen.py
from collections.abc import Mapping
from typing import Any, Callable

PASSED = "passed"
CONTRADICTION = "contradiction"
UNRESOLVED = "unresolved"
TOOL_FAILURE = "tool_failure"


def _error_class(exc: BaseException) -> str:
    cls = type(exc)
    return f"{cls.__module__}.{cls.__qualname__}"


def screen(checks: Mapping[str, Callable[[], Any]]) -> dict:
    if not isinstance(checks, Mapping):
        raise TypeError("checks must be a mapping")
    tests, trace = [], []
    for name, fn in checks.items():
        if not isinstance(name, str):
            raise TypeError("test names must be str")
        if not callable(fn):
            entry = {"name": name, "status": TOOL_FAILURE, "error": "not_callable"}
        else:
            try:
                value = fn()
            except Exception as exc:  # BaseException propagates
                entry = {
                    "name": name,
                    "status": TOOL_FAILURE,
                    "error_class": _error_class(exc),
                }
            else:
                if value is True:
                    entry = {"name": name, "status": PASSED}
                elif value is False:
                    entry = {"name": name, "status": CONTRADICTION}
                elif value is None:
                    entry = {"name": name, "status": UNRESOLVED}
                else:
                    entry = {
                        "name": name,
                        "status": TOOL_FAILURE,
                        "error": "invalid_result",
                    }
        tests.append(entry)
        trace.append(f"{name}:{entry['status']}")
    return {
        "tests": tests,
        "trace": trace,
        "passed": bool(tests) and all(t["status"] == PASSED for t in tests),
        "eliminated": any(t["status"] == CONTRADICTION for t in tests),
    }
