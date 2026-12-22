# tests/test_mechanism_screen.py
import pytest
from cytoweave.mechanism_screen import screen


def raises(exc):
    def fn():
        raise exc

    return fn


def test_statuses_and_trace():
    r = screen(
        {
            "t": lambda: True,
            "f": lambda: False,
            "n": lambda: None,
            "bad": lambda: 1,
            "err": raises(ValueError("x")),
        }
    )
    assert [t["status"] for t in r["tests"]] == [
        "passed",
        "contradiction",
        "unresolved",
        "tool_failure",
        "tool_failure",
    ]
    assert r["tests"][-1]["error_class"].endswith("ValueError")
    assert r["trace"] == [
        "t:passed",
        "f:contradiction",
        "n:unresolved",
        "bad:tool_failure",
        "err:tool_failure",
    ]
    assert r["passed"] is False
    assert r["eliminated"] is True


def test_empty_and_unknown_do_not_pass():
    assert screen({})["passed"] is False
    r = screen({"u": lambda: None})
    assert r["passed"] is False and r["eliminated"] is False


def test_tool_failure_does_not_eliminate():
    r = screen({"e": raises(RuntimeError())})
    assert r["passed"] is False and r["eliminated"] is False
    assert r["tests"][0]["error_class"].endswith("RuntimeError")


def test_all_true_passes():
    assert screen({"ok": lambda: True})["passed"] is True


def test_base_exception_propagates():
    with pytest.raises(KeyboardInterrupt):
        screen({"k": raises(KeyboardInterrupt())})
