import subprocess
import tools.verify.crnt_cert_audit as audit
import pytest
from tools.verify.crnt_cert_audit import check_axioms


def test_ok_and_blank_lines():
    s = (
        "\n'A.a' depends on axioms: [Quot.sound, propext]\n\n"
        "'B.b' does not depend on any axioms\n"
    )
    assert check_axioms(s, ["A.a", "B.b"]) == {
        "A.a": ["Quot.sound", "propext"],
        "B.b": [],
    }


def test_missing_second_rejected():
    s = "'A.a' does not depend on any axioms\n"
    with pytest.raises(ValueError):
        check_axioms(s, ["A.a", "B.b"])


def test_reject_statement_substitution():
    with pytest.raises(ValueError, match="unreviewed"):
        audit.verify_source("theorem weakly_reversible_cert : True := by trivial")


@pytest.mark.parametrize(
    "s,ns",
    [
        (
            "'A.a' does not depend on any axioms\n'A.a' does not depend on any axioms\n",
            ["A.a"],
        ),
        ("'A.a' depends on axioms: [propext, propext]\n", ["A.a"]),
        ("'A.a' depends on axioms: [sorryAx]\n", ["A.a"]),
        (
            "'A.a' depends on axioms: [Classical.choice, Quot.sound, propext, Nat.foo]\n",
            ["A.a"],
        ),
        ("'A.a' depends on axioms: [propext]\nJUNK\n", ["A.a"]),
        ("'A.a' depends on axioms: [propext\n", ["A.a"]),
        ("'A.b' does not depend on any axioms\n", ["A.a"]),
        ("'A.a' depends on axioms: []\n", ["A.a"]),
    ],
)
def test_reject_output(s, ns):
    with pytest.raises(ValueError):
        check_axioms(s, ns)


@pytest.mark.parametrize(
    "ns", [[], ["A.a", "A.a"], ["A..a"], ["A.a", "B-b"], ["A.a", 1]]
)
def test_bad_names(ns):
    with pytest.raises(ValueError):
        check_axioms("", ns)


PREFIX = "import Mathlib.Tactic.DeriveFintype\nimport CRNT\n\nopen CRNT\n"


def cp(*, code=0, out="", err=""):
    return subprocess.CompletedProcess(["lean"], code, out, err)


def test_render_guards_and_rewrites():
    with pytest.raises(ValueError):
        audit.render("import CRNT\n", slim=False, adapt=False)
    src = PREFIX + "theorem t : True := trivial\n"
    assert audit.render(src, slim=False, adapt=False) == src
    out = audit.render(src, slim=True, adapt=True)
    assert out.endswith("theorem t : True := trivial\n")
    assert "import CRNT\n" not in out.split("open CRNT\n")[0]
    assert out.count("import CRNT.Decision.") == 2
    assert "open CRNT\nset_option backward.isDefEq.respectTransparency false\n" in out


def test_inspect_run_rejects_failures(monkeypatch):
    called = []

    def bad(stdout, names):
        called.append(stdout)
        raise ValueError("missing theorem")

    monkeypatch.setattr(audit, "check_axioms", bad)
    assert audit.inspect_run(cp(code=1, out="x"), ["t"]) == {"status": "lean_failed"}
    assert audit.inspect_run(cp(err="err"), ["t"]) == {"status": "unexpected_stderr"}
    assert audit.inspect_run(cp(out="x"), ["t"]) == {"status": "audit_failed"}
    assert called == ["x"]


def test_inspect_run_passes(monkeypatch):
    monkeypatch.setattr(audit, "check_axioms", lambda stdout, names: {"t": []})
    got = audit.inspect_run(cp(out="x"), ["t"])
    assert got == {"status": "passed", "axioms": {"t": []}}


def test_actual_two_record_policy():
    names = ["CRNT.Generated.Net." + name for name in audit.THEOREMS]
    lines = [
        f"'{name}' depends on axioms: [propext, Classical.choice, Quot.sound]"
        for name in names
    ]
    assert audit.inspect_run(cp(out="\n".join(lines)), names)["status"] == "passed"
    for output in (lines[0], "\n".join(lines).replace(names[1], "Other.name")):
        assert audit.inspect_run(cp(out=output), names) == {"status": "audit_failed"}
