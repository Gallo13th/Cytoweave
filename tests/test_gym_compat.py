import pytest

from tools.verify.run_gym_compat import inject_transparency_option


@pytest.mark.parametrize("prefix", ["", "import CRNT\n\n"])
def test_compat_keeps_network_and_proof(prefix):
    body = "theorem p : True := by trivial\nend N\n"
    result = inject_transparency_option(prefix + "namespace N\n" + body, "N")
    assert (
        result
        == prefix
        + "namespace N\nset_option backward.isDefEq.respectTransparency false\n"
        + body
    )
    with pytest.raises(ValueError):
        inject_transparency_option(result, "N")


@pytest.mark.parametrize(
    "source", ["namespace Other\n", "namespace N\nnamespace N\n", "-- namespace N\n"]
)
def test_compat_requires_unique_namespace(source):
    with pytest.raises(ValueError):
        inject_transparency_option(source, "N")
