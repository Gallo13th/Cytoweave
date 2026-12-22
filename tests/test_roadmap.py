import pytest
from tools.verify.check_roadmap import (
    validate,
    check,
    validate_assets,
    check_dependencies,
)


def row(key, dep="", status="TODO", ev=""):
    return dict(
        id=key,
        depends=dep,
        status=status,
        owner="FLASH",
        scope="check",
        acceptance="verified",
        evidence=ev,
    )


def test_ready_and_review(tmp_path):
    (tmp_path / "proof").write_text("review")
    rows = [
        row("A", "", "DONE", "proof"),
        row("B", "A", "REVIEW", "proof"),
        row("D", "B"),
        row("C", "A"),
        row("E"),
    ]
    assert validate(rows, tmp_path) == ["C", "E"]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [row("A"), row("A")],
        [row("A", "A")],
        [row("A", "B"), row("B", "A")],
        [row("A", "X")],
        [row("A", "", "DONE")],
        [row("A", ev="/etc/passwd")],
        [row("A", ev="missing")],
        [row("A", ev="blank")],
        [row("A") | {"acceptance": " "}],
        [row("A") | {"owner": "other"}],
        [row("A") | {"status": "PASS"}],
    ],
)
def test_invalid(tmp_path, rows):
    (tmp_path / "blank").touch()
    with pytest.raises(ValueError):
        validate(rows, tmp_path)


@pytest.mark.parametrize("status", ["ACTIVE", "REVIEW", "DONE"])
def test_cannot_skip(tmp_path, status):
    (tmp_path / "proof").write_text("exists")
    with pytest.raises(ValueError):
        validate([row("A"), row("B", "A", status, "proof")], tmp_path)


def test_escape(tmp_path):
    d = tmp_path / "root"
    d.mkdir()
    (tmp_path / "outside").write_text("outside")
    (d / "alias").symlink_to(tmp_path / "outside")
    for p in ["alias", "../outside"]:
        with pytest.raises(ValueError):
            validate([row("A", ev=p)], d)


def test_board():
    check()


def test_source_lock_does_not_establish_verified_build():
    tasks = [row("P0.4", status="DONE"), row("P1.1", status="TODO")]
    upstream = assets()
    with pytest.raises(ValueError, match="EXT-01"):
        check_dependencies(tasks, upstream)
    for a in upstream[:3]:
        a.update(
            verification="PINNED", revision="a" * 40, license="MIT", toolchain="py"
        )
    check_dependencies(tasks, upstream)
    tasks[1]["status"] = "DONE"
    with pytest.raises(ValueError, match="P1.1"):
        check_dependencies(tasks, upstream)
    for a in upstream[:3]:
        a.update(verification="VERIFIED", build="PASS", tests="PASS")
    validate_assets(upstream)
    check_dependencies(tasks, upstream)


def assets():
    return [
        dict(
            id=f"EXT-{i:02d}",
            name="n",
            priority="P1",
            mode="ADAPT",
            scope="s",
            source="https://example.com/x",
            verification="CANDIDATE",
            revision="-",
            license="-",
            toolchain="-",
            build="NOT_RUN",
            tests="NOT_RUN",
        )
        for i in range(1, 22)
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"extra": "x"},
        {"name": ""},
        {"id": "EXT-02"},
        {"source": "http://example.com"},
        {"verification": "PINNED"},
        {"verification": "VERIFIED"},
        {"revision": "main"},
        {"tests": "unknown"},
    ],
)
def test_bad_asset(change):
    rows = assets()
    rows[0].update(change)
    with pytest.raises(ValueError):
        validate_assets(rows)


def test_asset_coverage():
    rows = assets()
    validate_assets(rows)
    for bad in (rows[:-1], rows + [rows[0] | {"id": "EXT-22"}]):
        with pytest.raises(ValueError):
            validate_assets(bad)


@pytest.mark.parametrize("task,asset", [
    ("P2.1","EXT-07"),("P2.4","EXT-11"),("P2.4","EXT-12"),("P2.5","EXT-13")
])
def test_p2_implementation_requires_replay(task,asset):
    rows = assets()
    for record in rows:
        record["verification"] = "PINNED" if record["id"] == asset else "VERIFIED"
    with pytest.raises(ValueError,match=asset):
        check_dependencies([row(task,status="DONE")], rows)


def test_build_before_verification():
    rows = assets()
    rows[0].update(
        verification="VERIFIED",
        revision="a" * 40,
        license="MIT",
        toolchain="py",
        build="PASS",
        tests="PASS",
    )
    validate_assets(rows)
    for change in (
        {"build": "FAIL"},
        {"tests": "NOT_RUN"},
        {"license": "-"},
        {"toolchain": "-"},
    ):
        with pytest.raises(ValueError):
            validate_assets([rows[0] | change, *rows[1:]])
