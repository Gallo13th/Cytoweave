import pytest
from cytoweave.specs import ModelSpec, ReactionSpec, EntitySpec
from cytoweave.crn_projection import project


def R(*args):
    return ReactionSpec(*args, rate_dag=None)


def mk(states, channels, reactions):
    return ModelSpec(
        state_order=tuple(states),
        channel_order=tuple(channels),
        channels=tuple(reactions),
    )


def test_birth_death_frozen_digests():
    p = project(
        mk(
            ("X",),
            ("birth", "death"),
            (
                R("birth", {}, {"X": 1}),
                R("death", {"X": 1}, {}),
            ),
        )
    )
    assert p.states == ("X",) and p.channels == ("birth", "death")
    assert p.sources == ((0,), (1,)) and p.targets == ((1,), (0,))
    assert p.net == ((1, -1),)
    assert isinstance(p.model_digest, str) and p.model_digest
    assert isinstance(p.structural_digest, str) and p.structural_digest
    assert p.network() == {
        "numSpecies": 1,
        "reactions": [
            {"source": [0], "target": [1]},
            {"source": [1], "target": [0]},
        ],
    }
    with pytest.raises(AttributeError):
        p.states = ()


def test_parallel_same_delta_distinct_complexes_and_reversible():
    p = project(
        mk(
            ("A", "B", "C"),
            ("r1", "r2"),
            (
                R("r1", {"A": 1, "B": 1}, {"A": 1, "C": 1}),
                R("r2", {"B": 1}, {"C": 1}),
            ),
        )
    )
    assert p.sources == ((1, 1, 0), (0, 1, 0))
    assert p.targets == ((1, 0, 1), (0, 0, 1))
    assert p.net == ((0, 0), (-1, -1), (1, 1))
    q = project(
        mk(
            ("A", "B"),
            ("f", "r"),
            (
                R("f", {"A": 1}, {"B": 1}),
                R("r", {"B": 1}, {"A": 1}),
            ),
        )
    )
    assert q.sources == ((1, 0), (0, 1))
    assert q.targets == ((0, 1), (1, 0))
    assert q.net == ((-1, 1), (1, -1))


def test_four_pool_multiple_channels():
    p = project(
        mk(
            ("A", "B", "C", "D"),
            ("r1", "r2", "r3", "r4"),
            (
                R("r1", {"A": 1}, {"B": 1}),
                R("r2", {"B": 1}, {"C": 1}),
                R("r3", {"C": 1}, {"D": 1}),
                R("r4", {"D": 1}, {"A": 1}),
            ),
        )
    )
    assert p.net == (
        (-1, 0, 0, 1),
        (1, -1, 0, 0),
        (0, 1, -1, 0),
        (0, 0, 1, -1),
    )
    assert p.network()["numSpecies"] == 4
    assert p.network()["reactions"][0] == {
        "source": [1, 0, 0, 0],
        "target": [0, 1, 0, 0],
    }


def test_rename_invariance_of_network_only():
    a = project(
        mk(
            ("A", "B"),
            ("f", "r"),
            (
                R("f", {"A": 1}, {"B": 1}),
                R("r", {"B": 1}, {"A": 1}),
            ),
        )
    )
    b = project(
        mk(
            ("x", "y"),
            ("u", "v"),
            (
                R("u", {"x": 1}, {"y": 1}),
                R("v", {"y": 1}, {"x": 1}),
            ),
        )
    )
    assert a.network() == b.network()
    assert a.states != b.states and a.channels != b.channels


def test_rejects_malformed_coefficients_and_bad_orders():
    for coef in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            project(mk(("A",), ("r",), (R("r", {"A": coef}, {}),)))
    with pytest.raises(ValueError):
        project(mk(("A", "A"), ("r",), (R("r", {"A": 1}, {}),)))
    with pytest.raises(ValueError):
        project(mk(("A",), ("r", "r"), (R("r", {"A": 1}, {}),)))
    with pytest.raises(ValueError):
        project(mk(("A",), ("r",), (R("r", {"B": 1}, {}),)))


def test_transport_and_entity_scope():
    m = mk(("in", "out"), ("transport",), (R("transport", {"in": 1}, {"out": 1}),))
    p = project(
        m.updated(
            entities=(
                EntitySpec("in", "molecule", "A", "c"),
                EntitySpec("out", "molecule", "A", "e"),
            )
        )
    )
    assert p.species == (("in", "c"), ("out", "e"))
    assert p.structural_digest != project(m).structural_digest
    assert p.network() == project(m).network()


def test_stage_h_and_duplicate_channels():
    from cytoweave.stage_h_pathway import load_stage_h_structure, build_stage_h_model
    from cytoweave.reaction import state_change_matrix

    from pathlib import Path
    from cytoweave.stage_h_pathway import STAGE_H_FIXTURE_NAME
    s = load_stage_h_structure(Path(__file__).parent / "fixtures" / STAGE_H_FIXTURE_NAME)
    model = build_stage_h_model(s, s.overlay)
    p = project(model)
    assert p.net == tuple(map(tuple, state_change_matrix(model)))
    assert p.sources[3] == p.targets[4] == (0, 0, 0, 0)
    duplicate = project(
        mk(
            ("A", "B"),
            ("g", "f"),
            (R("f", {"A": 1}, {"B": 1}), R("g", {"A": 1}, {"B": 1})),
        )
    )
    assert duplicate.channels == ("g", "f") and duplicate.sources == ((1, 0), (1, 0))
