# tests/test_channel_edit.py
import pytest
from cytoweave.specs import ModelSpec, ReactionSpec
from cytoweave.channel_edit import (
    Edit,
    AuditRecord,
    apply_edit,
    model_digest,
    replay,
)


def model():
    return ModelSpec(
        channels=(ReactionSpec("r", {"A": 1}, {"B": 1}, None),),
        channel_order=("r",),
        state_order=("A", "B"),
    )


def test_add_replace_delete_roundtrip_and_replay():
    m0 = model()
    r2 = ReactionSpec("r2", {"A": 1}, {"B": 1}, None)
    add = Edit("add", "r2", None, r2)
    m1 = apply_edit(m0, add)
    assert tuple(x.id for x in m1.channels) == ("r", "r2")
    assert m1.channel_order == ("r", "r2")

    rec = AuditRecord(model_digest(m0), model_digest(m1), add)
    assert replay(m0, rec) == m1

    rep_rs = ReactionSpec("r", {"A": 2}, {"B": 1}, None)
    rep = Edit("replace", "r", m0.channels[0], rep_rs)
    m2 = apply_edit(m1, rep)
    assert m2.channels[0] == rep_rs

    delete = Edit("delete", "r2", r2, None)
    m3 = apply_edit(m2, delete)
    assert tuple(x.id for x in m3.channels) == ("r",)


def test_rejections():
    m = model()
    r = m.channels[0]
    wrong = ReactionSpec("x", {"A": 1}, {"B": 1}, None)
    with pytest.raises(ValueError):
        Edit("add", "r", None, wrong)
    with pytest.raises(ValueError):
        Edit("replace", "r", r, r)
    with pytest.raises(ValueError):
        apply_edit(m, Edit("replace", "r", wrong, r))
    with pytest.raises(ValueError):
        apply_edit(
            m, Edit("add", "r", None, ReactionSpec("r", {"A": 1}, {"B": 1}, None))
        )

    bad = ReactionSpec("r", {"Z": 1}, {"B": 1}, None)
    with pytest.raises(ValueError):
        apply_edit(m, Edit("replace", "r", r, bad))


def test_nonexplicit_channel_and_digest():
    with pytest.raises(ValueError):
        model_digest(
            ModelSpec(
                channels=(ReactionSpec("r", {"A": 1}, {"B": 1}, None),),
                channel_order=(),
                state_order=("A", "B"),
            )
        )
    m = model()
    e = Edit("replace", "r", m.channels[0], ReactionSpec("r", {"A": 2}, {"B": 1}, None))
    c = apply_edit(m, e)
    with pytest.raises(ValueError):
        replay(m, AuditRecord("bad", model_digest(c), e))
