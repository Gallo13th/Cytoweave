import pytest
from cytoweave.evidence import families, publication_status


def test_merge_order():
    r = [
        {"id": "b", "sha256": "H", "parents": ["c"]},
        {"id": "c", "study": "s"},
        {"id": "a", "study": "s"},
        {"id": "d", "sha256": "h"},
        {"id": "e", "cohort": "s"},
    ]
    assert families(r) == {"a": "a", "b": "a", "c": "a", "d": "a", "e": "e"}
    assert families(list(reversed(r))) == families(r)


def test_empty_and_bad():
    assert families(
        [
            {"id": "a", "sha256": None, "study": " "},
            {"id": "b", "sha256": "", "study": None},
        ]
    ) == {"a": "a", "b": "b"}
    for rows in [
        [{"id": "a"}, {"id": "a"}],
        [{"id": "a", "parents": ["x"]}],
        [{"id": "a", "parents": ["a"]}],
        [{"id": "a", "parents": ["b"]}, {"id": "b", "parents": ["a"]}],
        [{"id": "a", "study": 42}],
    ]:
        with pytest.raises(ValueError):
            families(rows)


@pytest.mark.parametrize(
    "notice,status",
    [
        ("Retraction in", "hold"),
        ("Expression of concern", "hold"),
        ("Erratum in", "review"),
        ("Preprint in", "no_flag_found"),
    ],
)
def test_notices(notice, status):
    assert publication_status({}) == "unknown"
    assert (
        publication_status(
            dict(
                id="1",
                pubTypeList={"pubType": ["Journal Article"]},
                commentCorrectionList={"commentCorrection": [{"type": notice}]},
            )
        )
        == status
    )


def test_rejected_identity_and_publication_gate():
    import pandas as pd
    from tools.analysis.k562_evidence import unique_axis, screen

    a, b = unique_axis(
        pd.DataFrame({"gene": ["a", "b", "a", None], "x": [0, 0, 3, 4]}), "gene"
    )
    assert list(a.index) == ["b"] and a.x.iloc[0] == 0 and len(b) == 3
    pins = pd.DataFrame(
        dict(study=["ref", "s"], role=["literature", "RPF"], family=["a", "b"])
    )
    papers = pd.DataFrame(dict(pmid=["ref", "s"], status=["hold", "no_flag_found"]))
    assert screen(pins, papers).admission.tolist() == ["hold", "descriptive"]
    for status in ["unknown", "hold", "review"]:
        papers.loc[1, "status"] = status
        with pytest.raises(ValueError):
            screen(pins, papers)


def test_protein_predictions_do_not_use_holdout_labels():
    import pandas as pd
    import numpy as np
    from tools.analysis.k562_evidence import protein_holdout

    rng = np.random.default_rng(23)
    x = pd.DataFrame(
        np.exp(rng.normal(size=(80, 4))), columns=["A_RNA", "A_RPF", "B_RNA", "B_RPF"]
    )
    x["glycolysis"] = x.index < 10
    x["gene"] = x["symbol"] = x.index.astype(str)
    x["protein_intensity"] = rng.normal(size=len(x))
    a, _ = protein_holdout(x)
    x.loc[x.glycolysis, "protein_intensity"] += 1000
    b, _ = protein_holdout(x)
    np.testing.assert_allclose(a.iloc[:, 3:], b.iloc[:, 3:])
    x["B_RPF"] *= 100
    d, _ = protein_holdout(x)
    np.testing.assert_allclose(a.iloc[:, 3:], d.iloc[:, 3:], atol=1e-10)
