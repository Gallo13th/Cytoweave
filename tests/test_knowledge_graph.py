import pytest

from cytoweave.knowledge_graph import annotation, kgml, ontology


def test_closure_and_alternative():
    text = """format-version: 1.2
[Term]
id: GO:1
alt_id: GO:9
is_a: GO:2
relationship: regulates GO:4
[Term]
id: GO:2
relationship: part_of GO:3
[Term]
id: GO:3
[Term]
id: GO:4
[Term]
id: GO:5
is_obsolete: true
"""
    terms, ids, parents = ontology(text)
    assert ids["GO:9"] == "GO:1" and "GO:5" not in ids
    assert parents["GO:1"] == {"GO:2", "GO:3"}
    assert ("regulates", "GO:4") in terms["GO:1"]["edges"]
    for bad in ["GO:1", "GO:5", "GO:6"]:
        with pytest.raises(ValueError):
            ontology(text.replace("part_of GO:3", "part_of "+bad))


def test_negative_and_no_data():
    row = ["UniProtKB","A","X","involved_in","GO:9","ref","IEA"]+[""]*5+["taxon:9606"]+[""]*4
    parse = lambda: annotation("\t".join(row), {"GO:9":"GO:1"})
    assert parse()[0] == "GO:1"
    row[6] = "ND"
    assert parse() == "no_data"
    row[3] = "NOT|involved_in"
    assert parse() == "negative"


def test_native_kgml():
    xml = """<pathway name="path:test">
    <entry id="1" type="compound"/><entry id="2" type="compound"/>
    <entry id="3" type="gene" name="gene:a gene:b"/>
    <entry id="4" type="group"><component id="3"/></entry>
    <relation entry1="3" entry2="4"><subtype name="activation" value="a"/></relation>
    <reaction id="3" type="reversible"><substrate id="1"/><product id="2"/></reaction>
    </pathway>"""
    graph = kgml(xml)
    assert graph["entries"]["4"]["components"] == ["3"]
    assert graph["relations"][0]["subtypes"][0]["name"] == "activation"
    assert graph["reactions"][0]["type"] == "reversible"
    for attr in ['component id="3"', 'entry2="4"', 'product id="2"']:
        with pytest.raises(ValueError):
            kgml(xml.replace(attr, attr[:-2]+'9"'))


def test_incidence_scoring():
    pd = pytest.importorskip("pandas")
    from tools.analysis.knowledge_scores import summarize
    x = pd.DataFrame([dict(cell="A", donor=i, gene=g, actual=v, pooled=0, typed=1,
                           shrink=0, zero=0) for i in range(5) for g,v in [("x",1),("y",3)]])
    members = pd.DataFrame(dict(group=["a","a","a","b"], id=["x","x","y","z"]))
    out = summarize(x, members, ["a","b"])
    assert out.measured.tolist() == [2,0]
    assert out.gain.iloc[0] == pytest.approx(3)
    assert out.wins.iloc[0] == 5 and pd.isna(out.gain.iloc[1])
