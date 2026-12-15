"""Offline GO structural closure and KGML map records. No inferred kinetic laws."""
from graphlib import TopologicalSorter
from xml.etree import ElementTree as ET


def ontology(text):
    """Parse GO basic. Return active terms, canonical IDs and strict ancestors."""
    terms, aliases = {}, {}
    for block in text.split("\n[Term]\n")[1:]:
        term = dict(edges=[], alt=[])
        for line in block.splitlines():
            if line.startswith("["):
                break
            key, _, value = line.partition(": ")
            if key in ("id", "name", "namespace", "is_obsolete"):
                term[key] = value
            elif key == "alt_id":
                term["alt"].append(value.split()[0])
            elif key == "is_a":
                term["edges"].append(("is_a", value.split()[0]))
            elif key == "relationship":
                kind, target, *_ = value.split()
                term["edges"].append((kind, target))
        if term.get("is_obsolete") == "true":
            continue
        tid = term["id"]
        for alias in [tid]+term["alt"]:
            if alias in aliases:
                raise ValueError("duplicate GO identifier")
            aliases[alias] = tid
        terms[tid] = term
    if not terms:
        raise ValueError("missing GO terms")
    parents = {}
    for tid, term in terms.items():
        if any(target not in aliases for _, target in term["edges"]):
            raise ValueError("dangling GO edge")
        parents[tid] = {aliases[node] for kind, node in term["edges"] if kind in ("is_a", "part_of")}
    ancestors = {}
    for tid in TopologicalSorter(parents).static_order():
        ancestors[tid] = parents[tid].union(*(ancestors[p] for p in parents[tid]))
    return terms, aliases, ancestors


def annotation(line, aliases):
    """Parse one GAF 2.2 row as a human positive annotation or exclusion reason."""
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) != 17:
        raise ValueError("expected GAF 2.2")
    if fields[12].split("|")[0] != "taxon:9606":
        return "taxon"
    if "NOT" in fields[3].split("|"):
        return "negative"
    if fields[6] == "ND":
        return "no_data"
    if fields[4] not in aliases:
        return "unresolved_term"
    return aliases[fields[4]], fields[0], fields[1], fields[3], fields[6]


def kgml(text):
    """Keep native entry IDs, grouped alternatives, subtypes and reaction sides."""
    root = ET.fromstring(text)
    if root.tag != "pathway" or not root.get("name"):
        raise ValueError("invalid pathway")
    entries, relations, reactions = {}, [], []
    for node in root.findall("entry"):
        key = node.attrib["id"]
        if key in entries:
            raise ValueError("duplicate entry")
        entries[key] = dict(node.attrib, components=[c.attrib["id"] for c in node.findall("component")])
    refs = {c for v in entries.values() for c in v["components"]}
    for node in root.findall("relation"):
        refs.update((node.attrib["entry1"], node.attrib["entry2"]))
        subs = [s.attrib for s in node.findall("subtype")]
        refs.update(s["value"] for s in subs if s["name"] == "compound")
        relations.append(dict(node.attrib, subtypes=subs))
    for node in root.findall("reaction"):
        refs.add(node.attrib["id"])
        sides = {tag:[dict(v.attrib, alternatives=[a.attrib for a in v.findall("alt")])
                      for v in node.findall(tag)] for tag in ("substrate", "product")}
        refs.update(v["id"] for side in sides.values() for v in side)
        reactions.append(dict(node.attrib, **sides))
    if not entries or refs-entries.keys():
        raise ValueError("empty map or unresolved KGML references")
    tuple(TopologicalSorter({k:v["components"] for k,v in entries.items()}).static_order())
    return dict(pathway=root.attrib, entries=entries, relations=relations, reactions=reactions)
