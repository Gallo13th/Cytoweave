"""Conservative provenance grouping and publication-screening utilities."""

from graphlib import TopologicalSorter, CycleError


def families(records):
    """Group shared source IDs, specimen IDs, hashes and explicit derivations.

    Components are a conservative split unit, not proof of independence.
    All IDs must be namespaced across studies by the caller.
    """
    ids = {}
    for r in records:
        if not isinstance(r, dict):
            raise ValueError("expected a provenance record")
        i = r.get("id")
        if not isinstance(i, str) or not i.strip() or i != i.strip() or i in ids:
            raise ValueError("invalid or duplicate record ID")
        ids[i] = r
    p = {i: i for i in ids}

    def find(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        p[max(a, b)] = min(a, b)

    graph = {}
    for i, r in ids.items():
        ps = r.get("parents", [])
        if not isinstance(ps, (list, tuple)):
            raise ValueError("expected list of parents")
        for q in ps:
            if not isinstance(q, str) or q not in ids:
                raise ValueError("missing parent")
            union(i, q)
        graph[i] = ps
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as e:
        raise ValueError("cyclic provenance") from e
    for field in ("sha256", "study", "cohort", "aliquot"):
        seen = {}
        for i, r in ids.items():
            v = r.get(field)
            if v is None:
                continue
            if not isinstance(v, str):
                raise ValueError("source identities must be strings")
            v = v.strip()
            if field == "sha256":
                v = v.lower()
            if v:
                union(i, seen.setdefault(v, i))
    return {i: find(i) for i in ids}


def publication_status(record):
    """Triage Europe PMC core metadata. No flag is never proof of validity."""
    if (
        not record
        or not record.get("id")
        or not record.get("pubTypeList", {}).get("pubType")
    ):
        return "unknown"
    tags = [
        *record["pubTypeList"]["pubType"],
        *(
            q.get("type", "")
            for q in record.get("commentCorrectionList", {}).get(
                "commentCorrection", []
            )
        ),
    ]
    tags = " ".join(tags).casefold()
    if "retract" in tags or "concern" in tags:
        return "hold"
    if any(k in tags for k in ("errat", "corrig", "correct", "republish")):
        return "review"
    return "no_flag_found"
