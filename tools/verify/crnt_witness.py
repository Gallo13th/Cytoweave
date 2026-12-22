"""Sufficient conditions on positive, autonomous deterministic mass-action systems."""

from math import gcd
from tools.verify.check_crnt_probe import validate_network


def witness(net, objective):
    validate_network(net)
    n = net["numSpecies"]
    rs = net["reactions"]
    m = len(rs)
    S = [[rs[r]["target"][i] - rs[r]["source"][i] for r in range(m)] for i in range(n)]
    if objective == "oscillation":
        for i, row in enumerate(S):
            nz = [v for v in row if v]
            if nz and (all(v > 0 for v in nz) or all(v < 0 for v in nz)):
                return {
                    "kind": "oscillation",
                    "species": i,
                    "sign": 1 if nz[0] > 0 else -1,
                    "row": row,
                }
        return None
    if objective == "homeostasis":
        for i, row in enumerate(S):
            nz = [(r, v) for r, v in enumerate(row) if v]
            if len(nz) != 2:
                continue
            (r1, a), (r2, b) = nz
            if a * b >= 0:
                continue
            pos, neg = (r1, r2) if a > 0 else (r2, r1)
            A, B = S[i][pos], -S[i][neg]
            d = [rs[pos]["source"][k] - rs[neg]["source"][k] for k in range(n)]
            nd = [(k, v) for k, v in enumerate(d) if v]
            if len(nd) != 1 or abs(nd[0][1]) != 1:
                continue
            j, delta = nd[0]
            if delta == 1:
                num, den, p, q = neg, pos, B, A
            else:
                num, den, p, q = pos, neg, A, B
            g = gcd(p, q)
            p //= g
            q //= g
            return {
                "kind": "homeostasis",
                "balance_row": i,
                "species": j,
                "k_num_reaction": num,
                "k_den_reaction": den,
                "coefficient": [p, q],
            }
        return None
    return None


def refine(crn, result, verdict):
    """Only narrow the objective under Gym's structural mass-action semantics."""
    from dataclasses import replace

    if (
        verdict.verdict != "inconclusive"
        or result.status not in {"verified", "falsified"}
        or result.formal.analysis_version != 19
        or result.formal.crnt_lean_commit != "7386777488a41efd92e6abc2bccf889fb611660e"
    ):
        return verdict
    net = crn.to_network_data()
    w = witness(net, verdict.objective)
    if w is None:
        return verdict
    if w["kind"] == "oscillation":
        reason = f"Under autonomous positive mass action, species {w['species']} has signed stoichiometric row {w['row']}. Its derivative is strictly one-signed on the positive orthant, excluding positive periodic solutions."
        return replace(verdict, verdict="excluded", reason=reason)
    if not (
        result.value("has_acr_species") is True
        and result.value("deficiency_one") is True
    ):
        return verdict
    num, den = w["coefficient"]
    reason = (
        f"Under autonomous positive mass action, balance row {w['balance_row']} implies "
        f"x[{w['species']}] = {num}*k[{w['k_num_reaction']}]/({den}*k[{w['k_den_reaction']}]) "
        "at every positive steady state. Existence and convergence are not asserted."
    )
    return replace(verdict, verdict="guaranteed", reason=reason)
