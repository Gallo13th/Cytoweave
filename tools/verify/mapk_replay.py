from pathlib import Path
import hashlib
import json
import sys
import libsbml
import numpy as np
from scipy.integrate import solve_ivp

SHA256 = "906964e07ffd570ad94a03c1222e230b54b913cd536b008392bfb6155930a966"
SPECIES = ["MKKK", "MKKK_P", "MKK", "MKK_P", "MKK_PP", "MAPK", "MAPK_P", "MAPK_PP"]


def replay(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("SBML sha256 mismatch")
    document = libsbml.readSBML(str(path))
    m = document.getModel()
    sl = m.getListOfSpecies()
    if sl.size() != 8:
        raise RuntimeError("expected 8 species")
    sp = [sl.get(i) for i in range(8)]
    ids = [s.getId() for s in sp]
    if ids != SPECIES:
        raise RuntimeError("unexpected species order")
    x0 = np.array([float(s.getInitialConcentration()) for s in sp])
    idx = {sid: i for i, sid in enumerate(ids)}

    glob = {"uVol": 1.0}
    pl = m.getListOfParameters()
    for i in range(pl.size()):
        p = pl.get(i)
        glob[p.getId()] = float(p.getValue())
    cl = m.getListOfCompartments()
    for i in range(cl.size()):
        c = cl.get(i)
        glob[c.getId()] = float(c.getSize())

    rl = m.getListOfReactions()
    rd = {rl.get(i).getId(): rl.get(i) for i in range(rl.size())}
    rx = [rd["J%d" % i] for i in range(10)]
    locs = []
    for r in rx:
        kl = r.getKineticLaw()
        lp = kl.getListOfParameters()
        locs.append(
            {lp.get(i).getId(): float(lp.get(i).getValue()) for i in range(lp.size())}
        )
    Q = {}
    for d in locs:
        Q.update(d)

    def params(n, loc, g):
        t = n.getType()
        ch = [params(n.getChild(i), loc, g) for i in range(n.getNumChildren())]
        if t == libsbml.AST_INTEGER:
            v = float(n.getInteger())
            return lambda x, v=v: v
        if t == libsbml.AST_REAL:
            v = float(n.getReal())
            return lambda x, v=v: v
        if t == libsbml.AST_NAME:
            nm = n.getName()
            if nm in idx:
                j = idx[nm]
                return lambda x, j=j: x[j]
            if nm in loc:
                v = loc[nm]
                return lambda x, v=v: v
            if nm in g:
                v = g[nm]
                return lambda x, v=v: v
            raise KeyError(nm)
        if t == libsbml.AST_TIMES:
            return lambda x, ch=ch: float(np.prod([f(x) for f in ch]))
        if t == libsbml.AST_PLUS:
            return lambda x, ch=ch: sum(f(x) for f in ch)
        if t == libsbml.AST_DIVIDE:
            return lambda x, ch=ch: ch[0](x) / ch[1](x)
        if t == libsbml.AST_POWER or (
            hasattr(libsbml, "AST_FUNCTION_POWER") and t == libsbml.AST_FUNCTION_POWER
        ):
            return lambda x, ch=ch: ch[0](x) ** ch[1](x)
        raise RuntimeError("unsupported AST type %s" % t)

    N = np.zeros((8, 10))
    F = []
    for r, reaction in enumerate(rx):
        for i in range(reaction.getNumReactants()):
            sr = reaction.getReactant(i)
            N[idx[sr.getSpecies()], r] -= float(sr.getStoichiometry())
        for i in range(reaction.getNumProducts()):
            sr = reaction.getProduct(i)
            N[idx[sr.getSpecies()], r] += float(sr.getStoichiometry())
        F.append(params(reaction.getKineticLaw().getMath(), locs[r], glob))

    def ast_rhs(t, x):
        return N.dot(np.array([F[i](x) for i in range(10)]))

    hand_rhs = reference_rhs(Q)

    tt = np.linspace(0.0, 100.0, 101)
    opts = dict(t_eval=tt, rtol=1e-9, atol=1e-10)
    sa = solve_ivp(ast_rhs, (0.0, 100.0), x0, method="DOP853", **opts)
    sh = solve_ivp(hand_rhs, (0.0, 100.0), x0, method="Radau", **opts)
    if not sa.success or not sh.success:
        raise RuntimeError("integration failed")
    ya, yh = sa.y.T, sh.y.T

    max_diff = float(np.max(np.abs(ya - yh)))

    def pools(y):
        return np.column_stack(
            (
                y[:, 0] + y[:, 1],
                y[:, 2] + y[:, 3] + y[:, 4],
                y[:, 5] + y[:, 6] + y[:, 7],
            )
        )

    c0 = pools(x0[None, :])[0]
    da = np.max(np.abs(pools(ya) - c0), axis=0)
    dh = np.max(np.abs(pools(yh) - c0), axis=0)
    dc = np.maximum(da, dh)

    if not np.isfinite([ya, yh]).all() or max_diff > 1e-4 or float(np.max(dc)) > 1e-4:
        raise RuntimeError("replay error exceeds 1e-4")

    return {
        "ids": ids,
        "local_parameters": locs,
        "stoichiometry": N.tolist(),
        "time": tt.tolist(),
        "AST_trajectory": ya.tolist(),
        "hand_trajectory": yh.tolist(),
        "raw_initial": x0.tolist(),
        "max_diff": max_diff,
        "conservation": [
            {"pool": "MKKK", "initial": float(c0[0]), "max_drift": float(dc[0])},
            {"pool": "MKK", "initial": float(c0[1]), "max_drift": float(dc[1])},
            {"pool": "MAPK", "initial": float(c0[2]), "max_drift": float(dc[2])},
        ],
        "endpoint": {"DOP853_AST_N": ya[-1].tolist(), "Radau_hand": yh[-1].tolist()},
    }


def reference_rhs(Q, feedback=1.0):
    """Fixed unit volume. Zero feedback removes only the inhibitory factor in J0."""
    if feedback not in (0.0, 1.0):
        raise ValueError("binary switch")
    uVol = 1.0

    def hand_flux(x):
        MKKK, MKKK_P, MKK, MKK_P, MKK_PP, MAPK, MAPK_P, MAPK_PP = x
        j0 = (
            uVol
            * Q["V1"]
            * MKKK
            / ((1.0 + feedback * (MAPK_PP / Q["Ki"]) ** Q["n"]) * (Q["K1"] + MKKK))
        )
        j1 = uVol * Q["V2"] * MKKK_P / (Q["KK2"] + MKKK_P)
        j2 = uVol * Q["k3"] * MKKK_P * MKK / (Q["KK3"] + MKK)
        j3 = uVol * Q["k4"] * MKKK_P * MKK_P / (Q["KK4"] + MKK_P)
        j4 = uVol * Q["V5"] * MKK_PP / (Q["KK5"] + MKK_PP)
        j5 = uVol * Q["V6"] * MKK_P / (Q["KK6"] + MKK_P)
        j6 = uVol * Q["k7"] * MKK_PP * MAPK / (Q["KK7"] + MAPK)
        j7 = uVol * Q["k8"] * MKK_PP * MAPK_P / (Q["KK8"] + MAPK_P)
        j8 = uVol * Q["V9"] * MAPK_PP / (Q["KK9"] + MAPK_PP)
        j9 = uVol * Q["V10"] * MAPK_P / (Q["KK10"] + MAPK_P)
        return np.array([j0, j1, j2, j3, j4, j5, j6, j7, j8, j9])

    def hand_rhs(t, x):
        j = hand_flux(x)
        u, v, w, y, z = j[0] - j[1], j[2] - j[5], j[3] - j[4], j[6] - j[9], j[7] - j[8]
        return np.array([-u, u, -v, v - w, w, -y, y - z, z])

    return hand_rhs


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1]), indent=2))
