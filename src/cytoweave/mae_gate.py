"""Select only from validation scores, relative to fixed public anchors."""
import math
import numpy as np


def select(rows, cap, des_anchor, pds_anchor):
    def valid(x):
        return isinstance(x, (int,float)) and not isinstance(x,bool) and math.isfinite(x)

    if not isinstance(rows,list) or not rows:
        raise ValueError("empty candidates")
    if (not all(valid(x) for x in (cap,des_anchor,pds_anchor)) or cap < 0
            or not 0 < des_anchor <= 1 or not 0 < pds_anchor <= 1):
        raise ValueError("invalid cap or anchors")
    seen = set()
    eligible = []
    for row in rows:
        if not isinstance(row,dict) or not {"name","des","pds","mae"} <= row.keys():
            raise ValueError("row")
        name, des, pds, mae = (row[k] for k in ("name","des","pds","mae"))
        if not isinstance(name,str) or not name or name in seen:
            raise ValueError("name")
        if not all(valid(x) and x>=0 for x in (des,pds,mae)) or max(des,pds)>1:
            raise ValueError("score")
        seen.add(name)
        if mae <= cap:
            eligible.append((-min(des/des_anchor,pds/pds_anchor),mae,name,row))
    return min(eligible)[3] if eligible else None


def project(template, ranks, mu, base, uniform):
    """Mean-constrained empirical log profiles with adaptive zero mass."""
    n = len(template)
    p = (template > 0).mean(0)
    ratio = mu / np.maximum(base, 1e-9)
    target = np.clip(p*ratio, 0, 1)
    k = np.minimum(n, np.maximum(np.ceil(n*mu/4), np.floor(n*target+uniform)))
    active = ranks < k
    values = np.where(active, np.where(template>0, template, np.log(2)), 0.)
    out = values * (mu / np.maximum(values.mean(0),1e-12))
    if not np.isfinite(out).all() or out.max()>15 or not np.allclose(out.mean(0),mu,atol=1e-7):
        raise ValueError("invalid projected profile")
    return out.astype("float32")
