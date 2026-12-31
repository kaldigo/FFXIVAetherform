import numpy as np


def exposed(z, b):
    import scoring

    a = scoring.audit
    t = z["t"][z["active"]]
    A = z["x"][t]
    B = b["x"][b["t"]]
    hits = a.c.contacts(A, B)[1]
    sites = hits[hits[:, 1] >= len(A), 4:7]
    if not len(sites):
        return np.empty(0, int)
    raw = a.render(A, B, sites, 0.5)
    pixels = np.c_[np.zeros(len(raw)), raw]
    pixels = pixels[a.mask(pixels)]
    found = []
    for view in np.unique(pixels[:, 1]):
        p = pixels[pixels[:, 1] == view]
        found.extend(p[a.patches(p, 0.5) >= 25, 4].astype(int))
    return np.unique(t[found])


def anchors(g, pin, touched):
    # pin indexes the sample table. Never reinterpret it as a cut vertex.
    sample, sw = g["sample"][pin], g["sw"][pin]
    rows = np.flatnonzero((sw > 1.0e-8).sum(1) == 1)
    v = sample[rows, sw[rows].argmax(1)]
    _, alias = np.unique(g["x"].round(6), axis=0, return_inverse=True)
    alias = alias.ravel()
    return np.unique(v[np.isin(alias[v], alias[touched])])


def try_arc(g, r, pin, data, old, *, touched=None, rounds=1, span=7.0, margin=-0.45):
    from early_sheet import sewn_edges
    from material_policy import conditions, feasible
    from unbend import matrices

    b = data["b"]
    indices = anchors(g, pin, exposed(g, b) if touched is None else touched)
    if len(indices) < 2:
        return
    extra = {} if touched is None else dict(span=span, margin=margin)
    trial, vertices = sewn_edges(g, indices, b, r, data.get("skinPatch"), 0.1, rounds=rounds, **extra)
    if trial is g:
        return
    # An original interior sample on a split triangle would now refer
    # to an unsupported triangle. Reject rather than extrapolate its UV.
    multi = (g["sw"] > 1.0e-8).sum(1) > 1
    if multi.any():
        before = g["sample"][multi]
        incident = trial["t"][(trial["t"] >= len(g["x"])).any(1)]
        changed = np.isin(before, incident).sum(1) >= 2
        kept = {tuple(t) for t in np.sort(trial["t"], 1)} if changed.any() else set()
        for ids, weight in zip(before[changed], g["sw"][multi][changed]):
            used = ids[weight > 1.0e-8]
            if len(used) == 3:
                if tuple(sorted(used)) not in kept:
                    return
            elif not np.any(np.isin(trial["t"], used).sum(1) == len(used)):
                return
    extra = np.arange(len(g["sample"]), len(trial["sample"]))
    if not np.array_equal(vertices[len(indices) :], trial["sample"][extra, 0]):
        return
    locks = np.r_[pin, extra]
    new = conditions(trial, r, locks, b)
    if new[0][0] + 0.001 >= old[0][0] or not feasible(old, new):
        return
    if matrices(trial, r, locks)[6].any():
        return
    return trial, locks, new
