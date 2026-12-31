import numpy as np


def analyse(source):
    names = list(source["names"])
    classes = {}
    t = source["t"][source["active"]]
    if not len(t):
        return classes
    x = source["x"][t]
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    w = source["w"].astype(float)
    w /= w.sum(1, keepdims=True).clip(1.0e-8)
    for side in "lr":
        p = "j_te_" + side
        if p not in names:
            continue
        palm = w[:, names.index(p)][t].mean(1)
        wrist = "n_hte_" + side
        support = palm + w[:, names.index(wrist)][t].mean(1) if wrist in names else palm
        region = support > 0.5
        if not region.any():
            continue
        mass = area[region] * support[region]
        if mass.sum() < 1.0e-6:
            continue
        ratio = palm[region] / support[region]
        order = ratio.argsort()
        score = ratio[order[np.searchsorted(mass[order].cumsum(), mass.sum() * 0.90)]]
        if score > 0.25:
            classes[side] = "palm" if score > 0.68 else "hinged"
    return classes


def generate(z, pin, rig, classes):
    if not classes:
        return z
    from panel_support import ramp

    names = list(z["names"])
    pivots = dict(zip(rig["rigNames"], rig["bind"][:, :3, 3]))
    ids = z["sample"][pin][z["sw"][pin] > 1.0e-8]
    x = z["x"]
    _, alias = np.unique(x.round(6), axis=0, return_inverse=True)
    alias = alias.ravel()
    fixed = np.isin(alias, alias[ids])
    w = z["w"].copy()
    for side, kind in classes.items():
        palm = "j_te_" + side
        wrist = "n_hte_" + side
        finger = "j_naka_a_" + side
        if wrist not in names or palm not in names or finger not in pivots or palm not in pivots:
            continue
        h, j = names.index(wrist), names.index(palm)
        selected = np.flatnonzero((w[:, h] > 0) & ~fixed)
        if not len(selected):
            continue
        vec = pivots[finger] - pivots[palm]
        length2 = float(vec @ vec)
        if length2 < 1.0e-4:
            continue
        station = (x[selected] - pivots[palm]) @ vec / length2
        gain = 1.0 if kind == "palm" else 0.45
        add = np.rint(w[selected, h] * gain * ramp((station + 0.25) / 0.90)).astype(int)
        # Preserve the native eight-channel budget without truncating an
        # unrelated influence or dropping a partly supported rigid detail.
        full = (np.count_nonzero(w[selected], axis=1) >= 8) & (w[selected, j] == 0)
        add[full & (add < w[selected, h])] = 0
        w[selected, h] = w[selected, h] - add
        w[selected, j] = w[selected, j] + add
    return dict(z, w=w)
