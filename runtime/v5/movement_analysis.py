import numpy as np
import json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import least_squares

norm = lambda x: np.linalg.norm(x, axis=-1)


def classify_faces(m, W):
    t = m.t
    x = m.x
    skirt = np.array([b.startswith("j_sk_") for b in m.palette])
    drape = W[t].mean(1)[:, skirt].sum(1) > 0.18
    flex = np.ptp(W[t], axis=1).max(1)
    kind = np.select([drape, flex > 0.24, flex < 0.04], [1, 2, 3], 0).astype("u1")
    # Identify only whole welded islands attached to a single rigid joint.
    _, ids = np.unique(x.round(3), axis=0, return_inverse=True)
    ids = ids.ravel()
    ed = ids[t[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2)
    nc, ci = connected_components(
        coo_matrix((np.ones(len(ed)), ed.T), shape=(ids.max() + 1,) * 2), directed=False
    )
    island = ci[ids]
    rigid = {}
    for j in range(nc):
        w = W[island == j]
        if len(w) >= 6 and w.min(0).max() > 0.98:
            rigid[str(j)] = m.palette[w.min(0).argmax()]

    # Categorical support families, no magnitudes, joint indices or side coefficients.
    def family(k):
        if k.startswith("j_sk_"):
            return {"f": 4, "s": 5, "b": 6}[k.split("_")[2]]
        if k.startswith(("j_ude", "n_h", "j_te", "j_sako")):
            return 1
        if k == "j_kubi":
            return 2
        if k.startswith("j_asi"):
            return 3
        return 0

    fam = np.array([family(k) for k in m.palette])
    dist = W[t].mean(1) @ np.eye(7)[fam]
    support = dist.argmax(1)
    support[drape] = 4 + dist[drape, 4:].argmax(1)
    support[(dist[:, 1] > 0.28) & ~drape] = 1
    support[(dist[:, 2] > 0.25) & ~drape] = 2
    return dict(kind=kind, island=island, rigid=json.dumps(rigid), support=support)


def ramp(z):
    z = z.clip(0, 1)
    return z * z * (3 - 2 * z)


def panel_sectors(x, frontal, lateral, rear):
    # Identify where the free sheet changes carrier, independent of its
    # radius on the replacement body. Pool both sides and quantize angles.
    total = frontal + lateral + rear
    angle = np.degrees(np.arctan2(abs(x[:, 0]), x[:, 2]))
    bands = []
    for height in (420, 690, 860, 995):
        importance = total * np.maximum(0.0, 1.0 - abs(x[:, 1] - height) / 210.0)
        use = (importance > 0.04) & (np.hypot(x[:, 0], x[:, 2]) > 40.0)
        if use.sum() < 24:
            continue
        a = angle[use]
        w = np.sqrt(importance[use])

        def transition(mass, centre):
            target = mass[use] / total[use]
            if np.sum(target > 0.65) < 5 or np.sum(target < 0.35) < 5:
                return None

            def error(v):
                c, s = v
                return np.r_[w * (ramp((a - c) / s + 0.5) - target), 0.008 * (c - centre), 0.004 * (s - 70.0)]

            fit = least_squares(
                error,
                [centre, 70.0],
                bounds=([centre - 40.0, 15.0], [centre + 40.0, 160.0]),
                loss="soft_l1",
                f_scale=0.12,
            )
            return (np.round(fit.x / 5.0) * 5).astype(int).tolist()

        f = transition(lateral + rear, 50.0)
        r = transition(rear, 130.0)
        if f and r and r[0] > f[0] + 10:
            bands.append([height, *f, *r])
    return bands


def fit(z, response, mass, prior, width):
    use = (mass > 0.12) & (abs(z - prior) < 220)
    if use.sum() < 10 or mass[use].sum() < 3:
        return None

    def error(arg):
        c, w = arg
        return np.r_[
            (ramp((z[use] - c) / w + 0.5) - response[use]) * np.sqrt(mass[use]),
            0.002 * (c - prior),
            0.001 * (w - width),
        ]

    r = least_squares(
        error, [prior, width], bounds=([prior - 150, 35], [prior + 150, 380]), loss="soft_l1", f_scale=0.15
    )
    return (5 * np.round(r.x / 5)).astype(int).tolist()


def response(m, W):
    p = m.x
    u, y, z = p.T

    def group(*prefix):
        return W[:, [k.startswith(prefix) for k in m.palette]].sum(1)

    out = {}
    # Transition distances, pooled across source points, snapped to 5 mm
    f = group("j_sk_")
    out["sectors"] = panel_sectors(p, *[group("j_sk_" + s + "_") for s in "fsb"])
    out["waist"] = fit(-y, f, ((f > 0.015) & (y > 800)).astype(float), -980, 140)
    out["neck"] = fit(y, group("j_kubi"), (abs(u) < 85).astype(float), 1370, 100)
    out["hip"] = [
        fit(
            -y,
            group("j_asi"),
            ((abs(u) >= l) & (abs(u) < r) & (f < 0.01) & (y < 1030)).astype(float),
            -875,
            135,
        )
        for l, r in [(0, 65), (65, 115), (115, 190)]
    ]
    # Trunk flexion centres from cumulative lower to upper support changes
    sp = group("j_kosi", "j_sebo")
    out["trunk"] = [
        fit(y, group(*keys) / np.maximum(sp, 0.001), sp * (f < 0.05) * (abs(u) < 145), h0, 140)
        for keys, h0 in [(("j_sebo",), 1050), (("j_sebo_b", "j_sebo_c"), 1130), (("j_sebo_c",), 1240)]
    ]
    # Midline sharing widths in three vertical bands. No per-point coefficients.
    out["panels"] = {}
    for sector, y1, y2 in [("f", 710, 550), ("s", 875, 610), ("b", 900, 620)]:
        pref = "j_sk_" + sector + "_"
        mass = group(pref)
        den = np.maximum(mass, 0.001)
        trans = [
            fit(-y, group(*[pref + k for k in keys]) / den, mass, -c, 190)
            for keys, c in [("bc", y1), ("c", y2)]
        ]
        left = group(*[pref + k + "_l" for k in "abc"]) / den
        widths = []
        for lo, hi in [(0, 500), (500, 800), (800, 1100)]:
            mask = (y >= lo) & (y < hi) & (mass > 0.2)
            if mask.sum() < 12:
                widths.append(None)
                continue
            vals = np.arange(20, 405, 5)
            loss = (
                (np.clip(0.5 + 0.5 * u[mask, None] / vals, 0, 1) - left[mask, None]) ** 2 * mass[mask, None]
            ).sum(0)
            widths.append(int(vals[loss.argmin()]))
        out["panels"][sector] = [trans, widths]
    # How quickly directional change builds along a connected surface
    a, b = np.unique(np.sort(m.t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0).T
    length = norm(p[a] - p[b])
    change = norm(W[a] - W[b])
    direction = abs(p[a, 1] - p[b, 1]) / np.maximum(length, 0.001)
    out["reach"] = []
    for flag in (f < 0.1, f >= 0.1):
        ds = []
        for side in (direction > 0.6, direction <= 0.6):
            take = side & flag[a] & flag[b] & (length > 4) & (change > 0.025)
            ds.append(
                int(np.clip(np.median(length[take] / change[take]) // 10 * 10, 30, 240))
                if take.sum() > 5
                else 100
            )
        out["reach"].append(ds)
    return out
