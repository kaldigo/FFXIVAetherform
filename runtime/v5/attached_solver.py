import json
import numpy as np
from scipy.spatial import cKDTree

norm = lambda a: np.linalg.norm(a, axis=-1)


def response_points(h, p, ids, T, parent, B):
    """Evaluate learned lengths at source material addresses, before the race transform."""
    corners = B @ h["x"][h["t"][parent]]
    alias = ids[T].ravel()
    count = np.bincount(alias, minlength=len(p))
    coords = corners.reshape(-1, 3)
    centres = np.column_stack([np.bincount(alias, weights=a, minlength=len(p)) for a in coords.T])
    return np.where(count[:, None] > 0, centres / count[:, None].clip(1), p)


def panel_mix(below_upper, below_middle):
    # The analysed falloffs are cumulative, not a single bone coordinate.
    # A broad transition can have support in all three bands at once.
    tail = np.minimum(below_upper, below_middle)
    return (1.0 - below_upper, below_upper - tail, tail)


def generate(h, skin, rig, frozen, f, mode, join=None, scale=0.18, *, material_frame=False):
    tree = cKDTree(skin["p"])
    X, T, U, parent, B = [frozen[k] for k in ("x", "t", "uv", "parent", "bary")]
    # Coincident UV aliases always share one solve.
    p, ids = np.unique(X.round(4), axis=0, return_inverse=True)
    ids = ids.ravel()
    # Fields fitted by movement_analysis.response are expressed in source
    # millimetres. Keep anatomy queries and actual joint locations in AF space.
    material = response_points(h, p, ids, T, parent, B) if material_frame else p
    sy = material[:, 1]
    sx = material[:, 0]
    names = list(skin["names"])
    sk = [k for k in rig["names"] if k.startswith("j_sk_")]
    names += sk
    J = dict(zip(rig["names"], rig["pivots"]))
    A = np.zeros((len(p), 4))
    np.add.at(A, (ids[T].ravel(), h["kind"][parent].repeat(3)), 1)
    A /= np.maximum(1, A.sum(1, keepdims=True))
    d, idx = tree.query(p, k=12)
    kernel = np.exp(-(((d - d[:, :1]) / (6 + 6 * A[:, 3:4])) ** 2))
    kernel /= kernel.sum(1, keepdims=True)
    W = np.zeros((len(p), len(names)))
    W[:, : len(skin["names"])] = np.einsum("ij,ijk->ik", kernel, skin["w"][idx])
    S = np.zeros((len(p), 7))
    np.add.at(S, (ids[T].ravel(), h["support"][parent].repeat(3)), 1)
    S /= np.maximum(1, S.sum(1, keepdims=True))
    # Search only anatomically plausible stock skin for each support.
    stock = skin["w"]
    points = skin["p"]
    L = stock.shape[1]
    arm = stock[:, [k.startswith(("j_ude", "n_h", "j_te", "j_sako")) for k in skin["names"]]].sum(1)
    neck = stock[:, names.index("j_kubi")]
    leg = stock[:, [k.startswith("j_asi") for k in skin["names"]]].sum(1)
    base = W.copy()
    W *= 0
    for family, mask in enumerate(
        [(arm < 0.45) & (neck < 0.5) & (leg < 0.55), arm > 0.45, neck > 0.4, leg > 0.5]
    ):
        ids0 = np.flatnonzero(S[:, family] > 0)
        dt, ix = cKDTree(points[mask]).query(p[ids0], k=10)
        coef = np.exp(-(((dt - dt[:, :1]) / 5) ** 2))
        coef /= coef.sum(1, keepdims=True)
        W[ids0, :L] += S[ids0, family, None] * np.einsum("ij,ijk->ik", coef, stock[mask][ix])
    W += base * (1 - S[:, :4].sum(1, keepdims=True))
    pelvis = names.index("j_kosi")
    # Skirt supports follow the angular sectors of the six chains.
    angle = np.arctan2(p[:, 0], p[:, 2])
    y = p[:, 1]
    chains = []
    sectors = []
    for name in sk:
        if "_a_" not in name:
            continue
        chain = [name.replace("_a_", f"_{k}_") for k in "abc"]
        chains.append(chain)
        pos = J[name]
        sectors.append(np.arctan2(pos[0], pos[2]))
    dist = np.abs(np.angle(np.exp(1j * (angle[:, None] - sectors))))
    order = np.argsort(dist, axis=1)
    prob = np.zeros_like(dist)
    for j in (0, 1):
        prob[np.arange(len(p)), order[:, j]] = dist[np.arange(len(p)), order[:, 1 - j]]
    prob /= prob.sum(1, keepdims=True)
    # Allow wide panels to move bilaterally near their midline.
    guided = np.zeros_like(prob)
    for j, chain in enumerate(chains):
        k = chain[0].split("_")[2]
        side = 1 if chain[0].endswith("_l") else -1
        width = np.maximum(abs(p[:, 2]) * 0.85, 85) if k != "s" else 50
        guided[:, j] = S[:, {"f": 4, "s": 5, "b": 6}[k]] * np.clip(0.5 + 0.5 * side * p[:, 0] / width, 0, 1)
    enable = guided.sum(1) > 0
    prob[enable] = 0.8 * prob[enable] + 0.2 * guided[enable] / guided[enable].sum(1, keepdims=True)

    def curve(a, params):
        c, width = params
        z = np.clip(0.5 + (a - c) / width, 0, 1)
        return z * z * (3 - 2 * z)

    if material_frame in ("sectors", "lower", "cumulative") and f.get("sectors"):
        # Regenerate angular sharing between panel families. Keep the analysed
        # centreline widths below, and use rig directions where no band is known.
        band = np.asarray(f["sectors"]).T
        a = np.degrees(np.arctan2(abs(sx), material[:, 2]))

        def step(i):
            t = np.clip(
                0.5 + (a - np.interp(sy, band[0], band[i])) / np.interp(sy, band[0], band[i + 1]), 0.0, 1.0
            )
            return t * t * (3.0 - 2.0 * t)

        side = step(1)
        rear = np.minimum(side, step(3))
        pooled = np.zeros_like(prob)
        for k, mass in zip("fsb", (1.0 - side, side - rear, rear)):
            lr = [next(j for j, c in enumerate(chains) if c[0] == "j_sk_" + k + "_a_" + s) for s in "lr"]
            share = np.clip(0.5 + sx / 100.0, 0.0, 1.0)
            pooled[:, lr] = mass[:, None] * np.column_stack((share, 1.0 - share))
        fade = np.clip(1.0 - np.maximum(band[0, 0] - sy, sy - band[0, -1]) / 170.0, 0.0, 1.0)
        if material_frame in ("lower", "cumulative"):
            # The angular field describes the free part of the panel. Keep the
            # upper transition tied to the actual pelvis and skirt pivots.
            hip = J["j_asi_a_l"][1]
            knee = J["j_asi_b_l"][1]
            fade *= 1.0 - curve(y, ((0.69 * hip + 0.31 * knee), max(hip - knee, 1.0) * 0.46))
        prob += fade[:, None] * (pooled - prob)
    if "L" in mode:
        for k in "fsb":
            lr = [next(j for j, c in enumerate(chains) if c[0] == "j_sk_" + k + "_a_" + s) for s in "lr"]
            widths = f["panels"][k][1]
            if not any(widths):
                continue
            span = np.interp(sy, *zip(*[(a, b) for a, b in zip([275, 650, 940], widths) if b]))
            share = np.clip(0.5 + 0.5 * sx / span, 0, 1)
            both = prob[:, lr].sum(1)
            prob[:, lr] = np.column_stack([share, 1 - share]) * both[:, None]
    skirt = np.zeros_like(W)
    for j, chain in enumerate(chains):
        heights = np.array([J[k][1] for k in chain])
        depth = np.interp(-y, -heights + 60, [0, 1, 2])
        if "B" in mode:
            pars = f["panels"][chain[0].split("_")[2]][0]
            falls = [curve(-sy, v) if v else np.clip(depth - i, 0, 1) for i, v in enumerate(pars)]
            if material_frame == "cumulative":
                for key, mass in zip(chain, panel_mix(*falls)):
                    skirt[:, names.index(key)] += prob[:, j] * mass
                continue
            depth = falls[0] + np.minimum(*falls)
        for l, key in enumerate(chain):
            skirt[:, names.index(key)] += prob[:, j] * np.maximum(0, 1 - abs(depth - l))

    def ramp(z):
        z = np.clip(z, 0, 1)
        return z * z * (3 - 2 * z)

    drape = A[:, 1]
    support = ramp((J["j_kosi"][1] - y) / 130)
    if "P" in mode:
        if f["waist"]:
            support = curve(-sy, f["waist"])
        if f["neck"]:
            neck = names.index("j_kubi")
            spine = names.index("j_sebo_c")
            target = curve(sy, f["neck"]) * (W[:, neck] + W[:, spine])
            diff = (target - W[:, neck]) * ramp((100 - abs(sx)) / 40)
            W[:, neck] += diff
            W[:, spine] -= diff
        if all(f["hip"]) and mode not in ("PLBlocal", "PLBnoHip", "PLBconnected"):
            a = np.abs(sx)
            c = [curve(-sy, v) for v in f["hip"]]
            leg = c[0] + (c[1] - c[0]) * ramp((a - 32) / 58) + (c[2] - c[1]) * ramp((a - 90) / 57)
            lr = [names.index("j_asi_a_" + s) for s in "lr"]
            side = ramp(0.5 + sx / 60)
            target = leg * (W[:, lr].sum(1) + W[:, pelvis])
            W[:, pelvis] += W[:, lr].sum(1) - target
            W[:, lr] = target[:, None] * np.column_stack([side, 1 - side])
    if "B" in mode and all(f["trunk"]):
        ids0 = [pelvis] + [names.index("j_sebo_" + c) for c in "abc"]
        seq = np.minimum.accumulate(np.stack([curve(sy, h) for h in f["trunk"]]), axis=0)
        mix = np.column_stack([1 - seq[0], seq[0] - seq[1], seq[1] - seq[2], seq[2]])
        strength = (0.85 * ramp((sy - 995) / 70) * ramp((160 - abs(sx)) / 45))[:, None]
        W[:, ids0] += strength * (W[:, ids0].sum(1, keepdims=True) * mix - W[:, ids0])
    # Pin transition to pelvis rather than borrowing thigh weights.
    blend = np.minimum(1, drape * 2)
    W *= 1 - blend[:, None]
    W[:, pelvis] += blend * (1 - support)
    W += skirt * (blend * support)[:, None]
    for key, bone in json.loads(str(h["rigid"])).items():
        if bone not in names:
            continue
        k = np.unique(ids[T[h["island"][h["t"][parent, 0]] == int(key)]])
        W[k] = 0
        W[k, names.index(bone)] = 1
    from scipy.sparse import coo_matrix

    e = ids[T[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2)
    e = np.vstack([e, e[:, ::-1]])
    G = coo_matrix((1 / np.maximum(norm(p[e[:, 0]] - p[e[:, 1]]), 4), e.T), shape=(len(p), len(p))).tocsr()
    degree = np.array(G.sum(1))
    W += 0.35 * (G @ W - degree * W) / np.maximum(degree, 1e-8)
    # Anisotropic propagation across the welded cloth graph, anchored to the prior.
    if "P" in mode or "L" in mode:
        a, b = e.T
        delta = material[b] - material[a]
        length = np.maximum(norm(delta), 1.0)
        axial = (delta[:, 1] / length) ** 2
        reach = np.array(f["reach"])[np.intp(drape > 0.4)]
        cond = (axial * reach[a, 0] if "P" in mode else 0) + ((1 - axial) * reach[a, 1] if "L" in mode else 0)
        affinity = np.exp(-np.square(S[a] - S[b]).sum(1) * 2)
        graph = coo_matrix((affinity * cond / (120 * np.maximum(10, length)), e.T), shape=G.shape).tocsr()
        degree = np.array(graph.sum(1))
        if mode == "PLBconnected":
            # Keep independent skin motion below the waist where there is no drape.
            from scipy.sparse import diags
            from scipy.sparse.csgraph import connected_components

            count, labels = connected_components(G, directed=False)
            active = np.zeros(count)
            np.maximum.at(active, labels, ((y > J["j_kosi"][1] + 75) | (drape > 0)).astype(float))
            influence = active[labels]
            graph = diags(influence) @ graph @ diags(influence)
            degree = np.array(graph.sum(1))
        anchor = W.copy()
        for _ in range(3):
            W = (anchor + 1.4 * (graph @ W)) / (1 + 1.4 * degree)
    assert W.min() > -1e-8 and np.allclose(W.sum(1), 1)
    if join is not None:
        from skin_constraints import constrain

        W = constrain(W, p, ids, X, T, names, join, reach, S, scale)
    keep = np.argsort(-W, axis=1)[:, :8]
    rows = np.arange(len(p))[:, None]
    v = W[rows, keep]
    v *= 255 / v.sum(1, keepdims=True)
    q = np.floor(v)
    rank = np.argsort(np.argsort(q - v, axis=1), axis=1)
    q += rank < (255 - q.sum(1, keepdims=True))
    W[:] = 0
    W[rows, keep] = q
    assert np.all(W.sum(1) == 255)
    return dict(
        x=X, t=T, uv=U, parent=parent, bary=B, w=W[ids].astype("u1"), names=names, group=h["group"][parent]
    )
