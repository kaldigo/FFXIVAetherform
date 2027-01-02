import numpy as np
from material_origin import bary
from unbend import normal
from unbend import unit
from unbend import dot
from unbend import length
from shell_fit import unique
from layer_pairs import groups
from make import addr


def rotate(delta, source, target):
    cross = np.cross(source, target)
    factor = 1.0 / np.maximum(1.0e-8, 1.0 + dot(source, target))
    return delta + np.cross(cross, delta) + factor[:, None] * np.cross(cross, np.cross(cross, delta))


def chart(x):
    return abs(np.linalg.det(x[:, 1:] - x[:, :1])) > 1.0e-12


def mix(w, x):
    return np.einsum("ij,ijk->ik", w, x)


def attempt(z, h, layer, source, child, links, kind="frame"):
    raw = h["t"]
    X = h["x"]
    UV = h["uv"]
    a, b, perm = (np.asarray(k) for k in zip(*links))
    if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        return
    if len(b) * 2 < np.count_nonzero(layer == child):
        return
    left = raw[a]
    right = np.take_along_axis(raw[b], perm, axis=1)
    if not np.all(chart(UV[left]) & chart(UV[right])):
        return
    # A texture seam can duplicate vertices, but cannot request two
    # different positions from the same geometric corner.
    pa = left.ravel()
    pb = right.ravel()
    for P, Q in [(pa, pb), (pb, pa)]:
        _, first, reverse = np.unique(X[P].round(5), axis=0, return_index=True, return_inverse=True)
        if length(X[Q] - X[Q[first[reverse.ravel()]]]).max() > 0.01:
            return
    parent = z["parent"][z["source"]]
    remove = np.isin(parent, b)
    chosen = np.isin(parent, a)
    if not z["active"][remove | chosen].all():
        return
    old = np.unique(z["t"][remove])
    pins = np.r_[z["skinPins"], z.get("slotPins", np.empty(0, int))]
    if np.intersect1d(old, z["sample"][pins][z["sw"][pins] > 1.0e-7]).size:
        return
    # The overlay cannot cross an authored seam. All its faces must be
    # subdivisions of the corresponding source triangles on both sides.
    index = np.full(len(raw), -1, int)
    index[a] = np.arange(len(a))
    s = index[parent[chosen]]
    if len(np.unique(s)) != len(a):
        return
    driver = z["t"][chosen]
    uv = z["uv"][driver]
    weight, ok = bary(uv.reshape(-1, 2), np.repeat(UV[left[s]], 3, axis=0))
    if not ok.all() or weight.min() < -1.0e-5:
        return
    weight = weight.clip(0.0, 1.0)
    weight /= weight.sum(1, keepdims=True)
    co = weight.reshape(-1, 3, 3)
    if not np.allclose(np.bincount(s, abs(np.linalg.det(co)), minlength=len(a)), 1.0, atol=1.0e-4):
        return
    new_uv = co @ UV[right[s]]
    if not chart(new_uv).all():
        return
    off = (co @ (X[right] - X[left])[s]).reshape(-1, 3)
    axis = unit(normal(X[left[s]])).repeat(3, axis=0)
    base = z["x"][driver].reshape(-1, 3)
    oriented = unit(normal(z["x"][driver])).repeat(3, axis=0)
    if (dot(oriented, axis) < 0.15).any():
        return
    # A rotated point is shared by the complete incident fan, including
    # chart copies. Texture coordinates stay independent.
    group, alias = unique(base.round(6))

    def mean(v):
        accum = np.zeros((len(group), 3))
        np.add.at(accum, alias, v)
        return accum / np.bincount(alias)[:, None]

    offset = mean(off)
    if length(offset[alias] - off).max() > 0.05:
        return
    if kind == "frame":
        offset = rotate(offset, unit(mean(axis)), unit(mean(oriented)))
    elif kind == "normal":
        offset = unit(mean(oriented)) * dot(offset, unit(mean(axis)))[:, None]
    elif kind != "parallel":
        raise ValueError(kind)
    x = base + offset[alias]
    uv = new_uv.reshape(-1, 2)
    w = z["w"][driver.ravel()]
    u, v = unique(np.c_[x.round(7), uv.round(10), w])
    nt = v.reshape(-1, 3) + len(z["x"])
    # Recover all authored and construction samples in the new UV cells.
    sample = z["sample"].copy()
    sw = z["sw"].copy()
    inside = np.isin(sample, old)
    rows = (inside & (sw > 1.0e-8)).any(1)
    if np.any(~inside[rows] & (sw[rows] > 1.0e-8)):
        return
    if rows.any():
        p = mix(sw[rows], z["uv"][sample[rows]])
        f, weights = addr(p, new_uv)
        if weights.min() < -1.0e-5:
            return
        weights = weights.clip(0.0, 1.0)
        weights /= weights.sum(1, keepdims=True)
        old_x = mix(sw[rows], z["x"][sample[rows]])
        delta = length(mix(weights, x.reshape(-1, 3, 3)[f]) - old_x)
        if delta.max() > 10.0:
            return
        sample[rows] = nt[f]
        sw[rows] = weights
    lineage = np.full(len(raw), -1, int)
    lineage[parent[remove]] = z["source"][remove]
    if (lineage[b[s]] < 0).any():
        return
    out = dict(
        z,
        t=np.vstack((z["t"][~remove], nt)),
        source=np.r_[z["source"][~remove], lineage[b[s]]],
        active=np.r_[z["active"][~remove], z["active"][chosen]],
        typ=np.r_[z["typ"][~remove], z["typ"][chosen]],
        sample=sample,
        sw=sw,
    )
    for k, values in [("x", x), ("w", w), ("uv", uv)]:
        out[k] = np.vstack((z[k], values[u]))
    if "waistDelta" in z:
        shift = z["waistDelta"]
        out["waistDelta"] = np.vstack((shift, shift[driver.ravel()[u]]))
    from edge_splice import splice

    out = splice(z, remove, out, nt)
    if out is None:
        return
    keep = np.union1d(out["t"], out["sample"])
    index = np.full(len(out["x"]), -1, int)
    index[keep] = np.arange(len(keep))
    for k in ("t", "sample"):
        out[k] = index[out[k]]
    for k in ("x", "w", "uv"):
        out[k] = out[k][keep]
    if "waistDelta" in out:
        out["waistDelta"] = out["waistDelta"][keep]
    return out, dict(
        driver=int(source),
        follower=int(child),
        authored=len(links),
        previous=int(remove.sum()),
        shared=len(nt),
        assigned=int(rows.sum()),
    )


def trials(z, h, r, kind="frame", body=None, check=None):
    comp, layer, pairs = groups(h, r)
    pin = np.r_[z["skinPins"], z.get("slotPins", np.empty(0, int))]
    fixed = np.bincount(comp[pin[pin < len(comp)]], minlength=comp.max() + 1)
    rows = []
    prior = None
    if body is not None:
        from material_policy import conditions, feasible
        from independent_repairs import material_pairs
    for (a, b, sign), links in pairs.items():
        if sign != 1 or len(links) < 2:
            continue
        if fixed[b] > 0 and fixed[a] == 0:
            a, b = b, a
            links = [(v, u, np.argsort(p)) for u, v, p in links]
        if fixed[b] or not fixed[a]:
            continue
        trial = attempt(z, h, layer, a, b, links, kind)
        if trial is not None:
            q, record = trial
            if body is not None:
                if prior is None:
                    prior = conditions(z, r, pin, body)
                test = conditions(q, r, pin, body)
                safe = feasible(prior, test)
                # A split UV boundary must also stay together when animated.
                if safe:
                    i, j = material_pairs(r)

                    def sample(g, indices):
                        return mix(g["sw"][indices], g["w"][g["sample"][indices]])

                    safe = bool(np.all(abs(sample(q, i) - sample(q, j)) <= 0.01))
                if check is not None:
                    check.append(
                        dict(
                            record,
                            previousScores=prior[0].tolist(),
                            currentScores=test[0].tolist(),
                            safe=safe,
                            seamDelta=float(np.max(test[1] - prior[1], initial=0)),
                        )
                    )
                if not safe or test[0][2] + 0.001 >= prior[0][2]:
                    continue
                prior = test
            z = q
            rows.append(record)
    return z, rows
