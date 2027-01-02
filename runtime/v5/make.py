from scipy.sparse.csgraph import connected_components
from scipy.spatial._ckdtree import cKDTree
from buildaf import dot
from buildaf import afmesh
from fit import pack
import time
from fit_edges import patch
from scipy.sparse._coo import coo_matrix
from buildaf import boundary
from layout import charts
import shapely as sh
from buildaf import cross
from collections import defaultdict
from shape_audit521 import norm
from build import normal
import v4_deformation as vd
from buildaf import tri2
from buildaf import project
from build import unit
from buildaf import addr
import numpy as np


def pieces(T, ids):
    e = T[ids][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    h = np.argsort(inv)
    a, b = (h[cnt[inv[h]] == 2].reshape(-1, 2) // 3).T
    num, labels = connected_components(
        coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ids),) * 2), directed=False
    )
    return [ids[labels == i] for i in range(num)]


def refill(pts, P, faces, typ, Z, A, limit=8.0):
    # A gap diagonal in the flattened chart can cut through a whole limb.
    # Detect a long, unsupported chord using the original material address.
    loose = faces[typ != 1]
    if not len(loose):
        return pts, P, faces, typ
    edge = np.unique(np.sort(loose[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    edge = edge[norm(P[edge[:, 0]] - P[edge[:, 1]]) > 20.0]
    if not len(edge):
        return pts, P, faces, typ
    f, b = addr(pts[edge].mean(1), Z)
    miss = norm(np.einsum("ij,ijk->ik", b, A[f]) - P[edge].mean(1))
    # Keep AF cells. In the uncovered part, use the authored edges instead
    # of triangulating a wide UV gap with no interior constraints. Node both
    # charts together so every crossing is cut on both sides.
    if miss.max() < limit:
        return pts, P, faces, typ
    keep = typ != 0
    if np.all(keep):
        return pts, P, faces, typ
    af = sh.polygons(pts[faces[keep]])
    domain = sh.coverage_union_all(sh.polygons(pts[faces]))
    gap = sh.coverage_union_all(sh.polygons(pts[faces[~keep]]))
    zu, zi = np.unique(Z.reshape(-1, 2), axis=0, return_inverse=True)
    qe, qn = np.unique(
        np.sort(zi.reshape(-1, 3)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_counts=True
    )
    segments = sh.intersection(sh.linestrings(zu[qe[qn == 2]]), gap)
    line = sh.unary_union(np.r_[sh.boundary(af), segments, sh.boundary(domain)], grid_size=1.0e-11)
    cells = sh.get_parts(sh.polygonize(sh.get_parts(line)))
    cells = cells[sh.contains(domain, sh.point_on_surface(cells))]
    # Drop the repeated closing point. The stride of the four-corner
    # ring is incompatible with the flat edit below. Otherwise reshape
    # silently writes into a temporary and a real UV join looks open.
    new = (
        sh.get_coordinates(sh.get_parts(sh.constrained_delaunay_triangles(cells)))
        .reshape(-1, 4, 2)[:, :3]
        .copy()
    )
    d, ix = cKDTree(pts).query(new.reshape(-1, 2))
    new.reshape(-1, 2)[d < 1.0e-9] = pts[ix[d < 1.0e-9]]
    new = new[abs(tri2(new)) > 1.0e-13]
    rev = tri2(new) * np.sign(tri2(Z).sum()) < 0
    new[rev] = new[rev, ::-1]
    u, rows = np.unique(new.reshape(-1, 2), axis=0, return_inverse=True)
    tri = rows.reshape(-1, 3)
    if len(boundary(tri)) != len(boundary(faces)):
        return pts, P, faces, typ
    if abs(abs(tri2(new)).sum() - abs(tri2(Z)).sum()) > 1.0e-8:
        return pts, P, faces, typ
    fi, bc = addr(u, Z)
    pos = np.einsum("ij,ijk->ik", bc, A[fi])
    d, ix = cKDTree(pts).query(u)
    pos[d < 1.0e-9] = P[ix[d < 1.0e-9]]
    tags = typ[addr(new.mean(1), pts[faces])[0]]
    return u, pos, tri, tags


def inlay(base, target, faces):
    """Back off only the projected corners that reduce oriented area."""
    reference = normal(base[faces])
    scale = dot(reference, reference)
    x = target
    for _ in range(24):
        area = dot(reference, normal(x[faces]))
        bad = area < .25 * scale
        if not bad.any():
            return x
        tri = faces[bad]
        a, b, c = x[tri].transpose(1, 0, 2)
        grad = np.cross(np.stack([b-c, c-a, a-b], axis=1), reference[bad, None])
        restore = base - x
        gain = (grad * restore[tri]).sum(2).clip(0.)
        rate = (.28 * scale[bad] - area[bad]) / (gain ** 2).sum(1).clip(1.e-20)
        fraction = np.zeros(len(x))
        np.maximum.at(fraction, tri, gain * rate[:, None])
        x = x + restore * fraction.clip(0., 1.)[:, None]
    return base


def stencil(idx, X, T, U, x, t, n, alias, pins, restore=False, preserve=False):
    R = T[idx]
    Z = U[R]
    A = X[R]
    bd = boundary(R)
    if len(idx) < 2 or not len(bd) or len(np.setdiff1d(np.intersect1d(pins, R), bd)):
        return
    # A self-touching UV polygon can map one address to two distinct
    # physical corners. Retain its original seam vertices in that case.
    corners = np.unique(R)
    if len(np.unique(U[corners].round(12), axis=0)) != len(corners):
        return
    if not (abs(tri2(Z).sum()) > abs(tri2(Z)).sum() * 0.999999):
        return
    new, typ, uv, pos = patch(x, t, n, A, Z, guard=restore, interior=preserve in ("interior", "inlay"))
    if not np.any(typ):
        return
    if (abs(tri2(new)) < 1.0e-16).any():
        return
    pts, faces = np.unique(new.reshape(-1, 2).round(12), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    f, bc = addr(pts, Z)
    P = np.einsum("ij,ijk->ik", bc, A[f])
    if not np.isfinite(P).all():
        return
    if len(uv) and (not preserve or preserve == "inlay"):
        dist, ip = cKDTree(uv).query(pts)
        target = P.copy()
        match = dist < 1e-8
        target[match] = pos[ip[match]]
        P = inlay(P, target, faces)
    if restore:
        pts, P, faces, typ = refill(pts, P, faces, typ, Z, A, 18.0 if restore == "severe" else 8.0)
    rims = []
    nedge = 0
    for a, j in bd:
        if alias[a] > alias[j]:
            a, j = j, a
        d = U[j] - U[a]
        length = norm(d)
        assert length > 1e-9
        u = dot(pts - U[a], d) / length**2
        mask = (u >= -1e-6) & (u <= 1 + 1e-6) & (abs(cross(pts - U[a], d)) < 1e-10 * length)
        ix = np.flatnonzero(mask)
        ix = ix[np.argsort(u[ix])]
        params = np.clip(u[ix], 0, 1).round(8)
        assert len(ix) > 1 and params[0] < 1e-6 and params[-1] > 0.999999
        params[0] = 0
        params[-1] = 1
        assert np.min(np.diff(params)) > 0
        ident = (alias[a], alias[j])
        rims.append((ident, a, j, ix, params))
        nedge += len(ix) - 1
    assert len(boundary(faces)) == nedge
    assert abs(abs(tri2(new)).sum() - abs(tri2(Z)).sum()) < 1e-7
    assert addr(U[corners], pts[faces])[1].min() > -1e-5
    return idx, pts, P, faces, typ, rims


def generate_case(who, i, *, inputs=None, shield=None, restore=False, stencils=None, preserve=False):
    start = time.perf_counter()
    b, q, h, j = inputs
    X, T, U = q["x"], q["t"], q["uv"]
    g = charts(T)
    x, t, n, back = afmesh(b, X[:, 1].min(), X[:, 1].max())
    aliases = np.unique(X.round(4), axis=0, return_inverse=True)[1].ravel()
    kind = h["kind"][q["parent"]]
    ds = vd.surface(X, x[t], unit(normal(x[t])))[0]
    df = vd.surface(X[T].mean(1), x[t], unit(normal(x[t])))[0]
    eligible = (df < 6) & (ds[T].max(1) < 11) & (kind != 1)
    # Zero-area texture strips have no unique inverse. Retain their authored
    # faces and propagate cuts from adjacent usable charts across their edges.
    eligible &= abs(tri2(U[T])) > 1.0e-16
    if shield is not None:
        eligible &= ~shield
    if "sharedCorners" in q:
        from chart_edges import retain_corners

        eligible = retain_corners(eligible, T, X, q["sharedCorners"])

    def unchanged():
        sample = np.repeat(np.arange(len(X))[:, None], 3, axis=1)
        sw = np.zeros_like(X)
        sw[:, 0] = 1.0
        result = dict(
            x=X,
            t=T,
            uv=U,
            w=q["w"],
            names=q["names"],
            sample=sample,
            sw=sw,
            typ=np.zeros(len(T), int),
            source=np.arange(len(T)),
            seconds=time.perf_counter() - start,
        )
        if "waistDelta" in q:
            result["waistDelta"] = q["waistDelta"]
        return result

    if not np.any(eligible):
        return unchanged()
    candidates = pieces(T, np.where(eligible)[0])
    # Guard overlapping or self-touching UV islands before making cut paths.
    ready = []
    while candidates:
        idx = candidates.pop()
        try:
            ok = sh.is_valid(sh.coverage_union_all(sh.polygons(U[T[idx]])))
        except sh.errors.GEOSException:
            ok = False
        if ok or len(idx) < 4:
            ready.append(idx)
            continue
        pts = U[T[idx]].mean(1)
        order = pts[:, np.ptp(pts, axis=0).argmax()].argsort()
        for sub in np.array_split(idx[order], 2):
            candidates.extend(pieces(T, sub))
    candidates = ready
    # Establish surface and protected boundary paths before constructing cut stencils.
    ids, r, bc, off = project(x, n, X[T[eligible]])
    gap = np.ones(len(x))
    gap[ids] = np.clip(off, 1, 6)
    surface = x + n * gap[:, None]
    records = {}
    lines = []
    count = 0
    for idx in candidates:
        for a, l in boundary(T[idx]):
            if aliases[a] > aliases[l]:
                a, l = l, a
            key = (aliases[a], aliases[l])
            if key in records:
                continue
            m = max(4, int(np.ceil(norm(X[l] - X[a]))))
            P = np.linspace(X[a], X[l], m + 1)
            records[key] = (count, m, a, l)
            count += m + 1
            lines.append(P)
    if not lines:
        return unchanged()
    raw = np.vstack(lines)
    d, fi, bc, hit, nn, signed = vd.surface(raw, x[t], unit(normal(x[t])))
    base = t[fi]
    target = np.einsum("ij,ijk->ik", bc, surface[base])
    direction = unit(np.einsum("ij,ijk->ik", bc, n[base]))
    displacement = np.clip(dot(target - raw, direction), 0, 10)[:, None] * direction
    W = np.zeros((len(raw), len(q["names"])))
    W[:, [list(q["names"]).index(k) for k in b["names"]]] = np.einsum("ij,ijk->ik", bc, b["w"][back[base]])
    paths = {}
    for key, (l, m, a, r) in records.items():
        sl = slice(l, l + m + 1)
        offset = displacement[sl].copy()
        offset[1:-1] = 0.25 * offset[:-2] + 0.5 * offset[1:-1] + 0.25 * offset[2:]
        offset[[0, -1]] = 0
        w = W[sl].copy()
        w[[0, -1]] = q["w"][[a, r]] / 255.0
        if preserve:
            # A newly inserted point along a fixed surface edge has exactly the
            # same linear attachment as its neighbours. In particular, no snap
            # to the leg opposite the original seam.
            paths[key] = (raw[sl], np.linspace(*q["w"][[a, r]].astype(float) / 255.0, m + 1))
        else:
            paths[key] = (raw[sl] + offset, w)
    patches = []
    cuts = defaultdict(set)
    changed = np.zeros(len(T), bool)
    fails = []
    for idx in candidates:
        # A backing veto changes which charts are cut. Reuse untouched charts
        # from this exact input, then reconcile all rims with the new neighbours.
        key0 = (preserve, tuple(idx)) if stencils is not None else None
        try:
            if stencils is not None and key0 in stencils:
                result = stencils[key0]
            else:
                result = stencil(idx, X, T, U, x, t, n, aliases, j, restore, preserve)
                if stencils is not None:
                    stencils[key0] = result
        except (AssertionError, ValueError, sh.errors.GEOSException, IndexError) as err:
            fails.append(
                (
                    len(idx),
                    err.__traceback__.tb_next.tb_lineno,
                    err.__traceback__.tb_next.tb_next.tb_lineno if err.__traceback__.tb_next.tb_next else 0,
                )
            )
            continue
        if result is None:
            continue
        patches.append(result)
        changed[idx] = True
        for key, a, l, ix, params in result[-1]:
            cuts[key].update(params)
    print(who, i, len(T), len(candidates), sum(eligible), sum(changed), "skipped", fails[:6], flush=True)
    if not patches:
        return unchanged()
    # Propagate all cut addresses across coincident UV seams, including neighbouring loose panels.
    for id0 in np.where(~changed)[0]:
        R = T[id0]
        rim = []
        for a0, l0 in ((0, 1), (1, 2), (2, 0)):
            a, l = R[a0], R[l0]
            if aliases[a] > aliases[l]:
                a, l, a0, l0 = l, a, l0, a0
            key = aliases[a], aliases[l]
            if len(cuts.get(key, ())) > 2:
                rim.append((key, a, l, np.array([a0, l0]), np.array([0.0, 1.0])))
        if rim:
            patches.append((np.array([id0]), U[R], X[R], np.array([[0, 1, 2]]), np.array([0]), rim))
    fixed = np.ones(len(T), bool)
    for idx, *_ in patches:
        fixed[idx] = False
    outX = list(X)
    outU = list(U)
    outW = list(q["w"])
    relief = q.get("waistDelta")
    outD = list(relief) if relief is not None else None
    outT = list(T[fixed])
    src = list(np.flatnonzero(fixed))
    types = [0] * len(src)
    sample = np.repeat(np.arange(len(X))[:, None], 3, axis=1)
    sw = np.zeros_like(X)
    sw[:, 0] = 1
    seen = defaultdict(list)
    for idx, pts, P, faces, typ, rims in patches:
        R = T[idx]
        Z = U[R]
        tri = list(map(list, faces))
        tags = list(typ)
        u = list(pts)
        p = list(P)
        refs = {}
        ww = {}
        edge_shift = {}
        if len(idx) == 1:
            refs = dict(enumerate(R[0]))
        for key, a, l, ix, params in rims:
            dest = sorted(cuts[key])
            keys = dict(zip(params, ix))
            path, pw = paths[key]
            for l0, l1 in zip(params, params[1:]):
                between = [f for f in dest if l0 < f < l1]
                if not between:
                    continue
                m = keys[l0]
                o = keys[l1]
                (r,) = [r for r, row in enumerate(tri) if m in row and o in row]
                row = tri[r]
                other = next(y for y in row if y not in (m, o))
                for f0 in between:
                    keys[f0] = len(p)
                    p.append(None)
                    u.append(None)
                seq = [m] + [keys[f0] for f0 in between] + [o]
                if row[(row.index(m) + 1) % 3] != o:
                    seq.reverse()
                tri[r] = [seq[0], seq[1], other]
                for l2, y in zip(seq[1:], seq[2:]):
                    tri.append([l2, y, other])
                    tags.append(tags[r])
            for f0, y in keys.items():
                if f0 == 0 or f0 == 1:
                    refs[y] = a if f0 == 0 else l
                d0 = f0 * (len(path) - 1)
                jj = min(int(d0), len(path) - 2)
                r = d0 - jj
                p[y] = (1 - r) * path[jj] + r * path[jj + 1]
                u[y] = (1 - f0) * U[a] + f0 * U[l]
                ww[y] = (1 - r) * pw[jj] + r * pw[jj + 1]
                if relief is not None:
                    edge_shift[y] = (1.0 - f0) * relief[a] + f0 * relief[l]
            seen[key].append(np.array([p[keys[f0]] for f0 in dest]))
        tri = np.array(tri)
        p = np.array(p)
        u = np.array(u)
        assert abs(abs(tri2(Z)).sum() - abs(tri2(u[tri])).sum()) < 1e-7
        outidx = np.full(len(p), -1)
        for y, a0 in refs.items():
            outidx[y] = a0
        add = np.flatnonzero(outidx < 0)
        outidx[add] = np.arange(len(add)) + len(outX)
        outX.extend(p[add])
        outU.extend(u[add])
        outW.extend([ww.get(y, None) for y in add])
        if relief is not None and len(add):
            # Retain the material address used to cut this particular chart.
            # At a seam use the shared edge fraction, even on collapsed UVs.
            d = np.zeros((len(p), 3))
            if np.any(relief[R]):
                inside = np.array([k for k in add if k not in edge_shift], dtype=int)
                if len(inside):
                    f, bc = addr(u[inside], Z)
                    d[inside] = np.einsum("ij,ijk->ik", bc, relief[R[f]])
                for k, value in edge_shift.items():
                    d[k] = value
            outD.extend(d[add])
        outT.extend(outidx[tri])
        types.extend(tags)
        if len(idx) > 1:
            src.extend(idx[addr(u[tri].mean(1), Z)[0]])
            old = np.setdiff1d(np.unique(R), list(refs.values()))
            if len(old):
                fi, bw = addr(U[old], u[tri])
                sample[old] = outidx[tri[fi]]
                sw[old] = bw
        else:
            src.extend([idx[0]] * len(tri))
    x1 = np.array(outX)
    t1 = np.array(outT)
    u1 = np.array(outU)
    types = np.array(types)
    src = np.array(src)
    assert all(np.max(np.ptp(np.array(entries), axis=0)) < 1e-5 for entries in seen.values())
    ii = np.array([k for k, r in enumerate(outW) if r is None], int)
    if len(ii):
        _, fi, bc, *_ = vd.surface(x1[ii], x[t], unit(normal(x[t])))
        tmp = np.zeros((len(ii), len(q["names"])))
        tmp[:, [list(q["names"]).index(k) for k in b["names"]]] = np.einsum(
            "ij,ijk->ik", bc, b["w"][back[t[fi]]]
        )
        for k, val in zip(ii, tmp):
            outW[k] = val
    w1 = np.vstack([q["w"], pack(np.array(outW[len(X) :]))]) if len(outW) > len(X) else q["w"]
    used, inv = np.unique(t1, return_inverse=True)
    mapping = np.zeros(len(x1), int)
    mapping[used] = np.arange(len(used))
    sample = mapping[sample]
    assert np.isin(j, used).all()
    assert np.max(abs(np.einsum("ij,ijk->ik", sw, u1[used][sample]) - U)[np.unique(T)]) < 1e-6
    tr = x1[t1]
    ar = norm(normal(tr))
    rev = dot(normal(tr), normal(X[T[src]])) < 0
    print(
        "out",
        len(t1),
        "zero",
        sum(ar < 1.0e-9),
        "opposed",
        rev.sum(),
        "coverage",
        round(100 * ar[types > 0].sum() / ar.sum(), 1),
        flush=True,
    )
    result = dict(
        x=x1[used],
        t=inv.reshape(-1, 3),
        uv=u1[used],
        w=w1[used],
        names=q["names"],
        sample=sample,
        sw=sw,
        typ=types,
        source=src,
        seconds=time.perf_counter() - start,
    )
    if outD is not None:
        result["waistDelta"] = np.asarray(outD)[used]

    return result
