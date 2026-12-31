from collections import defaultdict
import shapely as sh
from shape_audit521 import norm
import v4_deformation as vd
from buildaf import dot
from buildaf import cross
from build import normal
from buildaf import project
from buildaf import tri2
from build import unit
from buildaf import addr
import numpy as np


def trace(x, n, A):
    ids, rows, bc, off = project(x, n, A)
    # Extend the local chart one body edge past the UV boundary.
    xyz = np.flatnonzero(((x > A.min((0, 1)) - 26) & (x < A.max((0, 1)) + 26)).all(1))
    xyz = np.setdiff1d(xyz, ids)
    d, f, w, p, nn, gap = vd.surface(x[xyz], A, unit(normal(A)))
    use = (d < 24) & (abs(dot(nn, n[xyz])) > 0.45)
    ii = xyz[use]
    ff = f[use]
    a, b, c = A[ff].transpose(1, 0, 2)
    r = b - a
    s = c - a
    N = unit(normal(A[ff]))
    z = dot(a - x[ii], N) / dot(n[ii], N)
    y = x[ii] + z[:, None] * n[ii] - a
    m = N / np.maximum(norm(normal(A[ff]))[:, None], 1e-12)
    u = dot(np.cross(y, s), m)
    v = dot(np.cross(r, y), m)
    keep = (abs(z) < 14) & (np.maximum(abs(u), abs(v)) < 6)
    return (
        np.r_[ids, ii[keep]],
        np.r_[rows, ff[keep]],
        np.vstack([bc, np.stack([1 - u - v, u, v], axis=1)[keep]]),
        np.r_[off, z[keep]],
        len(ids),
    )


def patch(x, t, n, A, Z, guard=False, interior=False):
    domain = sh.coverage_union_all(sh.polygons(Z))
    assert sh.is_valid(domain)
    ids, rows, bc, off, nin = trace(x, n, A)
    lookup = np.full(len(x), -1)
    lookup[ids] = np.arange(len(ids))
    local = lookup[t]
    local = local[(local >= 0).all(1)]
    uv = np.einsum("ij,ijk->ik", bc, Z[rows])
    sign = np.sign(tri2(Z).sum())
    pos = x[ids] + n[ids] * np.clip(off, 1, 6)[:, None]
    # Only faces whose projection has consistent orientation and scale.
    ref = dot(unit(normal(A[rows[local[:, 0]]])), unit(normal(x[ids[local]])))
    ok = (tri2(uv[local]) * sign * np.sign(ref) > 1e-10) & (abs(ref) > 0.4)
    ok &= norm(pos[local] - np.roll(pos[local], 1, axis=1)).max(1) < 32
    ok &= (off[local].min(1) < 6) & (off[local].max(1) > -8)
    local = local[ok]
    poly = sh.polygons(uv[local])
    sh.prepare(domain)
    ix = np.flatnonzero(sh.intersects(domain, poly))
    local = local[ix]
    poly = poly[ix]
    if interior and len(local):
        # Intact AF cells only. The original outer ring and every internal trim
        # boundary stay fixed. The narrow transition is filled in the same chart,
        # without slicing hairline wedges where two edge patterns nearly coincide.
        # Estimate mm per UV unit on this island, independent of texture scale.
        area = norm(normal(A)).sum()
        scale = np.sqrt(area / max(abs(tri2(Z)).sum(), 1.0e-12))
        complete = (local < nin).all(1) & sh.covers(domain, poly)
        keep = complete & (sh.distance(poly, sh.boundary(domain)) * scale > 1.5)
        local = local[keep]
        poly = poly[keep]
    clipped = sh.intersection(poly, domain)
    active = sh.area(clipped) > 1e-12
    local = local[active]
    clipped = clipped[active]
    poly = poly[active]
    if guard and len(local):
        # A short edge in body space can extrapolate across the other side
        # of a garment UV island. Validate the clipped corners in both spaces.
        pts, rows = sh.get_coordinates(clipped, return_index=True)
        cart, bc0 = addr(pts, Z)
        src = np.einsum("ij,ijk->ik", bc0, A[cart])
        a, b, c0 = uv[local[rows]].transpose(1, 0, 2)
        e = b - a
        f = c0 - a
        g = pts - a
        den = cross(e, f)
        u = cross(g, f) / den
        v = cross(e, g) / den
        pred = np.einsum("ij,ijk->ik", np.c_[1 - u - v, u, v], pos[local[rows]])
        miss = np.zeros(len(local))
        np.maximum.at(miss, rows, norm(pred - src))
        valid = miss < (18.0 if guard == "severe" else 9.0)
        local = local[valid]
        clipped = clipped[valid]
        poly = poly[valid]
    if not len(local):
        return Z, np.zeros(len(Z), int), uv[:nin], pos[:nin]
    # Keep complete faces in priority over competing extrapolated faces.
    l, r = sh.STRtree(clipped).query(clipped, predicate="intersects")
    sel = (l < r) & sh.relate_pattern(clipped[l], clipped[r], "T********")
    neighbors = defaultdict(set)
    for a, b in zip(l[sel], r[sel]):
        neighbors[a].add(b)
        neighbors[b].add(a)
    reject = set()
    for i in np.argsort((local >= nin).sum(1) + abs(off[local].mean(1) - 1) * 0.01):
        if i not in reject:
            reject.update(neighbors[i])
    good = np.array([i for i in range(len(local)) if i not in reject], int)
    local = local[good]
    clipped = clipped[good]
    # Intersect each projected face with the garment chart including internal trim cuts.
    gap = sh.difference(domain, sh.union_all(clipped))
    parts, origin = sh.get_parts(sh.constrained_delaunay_triangles(np.r_[clipped, [gap]]), return_index=True)
    new = sh.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
    rev = tri2(new) * sign < 0
    new[rev] = new[rev, ::-1]
    keep = abs(tri2(new)) > 1e-12
    new = new[keep]
    origin = origin[keep]
    typ = np.zeros(len(new), int)
    good = origin < len(local)
    typ[good] = np.where((local[origin[good]] < nin).all(1), 1, 2)
    assert abs(abs(tri2(new)).sum() / 2 - domain.area) < 1e-8
    return new, typ, uv[:nin], pos[:nin]
