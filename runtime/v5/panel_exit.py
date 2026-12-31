import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from unbend import length
from unbend import normal
from unbend import unit

lib = ct.CDLL(str(Path(__file__).with_name("fit_queries.dll").resolve()))

fn = lib.escape
# Match native/exit_surface.h. Without a prototype ctypes passes NumPy
# addresses as 32-bit integers and cannot marshal the floating ray limit.
fn.argtypes = [
    ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p,
    ct.c_int, ct.c_double, ct.c_void_p, ct.c_void_p,
]
fn.restype = ct.c_int


def hits(body, sites, directions, limit=65.0):
    a, p, d = [np.ascontiguousarray(i, dtype=np.float64) for i in (body, sites, directions)]
    if a.shape[1:] != (3, 3) or p.shape != d.shape or p.shape[1:] != (3,):
        raise ValueError("Bad panel ray")
    dist = np.empty(len(p), float)
    index = np.empty(len(p), np.int32)
    if fn(
        a.ctypes.data,
        len(a),
        p.ctypes.data,
        d.ctypes.data,
        len(p),
        limit,
        dist.ctypes.data,
        index.ctypes.data,
    ):
        raise ValueError("Body ray test")
    return dist, index


def normals(q, x, t, laplace, field, stiffness):
    n = normal(x[t])
    area = length(n)
    # Cancellation from double-sided panels must not turn into an axis.
    total = np.zeros_like(x)
    scale = np.zeros(len(x))
    for j in t.T:
        np.add.at(total, j, n)
        np.add.at(scale, j, area)
    value = total / scale.clip(0.001)[:, None]
    hold = np.clip(scale / 400.0, 0.10, 4.0) * (0.1 + 0.9 * field)
    solved = splu((diags(hold) + stiffness**2 * laplace).tocsc()).solve(hold[:, None] * value)
    return solved


def correction(points, depth, gaps, direction, weight, body, limit):
    valid = (gaps < -0.2) & (weight > 0.05) & (depth < limit) & (length(direction) > 0.06)
    sel = np.flatnonzero(valid)
    if not len(sel):
        return sel, direction[:0], depth[:0]
    axis = unit(direction[sel])
    distance, face = hits(body, points[sel], axis, limit + 25.0)
    ok = (face >= 0) & (distance < 2.5 * depth[sel] + 24.0)
    return sel[ok], axis[ok], distance[ok]
