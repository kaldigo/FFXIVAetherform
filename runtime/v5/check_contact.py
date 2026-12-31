from pathlib import Path
import numpy as np

r = Path(__file__).resolve().parent
import ctypes as ct

lib = ct.CDLL(str(r / "fit_queries.dll"))
audit = lib.audit
arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
audit.argtypes = [arr, ct.c_int, arr, ct.c_int, arr, ct.c_int, arr, ct.c_int]
vec = []
for el, step in [(0, 30), (25, 45), (-25, 45)]:
    for az in range(0, 360, step):
        a, b = np.deg2rad([az, el])
        vec.append([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
dirs = np.array(vec)


def hits(A, B):
    """The DLL returns the total count even when only a prefix fits."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = A if B is A else np.ascontiguousarray(B, dtype=np.float64)
    if A.shape[1:] != (3, 3) or B.shape[1:] != (3, 3):
        raise ValueError("Expected triangle arrays with shape (n,3,3)")
    if not len(A) or not len(B):
        return np.empty((0, 7))
    capacity = getattr(hits, "capacity", 80000)
    for attempt in range(2):
        out = np.empty((capacity, 7))
        n = audit(A, len(A), B, len(B), dirs, len(dirs), out, capacity)
        if n < 0 or n > len(A) * len(B):
            raise RuntimeError(f"Invalid movement audit count {n} for {len(A)} x {len(B)} triangles")
        if n <= capacity:
            return out if n == capacity else out[:n].copy()
        if attempt:
            raise RuntimeError(f"Movement audit changed count during retry ({capacity} to {n})")
        # A little headroom avoids repeating the traversal on every dance frame.
        capacity = min(2147483647, n + n // 8)
        hits.capacity = min(capacity, 500000)
        del out


_unordered_hits = hits


def hits(A, B):
    # Thread completion order in the collision DLL is not material order.
    # Always accumulate contact constraints in the same face-pair order.
    H = _unordered_hits(A, B)
    return H[np.lexsort((H[:, 1], H[:, 0]))] if len(H) > 1 else H


dirs = np.array(
    [
        [np.sin(h) * np.cos(v), np.sin(v), np.cos(h) * np.cos(v)]
        for v in np.deg2rad([0, 18])
        for h in np.deg2rad(np.arange(0, 360, 45))
    ]
)
active_queries = None


def contacts(c, body):
    if active_queries is None:
        h = hits(c, np.vstack([c, body]))
        keep = h[:, 0] < h[:, 1]
        h = h[keep]
    else:
        h = active_queries.pairs(c, body, dirs)
    data = []
    for skin in [True, False]:
        z = h[(h[:, 1] >= len(c)) == skin]
        data.extend(
            [len(z), z[:, 2].sum(), z[z[:, 3] > 0, 2].sum(), z[(z[:, 3] > 0) & (z[:, 2] >= 1), 2].sum()]
        )
    return data, h[h[:, 3] > 0]
