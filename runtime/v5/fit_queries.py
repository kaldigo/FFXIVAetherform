import ctypes as ct
import hashlib
from collections import OrderedDict
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

library = Path(__file__).resolve().with_suffix(".dll")

ptr = ct.c_void_p

size = ct.c_int


def native():
    if not library.exists():
        raise FileNotFoundError(library)
    dll = ct.CDLL(str(library))
    dll.build_surface.argtypes = [ptr, size]
    dll.build_surface.restype = ptr
    dll.free_surface.argtypes = [ptr]
    dll.free_surface.restype = None
    dll.nearest.argtypes = [ptr, ptr, size, ptr, ptr, ptr, ptr, ptr, size]
    dll.nearest.restype = None
    dll.contacts_once.argtypes = [ptr, size, ptr, ptr, size, ptr, size]
    dll.expose.argtypes = [ptr, size, ptr, size, ptr, size, ptr, size, ct.c_double, ptr, size]
    return dll


def key(x):
    return x.shape, x.dtype.str, hashlib.sha256(np.ascontiguousarray(x)).digest()


class Queries:
    def __init__(self, facing=False):
        self.lib = native()
        self.raster = self.lib
        if facing:
            self.raster = self.lib
            self.raster.expose.argtypes = [ptr, size, ptr, size, ptr, size, ptr, size, ct.c_double, ptr, size]
        self.surfaces = OrderedDict()
        self.results = OrderedDict()
        self.stats = Counter()
        self.capacity = 60000
        self.bytes = 0

    def close(self):
        for tree, _ in self.surfaces.values():
            self.lib.free_surface(tree)
        self.surfaces.clear()
        self.results.clear()

    def surface(self, k, t):
        if k in self.surfaces:
            self.surfaces.move_to_end(k)
            return self.surfaces[k]
        if len(self.surfaces) >= 4:
            self.lib.free_surface(self.surfaces.popitem(last=False)[1][0])
        t = np.ascontiguousarray(t, dtype=float)
        b = self.lib.build_surface(t.ctypes.data, len(t))
        if not b:
            raise MemoryError("Body index unavailable")
        self.surfaces[k] = [b, None]
        self.stats["trees"] += 1
        return self.surfaces[k]

    def closest(self, p, t, chunk=512):
        if not self.lib or p.dtype != np.float64 or t.dtype != np.float64 or not len(p) or not len(t):
            return self.original(p, t, chunk)
        entry = self.surface(key(t), t)

        def query(x, order=None):
            x = np.ascontiguousarray(x)
            d = np.empty(len(x))
            f = np.empty(len(x), np.int32)
            bc = np.empty_like(x)
            tie = np.empty(len(x), bool)
            self.lib.nearest(
                entry[0],
                x.ctypes.data,
                len(x),
                d.ctypes.data,
                f.ctypes.data,
                bc.ctypes.data,
                tie.ctypes.data,
                None if order is None else order.ctypes.data,
                0 if order is None else order.shape[1],
            )
            if np.any(f < 0):
                raise ValueError("Invalid surface input")
            return d, f, bc, tie

        d, f, bc, tie = query(p)
        if tie.any():
            # The scalar reference gives equal distances priority by centroid
            # rank (first 16), then by original face number.
            if entry[1] is None:
                entry[1] = cKDTree(t.mean(1))
            order = np.ascontiguousarray(entry[1].query(p[tie], k=min(16, len(t)))[1], dtype=np.int32)
            d[tie], f[tie], bc[tie], _ = query(p[tie], order.reshape(tie.sum(), -1))
        return d, f.astype(np.intp), bc

    def remember(self, kind, args, fn):
        k = (kind, *args)
        if k in self.results:
            self.stats[kind + "Reuse"] += 1
            self.results.move_to_end(k)
            return self.results[k].copy()
        self.stats[kind + "Runs"] += 1
        r = fn()
        if r.nbytes < 16 * 2**20:
            self.results[k] = r.copy()
            self.bytes += r.nbytes
            while self.bytes > 48 * 2**20 or len(self.results) > 160:
                self.bytes -= self.results.popitem(last=False)[1].nbytes
        return r

    def pairs(self, a, b, dirs):
        ka, kb = key(a), key(b)

        def compute():
            if not self.lib:
                return self.legacy(a, b)
            A = np.ascontiguousarray(a, dtype=float)
            D = np.ascontiguousarray(dirs, dtype=float)
            index = self.surface(kb, b)[0] if len(b) else None
            cap = 8192
            while True:
                h = np.empty((cap, 7))
                n = self.lib.contacts_once(
                    A.ctypes.data, len(A), index, D.ctypes.data, len(D), h.ctypes.data, cap
                )
                if n < 0:
                    raise MemoryError("Contact index unavailable")
                if n <= cap:
                    break
                cap = n
            h = h[:n]
            return h[np.lexsort((h[:, 1], h[:, 0]))]

        return self.remember("contact", (ka, kb, key(dirs)), compute)

    def legacy(self, a, b):
        h = self.hits(a, np.vstack((a, b)))
        return h[h[:, 0] < h[:, 1]]

    def render(self, a, b, site, gap, dirs):
        a, b, site, dirs = [np.ascontiguousarray(x, dtype=float) for x in (a, b, site, dirs)]
        cap = self.capacity
        while True:
            out = np.empty((cap, 11), np.float32)
            n = self.raster.expose(
                a.ctypes.data,
                len(a),
                b.ctypes.data,
                len(b),
                site.ctypes.data,
                len(site),
                dirs.ctypes.data,
                len(dirs),
                gap,
                out.ctypes.data,
                cap,
            )
            if n <= cap:
                return out[:n].copy()
            cap = n + max(n // 8, 100)
            self.capacity = min(cap, 1200000)


@contextmanager
def session(*, facing=False):
    # One worker process owns one fit and working directory, including any
    # alternate charts. Never patch the installed engine or the pose evaluator.
    import candidate_run as c

    vd = c.vd
    audit = c.score.audit
    s = Queries(facing)
    s.original = vd.closest_surface
    s.hits = c.c.hits
    render = audit.render

    def raster(a, b, site, gap, dirs=c.c.dirs):
        fn = s.render if s.raster else render
        return s.remember(
            "screen", (key(a), key(b), key(site), gap, key(dirs)), lambda: fn(a, b, site, gap, dirs)
        )

    old = getattr(c.c, "active_queries", None)
    try:
        vd.closest_surface = s.closest
        c.c.active_queries = s
        audit.render = raster
        yield s
    finally:
        vd.closest_surface = s.original
        c.c.active_queries = old
        audit.render = render
        s.close()
