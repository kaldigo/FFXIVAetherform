from race import racepos
from body_inputs import stock_triangles
from body_inputs import layout
from body_inputs import selected
import numpy as np
import shape_prototype as sp

stock = stock_triangles(selected()["stock"]) if selected() else sp.vanilla(layout())[0]


def pack(w):
    w = w.copy()
    idx = np.argsort(-w, axis=1)[:, :8]
    r = np.arange(len(w))[:, None]
    q = w[r, idx]
    q *= 255 / q.sum(1, keepdims=True)
    z = np.floor(q)
    z += np.argsort(np.argsort(z - q, axis=1), axis=1) < (255 - z.sum(1, keepdims=True))
    w[:] = 0
    w[r, idx] = z
    return w.astype("u1")
