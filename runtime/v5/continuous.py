import numpy as np
import scoring
from fit import pack


def corners(z, h):
    n = len(h["x"])
    t = h["t"]
    m = len(t)
    idx = np.arange(n)

    def sample(k):
        return scoring.audit.integrity.sample(z, k)[:n]

    q = dict(
        x=sample("x"),
        w=pack(sample("w").astype(float)),
        names=z["names"],
        uv=h["uv"],
        t=t,
        sample=np.repeat(idx[:, None], 3, axis=1),
        sw=np.broadcast_to([1.0, 0.0, 0.0], (n, 3)),
        parent=np.arange(m),
        bary=np.broadcast_to(np.eye(3), (m, 3, 3)),
        original=t,
        source=np.arange(m),
        typ=np.zeros(m, int),
    )
    return q
