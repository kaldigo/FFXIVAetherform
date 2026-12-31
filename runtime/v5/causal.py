import numpy as np
import body_inputs
from functools import lru_cache


@lru_cache(None)
def uniform(w):
    return dict(np.load(body_inputs.bank_path(w)))


def hits(q):
    import scoring

    h = scoring.audit.c.contacts(q, np.empty((0, 3, 3)))[1]
    i, j = h[:, :2].astype(int).T
    mask = np.minimum(scoring.audit.span(q[i], q[j]), scoring.audit.span(q[j], q[i])) > 0.1
    return i[mask], j[mask], h[mask, 2]
