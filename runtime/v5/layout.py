from scipy.sparse.csgraph import connected_components
import numpy as np
from scipy.sparse._coo import coo_matrix


def charts(t):
    e = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(t.max() + 1,) * 2), directed=False)[
        1
    ][t[:, 0]]
