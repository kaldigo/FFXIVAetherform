import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from matched import pairs


def groups(rows, n):
    return connected_components(coo_matrix((np.ones(len(rows)), rows.T), shape=(n, n)), directed=False)[1]


def common(ref):
    # Compare actual distances. Rounding before joining loses edge copies either
    # side of a quantisation boundary. Match both endpoints and their supports.
    x, w = ref["x"], ref["w"]
    a, c = cKDTree(x).query_pairs(0.00025, output_type="ndarray").T
    eq = np.all(w[a] == w[c], axis=1)
    group = groups(np.c_[a[eq], c[eq]], len(x))
    return pairs(group[:, None].astype(float), np.empty((len(x), 0)), ref["t"][ref["active"]])
