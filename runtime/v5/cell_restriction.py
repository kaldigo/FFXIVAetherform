import numpy as np
from shell_fit import unique


def neighbourhood(g, owners, depth=1):
    origin = g["parent"][g["source"]]
    mask = np.isin(origin, owners)
    _, alias = unique(g["x"].round(5))
    tri = alias[g["t"]]
    for i in range(depth):
        mask |= np.isin(tri, tri[mask]).any(1)
    return mask
