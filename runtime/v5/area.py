from scipy.ndimage import label
import numpy as np


def mask(x, min_depth=0.5, cosine=0.50):
    return (x[:, 7] >= min_depth) & (x[:, 8] >= cosine)


def patches(x, gap):
    # 8-neighbour connected skin pixels on the same external view.
    q = np.rint(x[:, 2:4] / gap).astype(int)
    q -= q.min(0)
    grid = np.zeros(q.max(0) + 1, np.uint8)
    grid[tuple(q.T)] = 1
    zones, n = label(grid, np.ones((3, 3), int))
    idx = zones[tuple(q.T)]
    counts = np.bincount(idx)
    return counts[idx] * gap**2
