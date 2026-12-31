import shape_audit521 as a
import numpy as np

norm = a.norm


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-12)


def normal(x):
    return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
