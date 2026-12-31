import numpy as np


def normal(A):
    return np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(length(a)[:, None], 1e-10)


def dot(a, b):
    return np.sum(a * b, 1)
