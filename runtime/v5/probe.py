from build import unit, normal
import numpy as np
from offset import dot


def span(A, B):
    r = dot(A - B[:, :1], unit(normal(B))[:, None])
    return np.minimum(-r.min(1), r.max(1))
