import numpy as np


def sample(z, field):
    return np.einsum("ij,ijk->ik", z["sw"], z[field][z["sample"]])
