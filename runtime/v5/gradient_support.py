import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from material_stencil import stencil
from shell_fit import unique
from fit import pack


def stiffness(x, t):
    # Minimize the derivative over the short altitude as well as along
    # the edge. Pairwise Laplacians miss long, thin transition triangles.
    p = x[t]
    side = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    normal = np.cross(side[:, 0], side[:, 1])
    area = np.linalg.norm(normal, axis=1)
    denominator = np.maximum(area, 0.025 * np.linalg.norm(side, axis=2).max(1))
    # A cell collapsing into a line has no reliable in-plane basis.
    gradient = np.cross(normal[:, None], side) / np.maximum(denominator[:, None, None] ** 2, 1.0e-12)
    k = np.einsum("nik,njk->nij", gradient, gradient)
    # Keep a contribution for tiny ribbon edges where packed weights
    # can change a dihedral angle by 90 degrees in one quantization step.
    k *= np.clip(area / 200.0, 0.10, 2.0)[:, None, None]
    i = np.broadcast_to(t[:, :, None], k.shape)
    return coo_matrix((k.ravel(), (i.ravel(), i.transpose(0, 2, 1).ravel())), shape=(len(x),) * 2).tocsc()


def fair(z, pin, radius, link=0.0, anchor=1.0):
    idx, g = unique(np.c_[z["x"].round(6), z["w"]])
    t = g[z["t"][z["active"]]]
    x = z["x"][idx]
    w = z["w"][idx] / 255.0
    fixed = np.zeros(len(x), bool)
    fixed[g[z["sample"][pin][z["sw"][pin] > 1.0e-7]]] = True
    free = np.setdiff1d(np.unique(t), np.where(fixed)[0])
    if not len(free):
        return z
    L = stiffness(x, t)
    if link:
        L += link * stencil(x, t)
    L *= radius**2
    prior = np.ones(len(x))
    prior[np.unique(g[z["t"][z["typ"] == 1]])] = anchor
    A = L[free][:, free] + diags(prior[free])
    change = splu(A.tocsc()).solve((L @ w)[free])
    moved = (w[free] - change).clip(0, 1)
    moved /= moved.sum(1, keepdims=True).clip(1.0e-12)
    packed = z["w"][idx].copy()
    packed[free] = pack(moved)
    return dict(z, w=packed[g])
