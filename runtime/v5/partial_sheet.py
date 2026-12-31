import numpy as np
from scipy.spatial import cKDTree

norm = lambda x: np.linalg.norm(x, axis=-1)

dot = lambda x, y: np.einsum("ij,ij->i", x, y)


def sample_cells(rest, tags):
    A, B, C = rest.transpose(1, 0, 2)
    normal = np.cross(B - A, C - A)
    length = np.maximum(norm(normal), 1e-10)
    n = normal / length[:, None]
    centres = rest.mean(1)
    tree = cKDTree(centres)
    samples = []
    for coord in [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]:
        pt = np.einsum("j,ijk->ik", coord, rest)
        k = min(len(pt), 32)
        a = np.repeat(np.arange(len(pt)), k)
        b = tree.query(pt, k=k)[1].ravel()
        align = dot(n[a], n[b])
        use = (abs(align) > 0.91) & (a != b)
        a, b, align = a[use], b[use], align[use]
        d = dot(A[b] - pt[a], n[b]) / align
        use = (abs(d) > 0.08) & (abs(d) < 12.0)
        a, b, d = a[use], b[use], d[use]
        Q = pt[a] + n[a] * d[:, None]
        u = dot(n[b], np.cross(Q - A[b], C[b] - A[b])) / length[b]
        v = dot(n[b], np.cross(B[b] - A[b], Q - A[b])) / length[b]
        mask = (u >= 0) & (v >= 0) & (u + v <= 1)
        for i in range(3):
            for j in range(3):
                mask &= tags[a, i] != tags[b, j]
        order = np.argsort(abs(d))
        order = order[mask[order]]
        ids = order[np.unique(a[order], return_index=True)[1]]
        samples.append(
            (a[ids], b[ids], np.tile(coord, (len(ids), 1)), np.column_stack([1 - u - v, u, v])[ids])
        )
    return tuple(np.concatenate(z) for z in zip(*samples))
