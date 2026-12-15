"""V4 female skirt contact on final render vertices in common body space.

Fit bounded weight transfers across sampled lower-body transforms. Output only
packed weight/index rows. The caller retains ownership of the original MDL.
"""

import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, bsr_matrix
from scipy.spatial import cKDTree


def read_mesh(snapshot, mesh, bones):
    raw = Path(snapshot["sourcePath"]).read_bytes()

    def field(use):
        f = next(
            f for f in mesh["fields"] if f["usage"] == use and f["usageIndex"] == 0
        )
        if use == 0 and f["type"] != 2:
            raise ValueError("Expected float3")
        dtype = "<f4" if use == 0 else "u1"
        size = 3 if use == 0 else 8 if f["type"] == 17 else 4
        return np.ndarray(
            (mesh["vertexCount"], size),
            dtype,
            raw,
            f["offset"],
            (f["stride"], np.dtype(dtype).itemsize),
        )

    x = field(0).astype(float) * 1000
    t = np.frombuffer(raw, "<u2", mesh["indexCount"], mesh["indexOffset"]).reshape(
        -1, 3
    )
    names = mesh["palette"]
    W = np.zeros((len(x), len(names)))
    ids = field(2).astype(int)
    values = field(1) / 255.0
    ids[values == 0] = 0
    np.add.at(W, (np.arange(len(x))[:, None], ids), values)
    idx = [bones.index(k) if k in bones else bones.index("j_kosi") for k in names]
    h = np.c_[x, np.ones(len(x))]

    active = W.max(axis=0) > 0
    weights = np.ascontiguousarray(W[:, active])
    columns = np.array(idx)[active]
    def pose(m):
        return np.einsum(
            "ijk,ik->ij", (weights @ m[columns].reshape(len(columns), 12)).reshape(-1, 3, 4), h
        )

    return x, t, pose, W, idx


def gap(p, tri):
    from compare_af_bases import point_triangle

    _, idx = cKDTree(tri.mean(1)).query(p, k=10)
    d, bc = point_triangle(p[:, None], tri[idx])
    ii = np.arange(len(p)), d.argmin(1)
    face = idx[ii]
    u = tri[face]
    n = np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None].clip(1e-8)
    return np.sum((p - u[:, 0]) * n, axis=1), n, face


def contacts(x, t, a, y, q, b, X, T, A, Y, Q, B, M):
    ids = np.unique(t[x[t, 1].min(1) < 980])
    ids = ids[x[ids, 1] < 990]
    baseids = np.unique(T[X[T, 1].min(1) < 990])
    if not len(baseids) or not len(ids):
        return None
    base = baseids[cKDTree(X[baseids]).query(x[ids])[1]]
    if not len(baseids) or not len(ids):
        return None
    rows = []
    for j, m in enumerate(M):
        P = a(m)[ids]
        S = b(m)[q]
        near = cKDTree(S.mean(1)).query(P)[0] < 45
        if not near.any():
            continue
        g, n, f = gap(P[near], S)
        keep = (g < 15) & (y[q[f], 1].mean(1) < 990) & (y[q[f], 1].mean(1) > 540)
        k = ids[near][keep]
        if len(k):
            old = gap(A(m)[base[near][keep]], B(m)[Q])[0]
            rows.append(np.c_[np.full(len(k), j), k, g[keep], old, n[keep]])

    return np.vstack(rows) if rows else None


def pack(v):
    ii = np.argsort(-v, axis=1, kind="stable")[:, :8]
    p = np.take_along_axis(v, ii, 1)
    p *= 255 / p.sum(1, keepdims=True)
    r = np.floor(p)
    r += np.argsort(np.argsort(-(p - r), axis=1), axis=1) < (
        255 - r.sum(1, keepdims=True)
    )
    out = np.zeros_like(v)
    np.put_along_axis(out, ii, r / 255, axis=1)
    return out


def solve(x, t, a, W, idx, names, M, C):
    # Match the rig in mm, with soft falloffs below the waist and at the hem.
    width, reg, limit, lam, offset = 24, 300, 0.32, 175, 0
    j, i = C[:, :2].astype(int).T
    g, old = C[:, 2:4].T
    K = [
        k
        for k, n in enumerate(names)
        if n.startswith(("j_sk_", "j_asi_a_")) or n == "j_kosi"
    ]
    Z = np.eye(len(names))[K]
    h = np.c_[x, np.ones(len(x))]

    centers = np.unique(np.round(x[i[g < 3]] / width), axis=0) * width
    dist = cKDTree(x).sparse_distance_matrix(
        cKDTree(centers), width * 2.8, output_type="coo_matrix"
    )
    kernel = csr_matrix(
        (np.exp(-0.5 * (dist.data / (width * 0.8)) ** 2), (dist.row, dist.col)),
        shape=dist.shape,
    )
    ramp = np.clip((997 - x[:, 1]) / 67, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    hem = np.clip((x[:, 1] - x[:, 1].min() - offset) / 55, 0, 1)
    ramp *= hem * hem * (3 - 2 * hem)
    kernel = kernel.multiply((ramp / np.maximum(1, kernel.sum(1).A1))[:, None]).tocsr()
    H = kernel[i]
    N = C[:, 4:]
    D = np.empty((len(i), len(K)))
    for frame in np.unique(j):
        sel = j == frame
        dest = h[i[sel]] @ M[frame, np.array(idx)[K]].transpose(0, 2, 1)
        D[sel] = np.einsum("kij,ij->ik", dest - a(M[frame])[i[sel]], N[sel])
    side = np.array(
        [
            1 if names[k].endswith("_l") else -1 if names[k].endswith("_r") else 0
            for k in K
        ]
    )
    allowable = centers[:, 0, None] * side >= -20
    target = np.clip(old, 2.5, 5) - g
    # Prioritise the tightest lower skirt contacts while preserving the upper skirt.
    boost = np.where(x[i, 1] < 890, 2.0, 1.0)
    D *= boost[:, None]
    target *= boost
    # Regularise the difference in added motion along physical skirt edges.
    tri = t[x[t, 1].min(1) < 1000]
    edges = np.unique(
        np.sort(np.vstack([tri[:, [k, (k + 1) % 3]] for k in range(3)]), 1), axis=0
    )
    length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    edges = edges[length > 0.05]
    length = length[length > 0.05]
    nodes, pairs = np.unique(edges.ravel(), return_inverse=True)
    pairs = pairs.reshape(-1, 2)
    # Rows outside the movement kernel have identically zero added motion.
    # Keep their edge penalties on active neighbours before dropping those
    # rows from the pose bank and the off-diagonal blocks.
    scale = 1 / np.maximum(length, 3) ** 2
    degree = np.bincount(pairs.ravel(), np.repeat(scale, 2), minlength=len(nodes))
    active = kernel[nodes].getnnz(axis=1) > 0
    keep = active[pairs].all(1)
    compact = np.cumsum(active) - 1
    nodes, pairs = nodes[active], compact[pairs[keep]]
    degree, scale = degree[active], scale[keep]
    if not len(nodes):
        return W
    if len(nodes) * len(K) > 240000 or len(pairs) * len(K) ** 2 > 13000000:
        raise ValueError("Skirt motion budget exceeded")
    C0 = kernel[nodes]
    left, right = pairs.T
    R = np.array(
        [
            (h[nodes] @ m[np.array(idx)[K]].transpose(0, 2, 1) - a(m)[nodes]).transpose(
                1, 0, 2
            )
            for m in M[1:]
        ]
    )
    R = R.transpose(1, 2, 0, 3).reshape(len(nodes), len(K), -1) / np.sqrt(len(M) - 1)
    diag = (R @ R.transpose(0, 2, 1)) * degree[:, None, None]
    ids = np.arange(len(nodes))
    mat = bsr_matrix(
        (diag, ids, np.arange(len(nodes) + 1)), shape=(len(nodes) * len(K),) * 2
    )
    arr = np.empty((len(left), len(K), len(K)))
    for block in np.array_split(np.arange(len(left)), max(1, len(left) // 512)):
        arr[block] = (
            -(R[left[block]] @ R[right[block]].transpose(0, 2, 1))
            * scale[block, None, None]
        )
    blockmat = bsr_matrix(
        (arr, right, np.r_[0, np.cumsum(np.bincount(left, minlength=len(nodes)))]),
        shape=mat.shape,
    )
    graph = mat + blockmat + blockmat.T

    def smooth(u):
        return lam * (C0.T @ (graph @ (C0 @ u).ravel()).reshape(len(nodes), -1))

    def fun(v):
        u = v.reshape(len(centers), -1)
        err = np.minimum((H @ u * D).sum(1) - target, 0)
        over = np.maximum(u.sum(1) - limit, 0)
        pen = smooth(u)
        return (
            (pen * u).sum() + err @ err + reg * (u * u).sum() + 1e6 * (over @ over)
        ), 2 * (H.T @ (D * err[:, None]) + reg * u + pen + 1e6 * over[:, None]).ravel()

    result = minimize(
        fun,
        np.zeros(allowable.size),
        jac=True,
        bounds=list(zip(np.zeros(allowable.size), limit * allowable.ravel())),
        method="L-BFGS-B",
        options={"maxiter": 130},
    )
    if not np.isfinite(result.x).all():
        raise ValueError("Invalid motion solve")
    u = result.x.reshape(len(centers), -1)
    u /= np.maximum(1, u.sum(1, keepdims=True) / limit)
    mix = kernel @ u
    mask = mix.sum(1) > 0
    out = W.copy()
    out[mask] = pack(W[mask] * (1 - mix[mask].sum(1, keepdims=True)) + mix[mask] @ Z)
    return out


def run(folder):
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    req = read(folder / "request.json")
    sys.path.extend([req["engine"], str(Path(req["engine"]) / "solver-libraries")])
    with np.load(folder / "skirt_samples.npz") as samples:
        bones = list(samples["names"])
        M = samples["mats"]

    def first(path):
        snap = read(path)
        return read_mesh(snap, snap["levels"][0]["meshes"][0], bones)[:3]

    y, q, b = first(folder / "skirt_target" / "snapshot.json")
    Y, Q, B = first(req["stock"]["_dwn"])
    stock = read(req["snapshot"])
    fit = read(folder / "skirt_fit" / "snapshot.json")
    changes = []
    for mesh in fit["levels"][0]["meshes"]:
        names = mesh["palette"]
        skirt = [k for k, n in enumerate(names) if n.startswith("j_sk_")]
        if not skirt or "b0001" in mesh["material"] or len(set(names)) != len(names):
            continue
        x, t, a, W, idx = read_mesh(fit, mesh, bones)
        active = W[:, skirt].sum(1) > 0.01
        if (
            not np.any(active & (x[:, 1] < 900))
            or np.count_nonzero(x[:, 1] < 1000) > 18000
        ):
            continue
        src = next(m for m in stock["levels"][0]["meshes"] if m["id"] == mesh["id"])
        X, T, A, _, _ = read_mesh(stock, src, bones)
        C = contacts(x, t, a, y, q, b, X, T, A, Y, Q, B, M)
        if C is None or not np.any(C[:, 2] < 0):
            continue
        out = solve(x, t, a, W, idx, names, M, C)
        rows = np.flatnonzero(np.any(out != W, axis=1))
        if not len(rows):
            continue
        ids = np.argsort(-out[rows], axis=1, kind="stable")[:, :8]
        values = np.rint(np.take_along_axis(out[rows], ids, 1) * 255).astype(int)
        if not np.all(values.sum(1) == 255):
            raise ValueError("Invalid packed weights")
        changes.extend(
            np.column_stack(
                (np.full(len(rows), mesh["id"]), rows, values, np.where(values, ids, 0))
            ).tolist()
        )
    (folder / "skirt_rows.json").write_text(json.dumps(changes), encoding="utf-8")
    print("Skirt motion vertices", len(changes))


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
