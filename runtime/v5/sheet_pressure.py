import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import eye
from scipy.sparse import kron
from scipy.sparse import coo_matrix
from unbend import matrices
from unbend import normal
from unbend import dot
from unbend import unit
from unbend import length
from independent_repairs import material_pairs
from shell_fit import vd
from warp_field import graph
from material_stencil import stencil


def exposed_rows(z, b, r, x, T, stock, pixels=None):
    from scoring import audit as a

    A = x[T]
    body = b["x"][b["t"]]
    if pixels is None:
        from contour_clearance import visible

        pixels = visible(z, body)
        if pixels is None:
            return
    pixels = pixels[:, 1:]
    if not len(pixels):
        return
    uv = pixels[:, 9:11]
    index = np.argsort(-pixels[:, 6], kind="stable")
    ids = index[
        np.unique(np.column_stack([pixels[index, 3], np.round(uv[index] * 10)]), axis=0, return_index=True)[1]
    ]
    bc = np.c_[1.0 - uv[ids].sum(1), uv[ids]].clip(0, 1)
    f = pixels[ids, 3].astype(int)
    pts = np.einsum("ij,ijk->ik", bc, A[f])
    d, _, _, _, n, gap = vd.surface(pts, body, vd.normals(body))
    # Reject facing conflicts in an armpit, and surfaces that are only
    # covered by another limb in front of the garment.
    good = (gap < 0.2) & (d < 12.0) & (dot(n, unit(normal(A[f]))) > 0.3)
    if not good.any():
        return
    if stock is not None:
        # Original cells and child cells share a material address until a
        # topology cut. Use the parent triangle as a conservative envelope.
        parents = z["parent"][z["source"][z["active"]][f]]
        keys, rev = np.unique(parents, return_inverse=True)
        coords = r["x"][r["t"][keys]]
        mid = np.concatenate((coords, coords.mean(1)[:, None]), axis=1).reshape(-1, 3)
        distances, _, _, _, _, original = vd.surface(mid, stock, vd.normals(stock))
        clean = original.reshape(-1, 4).max(1) > -0.5
        good &= clean[rev]
    if not good.any():
        return
    return T[f[good]], bc[good], n[good], gap[good]


def field(
    z, r, pin, b, stock, *, radius=25.0, binding=8.0, margin=0.6, gain=600.0, local=90.0, limit=0, pixels=None
):
    F, x, faces, dirs, area, scale, bad, fixed, alias = matrices(z, r, pin)
    n = len(x)
    T = alias[z["t"][z["active"]]]
    block = exposed_rows(z, b, r, x, T, stock, pixels)
    if block is None:
        return
    vertices, bc, normals, gap = block
    a, c = material_pairs(r)
    seams = F[n + a] - F[n + c]
    seams.eliminate_zeros()
    fixed[seams.indices] = True
    hot = np.unique(vertices)
    dist = cKDTree(x[hot]).query(x)[0]
    mobile = (dist < local) & ~fixed
    if not mobile[hot].any():
        return
    idx = np.flatnonzero(dist < local + 32.0)
    sub = np.full(n, -1, int)
    sub[idx] = np.arange(len(idx))
    ids = sub[T]
    t = ids[(ids >= 0).all(1)]
    xm = x[idx]
    use = mobile[idx]
    J = graph(xm, t)
    if binding:
        J += binding * stencil(xm, t)
    weights = eye(len(idx), format="csc") + radius**2 * J
    weights = weights[use][:, use]
    col = vertices[:, :, None] * 3 + np.arange(3)
    val = bc[:, :, None] * normals[:, None, :]
    H = coo_matrix(
        (val.ravel(), (np.arange(len(vertices)).repeat(9), col.ravel())), shape=(len(vertices), 3 * n)
    ).tocsc()
    H = H[:, mobile.repeat(3)]
    available = np.clip((bc * mobile[vertices]).sum(1), 0.0, 1.0)
    bound = np.minimum(available * margin - gap, 4.0 * available)
    K = kron(weights, eye(3, format="csc"), format="csc")
    shifted = np.zeros(3 * mobile.sum())
    rhs = np.zeros(len(bound))
    # Projected augmented Lagrangian on the visible surface. Clamp the
    # multipliers to keep already clear points free to move with the sheet.
    from scipy.sparse.linalg import splu

    solve = splu((K + gain * (H.T @ H)).tocsc()).solve
    for i in range(6):
        predicted = H @ shifted
        target = np.maximum(predicted, bound + rhs)
        shifted = solve(gain * (H.T @ target))
        rhs = np.maximum(0.0, rhs + bound - H @ shifted)
    if limit:
        from causal import hits
        from coupled_repair import edge_mat, material_rows
        from scipy.optimize import minimize
        from scipy.sparse import vstack
        from unbend import length as size

        tested = set()
        contacts = []
        for _ in range(limit):
            test = x.copy()
            u = shifted.reshape(-1, 3)
            test[mobile] = x[mobile] + u * np.minimum(1.0, 5.0 / size(u).clip(1.0e-6))[:, None]
            i, j, _ = hits(test[T])
            conflicts = mobile[T[i]].any(1) | mobile[T[j]].any(1)
            current = set(zip(i[conflicts], j[conflicts])) - tested
            if not current:
                break
            i, j = np.asarray(sorted(current)).T
            terms = material_rows(x, T, i, j)
            if terms is None:
                break
            a0, b0, d0, goal = terms
            tested.update(current)
            support = edge_mat(a0, b0, d0, n)[:, mobile.repeat(3)]
            contacts.append((support, np.minimum(goal, 0.35)))
            B = vstack([i[0] for i in contacts], format="csr")
            low = np.concatenate([i[1] for i in contacts])

            def value(u):
                du = K @ u
                prob = np.minimum(0.0, B @ u - low)
                leak = np.minimum(0.0, H @ u - bound)
                return (
                    0.5 * (u @ du + gain * leak @ leak + 8 * gain * prob @ prob),
                    du + gain * (H.T @ leak + 8 * (B.T @ prob)),
                )

            shifted = minimize(
                value, shifted, method="L-BFGS-B", jac=True, options=dict(maxiter=60, ftol=1.0e-8, maxcor=5)
            ).x
    step = np.zeros_like(x)
    step[mobile] = shifted.reshape(-1, 3)
    step *= np.minimum(1.0, 5.0 / length(step).clip(1.0e-6))[:, None]
    # Preserve the direction of every fine face as well as the original
    # controls. Roll back only its incident variables, using the same value
    # on UV seams and front/back duplicates.
    active = np.r_[z["active"], r["active"]] & ~bad & (length(dirs) > 0.99)
    allowed = area * 0.10
    for _ in range(16):
        changed = dot(normal((F @ (x + step))[faces]), dirs)
        unsafe = (changed < allowed - 1.0e-7) & active
        if not unsafe.any():
            break
        index = np.unique(F[faces[unsafe].ravel()].indices)
        step[index] *= 0.6
    else:
        return
    return step[alias], dict(
        contacts=len(bound),
        peak=float(length(step).max()),
        mobile=int(mobile.sum()),
        residual=float(np.mean(np.maximum(bound - H @ step[mobile].ravel(), 0.0))),
    )
