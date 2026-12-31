from causal import hits
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import diags
from scipy.sparse import eye
from scipy.sparse import vstack
from scipy.optimize import minimize
from unbend import length
from unbend import dot
from unbend import unit
from unbend import normal
from unbend import matrices
from material_barrier import axes
from material_barrier import support
from independent_repairs import material_pairs
from race import pbd
import scoring


def material_rows(x, t, i, j):
    if not len(i):
        return
    u = t[i]
    v = t[j]
    A = x[u]
    B = x[v]
    n = axes(A, B)
    l, r = support(A, B, n)
    score = np.maximum(l, r)
    valid = length(n) > 0.99
    score[~valid] = -1.0e6
    # Prefer shallow directions. For faces sharing one boundary vertex,
    # a supporting plane can pass through the common anchor.
    pref = np.zeros(11)
    pref[:2] = 0.025
    k = np.argmax(score + pref, 1)
    idx = np.arange(len(i))
    nn = n[idx, k] * np.where(l[idx, k] >= r[idx, k], 1.0, -1.0)[:, None]
    live = score[idx, k] > -3.5
    a = u[live].repeat(3, 1).ravel()
    b = np.tile(v[live], (1, 3)).ravel()
    d = nn[live].repeat(9, axis=0)
    limit = np.where(np.any(u[live, :, None] == v[live, None, :], axis=(1, 2)), 0.018, 0.09)
    need = limit.repeat(9) - dot(x[b] - x[a], d)
    sel = (need > -0.55) & (a != b)
    if not sel.any():
        return
    return a[sel], b[sel], d[sel], need[sel]


def edge_mat(a, b, d, n):
    idx = (np.c_[a, b][:, :, None] * 3 + np.arange(3)).reshape(-1, 6)
    return coo_matrix(
        (np.c_[-d, d].ravel(), (np.arange(len(a)).repeat(6), idx.ravel())), shape=(len(a), 3 * n)
    ).tocsr()


def skin_rows(x, T, body):
    """Resolve the visible penetration on the actual supporting face.

    A triangle can bridge the fitting body even if its three corners
    have positive clearance. Scatter the constraint by barycentric area.
    """
    import v4_deformation as vd

    A = x[T]
    H = scoring.audit.c.contacts(A, body)[1]
    sites = H[H[:, 1] >= len(A), 4:7]
    if not len(sites):
        return
    pixels = scoring.audit.render(A, body, sites, 0.5)
    pixels = pixels[(pixels[:, 6] >= 0.5) & (pixels[:, 7] >= 0.5)]
    if not len(pixels):
        return
    # Merge coincident views of each support, retaining the deepest sample.
    uv = pixels[:, 9:11]
    keys = np.c_[pixels[:, 3], np.round(uv * 8)]
    index = np.argsort(-pixels[:, 6], kind="stable")
    ids = index[np.unique(keys[index], axis=0, return_index=True)[1]]
    bc = np.c_[1.0 - uv[ids].sum(1), uv[ids]].clip(0, 1)
    f = pixels[ids, 3].astype(int)
    pts = np.einsum("ij,ijk->ik", bc, A[f])
    d, _, _, _, n, gap = vd.surface(pts, body, vd.normals(body))
    good = (gap < 0.20) & (d < 12.0) & (dot(n, unit(normal(A[f]))) > 0.3)
    if not good.any():
        return
    f = f[good]
    bc = bc[good]
    n = n[good]
    col = (T[f, :, None] * 3 + np.arange(3)).reshape(-1, 9)
    C = coo_matrix(
        ((bc[:, :, None] * n[:, None, :]).ravel(), (np.arange(len(f)).repeat(9), col.ravel())),
        shape=(len(f), len(x) * 3),
    ).tocsr()
    return C, np.minimum(0.55 - gap[good], 3.0)


def solve(z, r, pin, b, steps=4, skin=False, local=False, isolate=False, spacing=False):
    full, points, faces, directions, area, scale, flags, locked, alias = matrices(z, r, pin)
    n = len(points)
    m = len(z["t"])
    T = alias[z["t"][z["active"]]]
    src = r["t"][r["active"]]
    stock = scoring.racepos(r["x"], r["w"], r["names"]) if all(k in pbd for k in r["names"]) else r["x"]
    linked = scoring.audit.linked(stock[src]) if len(src) >= 40 else None
    if linked is not None and len(linked[0]):
        l, k, bc, gap = linked
        L = full[(n + src[l]).ravel()]
        R = (
            coo_matrix(
                (bc.ravel(), (np.arange(len(k)).repeat(3), (n + src[k]).ravel())),
                shape=(len(k), full.shape[0]),
            ).tocsr()
            @ full
        )
        H = R - (L[::3] + L[1::3] + L[2::3]) / 3
        side = np.sign(gap)
    else:
        H = L = None

    def gaps(x):
        if H is None:
            return np.zeros(0), np.empty((0, 3))
        nn = unit(normal((L @ x).reshape(-1, 3, 3))) * side[:, None]
        return dot(H @ x, nn), nn

    # Two sheets can pass the standing intersection check even after a
    # substantial loss of their authored gap. Preserve a clearance reserve
    # before they move. The target stays fixed during the nonlinear solve.
    spacing = spacing and H is not None
    if spacing:
        margin = np.minimum(4.0, abs(gap))
        original = gaps(points)[0]
        margin = np.minimum(margin, np.maximum(0.15, original + 1.4))
        mass = length(normal(stock[src[l]]))
        mass /= max(1.0e-8, mass.sum())

        def loss(y):
            return mass @ np.minimum(0.0, gaps(y)[0] - margin) ** 2

    # The cut vertices used by skin attachments and all source edge copies
    # whose coordinates differ only in the last digits must stay fixed.
    a, c = material_pairs(r)
    edge = full[n + a] - full[n + c]
    edge.eliminate_zeros()
    locked[edge.indices] = True
    body = b["x"][b["t"]]
    edges = np.unique(np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)

    def evaluate(x):
        A = x[T]
        exposure, peak, _, skin, contact, *_ = scoring.measure(A, body, 0.5)
        i, j, v = hits(A)
        orient = dot(normal((full @ x)[faces]), directions)
        reverse = gaps(x)[0] < -0.10
        return np.array([exposure, peak, contact, v.sum(), reverse.sum()]), orient, reverse, i, j

    x = points.copy()
    init = evaluate(x)
    current = init
    observed = flags.copy()
    active = np.r_[z["active"], r["active"]] & (length(directions) > 0.99)
    trace = []
    for turn in range(steps):
        costs, orient, reverse, i, j = current
        rows = material_rows(x, T, i, j)
        if isolate and (observed.any() or reverse.any()):
            # An unrelated contact repair must not block a patch that is
            # already reversed. Treat pre-existing contacts as constraints
            # on acceptance instead of forcing them all to move as well.
            rows = None
        blocks = []
        bounds = []
        factor = []
        if skin and costs[0] > 0.001 and not (isolate and (observed.any() or reverse.any())):
            skin_block = skin_rows(x, T, body)
            if skin_block:
                R, target = skin_block
                blocks.append(R)
                bounds.append(target)
                factor.append(np.full(len(target), 1.8))
        if rows:
            a, c, d, goal = rows
            blocks.append(edge_mat(a, c, d, n))
            bounds.append(goal)
            factor.append(np.ones(len(goal)))
        constrained = reverse
        if local and H is not None and not isolate:
            gv, gn = gaps(x)
            want = margin if spacing else np.minimum(0.32, 0.55 * abs(gap))
            constrained = gv < want
        if constrained.any():
            gv, gn = gaps(x)
            ix = np.where(constrained)[0]
            J = H[ix].tocoo()
            blocks.append(
                coo_matrix(
                    (
                        (J.data[:, None] * gn[ix[J.row]]).ravel(),
                        (J.row.repeat(3), (J.col[:, None] * 3 + np.arange(3)).ravel()),
                    ),
                    shape=(len(ix), 3 * n),
                ).tocsr()
            )
            bounds.append(np.minimum((want[ix] if local and not isolate else 0.08) - gv[ix], 2.0))
            factor.append(np.full(len(ix), 1.5))
        if observed.any():
            B = full[faces[observed].ravel()]
            u = (B @ x).reshape(-1, 3, 3)
            g = np.cross(
                u[:, [1, 2, 0]] - u[:, [2, 0, 1]], (directions[observed] / scale[observed, None])[:, None]
            )
            s = B.tocoo()
            blocks.append(
                coo_matrix(
                    (
                        (s.data[:, None] * g.reshape(-1, 3)[s.row]).ravel(),
                        ((s.row // 3).repeat(3), (s.col[:, None] * 3 + np.arange(3)).ravel()),
                    ),
                    shape=(len(u), 3 * n),
                ).tocsr()
            )
            bounds.append(np.clip(0.02 - orient[observed] / scale[observed], 0.01, 2.0))
            factor.append(np.full(len(u), 3.0))
        if not blocks:
            break
        C = vstack(blocks, format="csr")
        mobile = np.zeros(n, bool)
        mobile[C.indices // 3] = True
        if skin:
            mobile[edges[mobile[edges].any(1)]] = True
        mobile &= ~locked
        if not mobile.any():
            break
        idx = np.flatnonzero(mobile)
        weights = np.concatenate(factor)
        C = diags(weights) @ C[:, mobile.repeat(3)]
        target = weights * np.concatenate(bounds)
        touched = np.diff(full[:, mobile].indptr) > 0
        act = active & touched[faces].any(1)
        A = full[faces[act].ravel()]
        B = A[:, mobile]
        base0 = (A @ x).reshape(-1, 3, 3)
        dirs = directions[act] / scale[act, None]
        lower = np.minimum(0.32 * orient[act], orient[act]) / scale[act]
        lower[observed[act]] = np.minimum(0.02, lower[observed[act]] + 0.75)
        u, v = edges[mobile[edges].any(1)].T
        J = coo_matrix(
            (np.tile([1.0, -1.0], len(u)), (np.arange(len(u)).repeat(2), np.c_[u, v].ravel())),
            shape=(len(u), n),
        ).tocsr()[:, mobile]
        K = eye(len(idx), format="csr") + (1.0 if skin else 0.25) * (J.T @ J)

        def fun(dx, gain):
            D = dx.reshape(-1, 3)
            err = np.minimum(C @ dx - target, 0)
            Y = base0 + (B @ D).reshape(-1, 3, 3)
            deficit = np.minimum(dot(normal(Y), dirs) - lower, 0.0)
            grad = np.cross(Y[:, [1, 2, 0]] - Y[:, [2, 0, 1]], (deficit[:, None] * dirs)[:, None]).reshape(
                -1, 3
            )
            s = K @ D
            return 0.5 * (
                dx @ s.ravel() + gain * (err @ err + 12.0 * (deficit @ deficit))
            ), s.ravel() + gain * (C.T @ err + 12.0 * (B.T @ grad).ravel())

        dx = np.zeros(3 * len(idx))
        for gain in (5.0, 85.0):
            dx = minimize(
                fun,
                dx,
                args=(gain,),
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=30, maxcor=5, ftol=1.0e-8),
            ).x
        step = np.zeros_like(points)
        step[idx] = dx.reshape(-1, 3)
        # Back off only the offending incident patch. A distant small cell
        # cannot veto a successful correction elsewhere.
        for _ in range(10):
            test = x + step
            live_normal = normal((A @ test).reshape(-1, 3, 3))
            bad = dot(live_normal, directions[act]) < np.minimum(0.15 * orient[act], orient[act]) - 1.0e-9
            if local:
                bad |= (
                    (~observed[act]) & (dot(live_normal, directions[act]) < 0) & (length(live_normal) > 0.01)
                )
            unsafe = A[bad.repeat(3)].indices
            if H is not None:
                fail = (gaps(test)[0] < -0.095) & ~reverse
                if fail.any():
                    unsafe = np.r_[unsafe, H[fail].indices, L[fail.repeat(3)].indices]
            unsafe = np.union1d(unsafe, np.flatnonzero(length(test - points) > (6.0 if skin else 3.0)))
            if not len(unsafe):
                break
            step[unsafe] *= 0.5 if _ < 8 else 0.0
        if length(step).max() < 0.0002:
            break
        accepted = False
        for gain in (1.0, 0.5, 0.25, 0.1, 0.04) if isolate else (1.0, 0.5, 0.25):
            y = x + gain * step
            trial = evaluate(y)
            score, sign, rev = trial[:3]
            new = (sign < 0) & observed
            if (
                (score > costs + 0.001).any()
                or (rev & ~reverse).any()
                or np.any((sign < 0) & (orient >= 0) & active)
            ):
                continue
            if not (
                np.any(score < costs - 0.01)
                or new.sum() < observed.sum()
                or (spacing and loss(y) + 1.0e-6 < loss(x))
            ):
                continue
            current = trial
            x = y
            observed = new
            accepted = True
            trace.append([turn, gain, *score.tolist(), int(new.sum())])
            break
        if local and not accepted:
            from independent_repairs import retain

            original = dict(z, x=z["x"] + (x - points)[alias])
            retained = retain(original, dict(original, x=original["x"] + step[alias]), r, pin, b)
            if retained is not original:
                active_id = np.unique(alias, return_index=True)[1]
                y = x + (retained["x"] - original["x"])[active_id]
                trial = evaluate(y)
                score, sign, rev = trial[:3]
                new = (sign < 0) & observed
                if (
                    np.all(score <= costs + 0.001)
                    and not np.any(rev & ~reverse)
                    and not np.any((sign < 0) & (orient >= 0) & active)
                    and (
                        np.any(score < costs - 0.01)
                        or new.sum() < observed.sum()
                        or (spacing and loss(y) + 1.0e-6 < loss(x))
                    )
                ):
                    current = trial
                    x = y
                    observed = new
                    accepted = True
                    trace.append([turn, -1.0, *score.tolist(), int(new.sum())])
        if not accepted:
            break
    if not trace:
        return z, {}
    return dict(z, x=z["x"] + (x - points)[alias]), dict(
        before=init[0].tolist(), history=trace, maxShift=float(length(x - points).max())
    )
