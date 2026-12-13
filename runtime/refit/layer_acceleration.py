"""Fast paths for normalized layer inequalities C x >= b."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags
from scipy.sparse.linalg import factorized


def infeasible(C, b, tolerance):
    """Only skip a stage if even relaxed constraints are inconsistent."""
    if not len(b) or np.max(b) <= tolerance:
        return False
    try:
        result = linprog(np.zeros(C.shape[1]), -C, -b + 2*tolerance,
                         bounds=(None, None), method="highs",
                         options={"time_limit": 1.0})
    except (RuntimeError, ValueError):
        return False
    return result.status == 2


def _limit(v, dv):
    negative = dv < 0
    return min(1., np.min(-v[negative] / dv[negative], initial=1.))


def interior(Q, C, b, tol):
    """Try the cold vector QP. Return None to keep the existing iterative solve."""
    if not len(b) or not Q.shape[0]:
        return None
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            return _predict_correct(Q, C, b, tol)
    except (RuntimeError, FloatingPointError, ValueError):
        return None


def _predict_correct(Q, C, b, tol):
    # Minimize x.T Q x / 2 subject to C x - b = s, s >= 0.
    # Both the slack s and its multiplier y stay strictly positive.
    x = np.zeros(Q.shape[0])
    s = np.maximum(-b, 1.)
    y = np.ones(len(b))
    CT = C.T.tocsc()
    for iteration in range(35):
        gap = C @ x - b
        r = gap - s
        d = Q @ x - CT @ y
        mu = s @ y / len(y)
        primal = np.max(abs(r))
        dual = np.max(abs(d))
        if not np.isfinite(mu) or mu <= 0:
            return None
        if max(primal, dual, np.max(s*y), np.max(abs(np.minimum(gap, y)))) < tol*.1:
            return x, iteration, float(primal), float(dual)

        # Reuse the same sparse factor for predictor and centering correction.
        w = y / s
        solve = factorized((Q + CT @ (diags(w) @ C)).tocsc())

        def step(g):
            dx = solve(-d - CT @ (g/s + w*r))
            ds = C @ dx + r
            dy = -g/s - w*ds
            return dx, ds, dy

        _, ds, dy = step(s*y)
        affine = (s + _limit(s, ds)*ds) @ (y + _limit(y, dy)*dy)
        sigma = (affine / (len(y)*mu))**3
        dx, ds, dy = step(s*y + ds*dy - sigma*mu)
        del solve
        ap = .995 * _limit(s, ds)
        ad = .995 * _limit(y, dy)
        x += ap*dx
        s += ap*ds
        y += ad*dy
    return None
