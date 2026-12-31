from panel_response import coordinates
from fit import pack
import numpy as np
from panel_response import basis

KEYS = ["j_sk_" + f + "_" + tier + "_" + s for f in "fsb" for tier in "abc" for s in "lr"]


def ramp(x):
    u = x.clip(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def measure(ref, height=8, sectors=11, elastic=0.2):
    x = ref["x"]
    t = ref["t"][ref["active"]]
    names = list(ref["names"])
    if not len(t) or not any(k in names for k in KEYS):
        return
    response = np.zeros((len(x), len(KEYS)))
    for column, k in enumerate(KEYS):
        if k in names:
            response[:, column] = ref["w"][:, names.index(k)]
    total = response.sum(1)
    e, f = (x[t[:, 1:]] - x[t[:, :1]]).transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(e, f), axis=1)
    # Reject detached non-drape material even if it occupies the same
    # angular sector as a free panel. Include the sewn end of a free face.
    incident = area * (total[t].max(1) > 0.28)
    mass = np.bincount(t.ravel(), weights=incident.repeat(3), minlength=len(x))
    live = (mass > 1.0e-7) & (x[:, 1] < 1060.0) & (total > 0.015)
    if live.sum() < 80:
        return
    p = x[live]
    w = mass[live] ** 0.65
    w /= w.sum()
    bands = max(4, min(height, int(np.ptp(p[:, 1]) / 90.0 + 1.5)))
    lo = round((max(130.0, np.percentile(p[:, 1], 1)) - 25.0) / 10.0) * 10.0
    hi = round((min(1050.0, np.percentile(p[:, 1], 99)) + 10.0) / 10.0) * 10.0
    if hi - lo < 90.0:
        return
    field = chart(p, bands, sectors, lo, hi)
    a = response[live].reshape(-1, 3, 3, 2)
    local = a.sum(3)
    force = local.sum(2)
    mid = local[:, :, 1:].sum(2)
    tip = local[:, :, 2]
    transverse = (a[:, :, :, 0] - a[:, :, :, 1]) * np.sign(p[:, 0])[:, None, None]
    twist = transverse[:, :, 1] + 2.0 * transverse[:, :, 2]
    target = np.column_stack((force, mid, tip, transverse.sum(2), twist))
    # The first penalty resolves unobserved regions. The second preserves
    # smooth hinge ramps and damps bends at the scale of a single cell.
    n = bands * sectors
    h = np.eye(n).reshape(bands, sectors, n)

    def energy(axis, order):
        D = np.diff(h, axis=axis, n=order).reshape(-1, n)
        return D.T @ D

    P = 0.0001 * (energy(0, 1) + energy(1, 1)) + 0.00045 * (energy(0, 2) + energy(1, 2))
    values = np.linalg.solve(field.T @ (w[:, None] * field) + elastic * P, field.T @ (w[:, None] * target))
    return dict(
        levels=bands,
        sectors=sectors,
        low=lo,
        high=hi,
        properties=np.rint(values.clip(-2.0, 2.0) * 48.0).astype(int).tolist(),
    )


def chart(p, levels, sectors, lo, hi):
    x = p.copy()
    x[:, 1] = 220.0 + 810.0 * (p[:, 1] - lo) / (hi - lo)
    return basis(x, levels, sectors)


def evaluate(p, field, twist):
    C = chart(p, field["levels"], field["sectors"], field["low"], field["high"])
    force, mid, tip, across, moment = np.split(C @ (np.asarray(field["properties"]) / 48.0), 5, axis=1)
    force = force.clip(0.0, 1.0)
    amount = force.sum(1)
    mid = mid.clip(0.0, force)
    tip = tip.clip(0.0, mid)
    support = np.stack([force - mid, mid - tip, tip], axis=-1)
    bias = (across / force.clip(0.04)).clip(-1.0, 1.0)
    if twist:
        offset = np.arange(3) - ((mid + tip) / force.clip(0.04))[:, :, None]
        spin = moment - bias * (mid + tip)
        scale = spin / ((support * offset**2).sum(2) + 0.08)
        change = scale[:, :, None] * offset
    else:
        change = 0.0
    lateral = (bias[:, :, None] + change).clip(-1.0, 1.0) * (p[:, 0] / 15.0).clip(-1.0, 1.0)[:, None, None]
    distribution = support[:, :, :, None] * np.stack([0.5 + 0.5 * lateral, 0.5 - 0.5 * lateral], axis=3)
    return amount.clip(0.0, 1.0), distribution.reshape(-1, 18) / amount[:, None].clip(1.0e-7)
