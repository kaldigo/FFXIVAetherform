import numpy as np
from unbend import normal
from unbend import length
from free_response import ramp


def measure(x, t, mass, hip, knee, half):
    size = hip - knee
    if size < 150.0 or half < 20.0:
        return 0.0, 0.0
    active = t[(mass[t].max(1) > 0.025)]
    if not len(active):
        return 0.0, 0.0
    cells = x[active]
    area = length(normal(cells)) * mass[active].mean(1) * 0.5
    points = cells.mean(1)
    depth = (hip - points[:, 1]) / size
    total = area.sum()
    if total < 1.0e-6:
        return 0.0, 0.0
    lower = area @ ramp((depth - 0.90) / 0.42) / total
    mid = area * ramp((depth + 0.04) / 0.15) * ramp((0.76 - depth) / 0.34)
    azimuth = (np.arctan2(points[:, 0], points[:, 2]) / np.pi + 1.0) * 6.0
    # Spread a face's load over the two nearest sectors. Measure coverage,
    # never thickness. A deep ruffle cannot substitute for a missing side.
    start = azimuth.astype(int)
    end = azimuth - start
    spread = np.bincount(start % 12, mid * (1.0 - end), minlength=12) + np.bincount(
        (start + 1) % 12, mid * end, minlength=12
    )
    wrapped = np.minimum(1.0, spread / (size * half * 0.115)).mean()
    return float(wrapped), float(lower)


def allowance(x, t, mass, hip, knee, half):
    wrapped, lower = measure(x, t, mass, hip, knee, half)
    return float(ramp(np.asarray((wrapped - 0.55) / 0.32)) * (1.0 - ramp(np.asarray((lower - 0.015) / 0.15))))


def turn(x, w, hip, knee, half, amount):
    """Shift between directions at each tier without adding extra leg mass."""
    y = (hip - x[:, 1]) / (hip - knee)
    a = abs(x[:, 0])
    forward = x[:, 2] / np.hypot(a, x[:, 2]).clip(1.0)
    local = amount * ramp((y + 0.05) / 0.30) * (1.0 - ramp((y - 0.42) / 0.52))
    back = ramp((-forward - 0.08) / 0.62)
    front = ramp((forward - 0.48) / 0.48)
    centre = ramp((1.2 - a / half) / 1.04)
    # The outward leg of the side hinge can drive a rear panel into
    # the thigh. Keep the upper part over the back on its rear hinge.
    sheet = w.copy()
    value = sheet[:, 1] * (local * back)[:, None, None]
    sheet[:, 2] += value
    sheet[:, 1] -= value
    # The centre of a wide front panel shares some lift from both hips.
    value = sheet[:, 0] * (0.36 * local * centre * front)[:, None, None]
    sheet[:, 1] += value
    sheet[:, 0] -= value
    # As the panel wraps onto one thigh, less of its load crosses the
    # midline. Continuous on the centreline and at the upper seam.
    hand = np.where(x[:, 0] >= 0.0, 1.0, -1.0)
    other = np.where((hand > 0.0)[:, None, None], sheet[:, :, :, 1], sheet[:, :, :, 0])
    bias = hand * ramp(a / half) * local * ramp((forward + 0.18) / 0.65)
    share = bias[:, None, None] * other
    sheet[:, :, :, 0] += share
    sheet[:, :, :, 1] -= share
    return sheet


def rotate(q, field, cols, hip, knee, half, gain):
    mass = field[:, cols].sum(1)
    amount = gain * allowance(q["x"], q["t"], mass, hip, knee, half)
    if amount <= 1.0e-8:
        return
    # Rigid accessories already have a common movement address. A point
    # on the part must not be reclassified by the angle of its own corner.
    ids = np.flatnonzero(q["free"] & (q["extra"] < 0.2) & (q["rigid"] < 0.01) & (mass > 0.025))
    if not len(ids):
        return
    w = field[np.ix_(ids, cols)].reshape(-1, 3, 3, 2)
    updated = turn(q["x"][ids], w, hip, knee, half, amount)
    field[np.ix_(ids, cols)] = updated.reshape(-1, len(cols))
