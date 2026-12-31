import numpy as np
from free_response import ramp
from shell_fit import vd
from end_surface import parent
from end_surface import part_for


def bases(part, palette, slot):
    # This function is for body and leg garments. Gloves and shoes would
    # need their actual digit channels.
    if slot not in ("_top", "_dwn"):
        raise ValueError("Expected body or legs")
    axis = ["j_ude_b_", "n_hte_", "j_te_"] if slot == "_top" else ["j_asi_c_", "j_asi_d_"]
    keys = [k + s for s in "lr" for k in axis]
    if not set(keys) <= set(palette):
        return
    columns = [palette.index(k) for k in keys]
    w = np.zeros((len(part["x"]), len(keys)))
    for j, k in enumerate(part["names"]):
        mapped = parent(str(k), part_for(slot), keys)
        w[:, keys.index(mapped)] += part["w"][:, j]
    if not np.allclose(w.sum(1), 1.0, rtol=0, atol=0.00001):
        raise ValueError("Incomplete terminal coverage")
    return columns, w


def attached(z, q, part, slot, reach):
    p = bases(part, list(z["names"]), slot)
    if p is None:
        return
    cols, W = p
    current = q["w"][:, cols]
    mass = current.sum(1)
    selected = (mass > 0.15) & q["free"] & (q["rigid"] < 0.2) & (q["extra"] < 0.15)
    active = np.flatnonzero(selected)
    if not len(active):
        return
    mesh = part["x"][part["t"]]
    d, j, bc, _, _, gap = vd.surface(q["x"][active], mesh, vd.normals(mesh))
    support = np.einsum("ij,ijk->ik", bc, W[part["t"][j]])
    # The fitted forearm or shin is authoritative through its own side
    # of the boundary. Avoid coupling an unrelated patch at the same height.
    zone = ramp((q["dist"][active] - d + 0.25) / 3.0)
    zone *= ramp((reach - d) / (0.48 * reach)) * ramp((mass[active] - 0.15) / 0.55)
    zone *= ramp((0.16 - q["extra"][active]) / 0.12) * (1.0 - q["rigid"][active])
    sides = len(cols) // 2
    existing = current[active] / mass[active, None]
    same = (existing[:, :sides].sum(1) > 0.5) == (support[:, :sides].sum(1) > 0.5)
    valid = (zone > 0.00001) & same
    if not valid.any():
        return
    k = active[valid]
    return cols, k, zone[valid], mass[k, None] * (support[valid] - existing[valid])


def wrist(z, q, palm, classes):
    """Hand contribution for the existing sleeve solve on final cells."""
    action = attached(z, q, palm, "_top", 48.0)
    if action is None:
        return
    cols, ids, zone, displacement = action
    sides = q["w"][np.ix_(ids, cols)].reshape(len(ids), 2, -1).sum(2).argmax(1)
    factors = {"palm": 1.0, "hinged": 0.4, None: 0.0}
    zone *= np.asarray([factors[classes.get(side)] for side in "lr"])[sides]
    # Retain the prior anchor if projection would pull it off the palm.
    live = (zone > 0.00001) & (displacement.reshape(len(ids), 2, -1)[:, :, -1].sum(1) > 0.0)
    if live.any():
        return cols, ids[live], zone[live], displacement[live]
