import numpy as np
from unbend import normal
from unbend import length
from free_response import coordinates
from free_response import ramp


def gauge(z, h, b, mode):
    from race import pbd, racepos

    x = z["x"]
    t = z["t"][z["active"]]
    parent = z["parent"][z["source"][z["active"]]]
    drape = h["kind"][parent] == 1
    if not drape.any():
        return
    rig = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
    hip = rig["j_asi_a_l"][1]
    leg = hip - rig["j_asi_b_l"][1]
    width = abs(rig["j_ude_a_l"][0])
    if not (180.0 < leg < 650.0 and 60.0 < width < 210.0):
        return

    def basis(X):
        down = (hip - X[:, 1]) / leg
        radius = abs(X[:, 0])
        # Near affine in each cross-section. The centre tapers to zero.
        hold = ramp((down + 0.39) / 0.53) * ramp((1.15 - down) / 0.96)
        hold *= ramp((3.15 - radius / width) / 0.84)
        if mode == "scale":
            lateral = radius / (width * 1.5)
        elif mode == "rim":
            lateral = ramp((radius / width - 0.45) / 1.08)
        elif mode == "arc":
            lateral = np.sin(np.minimum(radius / (1.48 * width), 1.0) * (np.pi / 2.0))
        else:
            raise ValueError(mode)
        return np.sign(X[:, 0]) * lateral * hold

    source, active = coordinates(z, h)
    names = list(z["names"])
    if any(k not in pbd for k in names):
        return
    old = racepos(source, z["w"].astype(float) / 255.0, names)
    faces = t[drape & active[t].all(1)]
    if not len(faces):
        return
    c = x[faces].mean(1)
    pull = basis(c)
    weight = length(normal(x[faces])) * pull**2
    # A side must expand over a material area, not just at a vertex.
    price = abs(c[:, 0]) - abs(old[faces].mean(1)[:, 0])
    select = (abs(pull) > 0.52) & (abs(c[:, 0]) > 0.72 * np.hypot(c[:, 0], c[:, 2]))
    values = []
    for sign in (-1, 1):
        mask = select & (sign * c[:, 0] > 0.0)
        if weight[mask].sum() < 1200.0:
            return
        local = price[mask] / abs(pull[mask])
        mass = weight[mask]
        order = np.argsort(local, kind="stable")
        values.append(local[order][np.searchsorted(mass[order].cumsum(), 0.55 * mass.sum())])
    goal = min(min(values) * 1.25, np.mean(values), 15.0)
    if goal < 1.0:
        return
    # Share one amplitude. Keep a local obstruction from preventing
    # the opposite end of an otherwise free panel from settling.
    pins = np.r_[z["skinPins"], z.get("slotPins", np.empty(0, int))]
    locked = z["sample"][pins][z["sw"][pins] > 1.0e-8]
    from flank_domain import plan

    return plan(x, t, b, basis(x), goal, locked, 145.0)
