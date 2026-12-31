import numpy as np
from material_policy import conditions
from material_policy import feasible
from source_surface import exposed_zone
from warp_field import inflate
from unbend import correct as orient


def attempt(
    sheet,
    q,
    g,
    cleared,
    ref,
    data,
    profile,
    pin,
    preserve,
    protect,
    axis,
    spacing,
    tie,
    radius,
    log,
    finished=False,
):
    b = data["b"]
    support = exposed_zone(q, g, b, ref, sheet.c.stock, "connected")
    if support is None:
        return
    if finished:
        cleared = g
    # Identify children by their authored face. Include occupied AF
    # neighbours in the mechanical graph but not the pressure targets.
    original = ref["t"][cleared["parent"][cleared["source"]]]
    selected = (support[original].min(1) > 0.5) & cleared["active"]
    if not selected.any():
        return
    field = np.zeros(len(cleared["x"]))
    field[cleared["t"][selected]] = 1.0
    current = dict(cleared, outerSupport=field, outerAxis=axis, outerReach=42.0, outerLength=spacing)
    current.pop("sourceSurface", None)
    # Only an identified exposed sample can acquire a positive deficit.
    current["clearanceOffset"] = np.full(len(field), -60.0)
    prior = conditions(g, ref, pin, b)
    fresh = inflate(current, pin, b, np.inf, radius, 2.2, tie, False, reference=ref, paired=True)
    for name in ("outerSupport", "outerAxis", "outerReach", "outerLength", "clearanceOffset"):
        fresh.pop(name, None)
    fresh, _ = orient(fresh, ref, pin, expand=True)
    fresh, _ = sheet.correct(fresh, ref, pin, b, skin=True, local=True, spacing=True)
    shield = sheet.guard_cells(fresh, 2.5) if protect else None
    trial = fresh if finished else sheet.cut(fresh, data, ref, profile, preserve=preserve, shield=shield)
    after = conditions(trial, ref, pin, b)
    log.update(
        skinAfter=float(after[0][0]),
        trialContact=float(after[0][2]),
        trialFlags=int(after[0][3:].sum()),
        trialLost=int(np.sum(after[2] & ~prior[2])),
    )
    if feasible(prior, after) and after[0][0] + 0.01 < prior[0][0]:
        return trial, pin, dict(applied=True, skinAccepted=float(after[0][0]), retained=int(selected.sum()))
    return g, pin, dict(applied=False, retained=int(selected.sum()))
