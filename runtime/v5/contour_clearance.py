import numpy as np
from unbend import matrices
from unbend import unit
from unbend import normal
from unbend import length
from independent_repairs import material_pairs
from shell_fit import vd
from scoring import audit


def visible(q, body):
    a = q["x"][q["t"][q["active"]]]
    hits = audit.c.contacts(a, body)[1]
    sites = hits[hits[:, 1] >= len(a), 4:7]
    if not len(sites):
        return
    raw = audit.render(a, body, sites, 0.5)
    pix = np.column_stack((np.zeros(len(raw)), raw))
    pix = pix[audit.mask(pix)]
    groups = []
    for i in np.unique(pix[:, 1]):
        pts = pix[pix[:, 1] == i]
        # Include a reserve before the native writer rounds positions.
        # Qualification independently uses the original 25 mm² threshold.
        groups.append(pts[audit.patches(pts, 0.5) >= 20])
    if not groups:
        return
    pix = np.vstack(groups)
    if not len(pix):
        return
    return pix


def project(z, r, pin, b, stock, pix, margin=0.35, authored=False):
    # Only outward-facing contact with the adjacent body surface. This
    # excludes an opposite limb travelling in front of the garment.
    F, x, faces, dirs, area, scale, bad, fixed, alias = matrices(z, r, pin)
    a, c = material_pairs(r)
    n = len(x)
    rows = F[n + a] - F[n + c]
    rows.eliminate_zeros()
    fixed[rows.indices] = True
    body = b["x"][b["t"]]
    live = np.flatnonzero(z["active"])[np.unique(pix[:, 4].astype(int))]
    vertices = alias[z["t"][live]]
    points = np.unique(vertices)
    d, _, _, _, norm, gap = vd.surface(x[points], body, vd.normals(body))
    cloth = unit(normal(x[vertices]))
    idx = np.searchsorted(points, vertices)
    aligned = (norm[idx] * cloth[:, None, :]).sum(2) > 0.3
    # A parent intentionally crossing the whole body (waist cap, axilla
    # return) cannot become a newly exterior patch at an inlaid corner.
    parents = z["parent"][z["source"][live]]
    orig = r["x"][r["t"][parents]]
    probe = np.concatenate((orig, orig.mean(1)[:, None, :]), axis=1)
    source = vd.surface(probe.reshape(-1, 3), stock, vd.normals(stock))[-1].reshape(-1, 4)
    exposed = ((source.max(1) > -0.5) & (source[:, 3] > -8.0)) | authored
    selected = np.unique(idx[aligned & exposed[:, None]])
    eligible = (gap < -0.01) & (d < 8.0) & (~fixed[points])
    selected = selected[eligible[selected]]
    if not len(selected):
        return
    step = np.zeros_like(x)
    step[points[selected]] = norm[selected] * np.clip(margin - gap[selected], 0.0, 4.5)[:, None]
    return step[alias], dict(points=len(selected), peak=float(length(step).max()))


def decision(z, r, pin, b, stock, *, assembly=True, source=None, arc=None):
    from fit_queries import session
    from material_policy import conditions, feasible
    from sheet_pressure import field

    info = {}
    authored = False
    with session(facing=True):
        pixels = visible(z, b["x"][b["t"]])
        if pixels is None:
            return z, info
        info.update(area=len(pixels) / 64.0)
        if source is not None:
            from material_origin import risk

            live, origin = risk(z, source, pixels, stock)
            if not live.any() and origin["known"] > 0.8:
                # The clothing can replace stock skin under a visible patch.
                # Verify the parent against the actual drawn source first.
                from source_surface import visible as exterior

                face = np.flatnonzero(z["active"])[pixels[:, 4].astype(int)]
                parent = z["parent"][z["source"][face]]
                selected = np.unique(parent)
                live = exterior(r, stock, selected).sum(1)[parent] >= 3
                authored = True
                info["authored"] = int(live.sum())
            pixels = pixels[live]
            info.update(origin=origin, eligible=len(pixels) / 64.0)
            if not len(pixels):
                return z, info
        candidate = project(z, r, pin, b, stock, pixels, authored=authored)
        before = None
        if candidate is not None:
            before = conditions(z, r, pin, b)
            delta, meta = candidate
            trial = dict(z, x=z["x"] + delta)
            after = conditions(trial, r, pin, b)
            if feasible(before, after) and (after[0][0] <= before[0][0] * 0.90):
                return trial, dict(info, **meta, after=float(after[0][0]), kind="direct")
        if arc is not None and len(pin) and not authored:
            from edge_support import anchors

            touched = z["t"][z["active"]][np.unique(pixels[:, 4].astype(int))].ravel()
            if len(anchors(z, pin, touched)) >= 2:
                if before is None:
                    before = conditions(z, r, pin, b)
                refined = arc(z, r, pin, touched, before)
                if refined is not None:
                    trial, locks, after = refined
                    if after[0][0] <= before[0][0] * 0.90:
                        info.update(kind="arc", points=len(locks) - len(pin), after=float(after[0][0]))
                        return trial, info
        if assembly:
            use = field(z, r, pin, b, None if authored else stock, radius=5.0, binding=1.0, limit=5, pixels=pixels)
            if use is not None:
                if before is None:
                    before = conditions(z, r, pin, b)
                delta, meta = use
                from clearance_limit import allowance

                fraction = allowance(z, r, delta)
                if fraction < 0.01:
                    return z, info
                trial = dict(z, x=z["x"] + fraction * delta)
                meta = dict(meta, appliedFraction=fraction)
                after = conditions(trial, r, pin, b)
                if feasible(before, after) and after[0][0] <= before[0][0] * 0.90:
                    return trial, dict(info, **meta, after=float(after[0][0]), kind="assembly")
        return z, info
