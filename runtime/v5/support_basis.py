import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from gradient_support import stiffness
from panel_support import ramp
from panel_support import graph
from panel_support import stencil
from panel_support import pack
from adjacent_motion import inspect


def articulation_scale(z, data, length_mm):
    """Resolve fine joint branches from the selected bind, in model space."""
    b = data["body"]
    names = list(b["rigNames"])
    support = set(b["names"])
    parents = np.asarray(b["parents"])
    p = b["bind"][:, :3, 3]
    scale = np.ones(len(data["x"]))
    for i, name in enumerate(names):
        if not name.startswith("j_te_"):
            continue
        children = np.array([j for j in np.flatnonzero(parents == i) if names[j] in support], int)
        if len(children) < 2:
            continue
        # Palm branches include an opposed thumb. Median nearest spacing
        # gives the separation between adjacent fingers on this skeleton.
        d = np.linalg.norm(p[children, None] - p[None, children], axis=2)
        d[d < 0.001] = np.inf
        spacing = np.median(d.min(1))
        if not np.isfinite(spacing):
            continue
        # The root of a finger also moves the palm. A cuff covering
        # just those knuckles does not establish a separate finger tube.
        # Require actual support further down the same branch, measured
        # by cloth area rather than the density of the input triangulation.
        t = data["t"]
        a, b0, c = data["x"][t].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b0 - a, c - a), axis=1)
        occupied = np.zeros(len(scale))
        for child in children:
            chain = {child}
            for j, parent in enumerate(parents):
                if parent in chain:
                    chain.add(j)
            tip = np.isin(z["names"], [names[j] for j in chain if j != child])
            if not tip.any():
                continue
            carried = data["goal"][:, tip].sum(1)
            reach = (data["dist"] < spacing * 0.5) & data["free"]
            if area[((carried > 0.5) & reach)[t].sum(1) >= 2].sum() < 0.4 * spacing**2:
                continue
            occupied += carried + data["goal"][:, z["names"] == names[child]].sum(1)
        digit = occupied
        amount = ramp((digit - 0.03) / 0.65) * (1.0 - data["rigid"])
        width = np.clip(0.1 * spacing / length_mm, 0.05, 1.0)
        scale = np.minimum(scale, 1.0 - amount * (1.0 - width))
    return scale


def project(z, data, method, reach, *, digits=False):
    """Regularize the difference from the AF response on supported material.

    A gradient in the fitting body's own support is needed at e.g. an
    elbow. Smoothing the absolute gradient there freezes this movement.
    The two sides of the cloth still need the same response at contact.
    """
    x, t, w, goal = [data[k] for k in ("x", "t", "w", "goal")]
    near = ramp((reach - data["dist"]) / (0.60 * reach))
    related = ramp((data["chain"] - 0.25) / 0.55)
    free = ramp((0.48 - data["hanging"]) / 0.40) * ramp((0.2 - data["extra"]) / 0.18)
    span = near * related * free
    if not np.any(span > 1.0e-5):
        return z
    if "terms" not in data:
        data["terms"] = graph(x, t), stiffness(x, t), stencil(x, t)
    G, S, P = data["terms"]
    loaded = span > 1.0e-5
    for _ in range(2):
        loaded |= (abs(P) @ loaded.astype(float)) > 1.0e-7
        loaded[np.unique(t[loaded[t].any(1)])] = True
    mobile = loaded & data["free"] & (data["extra"] < 0.3)
    if not mobile.any():
        return z
    if method == "skin":
        # The local solver can keep the skin response where it is known
        # with high confidence. Use the existing material field elsewhere.
        align = near * related * free
        force = 58.0 * align**2
        fade = align
        stiffness_mm, drag_mm, contact_mm = 12.0, 9.0, 40.0
    elif method == "inlay":
        fraction = np.zeros(len(x))
        fraction[data["alias"][z["t"][z["active"] & (z["typ"] == 1)]]] = 1.0
        align = span * (0.25 + 0.75 * fraction)
        force = 14.0 * span**2 + 40.0 * align**2
        fade = 0.65 * align
        stiffness_mm, drag_mm, contact_mm = 20.0, 14.0, 50.0
    elif method == "sheet":
        align = span * ramp((16.0 - data["dist"]) / 11.0) * (1.0 - data["rigid"])
        force = 14.0 * span**2 + 24.0 * align**2
        fade = 0.5 * align
        stiffness_mm, drag_mm, contact_mm = 21.0, 14.0, 50.0
    elif method == "clear":
        align = span * ramp((8.0 - data["dist"]) / 6.0)
        force = 14.0 * span**2 + 50.0 * align**2
        fade = 0.2 * align
        stiffness_mm, drag_mm, contact_mm = 21.0, 14.0, 50.0
    else:
        raise ValueError(method)
    hold = 1.0 + force + 16.0 * ramp(data["hanging"] / 0.4) + 9.0 * (1.0 - span) ** 2
    if digits:
        # The same regularizer in local units. Raising the confidence
        # leaves the physical graph symmetric at the hand transition.
        hold /= articulation_scale(z, data, stiffness_mm) ** 2
    prior = (goal - w) * span[:, None] * hold[:, None]
    prior[~mobile] = 0.0
    hold += np.minimum(30.0, 40.0 * np.maximum(0.0, -(G @ (~mobile).astype(float))))
    # Apply lower penalties only where *both* the nearest skin target
    # and the garment support are unambiguous. The stiffness on the
    # displacement field keeps the transition continuous.
    softness = np.sqrt(1.0 - 0.94 * fade)
    H = diags(softness)
    S0 = G * stiffness_mm**2
    C = contact_mm**2 * P
    A = diags(hold) + drag_mm**2 * (G + 0.8 * S + 2.0 * P) + C
    # Make the regularizer translation invariant. Subtract the row
    # sum of the restricted operator (constant fields have zero cost).
    local = H @ S0 @ H
    rows = np.asarray(local.sum(1)).ravel()
    # Keep the full short-altitude penalty. Unlike the graph, its
    # off-diagonal entries need not all be nonpositive.
    local = local - diags(rows) + S * stiffness_mm**2
    A = A + local
    rhs = prior - local @ w - C @ w
    sub = mobile.nonzero()[0]
    change = splu(A.tocsc()[sub][:, sub]).solve(rhs[sub])
    packed = z["w"][data["head"]].copy()
    packed[mobile] = pack((w[mobile] + change).clip(0.0, 1.0))
    if not np.all(packed.sum(1) == 255):
        raise ValueError("Lost normalized support")
    return dict(z, w=packed[data["alias"]])


def owned(z, h, b, paths, *, tubes=False):
    from side_support import oriented

    if not np.any(h["legSide"]):
        return z
    field = inspect(z, h, b, paths)
    return oriented(field, z, h["legSide"], "tube" if tubes else "flare", h)
