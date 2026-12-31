import numpy as np
import shell_fit
from folded_edge import partners
from folded_edge import identify
from hem_decision import seat
from hem_decision import protection


def cell_domain(h, reference, pin):
    """Keep the material edges used by a registered raised layer."""
    from address_lock import support_patches

    groups = [first for first, _ in support_patches(h, reference, pin)]
    return dict(drivers=np.concatenate(groups) if groups else np.empty(0, int))


def keep_cells(g, domain, pin, prior):
    mask = None
    if len(domain["drivers"]):
        mask = np.isin(g["parent"][g["source"]], domain["drivers"])
    if "invalid" in domain:
        # One retry on the pre-cut field. Use source addresses since
        # triangle offsets can change between tessellations.
        from cell_restriction import neighbourhood

        incident = neighbourhood(g, domain["invalid"])
        incident |= np.isin(g["t"], pin).sum(1) >= 2
        mask = incident if mask is None else mask | incident
    if mask is None:
        return prior
    return mask if prior is None else prior | mask


def follower(q, pin, body, bn, radius, blocked):
    backing = None

    def select(x, a, c, seed, active):
        nonlocal backing
        edges = np.column_stack((a, c))
        driver = partners(q, edges, seed, active, pin, radius)
        if seed.any():
            backing = identify(q, edges, seed, driver)
        return seed | (driver >= 0)

    trial = shell_fit.split(q, body, bn, 7.0, -0.45, sewn=pin, blocked=blocked, relative=True, select=select)
    return trial, backing


def subdivide(z, body, edge, choice):
    def select(x, a, c, seed, active):
        if not np.array_equal(edge, np.c_[a, c]) or (choice & ~active).any():
            raise ValueError("Lost material address in shared edge refinement")
        return choice

    tris = body["x"][body["t"]]
    return shell_fit.split(z, tris, shell_fit.vd.normals(tris), 15.0, -1.0e8, select=select)


def bind(q, pin, r, data, sewn, anchors):
    stats = data.setdefault("edgeSupport", {})
    sewn, anchors, band = seat(
        q,
        pin,
        data["b"],
        r,
        data.get("skinPatch"),
        sewn,
        anchors,
        repair=bool(data.get("anchorRepair")),
        split=follower,
        subdivide=subdivide,
        rounds=2,
        join=12.0,
        report=stats,
    )
    if band is not None:
        data["turnBand"] = band
    return sewn, anchors


def shield(g, data, r, old):
    band = data.get("turnBand")
    if band is not None:
        old = protection(g, band, 3, old)
    # A source sliver narrower than the clearance distance cannot take
    # a new diagonal reliably. Keep its incident fan intact. This leaves
    # the existing detail, offsets and authored UV addresses in place.
    from unbend import normal, length

    tri = r["x"][r["t"]]
    longest = length(tri - tri[:, [1, 2, 0]]).max(1)
    width = length(normal(tri)) / np.maximum(longest, 0.001)
    narrow = (longest > 10.0) & (width < np.minimum(1.0, 0.02 * longest)) & r["active"]
    if not narrow.any():
        return old
    strip = narrow[g["parent"][g["source"]]]
    protected = np.isin(g["t"], g["t"][strip]).any(1)
    return protected if old is None else old | protected


def constrain(q, g, cleared, r, data, profile, pin, preserve, protect, **kwargs):
    from retained_panel import attempt
    from contour_clearance import decision
    from edge_support import try_arc
    import early_sheet as sheet

    panel = {}
    choice = attempt(
        sheet,
        q,
        g,
        cleared,
        r,
        data,
        profile,
        pin,
        preserve,
        protect,
        42.0,
        24.0,
        10.0,
        56.0,
        panel,
        finished=True,
    )
    # An unsuccessful outer-panel trial must leave the normal signed
    # layer-order and shared attachment checks available.
    if choice is None or not choice[2].get("applied"):
        choice = sheet.constrained_cut(
            q, g, cleared, r, data, profile, pin, preserve, protect, True, **kwargs
        )
    z, locks, order = choice
    if panel:
        order["outerPanel"] = panel
    if "edgeSupport" in data:
        order["edgeSupport"] = data["edgeSupport"]
    if order.get("skinAccepted") == 0.0:
        return z, locks, order

    def arc(z, r, pin, touched, before):
        return try_arc(z, r, pin, data, before, touched=touched, rounds=3, span=4.0, margin=-0.2)

    revised, stats = decision(
        z, r, locks, data["b"], data.get("stock", sheet.c.stock), assembly=True, source=data["h"], arc=arc
    )
    if stats.get("kind") == "arc":
        locks = np.r_[locks, np.arange(len(z["sample"]), len(revised["sample"]))]
    if "kind" in stats:
        order.update(applied=True, skinAccepted=stats["after"], repair=stats["kind"])
    if stats:
        order["contour"] = stats
    return revised, locks, order
