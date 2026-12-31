import numpy as np
from types import SimpleNamespace


def overlap(mask, live):
    if not np.any(live) or np.all(live):
        return 0.0
    import shapely as sh

    # A shared boundary is normal. Only a positive-area overlap allows the
    # wrong visibility flag to win a nearest-triangle projection.
    regions = sh.polygons(mask)
    return float(sh.intersection(sh.union_all(regions[live]), sh.union_all(regions[~live])).area)


def split_draw(
    draw,
    w,
    slot,
    m,
    shape,
    sub,
    cloth,
    native,
    base,
    bindings=None,
    follow=False,
    visibility=None,
    shared_edge=False,
    *,
    active_draw=None,
):
    from independent import skin_uv, registered

    if visibility is None or np.all(visibility[0]):
        return (active_draw or draw)(
            w, slot, m, shape, sub, cloth, native, base, bindings, follow, visibility, shared_edge
        )
    if not np.any(visibility[0]):
        return draw(w, slot, m, shape, sub, cloth, native, base, bindings, follow, visibility, shared_edge)
    pos = m.x[m.t]
    uv = m.uv[m.t]
    mask = skin_uv(uv, pos, "ffxiv-mirrored-skin")
    live, targets = visibility
    area = overlap(mask, live)
    if area < 1.0e-9 and active_draw is None:
        return draw(w, slot, m, shape, sub, cloth, native, base, bindings, follow, visibility, shared_edge)
    # Each submesh keeps its original attribute mask. Inside either chart
    # all owners share the same IMC visibility. Never assign a visible
    # triangle to a hidden copy at the same address.
    attrs = []
    rows = []
    original = [None] * len(m.x)
    for visible, select in ((True, live), (False, ~live)):
        chosen = np.flatnonzero(select)
        view = SimpleNamespace(x=m.x, uv=m.uv, t=m.t[chosen])
        draw_part = active_draw if visible and active_draw is not None else draw
        origins, part, stats, addresses = draw_part(
            w,
            slot,
            view,
            shape[chosen],
            sub[chosen],
            cloth,
            native,
            base,
            bindings if visible else None,
            follow and visible,
            None,
            shared_edge,
        )
        for j, x in enumerate(origins):
            if x is not None and original[j] is None:
                original[j] = x
        last = base
        for face in part:
            face["id"] = len(rows)
            for c in face["corners"]:
                c["nativeFace"] = int(chosen[c["nativeFace"]])
                last = max(last, c["group"])
            rows.append(face)
        base = last + 1
        attrs.append(addresses)
    if {f["submesh"] for f in rows} != set(sub):
        raise ValueError("Lost native draw while separating skin")
    stats = dict(
        registered=bool(registered(pos, uv, native["ringReference"])),
        skinFaces=len(rows),
        slot=slot,
        visibilityOverlap=area,
        activeSkinFaces=len(attrs[0]["parent"]),
    )
    return original, rows, stats, {k: np.concatenate([v[k] for v in attrs]) for k in attrs[0]}
