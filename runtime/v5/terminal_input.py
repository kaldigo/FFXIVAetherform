from pathlib import Path
import numpy as np
from body_inputs import selected
from body_inputs import end
from fixed_connections import PARENT
from fixed_connections import bank
from profile_geometry import pack


def level(slot, eq):
    shift = {"_glv": 24, "_sho": 32}[slot]
    bits = (int(eq) >> shift) & 6
    # Stock hands, low shoes and wrist-only gloves also set bit 1.
    # It indicates the longer cut only when the extension bit is set.
    if not bits & 4:
        return 0
    return 2 if bits & 2 else 1


def coverage(e):
    if "eq" not in e:
        raise ValueError("Equipment parameters are required for a limb slot")
    return level(e["slot"], e["eq"])


def embedded(e):
    """Extra regions supplied by the garment when EQP hides a neighbouring model."""
    flags = int(e.get("eq", 0))
    top = e["slot"] == "_top" and flags & 1
    legs = top and not flags & 0x100
    parts = []
    if legs:
        parts.append("_dwn")
    if top and not flags & 0x200:
        parts.append("_glv")
    if (legs or e["slot"] == "_dwn") and flags & 0x10000 and not flags & 0x200000:
        parts.append("_sho")
    return parts


def supplied_skin(item, cfg, extra, stock):
    """Which hidden neighbouring slots have skin supplied by the garment?"""
    from body_inputs import decode
    from compare_af_bases import closest_surface
    from footwear import active_triangles

    pieces = [m for m in decode(cfg["snapshot"]) if m["skin"]]
    active_triangles(item, pieces)
    faces = [m["positions"][m["triangles"]] for m in pieces if len(m["triangles"])]
    if not faces:
        return []
    # Use whole native faces to disambiguate coincident seam vertices.
    # The source decides ownership only. Always emit the entire AF region.
    centers = np.concatenate(faces).mean(1)
    regions = [item["slot"], *extra]
    distance = []
    for slot in regions:
        ref = stock[slot]
        d, _, _ = closest_surface(centers, ref["positions"][ref["triangles"]])
        distance.append(d)
    owners = np.argmin(distance, axis=0)
    return [slot for i, slot in enumerate(regions) if i and np.any(owners == i)]


def extend_guide(e, x, predicted, stock):
    """Stop extrapolating the last trunk ring down the fingers or foot."""
    from body_inputs import decode
    from compare_af_bases import closest_surface

    cfg = selected(e["profile"])
    if not cfg:
        raise ValueError("An explicit limb reference is required")
    src = next(p for p in decode(cfg["stock"][e["slot"]]) if p["skin"])
    dst = end(e["profile"], e["slot"])
    limb = src["positions"][src["triangles"]]
    target = dst["positions"][dst["triangles"]]
    neutral = target
    # The prepared limb is already fitted to the socket and shoe last.
    # Its positions before skeleton transforms retain the native addresses.
    if cfg.get("matrices") and (e["slot"] == "_glv" or cfg.get("shoeLast")):
        path = Path(cfg["ends"][e["slot"]])
        if path.suffix == ".json":
            part, = (mesh for mesh in decode(path) if mesh["skin"])
            neutral = part["positions"][dst["triangles"]]
        else:
            with np.load(path) as raw:
                neutral = raw["positions"][dst["triangles"]]
    if e["slot"] == "_sho" and cfg.get("shoeLast"):
        # The foot already matches the shoe. Transfer only the change from
        # the neutral fitted foot, never the difference to the starter sandal.
        near, face, bary = closest_surface(x, neutral)
        delta = np.einsum("ij,ijk->ik", bary, (target - neutral)[face])
        fitted = x + delta
        if "_sho" in cfg.get("embedded", ()):
            # Integrated pieces also supply a torso or a lower body. Respect
            # the guide already established there, including any hand chart.
            fitted = join_guide(x, predicted, fitted, stock, near)
        return fitted, np.vstack([stock, neutral])
    near, face, bary = closest_surface(x, limb)
    origin = np.einsum("ij,ijk->ik", bary, limb[face])
    # Find the matching surface before Customize+ translates the limb.
    # A wrist translation can exceed a finger width. Establish the finger
    # correspondence before applying the target skeleton to the hand.
    _, hit, uv = closest_surface(origin, neutral if e["slot"] == "_glv" else target)
    moved = np.einsum("ij,ijk->ik", uv, target[hit])
    return join_guide(x, predicted, x + moved - origin, stock, near), np.vstack([stock, limb])


def join_guide(x, predicted, local, stock, near):
    from compare_af_bases import closest_surface

    root = closest_surface(x, stock)[0]
    # Blend by support distance. Hard thresholds make the wrist turn
    # into a crease where a glove continues onto the forearm.
    mix = np.clip(0.5 + (root - near) / 50.0, 0.0, 1.0)
    mix = mix * mix * (3.0 - 2.0 * mix)
    return predicted + mix[:, None] * (local - predicted)


def compact(parts):
    names = list(dict.fromkeys(k for p in parts for k in p["names"]))
    x, n, uv, w, t, regions = [], [], [], [], [], []
    offset = 0
    for i, p in enumerate(parts):
        ids, tx = np.unique(p["t"], return_inverse=True)
        if not len(ids):
            raise ValueError("Empty interface band")
        x.append(p["x"][ids])
        n.append(p["n"][ids])
        uv.append(p["uv"][ids])
        w.append(bank(p["w"][ids], p["names"], names))
        t.append(tx.reshape(-1, 3) + offset)
        regions.extend([i] * len(p["t"]))
        offset += len(ids)
    mass = np.vstack(w)
    live = mass.any(0)
    return dict(
        x=np.vstack(x),
        n=np.vstack(n),
        uv=np.vstack(uv),
        t=np.vstack(t),
        w=mass[:, live].astype(np.uint8),
        names=np.array(names)[live],
        band=np.array(regions),
    )


def build(cfg, streams, e, extra=()):
    from af_bands import sample
    from race import racepos

    w = cfg["profile"]
    dest = Path(cfg["cache"])
    with np.load(cfg["bank"]) as z:
        base = dict(z)
    slots = {}
    for slot, host in PARENT.items():
        limb = end(w, slot)
        q = dict(
            x=limb["positions"],
            t=limb["triangles"],
            uv=limb["uv"],
            n=limb["normals"],
            names=limb["bones"],
            w=pack(limb["weights"]),
        )
        parent = sample(w, host)
        slots[slot] = [q] + [dict(parent, t=parent["t"][parent["band"] == j]) for j in (2, 1)]
        # The fit always sees the entire limb. Coverage only affects drawing.
        names = list(dict.fromkeys([*base["names"], *q["names"]]))
        missing = set(names) - set(base["rigNames"])
        if missing:
            raise ValueError("Missing end joints " + str(missing))
        mass = bank(q["w"] / 255.0, q["names"], names)
        x = racepos(q["x"], mass, names)
        body = dict(
            base,
            x=np.vstack([base["x"], x]),
            t=np.vstack([base["t"], q["t"] + len(base["x"])]),
            w=np.vstack([bank(base["w"], base["names"], names), mass]),
            names=np.array(names),
        )
        np.savez(dest / (slot + "-bank.npz"), **body)
        if slot in extra:
            # Preserve the whole trunk's indices. A combined outfit can own
            # both terminal pairs and needs one bank for fitting and motion.
            base = body
            cfg["bank"] = str(dest / (slot + "-bank.npz"))
    for count in (0 if extra else coverage(e),):
        folder = dest / ("limbs-" + str(count))
        folder.mkdir(exist_ok=True)
        meshes = []
        for slot in PARENT:
            q = compact(slots[slot][: count + 1])
            meshes.append(q)
            np.savez(folder / (slot + ".npz"), **q)
        whole = compact(meshes)
        render = dict(
            positions=whole["x"],
            triangles=whole["t"],
            normals=whole["n"],
            uv=whole["uv"],
            weights=whole["w"] / 255.0,
            bones=whole["names"],
        )
        # Hands and feet borrow the two stream slots, never the back decal.
        streams.target_reference(folder, cfg["layout"], render, np.where(whole["band"] == 0, "top", "legs"), limbs=True)


def donor(e):
    return Path(selected(e["profile"])["cache"]) / ("limbs-" + str(coverage(e))) / (e["slot"] + ".mdl")


def surface(e):
    with np.load(donor(e).with_suffix(".npz")) as z:
        return dict(z)


def draw(e, z, x, m, shape, sub, base, native):
    """Keep material ownership from the source, positioning from the compiled AF limb."""
    from skin_nodes import pins, insert
    from continuous_skin import verify_domain
    from compare_af_bases import closest_surface
    import native_payload

    q = surface(e)
    t = q["t"]
    indices = np.arange(len(t))
    cut = dict(
        parent=indices,
        bary=np.tile(np.eye(3), (len(t), 1, 1)),
        position=q["x"][t],
        normal=q["n"][t],
        uv=q["uv"][t],
    )
    cloth = pins(z, x) if "skinPins" in z else {}
    cut, fixed, owner = insert(cut, cloth, bands=q["band"])
    verify_domain(indices, cut["parent"], cut["bary"])
    # Never move an existing AF station for a coincident material anchor.
    palette = q["names"]
    for xyz, row in zip(q["x"].round(6), q["w"]):
        support = {str(palette[i]): int(row[i]) for i in np.flatnonzero(row)}
        fixed[tuple(xyz)] = support
    out = cut["position"]
    unique, rev = np.unique(out.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    rev = rev.reshape(-1, 3)
    _, face, bary = closest_surface(unique, m.x[m.t])
    anchors = np.einsum("ij,ijk->ik", bary, m.x[m.t[face]])
    parent = cut["parent"]
    if e["slot"] == "_sho":
        parent = parent + len(native["_top"]["indices"]) // 3
    bits = (q["band"][owner] > 0).astype(int)
    normal = cut["normal"]
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.0e-12)
    origin = face[rev]
    # Use a face owner for inherited variant flags. The two sides of a
    # visibility cut receive their own equipment bands in the writer.
    _, nearest, _ = closest_surface(q["x"][t].mean(1), m.x[m.t])
    domain = sub[nearest[owner]]
    rows = native_payload.skin(
        rev + base,
        origin,
        bary[rev],
        out,
        normal,
        cut["uv"],
        parent,
        cut["bary"],
        anchors[rev],
        fixed,
        domain,
        (shape[origin] >= 0).any(1),
        bits,
    )
    _, ref, weights = closest_surface(m.x, q["x"][t])
    positions = np.einsum("ij,ijk->ik", weights, q["x"][t[ref]]).tolist()
    info = dict(
        slot=e["slot"],
        registered=True,
        skinFaces=len(parent),
        coverageLevel=coverage(e),
        attachmentPoints=len(cloth),
    )
    return positions, rows, info, dict(parent=cut["parent"], bc=cut["bary"], sub=domain)


def contract(e):
    q = surface(e)
    count = len(q["t"])
    return dict(
        Faces=q["t"].tolist(),
        X=q["x"].tolist(),
        N=q["n"].tolist(),
        Uv=q["uv"].tolist(),
        Names=q["names"].tolist(),
        Weights=q["w"].tolist(),
        Slot=e["slot"],
        Counts=np.bincount(np.minimum(q["band"], 1)).tolist(),
        Parent=list(range(count)),
        Bary=np.tile(np.eye(3), (count, 1, 1)).tolist(),
    )
