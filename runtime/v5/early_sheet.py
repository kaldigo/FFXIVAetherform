import json

import numpy as np
import body_inputs
import candidate_run as c
from warp_field import solve
from warp_field import inflate
from inset import evidence
from unbend import correct as orient
from material_policy import correct
from fit import pack


def source(data):
    h = data["h"]
    x = h["x"]
    t = h["t"]
    idx = np.arange(len(x))
    f = np.arange(len(t))
    return dict(
        x=x,
        t=t,
        uv=h["uv"],
        sample=np.repeat(idx[:, None], 3, axis=1),
        sw=np.broadcast_to([1.0, 0.0, 0.0], (len(idx), 3)),
        parent=f,
        bary=np.broadcast_to(np.eye(3), (len(f), 3, 3)),
        original=t,
        source=f,
        typ=np.zeros(len(f), int),
        active=data["active"],
    )


def attachment_conflict(q, r, pin):
    from material_barrier import contacts

    t = r["t"][r["active"]]
    seam = np.isin(t, pin).any(1)
    if not seam.any():
        return 0.0

    def incident(x):
        a, b, v = contacts(x[t])
        near = seam[a] | seam[b]
        return {(int(i), int(j)): float(n) for i, j, n in zip(a[near], b[near], v[near])}

    contact = incident(q["x"])
    if not contact:
        return 0.0
    source = incident(r["x"])
    return sum(max(0.0, v - source.get(k, 0.0)) for k, v in contact.items())


def prepare(
    data, r, skin_source=None, material_frame=False, bind_radius=8.0, pinned_only=False, selective=False
):
    j = data["j"].copy()
    pin = j["vertices"]
    h = data["h"]
    b = data["b"]
    g = source(data)
    # Skin support, not the equipment's authored weights, determines the
    # transition to the selected race. This pass needs no densified cloth.
    y = data["base"].copy()
    target = b["x"][b["t"]]
    if len(pin):
        _, face, bc, hit, _, _ = c.vd.surface(y[pin], target, c.vd.normals(target))
        # A combined model owns skin outside its nominal UV chart. Its
        # pins already lie on the complete fitting bank, including limbs.
        if (skin_source is not None and skin_source[1]["slot"] in ("_top", "_dwn")
                and not body_inputs.selected().get("embedded")):
            from skin_address import addresses

            d, e, domain = skin_source
            anchors = addresses(
                d,
                e,
                b,
                j["positions"],
                hit,
                domain,
                0.021 if domain == "follow" else 0.0015,
                store=data if data.get("retainPatch") else None,
            )
            data["addresses"] = dict(total=len(pin), mapped=0)
            if anchors is not None:
                ids, fi, uv, points, dist = anchors
                face = face.copy()
                bc = bc.copy()
                hit = hit.copy()
                face[ids] = fi
                bc[ids] = uv
                hit[ids] = points
                data["addresses"].update(
                    mapped=len(ids), median=float(np.median(dist)), maximum=float(dist.max())
                )
        if skin_source is not None and skin_source[1]["slot"] in ("_glv", "_sho"):
            from skin_address import reseat

            data["reseated"] = reseat(r["x"], r["t"][r["active"]], pin, target, face, bc, hit)
        y[pin] = hit
        j.update(
            positions=hit, palette=b["names"], weights=pack(np.einsum("ij,ijk->ik", bc, b["w"][b["t"][face]]))
        )
    rig = dict(names=b["rigNames"], pivots=b["bind"][:, :3, 3])
    q = c.generate(
        h,
        dict(p=b["x"], w=b["w"], names=b["names"]),
        rig,
        dict(g, x=y),
        data["field"],
        "PLBconnected",
        j if len(pin) else None,
        material_frame=material_frame,
    )
    g.update(x=y, w=q["w"], names=np.asarray(q["names"]))
    ground = data.get("ground")
    z = solve(g, h, r, pin, 12.0, 10.0, 3.0, seams=True, bind_radius=bind_radius, pinned_only=pinned_only, ground=ground)
    if selective:
        loss = attachment_conflict(z, r, pin)
        data["anchorRepair"] = False
        if loss > 0.1:
            wide = solve(g, h, r, pin, 12.0, 10.0, 3.0, seams=True, bind_radius=16.0, pinned_only=True, ground=ground)
            if attachment_conflict(wide, r, pin) + 0.1 < loss:
                data["anchorRepair"] = True
                return wide
    return z


def sewn_edges(
    q,
    pin,
    b,
    reference=None,
    patch=None,
    tolerance=0.01,
    rounds=2,
    trace=None,
    curved=False,
    *,
    span=7.0,
    margin=-0.45,
):
    from shell_fit import split, vd

    body = b["x"][b["t"]]
    normal = vd.normals(body)
    if reference is not None:
        from unbend import unit, normal as tri_normal, dot
        from race import pbd

        pos = reference["x"]
        if all(k in pbd for k in reference["names"]):
            pos = c.racepos(pos, reference["w"], reference["names"])
        source = unit(tri_normal(pos[reference["t"]]))
    blocked = None
    for _ in range(rounds):
        before = len(q["x"])
        for attempt in range(4):
            t = split(
                q,
                body,
                normal,
                span,
                margin,
                sewn=pin,
                blocked=blocked,
                relative=reference is not None,
                curved=curved,
            )
            if t is q:
                return q, pin
            added = np.arange(before, len(t["x"]))
            mid = t["x"][added]
            _, face, bc, p, direction, gap = vd.surface(mid, body, normal)
            sewn = added
            if curved:
                # The matching trim keeps its signed offset and independent
                # movement. Only points between two anchors become anchors.
                left, right, fixed = t.pop("arcEdges")
                _, _, _, _, ns, sg = vd.surface(q["x"], body, normal)
                shift = np.clip(0.5 * (sg[left] + sg[right]) - gap, 0.0, 9.0)
                shift[(ns[left] * ns[right]).sum(1) < 0.10] = 0.0
                t["x"][added[~fixed]] += (shift[:, None] * direction)[~fixed]
                sewn = added[fixed]
                face, bc, p = face[fixed], bc[fixed], p[fixed]
            if patch is not None:
                # The closest point on the full body can sit across an
                # atlas cut. Reuse the material domain of both end pins.
                from skin_address import on_patch

                match = on_patch(patch, p, tolerance)
                if match is not None:
                    ids, fi, uv, points, dist = match
                    face = face.copy()
                    bc = bc.copy()
                    p = p.copy()
                    face[ids] = fi
                    bc[ids] = uv
                    p[ids] = points
            t["x"][sewn] = p
            if reference is None:
                break
            # Never add a fixed point that turns an adjacent cell inward.
            # Test in source orientation before the clearance solve.
            changed = (t["t"] >= before).any(1) & t["active"]
            cells = t["t"][changed]
            axis = source[t["parent"][t["source"][changed]]]
            bad = dot(unit(tri_normal(t["x"][cells])), axis) < 0.12
            if trace is not None:
                trace(before, t, added, cells, bad, mid, p)
            if not bad.any():
                break
            rejected = np.unique(cells[bad])
            skip = mid[rejected[rejected >= before] - before]
            blocked = skip if blocked is None else np.vstack([blocked, skip])
        else:
            return q, pin
        weights = np.einsum("ij,ijk->ik", bc, b["w"][b["t"][face]])
        t["w"][sewn] = 0
        cols = [list(t["names"]).index(n) for n in b["names"]]
        t["w"][np.ix_(sewn, cols)] = pack(weights)
        t["sample"] = np.vstack([q["sample"], np.repeat(added[:, None], 3, axis=1)])
        t["sw"] = np.vstack([q["sw"], np.tile([1.0, 0.0, 0.0], (len(added), 1))])
        pin = np.r_[pin, sewn]
        q = t
    return q, pin


def affected_attachments(z, inserted):
    """Count inserted supports incident on intersecting faces of the sewn mesh."""
    if not len(inserted):
        return 0
    from material_barrier import contacts

    t = z["t"][z["active"]]
    a, b, _ = contacts(z["x"][t])
    return int(np.isin(inserted, t[np.r_[a, b]]).sum())


def surface(q, data, r, mode, paired=False):
    b = data["b"]
    pin = data.get("sewn", data["j"]["vertices"])
    if mode in ("depth", "guard"):
        # Leave the ring location alone where vanilla uses buried returns.
        depth = evidence(r["x"], data.get("stock", c.stock))
        if len(depth) < len(q["x"]):
            # Inserted attachment points lie on the actual AF boundary.
            depth = np.pad(depth, (0, len(q["x"]) - len(depth)))
        q = dict(q, clearanceOffset=depth * np.clip((-depth - 3.0) / 7.0, 0.0, 1.0))
    # Keep the correction close to a constrained bend when an attachment
    # had to slide on the hand or foot.
    radius = 48.0 if data.get("reseated") else 56.0
    g = inflate(
        q, pin, b, 30.0, radius, 2.2, 10.0, True, reference=r if mode == "guard" else None, paired=paired,
        ground=data.get("ground"), closure=data.get("waistClosure"), front=data.get("waistFront", False),
    )
    g.pop("clearanceOffset", None)
    g.pop("outerSupport", None)
    g.pop("outerReach", None)
    g.pop("outerLength", None)
    g.pop("outerAxis", None)
    g, _ = orient(g, r, pin, expand=True)
    g, _ = correct(g, r, pin, b, skin=True, local=True, spacing=True)
    return g


def guard_cells(g, radius):
    # Preserve diagonals where two separated layers are closer than the
    # clearance correction. Coincident chart edges are one surface.
    from material_stencil import stencil
    from shell_fit import unique

    unique_id, alias = unique(g["x"].round(5))
    mask = np.zeros(len(g["t"]), bool)
    mask[g["active"]] = stencil(g["x"][unique_id], alias[g["t"][g["active"]]], radius, protect=True)
    return mask


def recover_inlay(result, cleared, r, pin, body, diagnostic=None):
    """Seed the orientation solve from the pre-cut sheet on inverted cells only."""
    from unbend import matrices

    bad = matrices(result, r, pin)[6][: len(result["t"])]
    if not bad.any():
        return result
    if diagnostic is not None:
        diagnostic["invertedCells"] = bad
    from make import addr
    from shell_fit import unique
    from material_policy import conditions, feasible

    # Shared weights and source samples must still refer to exactly the
    # same vertices. Move only interior points introduced by the AF cut.
    _, alias = unique(result["x"].round(6))
    fixed = alias[result["sample"][result["sw"] > 1.0e-8]]
    parent = result["parent"][result["source"]]
    source = cleared["parent"][cleared["source"]]
    x = result["x"].copy()
    for cell in np.unique(parent[bad]):
        tri = cleared["t"][source == cell]
        uv = cleared["uv"][tri]
        live = np.abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) > 1.0e-16
        ids = np.unique(result["t"][bad & (parent == cell)])
        ids = ids[~np.isin(alias[ids], fixed)]
        if not len(ids) or not live.any():
            continue
        f, bc = addr(result["uv"][ids], uv[live])
        points = np.einsum("ij,ijk->ik", bc, cleared["x"][tri[live][f]])
        take = (bc.min(1) > -0.001) & (np.linalg.norm(points - result["x"][ids], axis=1) <= 4.0)
        for i, p in zip(ids[take], points[take]):
            x[alias == alias[i]] = result["x"][i] + 0.25 * (p - result["x"][i])
    # Even with no unique UV seed, the cut corners can be redistributed
    # geometrically. Hold every sampled address and check the final mesh
    # against the unmodified sheet, including the effect of the seed.
    trial, _ = orient(dict(result, x=x), r, np.arange(len(result["sample"])), expand=True, wide=True)
    if matrices(trial, r, pin)[6].any():
        return result
    if np.linalg.norm(trial["x"] - result["x"], axis=1).max() > 2.0:
        return result
    if not feasible(conditions(result, r, pin, body), conditions(trial, r, pin, body)):
        return result
    if diagnostic is not None:
        diagnostic.pop("invertedCells", None)
    return trial


def cut(g, data, r, profile, preserve=False, shield=None, keep_input=False):
    # Carry the authored parent and barycentric corner addresses through
    # the adaptive splits. The output writer resolves full chart coordinates
    # from those addresses, including at the original seam vertices.
    pin = data.get("sewn", data["j"]["vertices"])
    h = data["h"]
    b = data["b"]
    lineage = g["parent"][g["source"]]
    args = dict(g, parent=lineage, group=h["group"][lineage])
    if "sharedCorners" in data:
        args["sharedCorners"] = data["sharedCorners"]
    if "cellDomain" in data:
        from whole_fit import keep_cells

        shield = keep_cells(g, data["cellDomain"], pin, shield)
    if data.get("edgeSupport", {}).get("method") in ("matched edge", "supported band") and not data.get(
        "curved"
    ):
        from whole_fit import shield as protect

        shield = protect(g, data, r, shield)
    z = c.do_cut(profile, 9, inputs=(b, args, h, pin), restore="bounded", preserve=preserve, shield=shield)
    z.pop("seconds", None)
    z["source"] = g["source"][z["source"]]
    z.update(parent=g["parent"], original=g["original"], bary=g["bary"])
    z["active"] = r["active"][z["parent"][z["source"]]]
    z, _ = orient(z, r, pin, expand=True)
    result, _ = correct(z, r, pin, b, skin=True, local=True, spacing=True)
    if keep_input:
        if "cellDomain" in data:
            data.pop("invertedCells", None)
        result = recover_inlay(result, g, r, pin, b, data)
        if "cellDomain" in data and "invertedCells" in data:
            bad = data["invertedCells"]
            owners = result["parent"][result["source"][bad]]
            data["cellDomain"].setdefault("invalid", np.unique(owners))
    if "waistDelta" in result:
        result["waistGain"] = g["waistGain"]
    return (result, z) if keep_input else result


def linked_faces(r, flipped):
    """Find both source faces for each signed layer sample."""
    from race import pbd

    x = c.score.racepos(r["x"], r["w"], r["names"]) if all(k in pbd for k in r["names"]) else r["x"]
    active = np.flatnonzero(r["active"])
    u, v, _, _ = c.score.audit.linked(x[r["t"][active]])
    return active[np.r_[u[flipped], v[flipped]]]


def cut_conflicts(g, cleared, r, b, uncorrected, excess):
    """Trace new contacts to original faces. Keep both sides of a lost link."""
    from material_barrier import contacts
    from material_policy import reversals

    def lost(z):
        return reversals(c.score.audit.integrity.sample(z, "x")[: len(r["x"])], r)

    def parents(z):
        return z["parent"][z["source"]]

    def pairs(z):
        a, t = z["active"], z["t"]
        u, v, _ = contacts(z["x"][t[a]])
        return set(map(tuple, np.sort(parents(z)[a][np.column_stack((u, v))], axis=1)))

    flipped = lost(g)
    ids = set()
    if flipped.any():
        flipped = flipped & ~lost(cleared)
        if flipped.any():
            ids.update(linked_faces(r, flipped))
    if excess:
        for pair in pairs(g) - pairs(cleared):
            ids.update(pair)
    if not ids:
        return None
    # A repaired exposure elsewhere can return when the topology changes.
    # Preserve its original support too, only for connected visible patches.
    a = uncorrected["active"]
    A = uncorrected["x"][uncorrected["t"][a]]
    B = b["x"][b["t"]]
    hits = c.score.audit.c.contacts(A, B)[1]
    sites = hits[hits[:, 1] >= len(A), 4:7]
    if len(sites):
        raw = c.score.audit.render(A, B, sites, 0.5)
        pixels = np.column_stack((np.zeros(len(raw)), raw))
        pixels = pixels[c.score.audit.mask(pixels)]
        source = parents(uncorrected)[a]
        for view in np.unique(pixels[:, 1]):
            sel = pixels[pixels[:, 1] == view]
            ids.update(source[sel[c.score.audit.patches(sel, 0.5) >= 25, 4].astype(int)])
    return np.isin(parents(cleared), list(ids))


def constrained_cut(
    q,
    g,
    cleared,
    r,
    data,
    profile,
    pin,
    preserve,
    protect,
    check_skin,
    registered=False,
    uncorrected=None,
    original=None,
):
    """One optional re-cut based on the actual static result."""
    from material_barrier import excess, original_order
    from material_policy import conditions, feasible

    b = data["b"]
    order = excess(g, r)
    skin = False
    if check_skin and (len(pin) or "exposedZone" in data):
        z = g["x"][g["t"][g["active"]]]
        skin = c.score.measure(z, b["x"][b["t"]], 0.5)[0] > 0.001
    if original is not None and ((order["excess"] and not skin) or "invertedCells" in data):
        from paired_cut import alternative

        replacement = alternative(
            *original, g, cleared, r, data, profile, pin, preserve, protect, uncorrected, order
        )
        if replacement is not None:
            return replacement
    retry = q
    if order["excess"]:
        retry, step = original_order(q, r, data["h"], pin, b)
        order["trial"] = step
    moved = retry is not q
    # Inherited transforms can change the signed order across a close
    # fold. Reuse the one allowed re-cut instead of a second repair pass.
    lost = False
    if registered:
        from material_policy import reversals

        corners = c.score.audit.integrity.sample(g, "x")[: len(r["x"])]
        lost = bool(reversals(corners, r).any())
    local_shield = None
    if not moved and not skin and not lost:
        if uncorrected is None:
            return g, pin, order
        local_shield = cut_conflicts(g, cleared, r, b, uncorrected, order["excess"])
        if local_shield is None:
            return g, pin, order
        order["protectedCells"] = int(local_shield.sum())
    old = conditions(g, r, pin, b)
    anchors = pin
    local = data
    # When the cleared sheet has no layer conflict, preserve just the two
    # sides of lost links. Leave the other cells available for clearance.
    joint_retry = False
    if original is not None and skin and not moved and order["excess"] and old[2].any():
        from material_policy import reversals

        x = c.score.audit.integrity.sample(cleared, "x")[: len(r["x"])]
        if not reversals(x, r).any() and excess(cleared, r)["before"] == 0.0:
            affected = linked_faces(r, old[2])
            local_shield = np.isin(cleared["parent"][cleared["source"]], affected)
            order["protectedCells"] = int(local_shield.sum())
            joint_retry = True
    if skin and len(pin) and not joint_retry:
        # Long chords can survive two rounds at an armpit. Only extend
        # subdivision when the finished cut still exposes skin.
        retry, anchors = sewn_edges(
            retry, pin, b, r, data.get("skinPatch"), 0.1, curved=data.get("curved", False)
        )
        local = dict(data, sewn=anchors)
        order["extraAnchors"] = len(anchors) - len(pin)
    refined = (
        surface(retry, local, r, "guard", paired=True)
        if retry is not q or lost or "exposedZone" in data
        else cleared
    )
    if moved and not skin and "edgeSupport" in data and step["peak"] > 2.2:
        # Moving a turned edge farther than the clearance solve's own
        # margin can open a new skin contact. Bound that displacement
        # on the original sheet, before changing its triangulation.
        sample = refined["x"][refined["t"][refined["active"]]]
        if c.score.measure(sample, b["x"][b["t"]], 0.5)[0] > old[0][0] + 0.001:
            scale = 2.2 / step["peak"]
            bounded = dict(retry, x=q["x"] + scale * (retry["x"] - q["x"]))
            refined = surface(bounded, local, r, "guard", paired=True)
            order["pressureScale"] = scale
    shield = guard_cells(refined, 2.5) if protect or moved else None
    if local_shield is not None:
        shield = local_shield if shield is None else shield | local_shield
    if skin and not joint_retry and len(pin) == len(anchors):
        # Keep the cell when both ends are fixed to the skin. A diagonal
        # generated across a curved attachment can go through the body.
        attached = np.isin(refined["t"], anchors).sum(1) >= 2
        shield = attached if shield is None else shield | attached
    trial = cut(refined, local, r, profile, preserve=preserve, shield=shield)
    new = conditions(trial, r, anchors, b)
    order["trialContact"] = float(new[0][2])
    if skin:
        order.update(skinBefore=float(old[0][0]), skinAfter=float(new[0][0]))
    better = (moved and new[0][2] + 0.1 < old[0][2]) or (skin and new[0][0] + 0.001 < old[0][0])
    if local_shield is not None:
        better = order["excess"] and new[0][2] + 0.1 < old[0][2]
    if lost or local_shield is not None:
        order.update(reverseBefore=int(old[2].sum()), reverseAfter=int(new[2].sum()))
        better = better or order["reverseAfter"] < order["reverseBefore"]
    if better and feasible(old, new):
        order.update(applied=True, restoredOrder=moved or lost or local_shield is not None)
        return trial, anchors, order
    if original is not None and skin:
        from edge_support import try_arc

        arc = try_arc(g, r, pin, data, old)
        if arc is not None:
            mesh, locks, state = arc
            order.update(arcPoints=len(locks) - len(pin), skinAccepted=float(state[0][0]), applied=True)
            return mesh, locks, order
    return g, pin, order


def carrier_map(e, d):
    """Resolve reference-space transforms only. Do not merge movement columns."""
    from race import pbd

    with np.load(d / "reference.npz") as a:
        missing = set(a["names"]) - set(pbd)
    if not missing:
        return {}
    from extra import bindings

    track = bindings(e, pbd)["parents"]
    cfg = body_inputs.selected()
    if cfg.get("equipmentRoots"):
        from extra import shared_hosts

        with np.load(d / "reference.npz") as ref, np.load(cfg["bank"]) as rig:
            hosts = shared_hosts(cfg["equipmentRoots"], ref["names"], ref["w"], rig["rigNames"], rig["parents"])
        # The writer and fitting cache must see the same resolved carriers.
        cfg["equipmentParents"] = track = {**hosts, **track}
    if missing - set(track):
        raise ValueError("No race transform for " + str(sorted(missing - set(track))))
    return {str(k): str(track[k]) for k in sorted(missing)}


def live_anchors(data, r):
    """A live cloth corner can only be sewn to skin in the same variant."""
    j = data["j"]
    pin = j["vertices"]
    if not len(pin) or not len(r["skin_t"]):
        return 0
    from scipy.spatial import cKDTree

    distance = cKDTree(r["skin_x"][np.unique(r["skin_t"])]).query(r["x"][pin])[0]
    keep = (distance < 0.01) | ~np.isin(pin, r["t"][r["active"]])
    if keep.all():
        return 0
    data["j"] = dict(j, **{k: j[k][keep] for k in ("vertices", "positions", "weights")})
    data["anchorMap"] = c.shared_pins(r, data["j"])
    return int((~keep).sum())


def build(e, d, carriers):
    from chart_edges import aliases
    import whole_fit
    import time
    from unbend import matrices

    start = time.perf_counter()
    data = c.basic(e, d, e["profile"], canonical=True)
    if body_inputs.selected().get("shoeLast"):
        # Preserve the sole and heel's support plane throughout attachment
        # fitting and clearance repair. Use the current baked coordinates.
        data["ground"] = data["base"][:, 1].min() + 2.0

    data["retainPatch"] = True
    r = dict(np.load(d / "reference.npz"))
    hidden = live_anchors(data, r)
    pin = data["j"]["vertices"]
    r["chartAliases"] = aliases(r)
    data["sharedCorners"] = r["chartAliases"]
    q = prepare(data, r, (d, e, "follow"), True, selective=True)
    first = time.perf_counter()
    q = dict(q, sourceSurface=r["x"], sourceBody=data.get("stock", c.stock))
    original = (q, pin)
    if len(pin):
        from slot_reach import fixed_before_subdivision

        anchors = fixed_before_subdivision(r, e["slot"])
        if len(anchors):
            q = dict(q, slotVertex=anchors)

        opts = dict(b=data["b"], reference=r, patch=data.get("skinPatch"), tolerance=0.1)
        sewn, anchors = sewn_edges(q, pin, **opts)
        sewn, anchors = whole_fit.bind(q, pin, r, data, sewn, anchors)
        if data.get("anchorRepair"):
            inserted = anchors[len(pin) :]
            incident = affected_attachments(sewn, inserted)
            data["arcCheck"] = [incident, len(inserted)]
            # Rebuild from the unsplit sheet only if the seam as a whole
            # lost its backing. Keep isolated crossings on the local path.
            if 2 * incident > len(inserted):
                sewn, anchors = sewn_edges(q, pin, **opts, curved=True)
                data.pop("turnBand", None)
                data["curved"] = True
        q, pin = sewn, anchors
        data["sewn"] = pin
    boundary = None
    # A cloth edge can terminate on the neighbour even if this slot's
    # own native skin does not touch it. Keep that distinction through
    # material cutting, movement generation and the final skin draw.
    import slot_material
    from slot_curve import cut_target, cut_name

    own = pin
    socket = cut_target(e, data["b"])
    q, pin, boundary = slot_material.place(q, r, pin, socket, cut_name(e))
    if boundary.get("vertices"):
        original = None
        data["sewn"] = pin
        source_pins = q["slotPins"]
        targets = q["slotAF"]

    routes = json.loads((d / "broad/routed9.json").read_bytes())
    if e["slot"] == "_top":
        from source_clearance import continuous_front, waist_closure

        closure = waist_closure(r, data["h"], q.get("sourceBody"))
        if closure is not None:
            linked = linked_faces(r, slice(None))
            data["waistClosure"] = closure, np.unique(r["t"][linked])
            data["waistFront"] = continuous_front(q, data["h"], data["b"], closure)
    g = surface(q, data, r, "guard", paired=True)
    # Keep the coarse pressure solve independent of display density.
    # The AF inlay can now sample curvature instead of flat chords.
    curved = None
    if e["slot"] == "_top":
        from panel_arcs import arcs

        g, curved = arcs(g, pin, data["h"], data["b"], routes)
    second = time.perf_counter()
    protect = data.get("anchorRepair", False)
    preserve = "inlay"
    cleared = g
    coarse_pins = pin
    if carriers:
        r["names"] = np.asarray([carriers.get(k, k) for k in r["names"]])

    data["cellDomain"] = whole_fit.cell_domain(data["h"], r, data.get("sewn", pin))
    g, uncorrected = cut(
        g,
        data,
        r,
        e["profile"],
        preserve=preserve,
        shield=guard_cells(g, 2.5) if protect else None,
        keep_input=True,
    )
    g, pin, order = whole_fit.constrain(
        q,
        g,
        cleared,
        r,
        data,
        e["profile"],
        pin,
        preserve,
        protect,
        registered=bool(carriers),
        uncorrected=uncorrected,
        original=original,
    )
    if boundary and boundary.get("vertices"):
        # Downstream span correction can add a midpoint for clearance.
        # Rebind the slot addresses as soon as cut indices are known.
        g, boundary["cut"] = slot_material.recover(g, socket, source_pins, targets, movement=False)
        g["slotShared"] = np.intersect1d(source_pins, own)
    from panel_width import calibrate

    # Evaluate the original flank and underarm taper on the carrier.
    # The separate closure load must never change this acceptance decision.
    g = calibrate(g, r, data["h"], data["b"], pin, order, bodice=routes if e["slot"] == "_top" else None)
    # A curved free panel can cross the body between corners even when
    # the item has no sewn skin. Keep coarse support for generic feet. Only
    # a fitted shoe last resolves contact close to the instep.
    from chordal_clearance import apply as support_spans

    before_support = len(g["x"])
    g = support_spans(
        g, r, pin, data["h"], data["b"], routes, order, ground=data.get("ground"),
        refine_seams=e["slot"] != "_sho" or "ground" in data,
    )

    g = dict(
        g,
        skinPins=pin,
        followSkin=np.array(True),
        sewnVisibility=np.array(True),
        liveAttachments=np.array(True),
        reboundMask=np.array(bool(hidden)),
    )
    if e["slot"] == "_top":
        from panel_arcs import attached_panel

        attached = attached_panel(g, pin, data["h"], routes, before_support)
        if attached is not None:
            g["attachedPanel"] = attached
    if curved is not None:
        g["curvedPanel"] = curved
    if "waistDelta" in g:
        from waist_panel import finish

        g = finish(g, r, pin, data["b"], order)
        order["waistPanel"]["continuousFront"] = data["waistFront"]
    af = int((g["typ"] > 0).sum())
    final = time.perf_counter()

    def flags(z, anchors):
        bad = matrices(z, r, anchors)[6]
        n = len(z["t"])
        return [int(bad[:n].sum()), int(bad[n:].sum())]

    dest = d / "fitted"
    dest.mkdir(exist_ok=True)
    np.savez(dest / "fit.npz", **g)
    from independent_repairs import material_pairs

    l, j = material_pairs(r)
    fitted = c.score.audit.integrity.sample(g, "x")
    supports = c.score.audit.integrity.sample(g, "w")
    opened = bool(
        (np.linalg.norm(fitted[l] - fitted[j], axis=1) > 0.01).any()
        or (abs(supports[l] - supports[j]) > 0.01).any()
    )
    sol = dict(
        stage="fitted",
        saved=str(dest / "fit.npz"),
        initial=flags(q, coarse_pins),
        residual=flags(g, pin),
        sheetTimes=dict(prepare=first - start, clearance=second - first, cut=final - second),
        afFaces=af,
        seconds=time.perf_counter() - start,
        sourceHash=e["hash"],
        open=opened,
        anchorRepair=data.get("anchorRepair"),
        skinBindings=data.get("addresses"),
        reseated=data.get("reseated", 0),
        extraPins=len(pin) - len(data["j"]["vertices"]),
        curved=data.get("curved", False),
        arcCheck=data.get("arcCheck"),
    )

    sol["materialOrder"] = order
    if boundary is not None:
        sol["slotBoundary"] = boundary
    sol["inactiveSupports"] = hidden
    return sol, g


def movement(d, e, sol, z):
    import time
    from material_traits import read as traits
    from gradient_support import fair
    from panel_support import pressure
    from whole_response import resolve
    from equipment_motion import generate as equipment_weights

    st = time.perf_counter()
    pin = z["skinPins"]
    if "waistControl" in z:
        # Generate motion once, from the exact material positions used
        # to choose the cuts. Keep the fitted surface for the writer.
        z = dict(z)
        z["x"] = z.pop("waistControl")
    material = traits(d)
    if e["slot"] == "_top" and material["cuffs"]:
        from cuff_response import generate

        classes = material["cuffs"]
        from palm_coverage import covered

        with np.load(body_inputs.bank_path(e["profile"], e["slot"])) as rig:
            accepted = covered(z, rig, classes)
            revised = generate(z, pin, rig, accepted)
        sol["cuffResponse"] = dict(
            classes=classes, accepted=accepted, changed=int(np.any(revised["w"] != z["w"], 1).sum())
        )
        z = revised

    z = fair(z, pin, 6.0, 2.0)
    with np.load(body_inputs.bank_path(e["profile"], e["slot"])) as bank:
        body = {k: bank[k] for k in ("x", "t", "w", "names", "rigNames", "bind", "parents") if k in bank}
    z = pressure(
        z,
        pin,
        body,
        0.8,
        70.0,
        contact=35.0,
        fidelity=10.0,
        leg_share=0.0,
        upper=0.0,
        collar=False,
        transition=None,
    )
    channels, classes = material["channels"], material["classes"]
    if channels and len(pin) and len(classes) <= pin.max():
        classes = np.pad(classes, ((0, 1 + pin.max() - len(classes)), (0, 0)))
    if channels:
        body["equipmentParents"] = body_inputs.selected().get("equipmentParents", {})
    z, info = equipment_weights(z, pin, channels, classes)
    sol.update(info)
    z = resolve(d, e, z, body, sol, material["panels"], cuffs=material["cuffs"])
    if "slotPins" in z:
        from slot_material import recover
        from slot_curve import cut_target

        z, sol["slotBoundary"]["motion"] = recover(
            z, cut_target(e, body), z["slotPins"], z["slotAF"], movement=True, shared=z["slotShared"]
        )
    if "waistDelta" in z:
        from waist_panel import restore

        z = restore(z, d, body, sol["materialOrder"])
    assert np.all(z["w"].sum(1) == 255) and np.max(np.count_nonzero(z["w"], 1)) <= 8
    dest = d / "generated"
    dest.mkdir()
    np.savez(dest / "fit.npz", **z)
    sol.update(stage="generated", saved=str(dest / "fit.npz"), smoothingSeconds=time.perf_counter() - st)
    return sol, z
