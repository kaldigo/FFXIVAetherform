"""Standalone V5 native emission, preserving UV charts, visibility and shape addresses."""

import json, time
from pathlib import Path
import numpy as np
from body_inputs import selected, layout
from body import req, load
from bank_info import get
from race import racepos, pbd
from fit import pack
import shape_audit521 as bank
from native_lineage import face_domains
from v4_skin_export import registered, project_uv
from uv_fitting_skin import cut_fitting_skin
from zone_binding import skin_uv
from scipy.spatial.transform import Rotation

read = lambda path: json.loads(Path(path).read_bytes())


def canonical(z, parents=None):
    W = z["w"]
    x = z["x"]
    names = z["names"]
    if parents:
        names = [parents.get(k, k) for k in names]
    m = (W.astype(float) / 255 @ np.array([pbd[k] for k in names]).reshape(len(names), 16)).reshape(-1, 4, 4)
    y = np.linalg.solve(m[:, :3, :3], (x - m[:, :3, 3])[..., None])[..., 0]
    assert np.max(abs(racepos(y, W / 255.0, names) - x)) < 1e-6
    return y


def sources(w, names, snap):
    cfg = selected(w)
    sources = cfg["originals"].copy()
    if any(k.startswith("j_sk_") and k not in snap["tables"]["Bones"] for k in names) and "bounds" in cfg:
        sources["bounds-skirt"] = cfg["bounds"]
    return sources, cfg["targets"].copy(), read(cfg["nativeBodies"])


def clothed(z, x, raw, shape, sub, faces, start, base, *, packed=False, carrier=None):
    # Use one native chart address per corner, retaining exact authored
    # boundary vertices even where the original UV triangle collapsed.
    t = z["t"][faces]
    index = z["parent"][z["source"][faces]] - start
    a = raw.uv[raw.t[index]]
    u = a[:, 1] - a[:, 0]
    v = a[:, 2] - a[:, 0]
    b = z["uv"][t] - a[:, 0, None]
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    det = cross(u, v)
    den = np.where(abs(det) < 1.0e-14, 1.0, det)
    y = cross(b, v[:, None]) / den[:, None]
    w = cross(u[:, None], b) / den[:, None]
    bc = np.stack([1 - y - w, y, w], axis=2)
    native = z["bary"][z["source"][faces]]
    ot = z["original"][z["source"][faces]]
    # Interpolate through the reconstructed parent on unparameterized cuts.
    for i in np.flatnonzero(abs(det) < 1.0e-14):
        for j, l in enumerate(t[i]):
            k = np.flatnonzero((z["sample"][ot[i]] == l).any(1) & (z["sw"][ot[i]].max(1) > 0.999999))
            if len(k):
                bc[i, j] = native[i, k[0]]
            else:
                d = np.linalg.norm(a[i] - z["uv"][l], axis=1)
                bc[i, j] = np.eye(3)[d.argmin()]
    # AF cells can cross interior native edges. Resolve the lineage of each
    # corner in the same draw and visibility domain as its parent centroid.
    addr = np.broadcast_to(index[:, None], t.shape).copy()
    ii, jj = np.where((bc.min(2) < -1e-6) | (abs(bc @ a - z["uv"][t]).max(2) > 1e-6))
    if len(ii):
        import shapely as sh

        chart = raw.uv[raw.t]
        pts = z["uv"][t[ii, jj]]
        rows, faces0 = sh.STRtree(sh.polygons(chart)).query(
            sh.points(pts), predicate="dwithin", distance=1.0e-7
        )
        A, B, C = chart[faces0].transpose(1, 0, 2)
        det = cross(B - A, C - A)
        den = np.where(abs(det) < 1.0e-14, 1.0, det)
        y = cross(pts[rows] - A, C - A) / den
        v = cross(B - A, pts[rows] - A) / den
        bary = np.stack([1 - y - v, y, v], axis=1)
        ok = (abs(det) > 1.0e-14) & (bary.min(1) > -1.0e-5) & (sub[faces0] == sub[index[ii[rows]]])
        rows, faces0, bary = rows[ok], faces0[ok], bary[ok]
        surface = np.einsum("ij,ijk->ik", bary, raw.x[raw.t[faces0]])
        cost = np.linalg.norm(surface - raw.x[raw.t[index[ii[rows]]]].mean(1), axis=1)
        order = np.lexsort((faces0, cost, rows))
        choices = order[np.unique(rows[order], return_index=True)[1]]
        selected = rows[choices]
        addr[ii[selected], jj[selected]] = faces0[choices]
        bc[ii[selected], jj[selected]] = bary[choices]
        # A strip of constant texture colour can collapse to a UV line. Use its
        # 1D parameter in the source chart instead of an arbitrary end vertex.
        for j in np.setdiff1d(np.arange(len(ii)), selected):
            u0, v0 = ii[j], jj[j]
            src = index[u0]
            q = pts[j]
            pool = np.flatnonzero(sub == sub[src])
            ax = chart[pool]
            edge = np.roll(ax, -1, axis=1) - ax
            t0 = (np.sum((q - ax) * edge, axis=-1) / np.maximum(1.0e-25, np.sum(edge**2, axis=-1))).clip(0, 1)
            a0, k0 = np.where(np.linalg.norm(ax + t0[..., None] * edge - q, axis=2) < 1.0e-7)
            if not len(a0):
                raise ValueError("Corner outside native UV domain")
            candidates = pool[a0]
            blend = t0[a0, k0]
            B = np.eye(3)[k0] * (1 - blend[:, None]) + np.eye(3)[(k0 + 1) % 3] * blend[:, None]
            sample = np.einsum("ij,ijk->ik", B, raw.x[raw.t[candidates]])
            pick = np.argmin(
                np.linalg.norm(sample - raw.x[raw.t[src]].mean(0), axis=1) + 1000 * (src != candidates)
            )
            addr[u0, v0] = candidates[pick]
            bc[u0, v0] = B[pick]
    ax = raw.uv[raw.t[addr]]
    err = abs(np.einsum("ijk,ijkl->ijl", bc, ax) - z["uv"][t]).max()
    if err > 1e-5 or bc.min() < -0.001:
        raise ValueError(("UV interpolation", float(err), float(bc.min())))
    bc = bc.clip(0, 1)
    bc /= bc.sum(2, keepdims=True)
    assert abs(np.einsum("ijk,ijkl->ijl", bc, ax) - z["uv"][t]).max() < 1e-5
    orig = np.einsum("ijk,ijkl->ijl", bc, raw.x[raw.t[addr]])
    from surface_normals import normals

    authored = np.einsum("ijk,ijkl->ijl", bc, raw.n[raw.t[addr]])
    # Shading eligibility is stored on the whole garment. Only the
    # native draw below uses chart-local triangle addresses.
    source = index + start
    panel = z["curvedPanel"][source] if "curvedPanel" in z else None
    attached = z["attachedPanel"][source] if "attachedPanel" in z else None
    n = normals(x, t, orig, authored, panel, carrier=carrier, attached=attached)
    assert np.isfinite(n[t]).all()
    if packed:
        from native_payload import clothing

        return clothing(base, sub[index], (shape[addr] >= 0).any(1), addr, t, bc, x, n, z["uv"], orig)
    pos = x.tolist()
    nn = n.tolist()
    uv = z["uv"].tolist()
    rows = []
    alias = {}
    for i, idx in enumerate(index):
        c = []
        for k, l in enumerate(t[i]):
            key = (int(addr[i, k]), int(l))
            if key not in alias:
                p = orig[i, k].tolist()
                alias[key] = dict(
                    group=int(l),
                    nativeFace=key[0],
                    bary=bc[i, k].tolist(),
                    positionMm=pos[l],
                    normal=nn[l],
                    uv=uv[l],
                    afFace=0,
                    afBary=[1, 0, 0],
                    sourcePositionMm=p,
                    sourceBodyAnchorMm=p,
                )
            c.append(alias[key])
        rows.append(
            dict(id=base + i, submesh=int(sub[idx]), shaped=bool(np.any(shape[addr[i]] >= 0)), corners=c)
        )
    return rows


def skin_draw(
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
    complete_slot=False,
    packed=False,
):
    atlas = dict(np.load(get(w) / "atlas.npz"))
    f = load(w)[1]
    use = np.flatnonzero(atlas["bodyRegion"] == ("top" if slot == "_top" else "legs"))
    t = f["triangles"][use]
    P = f["positions"][t]
    chart = atlas["alignedUv"][use]
    uv = f["uv"][t]
    assert np.allclose(uv, atlas["targetUv"][use])
    pos = m.x[m.t]
    mask = skin_uv(m.uv[m.t], pos, "ffxiv-mirrored-skin")
    regular = registered(pos, m.uv[m.t], native["ringReference"])
    # Map visible stock skin in the unfolded chart while preserving the
    # original AF render chart and the actual AF positions at the waist.
    domain = mask
    if follow and bindings and not complete_slot:
        from skin_nodes import collar

        domain = collar(mask, chart, P, bindings, shared_edge)
    if complete_slot:
        import af_bands

        cut = af_bands.intact(w, slot, domain, chart, P, f["normals"][t], uv, cloth)
        lineage = np.arange(len(cut["parent"]))
    else:
        cut = cut_fitting_skin(domain, chart, P, f["normals"][t], uv, cloth)
    fixed = {}
    if bindings:
        from skin_nodes import insert

        before = cut["bary"] @ chart[cut["parent"]]
        originalOwner, _ = project_uv(before.mean(1), mask)
        if visibility is not None:
            from skin_nodes import propagate_visibility

            originalOwner = propagate_visibility(cut["position"], originalOwner, *visibility)
        cut, fixed, lineage = insert(
            cut,
            bindings,
            fitting_domain=(w, slot) if complete_slot else None,
            bands=af_bands.chart(w, slot)[2] if complete_slot else None,
        )
    p = cut["parent"]
    bc = cut["bary"]
    X = cut["position"]
    aligned = bc @ chart[p]
    if complete_slot:
        from domain_boundary import closed

        af_bands.verify_domain(use, use[p], bc)
        closed(use, use[p], bc)
        bands = af_bands.chart(w, slot)[2][lineage]
        af_bands.exact_weights(w, slot, fixed)
    if bindings:
        owners = originalOwner[lineage]
    else:
        owners, _ = project_uv(aligned.mean(1), mask)
    if set(sub[owners]) != set(sub):
        raise ValueError("Skin visibility region lost")
    single, inv = np.unique(aligned.reshape(-1, 2), axis=0, return_inverse=True)
    face, bary = project_uv(single, mask)
    inv = inv.reshape(-1, 3)
    addresses = face[inv]
    placed = bary[inv]
    anchors = np.einsum("ijk,ijkl->ijl", placed, pos[addresses])
    norm = cut["normal"]
    norm /= np.maximum(np.linalg.norm(norm, axis=-1, keepdims=True), 1.0e-12)
    groups = np.unique(X.reshape(-1, 3).round(6), axis=0, return_inverse=True)[1].reshape(-1, 3) + base
    # Resolve all native vertex positions for native shape deltas.
    corner, vbc = project_uv(mask.reshape(-1, 2), chart)
    target = np.einsum("ij,ijk->ik", vbc, P[corner])
    original = [None] * len(m.x)
    for j, v in zip(m.t.ravel(), target):
        original[j] = v.tolist()
    rows = []
    shaped = (shape[addresses] >= 0).any(1)
    if np.any(shape >= 0) and not shaped.any():
        raise ValueError("Skin shape lost")
    if packed and complete_slot:
        from native_payload import skin

        rows = skin(
            groups,
            addresses,
            placed,
            X,
            norm,
            cut["uv"],
            use[p],
            bc,
            anchors,
            fixed,
            sub[owners],
            shaped,
            bands,
        )
        return (
            original,
            rows,
            dict(registered=bool(regular), skinFaces=len(p), slot=slot),
            dict(parent=use[p], bc=bc, sub=sub[owners]),
        )
    for i, tri in enumerate(X):
        cs = []
        for k, x in enumerate(tri):
            a = anchors[i, k].tolist()
            cs.append(
                dict(
                    group=int(groups[i, k]),
                    nativeFace=int(addresses[i, k]),
                    bary=placed[i, k].tolist(),
                    positionMm=x.tolist(),
                    sourcePositionMm=a,
                    sourceBodyAnchorMm=a,
                    normal=norm[i, k].tolist(),
                    uv=cut["uv"][i, k].tolist(),
                    afFace=int(use[p[i]]),
                    afBary=bc[i, k].tolist(),
                    fittingSkin=True,
                )
            )
            if fixed:
                w0 = fixed.get(tuple(x.round(6)))
                if w0:
                    cs[-1]["armWeights"] = w0
        rows.append(dict(id=i, submesh=int(sub[owners[i]]), shaped=bool(shaped[i]), corners=cs))
        if complete_slot:
            rows[-1]["band"] = int(bands[i])
    return (
        original,
        rows,
        dict(registered=bool(regular), skinFaces=len(p), slot=slot),
        dict(parent=use[p], bc=bc, sub=sub[owners]),
    )


def export(e, d, z, out, *, complete_slot=False, packed=None):
    if packed is None:
        packed = complete_slot
    if packed and not complete_slot:
        raise ValueError("The packed writer requires intact coverage")
    start = time.perf_counter()
    w = e["profile"]
    s = read(d / "snapshot.json")
    parts = s["levels"][0]["meshes"]
    domain = face_domains(s, parts)
    assert s["sha256"] == e["hash"]
    src, targets, native = sources(w, z["names"], s)
    terminal = e["slot"] in ("_glv", "_sho")
    if terminal:
        import terminal_input

        if not complete_slot or not packed:
            raise ValueError("Limb skin requires complete packed export")
        targets = dict(targets)
        targets[terminal_input.PARENT[e["slot"]]] = str(terminal_input.donor(e))
    packet = dict(
        source=s["sourcePath"],
        sourceSha256=s["sha256"],
        originals=src,
        targets=targets,
        legOptions=[],
        legOption=layout(w),
        chestOption=layout(w),
        heldNative={},
        nativePositions={},
        meshes=[],
    )
    parents = {}
    if set(z["names"]) - set(pbd):
        from extra import bindings

        parents = bindings(e, pbd)["parents"]
        for k in set(z["names"]) - set(pbd):
            if k not in parents or k not in s["tables"]["Bones"]:
                raise ValueError("Unregistered equipment joint " + str(k))
    x = canonical(z, parents)
    carrier = None
    if "shadeIds" in z:
        ids = z["shadeIds"]
        carrier = x.copy()
        carrier[ids] = canonical(dict(x=z["shadePositions"], w=z["w"][ids], names=z["names"]), parents)
    targets = np.einsum("ij,ijk->ik", z["sw"], x[z["sample"]])
    parent = z["parent"][z["source"]]
    info = dict(registered=None, skinFaces=0, slot=e["slot"])
    seen = []
    av = at = 0
    offsets = np.cumsum([0] + [a["indexCount"] // 3 for a in parts])
    for m in bank.mesh(d / "snapshot.json"):
        n = m.id
        seg = slice(offsets[n], offsets[n + 1])
        sub = domain["sourceSubmesh"][seg]
        shape = domain["sourceShapeFace"][seg]
        if m.skin and terminal:
            positions, rows, info, addr = terminal_input.draw(e, z, x, m, shape, sub, len(x) + 1, native)
            np.savez(out / "skin.npz", **addr)
        elif m.skin:
            active = z["t"][z["active"]]
            skin_writer = skin_draw
            if complete_slot:
                from functools import partial
                from skin_partition import split_draw

                skin_writer = partial(
                    split_draw, skin_draw, active_draw=partial(skin_draw, complete_slot=True)
                )
            if "skinPins" in z:
                from skin_nodes import pins

                bindings = pins(z, x)
                visibility = None
                if z.get("sewnVisibility", False):
                    from native_visibility import variant_visible
                    from skin_nodes import visible_targets

                    visible = variant_visible(
                        s["tables"]["Attributes"],
                        [q["AttributeMask"] for q in s["tables"]["SubMeshes"]],
                        e["mask"],
                    )
                    visibility = (
                        np.asarray(visible, dtype=bool)[sub],
                        visible_targets(z, x, dict(np.load(d / "reference.npz"))),
                    )
                if packed and (visibility is None or np.all(visibility[0])):
                    skin_writer = partial(skin_draw, complete_slot=True, packed=True)
                positions, rows, info, addr = skin_writer(
                    w,
                    e["slot"],
                    m,
                    shape,
                    sub,
                    x[active],
                    native,
                    len(x) + 1,
                    bindings,
                    bool(z.get("followSkin", False)),
                    visibility,
                    bool(z.get("liveAttachments", False)),
                )
            else:
                positions, rows, info, addr = skin_writer(
                    w, e["slot"], m, shape, sub, x[active], native, len(x) + 1
                )
            np.savez(out / "skin.npz", **addr)
        else:
            idx = np.flatnonzero((parent >= at) & (parent < at + len(m.t)))
            rows = clothed(z, x, m, shape, sub, idx, at, len(seen), packed=packed, carrier=carrier)
            positions = [None] * len(m.x)
            for j in np.unique(m.t):
                positions[j] = targets[av + j].tolist()
            seen.extend(idx)
            av += len(m.x)
            at += len(m.t)
        packet["meshes"].append(dict(mesh=n, skin=m.skin, faces=rows))
        if complete_slot and m.skin:
            packet["meshes"][-1]["coverage"] = e["slot"]
            from native_payload import bands as coverage_bands

            info["activeBands"] = np.bincount(coverage_bands(rows)).tolist()
        packet["nativePositions"][str(n)] = positions
        packet["heldNative"][str(n)] = []
    assert len(seen) == len(z["t"])
    packet["movement"] = {
        str(i): {str(k): int(a) for k, a in zip(z["names"], z["w"][i]) if a} for i in np.unique(z["t"])
    }
    dst = out / "fit.mdl"
    rep = out / "native-report.json"
    packet.update(output=str(dst), report=str(rep))
    job = out / "job.json"
    if packed:
        from native_payload import write as send

        job = job.with_suffix(".af5")
        send(job, packet)
    else:
        job.write_text(json.dumps(packet, separators=(",", ":"), allow_nan=False), encoding="utf8")
    del packet, rows

    if not info["skinFaces"]:
        from append_section import section

        section(e, out)
    for part in selected(w).get("embeddedSkin", ()):
        from append_section import section

        # The host already supplies the entire arm/leg. Embedded hands and
        # feet start at the wrist and ankle with no second sleeve or shank.
        section(dict(e, slot=part, eq=0), out, "section" + part + ".json")
    return dict(
        skinFaces=info["skinFaces"],
        slot=e["slot"],
        needsBounds="bounds-skirt" in src,
        seconds=time.perf_counter() - start,
    )
