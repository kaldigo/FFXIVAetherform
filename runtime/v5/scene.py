from pathlib import Path
import hashlib
import json
import time
import numpy as np
import body_inputs
from types import SimpleNamespace
from scipy.spatial import cKDTree
from batch import write


def snapshots(e, d):
    p = Path(e["path"])
    s = json.loads(p.read_bytes())
    ev = e.get("nativeEvidence")
    if (
        hashlib.sha256(Path(s["sourcePath"]).read_bytes()).hexdigest() != s["sha256"]
        or e["hash"] != s["sha256"]
    ):
        raise ValueError("Source mismatch")
    if ev["verified"] and s["sha256"] == ev["sourceHash"]:
        masks = ev["submeshMasks"]
    else:
        import re

        if any(re.fullmatch("atr_[a-z]v_[a-j]", a) for a in s["tables"]["Attributes"]):
            raise ValueError("Missing native variant evidence")
        # No variant letters. Retain every part in this single-item geometry audit.
        masks = [0] * len(s["tables"]["SubMeshes"])
    for sm, mask in zip(s["tables"]["SubMeshes"], masks, strict=True):
        sm["AttributeMask"] = mask
    write(d / "snapshot.json", s)
    return s


def analyse(e, d):
    start = time.perf_counter()
    p = Path(e["path"])
    s = snapshots(e, d)

    import shape_audit521 as bank
    from native_visibility import variant_visible
    from zone_surfaces import read_source
    from zone_window import analyze
    import assembly_analysis, nested_assembly
    from compare_af_bases import closest_surface
    import details, route, movement_analysis as ma

    try:
        src = read_source(str(p))
    except ValueError as err:
        if "neither a usable normal nor geometric direction" not in str(err):
            raise
        # Zones need per-face weights, not unit normals on collapsed native padding.
        # Preserve triangle offsets. Validate that only zero-area faces lose a normal.
        from zone_surfaces import Source

        samples = list(bank.mesh(d / "snapshot.json"))
        pos = []
        faces = []
        wg = []
        tag = []
        off = []
        is_skin = []
        materials = []
        base = 0
        bones = s["tables"]["Bones"]
        for m in samples:
            w = np.zeros((len(m.x), len(bones)))
            np.add.at(
                w, (np.arange(len(w))[:, None], np.array([bones.index(k) for k in m.palette])[m.idx]), m.w
            )
            pos.append(m.x)
            faces.append(m.t + base)
            wg.append(w[m.t].mean(1))
            base += len(m.x)
            tag.extend([m.id] * len(m.t))
            off.extend(np.arange(len(m.t)) * 3)
            is_skin.extend([m.skin] * len(m.t))
            materials.extend([s["levels"][0]["meshes"][m.id]["material"].lower()] * len(m.t))
        src = Source(
            np.vstack(pos),
            np.vstack(faces),
            np.vstack(wg),
            np.array(tag),
            np.array(off),
            np.array(is_skin),
            np.array(materials),
            bones,
            s["sha256"],
        )
    with np.load(body_inputs.asset("skin")) as reference:
        source_body = reference["zone"]
    zones, g = analyze(src, source_body, infer_body_carriers=False)
    parents = assembly_analysis.attach(zones)
    nested_assembly.attach_nested(zones, src, parents, closest_surface)
    cloth = ~src.skin
    target = d / "broad"
    target.mkdir(exist_ok=True)
    labels = g["zone"][cloth]
    dist = g["bodyDistanceMm"][cloth]
    np.savez(target / "zone9.npz", zone=labels, distance=dist)
    (target / "zones9.json").write_text(json.dumps(zones["zones"], default=lambda x: np.asarray(x).tolist()))
    meshes = list(bank.mesh(d / "snapshot.json"))
    raw = Path(s["sourcePath"]).read_bytes()
    use = variant_visible(
        s["tables"]["Attributes"], [r["AttributeMask"] for r in s["tables"]["SubMeshes"]], e["mask"]
    )
    allbones = s["tables"]["Bones"]

    def combine(skin):
        x = []
        n = []
        uv = []
        t = []
        weights = []
        fp = []
        offset = 0
        for m in meshes:
            if m.skin != skin:
                continue
            desc = s["levels"][0]["meshes"][m.id]
            f = next(f for f in desc["fields"] if f["usage"] == 3)
            assert f["type"] == 14
            n.append(np.ndarray((len(m.x), 3), "<f2", raw, f["offset"], (f["stride"], 2)).astype(float))
            w = np.zeros((len(m.x), len(allbones)))
            names = np.array([allbones.index(k) for k in m.palette])
            np.add.at(w, (np.arange(len(w))[:, None], names[m.idx]), m.w)
            group = np.full(len(m.t), -1)
            for j in range(desc["subMeshStart"], desc["subMeshStart"] + desc["subMeshCount"]):
                r = s["tables"]["SubMeshes"][j]
                o = (r["IndexOffset"] - desc["startIndex"]) // 3
                group[o : o + r["IndexCount"] // 3] = j
            assert group.min() >= 0
            x.append(m.x)
            t.append(m.t + offset)
            uv.append(m.uv)
            weights.append(w)
            fp.append(group)
            offset += len(m.x)
        if not x:
            return None
        nn = np.vstack(n)
        good = np.isfinite(nn).all(1) & (np.linalg.norm(nn, axis=1) > 1.0e-10)
        if not good.all():
            # Missing normals occur on real triangles as well as padding. Stay on
            # the vertex's own material fan when there is usable geometric evidence.
            X = np.vstack(x)
            T = np.vstack(t)
            tr = X[T]
            faces = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
            accum = np.zeros_like(nn)
            for col in T.T:
                np.add.at(accum, col, faces)
            derived = (~good) & (np.linalg.norm(accum, axis=1) > 1.0e-9)
            nn[derived] = accum[derived]
            good |= derived
            if not good.any():
                raise ValueError("No usable direction for this mesh")
            if not good.all():
                nn[~good] = nn[good][cKDTree(X[good]).query(X[~good])[1]]
        nn /= np.maximum(np.linalg.norm(nn, axis=1)[:, None], 1.0e-12)
        return SimpleNamespace(
            x=np.vstack(x),
            t=np.vstack(t),
            palette=allbones,
            uv=np.vstack(uv),
            n=nn,
            fp=np.concatenate(fp),
            w=np.vstack(weights),
        )

    m = combine(False)
    skin = combine(True)
    assert np.allclose(m.x[m.t], src.position[src.triangles[cloth]])
    assert len(labels) == len(m.t)
    ids = np.unique(m.t)
    if skin is not None:
        dis, ix = cKDTree(skin.x).query(m.x[ids])
        keep = dis < 0.01
        ids = ids[keep]
        indices = ix[keep]
        points = skin.x[indices]
        w = skin.w[indices]
    else:
        ids = ids[:0]
        w = m.w[:0]
        points = m.x[:0]
    np.savez(
        target / "skin9.npz",
        vertices=ids,
        positions=points,
        weights=np.rint(w * 255).astype("u1"),
        palette=allbones,
    )
    support = ma.classify_faces(m, m.w)
    if e["slot"] in ("_dwn", "_sho"):
        from leg_zone import analyse as support_labels

        support["legSide"] = support_labels(dict(w=m.w, names=allbones, t=m.t))
    np.savez(
        target / "case9.npz",
        x=m.x,
        t=m.t,
        uv=m.uv,
        n=m.n,
        group=m.fp,
        race=body_inputs.source_model(),
        title=e["id"],
        **support,
    )
    write(target / "field9.json", ma.response(m, m.w))
    classification = details.classify(m.x, m.t, m.w)
    write(target / "routed9.json", route.route(classification, dist, m.x, m.t))
    np.savez(
        d / "reference.npz",
        x=m.x,
        t=m.t,
        w=m.w,
        names=allbones,
        fp=m.fp,
        active=use[m.fp],
        skin_x=skin.x if skin else m.x[:0],
        skin_t=skin.t[use[skin.fp]] if skin else m.t[:0],
        skin_w=skin.w if skin else m.w[:0],
    )
    write(
        d / "prep.json",
        dict(
            faces=len(m.t),
            active=int(use[m.fp].sum()),
            anchors=len(ids),
            details=len(classification),
            zones=len(zones["zones"]),
            seconds=time.perf_counter() - start,
        ),
    )
