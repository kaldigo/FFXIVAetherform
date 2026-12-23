"""V4 worker for fresh source models and the selected AF body."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from garment_zones import analyze, read_body_map
from v4_adaptive_source import prepare_source
from native_rings import prepare_rings
from v4_deformation import face_cross
from v4_attachments import transport
from v4_native import stage_native
from v4_local_contact import packed, repair
from v4_quality import audit, compute_seams
from v4_ring_fit import fit_with_drape
from zone_surfaces import read_source



def retain_assembly_spacing(original, surface, support):
    # The overlap pass can reorder faces and append vertices. Only reuse
    # original rows whose active corners still address the same input IDs.
    if not len(support) or 'boundarySpacingVertex' not in original:
        return 0
    v = original['boundarySpacingVertex']
    w = original['boundarySpacingWeight']
    keep = np.isin(v, support).any(axis=1)
    if surface is not original:
        if 'overlayParent' not in surface or 'overlayBary' not in surface:
            return 0
        n = min(len(original['position']), len(surface['position']))
        parent = surface['overlayParent'][:n]
        bary = surface['overlayBary'][:n]
        valid = np.zeros(len(original['position']), bool)
        ids = np.flatnonzero((parent >= 0) & (parent < len(original['triangles'])))
        corner = bary[ids].argmax(axis=1)
        exact = (bary[ids] == np.eye(3)[corner]).all(axis=1)
        valid[ids] = exact & (original['triangles'][parent[ids], corner] == ids)
        valid[:n] &= np.isin(np.arange(n), surface['triangles'])
        keep &= valid[v].all(axis=1)
    if keep.any():
        surface['assemblySpacing'] = (v[keep], w[keep])
    return int(keep.sum())

def preserve_upper_fit(source, fitted, draped, report):
    """Keep a long supported sheet from pulling its sleeves into the skirt."""
    rest = source['position']
    height = rest[:, 1]
    span = np.ptp(height)
    if span < 800. or not report.get('drape'):
        return draped
    h = (height-height.min())/span
    shift = np.linalg.norm(draped-fitted, axis=1)
    if not np.any((h > .7) & (shift > 70.)):
        return draped
    tri = source['triangles']
    upper = tri[((h[tri] > .7) & (shift[tri] > 70.)).any(1)]
    n = face_cross(rest, upper)
    if not np.any(((n*face_cross(draped,upper)).sum(1) <= 0.) &
                  ((n*face_cross(fitted,upper)).sum(1) > 0.)):
        return draped
    w = np.clip((h-.35)/.2, 0., 1.)
    proposal = draped+(fitted-draped)*(w*w*(3.-2.*w))[:,None]
    report['restoredUpper'] = True
    return proposal


def coherent_patch(stock, mesh, links, addresses, atlas, rigid):
    """Reconcile local displacement before solving individual crossed faces."""
    from scipy.spatial import cKDTree
    from v4_deformation import surface, contact_surface, normals
    from v4_ring_contact import samples_for
    t=mesh['triangles']
    x=mesh['position']
    y=stock['position']
    owner,alias,_=links
    pairs=addresses['crossings'][addresses['exterior']]
    flags=np.flatnonzero(addresses['orientation'])
    seed=np.unique(t[np.r_[pairs.ravel(),flags]])
    if not len(seed):
        return x
    locked=np.unique(alias[t[addresses['skin_faces']|rigid]])
    if 'waist' in atlas:
        locked=np.union1d(locked,alias[atlas['waist'].ids])
    rest=y[owner]
    distance=cKDTree(y[seed]).query(rest)[0]
    use=np.setdiff1d(np.flatnonzero(distance<50.),locked)
    if not len(use):
        return x
    # Estimate movement in neutral coordinates, so two layers pushed
    # through one another cannot become their own false reference.
    tree=cKDTree(rest)
    delta=x[owner]-rest
    step=np.zeros_like(rest)
    for start in range(0,len(use),1500):
        ids=use[start:start+1500]
        dist,idx=tree.query(rest[ids],k=min(len(rest),192))
        weight=np.exp(-.5*(dist/18.)**2)
        weight/=weight.sum(1,keepdims=True)
        value=np.einsum('ij,ijk->ik',weight,delta[idx])
        w=np.clip(1.-distance[ids]/50.,0.,1.)
        step[ids]=(value-delta[ids])*(w*w*(3-2*w))[:,None]
    touched=np.flatnonzero(np.isin(alias[t],use).any(1)&~addresses['skin_faces'])
    body=contact_surface(atlas)
    nr=normals(body)
    probe=samples_for(touched,stock['flatPosition'],t,atlas['vanilla'])
    if probe.shape[0]:
        start=probe@x
        # Retain existing clearance up to the contact margin. Spread the
        # outward corrections over the same surface neighbourhood.
        margin=np.minimum(surface(start,body,nr)[-1],.12)
        ref=probe@y
        for _ in range(4):
            current=start+probe@step[alias]
            *_,normal,gap=surface(current,body,nr)
            bad=np.flatnonzero(gap<margin-.015)
            if not len(bad):break
            tree=cKDTree(ref[bad])
            push=normal[bad]*(margin[bad]-gap[bad]+.04)[:,None]
            for n in range(0,len(use),1500):
                ids=use[n:n+1500]
                d,j=tree.query(rest[ids],k=min(len(bad),16))
                d=d.reshape(len(ids),-1)
                j=j.reshape(len(ids),-1)
                wt=np.exp(-.5*(d/10.)**2)
                step[ids]+=np.einsum('ij,ijk->ik',wt,push[j])/np.maximum(1.,wt.sum(1,keepdims=True))
    step*=np.minimum(1.,30./np.maximum(1.e-7,np.linalg.norm(step,axis=1)))[:,None]
    return x+step[alias]


def seam_patch(current, proposed, aliases, links, pins):
    """Constrain local corrections to a single translation per seam."""
    if not len(links):
        return proposed
    delta = proposed-current
    a,b = links.T
    split = np.linalg.norm(delta[a]-delta[b],axis=1) > .0005
    if not split.any():
        return proposed
    affected = np.isin(aliases,aliases[a[split]])
    groups = aliases[affected]
    count = np.bincount(groups)
    sums = np.zeros((len(count),3))
    np.add.at(sums,groups,delta[affected])
    shift = sums/np.maximum(count[:,None],1)
    fixed = np.intersect1d(groups,aliases[np.asarray(pins,dtype=int)])
    shift[fixed] = 0
    result = proposed.copy()
    result[affected] = current[affected]+shift[groups]
    return result


def packing_safe(position, source, aliases, pinned):
    """Find a representable neighbourhood for sub-micron slivers before audit."""
    t = source["triangles"]
    valid = np.linalg.norm(face_cross(source["position"],t),axis=1) > 1.e-10
    def collapsed(x):
        return valid & (np.linalg.norm(face_cross(packed(x),t),axis=1) <= 1.e-10)
    lost = collapsed(position)
    if not lost.any():
        return position
    current = position.copy()
    fixed = set(aliases[np.asarray(pinned,dtype=int)])
    # Packed coordinates have a grid spacing of about .00012 mm at 1 m.
    # Shift all copies by the same amount, including across material splits.
    for _ in range(3):
        for face in np.flatnonzero(lost):
            if not lost[face]:
                continue
            ids = t[face]
            ref = source["position"][ids]
            # Near-coincident corners can share a seam alias yet form a
            # real micron-wide edge. Keep exact source copies together.
            for corner in range(3):
                vertex = ids[corner]
                group = aliases[vertex]
                if group in fixed:
                    continue
                other = np.delete(ref,corner,axis=0)
                edge = other[1]-other[0]
                delta = ref[corner]-other[0]
                delta -= edge*(delta@edge)/max(edge@edge,1.e-24)
                if np.linalg.norm(delta) < 1.e-14:
                    continue
                select = np.flatnonzero(aliases == group)
                if np.count_nonzero(aliases[ids] == group)>1:
                    select = select[np.linalg.norm(source["position"][select]-ref[corner],axis=1)<1.e-9]
                trial = current.copy()
                trial[select] += delta*(.00028/np.linalg.norm(delta))
                remaining = collapsed(trial)
                if not remaining[face] and not (remaining & ~lost).any():
                    current,lost = trial,remaining
                    break
        if not lost.any():
            break
    if lost.any():
        raise ValueError("Cannot represent source triangle at packed precision")
    return current


def preserve_packed_faces(current, proposed, source, aliases):
    """Recover packed slivers by rolling back only their shared displacement."""
    t = source["triangles"]
    def area(p):
        return np.linalg.norm(face_cross(p,t),axis=1)
    valid = area(source["position"]) > 1.e-10
    result = proposed.copy()
    for _ in range(8):
        lost = valid & (area(result) <= 1.e-10)
        if not lost.any():
            return result
        affected = np.isin(aliases,aliases[t[lost]])
        if np.array_equal(current[affected],result[affected]):
            break
        result[affected] = current[affected]
    return current


def validate_mesh(mesh, source, seam_links):
    """Gate structural damage while leaving visual quality to the tester."""
    p, t = mesh["position"], mesh["triangles"]
    if (p.shape != source["position"].shape or t.ndim != 2 or t.shape[1] != 3 or
            not len(t) or t.min() < 0 or t.max() >= len(p)):
        raise ValueError("V4 candidate has invalid vertex or triangle addresses")
    if mesh["uv"].shape != (len(t), 3, 2) or not all(
            np.isfinite(mesh[field]).all() for field in ("position", "uv", "sourceBarycentric")):
        raise ValueError("V4 candidate has invalid geometry or UV coordinates")
    for field in ("triangles", "sourceFace", "sourceBarycentric"):
        if not np.array_equal(mesh[field], source[field]):
            raise ValueError("V4 candidate changed reconstructed native lineage")
    source_area = np.linalg.norm(face_cross(source["position"], t), axis=1)
    area = np.linalg.norm(face_cross(p, t), axis=1)
    if ((source_area > 1.e-10) & (area <= 1.e-10)).any():
        raise ValueError("V4 candidate collapsed a previously valid face")
    a, b = seam_links.T
    gap_change = (p[a]-p[b]) - (source["position"][a]-source["position"][b])
    if np.linalg.norm(gap_change, axis=1).max(initial=0.) > .001:
        raise ValueError("V4 candidate changed a matching seam offset")


def align_twins(high, features, pinned=()):
    """Share positions on split backfaces without changing render topology.

    Reverse copies can straddle rounding boundaries in the native model.
    Wait until reconstruction is complete so separate authored normals
    still contribute to curvature and to the clearance constraints.
    """
    from scipy.spatial import cKDTree
    from garment_topology import opposite_faces
    t, sf = high["triangles"], high["sourceFace"]
    flat, rest = high["flatPosition"], high["position"]
    sheets = np.asarray(features["sourceSheets"])
    labels = sheets[sf]
    native = high["sourcePosition"]
    mids = native.mean(axis=1)
    dist, idx = cKDTree(mids).query(mids, k=3)
    other = np.where(idx[:, 0] == np.arange(len(native)), idx[:, 1], idx[:, 0])
    a = np.flatnonzero((dist[:, 1] <= .001) & (dist[:, 2] > .001) &
                       (np.arange(len(native)) < other))
    b = other[a]
    order = np.array([[0,2,1], [1,0,2], [2,1,0]])
    delta = np.linalg.norm(native[a,None] - native[b][:,order], axis=3)
    matched = delta.max(axis=2).min(axis=1) <= .001
    groups = np.unique(np.sort(np.c_[sheets[a[matched]], sheets[b[matched]]], axis=1), axis=0)
    locked = np.zeros(len(rest), bool)
    locked[np.asarray(pinned, dtype=int)] = True
    skin = np.array([features['materialRoles'][str(int(i))]['role'] == 'skin'
                     for i in high['sourceMaterial']])[sf]
    locked[t[skin]] = True
    count = 0
    for left, right in groups:
        if left == right:
            continue
        mask = (labels == left) | (labels == right)
        faces = t[mask]
        if any(np.unique(high[key][sf[mask]]).size != 1 for key in ('sourceMesh','sourceMaterial')):
            continue
        u, v = (np.unique(t[labels == k]) for k in (left, right))
        if not len(u) or len(u) != len(v) or locked[u].any() or locked[v].any():
            continue
        d, j = cKDTree(flat[v]).query(flat[u])
        # Require a common knot, no distinct authored gap and a bijection.
        if d.max() > .002 or len(np.unique(j)) != len(u) or d.min() >= 1.e-5:
            continue
        v = v[j]
        separate = u != v
        if not separate.any():
            continue
        canonical = np.arange(len(rest))
        canonical[v] = u
        i, _, _ = opposite_faces(canonical[faces], np.zeros(len(faces), int))
        if 2 * len(i) != len(faces):
            continue
        u, v = u[separate], v[separate]
        if np.intersect1d(u, v).size:
            continue
        # Existing seam constraints can already carry sub-tolerance gaps.
        if np.linalg.norm(rest[u] - rest[v], axis=1).max() <= .08:
            continue
        merged = rest.copy()
        merged[u] = merged[v] = (rest[u] + rest[v]) * .5
        touched = t[np.isin(t, np.r_[u,v]).any(axis=1)]
        if (np.einsum("ij,ij->i", face_cross(merged,touched), face_cross(flat,touched)) <= 0).any():
            continue
        rest[u] = rest[v] = merged[u]
        flat[u] = flat[v] = (flat[u] + flat[v]) * .5
        locked[u] = locked[v] = True
        count += len(u)
    return count


def recover_folded_regions(stock, position, report):
    """Remove abrupt displacement at dense fold clusters, in neutral space."""
    from scipy.spatial import cKDTree
    t, x = stock["triangles"], stock["position"]
    rest = face_cross(x, t)
    def reversed_mask(p):
        return (rest*face_cross(p,t)).sum(1) < 0.
    bad = reversed_mask(position)
    if bad.sum() < 80:
        return position
    centers = x[t[bad]].mean(1)
    seeds = centers[cKDTree(centers).query_ball_point(centers, 45., return_length=True) >= 16]
    if not len(seeds):
        return position
    distance = cKDTree(seeds).query(x)[0]
    ids = np.flatnonzero(distance < 100.)
    tree = cKDTree(x)
    shift = position-x
    trial = position.copy()
    for start in range(0, len(ids), 512):
        use = ids[start:start+512]
        d, j = tree.query(x[use], k=min(len(x), 384))
        weights = np.exp(-.5*(d/32.)**2)
        weights /= weights.sum(1,keepdims=True)
        delta = np.einsum('ij,ijk->ik',weights,shift[j])
        alpha = np.clip((100.-distance[use])/70.,0.,1.)
        trial[use] += (delta-shift[use])*(alpha*alpha*(3.-2.*alpha))[:,None]
    after = reversed_mask(trial)
    report["foldRecovery"] = [int(bad.sum()),int(after.sum())]
    if after.sum() * 2 < bad.sum() and not np.any(after & ~bad & (distance[t].min(1)>50.)):
        return trial
    return position


def orientation_count(stock, position):
    triangles = stock["triangles"]
    cross = face_cross(stock["position"], triangles)
    current = face_cross(position, triangles)
    return int(np.count_nonzero(np.einsum("ij,ij->i", cross, current) <= 0.))


def load_index_maps(config):
    """Read the job-local decoded BGRA maps, keyed by source material slot."""
    maps = {}
    entries = config.get("indexMaps")
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or not all(k in entry for k in ("slot", "width", "height")):
            continue
        slot, w, h = (entry[k] for k in ("slot", "width", "height"))
        if not all(type(x) is int for x in (slot,w,h)) or slot < 0 or min(w,h)<1 or max(w,h)>8192:
            continue
        path = Path(config["assets"]) / f"index-{slot}.bgra"
        try:
            if path.stat().st_size == w*h*4:
                maps[slot] = np.fromfile(path, dtype=np.uint8, count=w*h*4).reshape(h,w,4)
        except (OSError, ValueError) as error:
            print("Index texture unavailable", slot, str(error), flush=True)
    return maps


def run_candidate(config, output, index_maps=None, *, movement=None):
    """Generate and audit one candidate using the live worker's request data."""
    output = Path(output)
    output.mkdir(parents=True)
    stages = {}
    start = previous = perf_counter()

    def mark(stage):
        nonlocal previous
        now = perf_counter()
        stages[stage] = now - previous
        previous = now

    snapshot = config["snapshot"]
    source = read_source(snapshot)
    # Static driver-only root hints would hide independent hanging sheets
    # before V4 pairs them. Keep structural carriers and let V4 drive the roots.
    zones, source_geometry = analyze(source, read_body_map(config["zoneBodyReference"]), infer_body_carriers=False)
    import assembly_analysis
    import nested_assembly
    from compare_af_bases import closest_surface
    from v4_surface_review import restore_assemblies, surface_review
    parents = assembly_analysis.attach(zones)
    nested_assembly.attach_nested(zones, source, parents, closest_surface)
    import rigid_shell
    start_detection = perf_counter()
    shells = rigid_shell.detect(source,zones)
    print("Rigid detection", shells, perf_counter()-start_detection, flush=True)
    from v4_relationships import analyze_relationships
    relationships = analyze_relationships(zones, source_geometry, shells)
    mark("source_analysis")
    with np.load(config["bodyAtlas"]) as body:
        atlas = {field: body[field] for field in ("mappedPosition", "targetPosition", "bodyTriangles")}
        if "contactExtras" in body:
            atlas["contactExtras"] = body["contactExtras"]
    atlas["slot"] = config.get("slot")
    rings = prepare_rings(config, atlas)
    mark("body_rings")
    geometry = output / "v4-working"
    from waist_interface import load_waist
    from v4_shared_drape import DivergentContact
    for strict_reverse in (False, True):
        waist = load_waist(config)
        panels = []
        prepare_source(snapshot, config["assets"], zones, atlas, rings, geometry, panels=panels, waist=waist,
                       strict_reverse=strict_reverse, relationships=relationships)
        if waist is not None and len(waist.ids):
            atlas["waist"] = waist
            config = dict(config, waistAddresses=waist.export())
        else:
            waist = None
        with np.load(geometry / "reconstruction/normal-map-reference.npz") as archive:
            high = dict(archive)
        # Panel placement can make distinct corners coincide. Preserve the
        # source adjacency before it moves either side of the join.
        audit_rest = high['position'].copy() if panels else None
        features = json.loads((geometry / "analysis.json").read_text(encoding="utf-8"))
        if panels:
            panel = panels[0]
            from gap_trial import detect
            from v4_ring_contact import strict_crossing
            tri=high['triangles']
            before_panel=high['position']
            panel_fit=before_panel.copy()
            panel_fit[panel.free]=panel.base[panel.free]
            def panel_pairs(points):
                pairs=detect(points[tri],tri)
                return pairs[~strict_crossing(*high['sourcePosition'][high['sourceFace'][pairs]].transpose(1,0,2,3))]
            def encoded(h):
                return h[:,0].astype(np.int64)*len(tri)+h[:,1]
            prev=encoded(panel_pairs(before_panel))
            newpairs=panel_pairs(panel_fit)
            introduced=newpairs[~np.isin(encoded(newpairs),prev)]
            displacement=np.linalg.norm(panel_fit-before_panel,axis=1)
            introduced=introduced[displacement[tri[introduced]].max((1,2))<.1]
            if len(introduced):
                free=np.zeros(len(panel_fit),bool)
                free[panel.free]=True
                changed=free&np.any(panel_fit!=before_panel,axis=1)
                seeds=np.unique(tri[introduced])
                seeds=seeds[changed[seeds]]
                if len(seeds):
                    from scipy.spatial import cKDTree
                    dist=cKDTree(before_panel[seeds]).query(before_panel)[0]
                    u=np.clip(dist/6.,0,1)
                    u[displacement>=.1]=1.
                    for _ in range(5):
                        proposal=before_panel+(panel_fit-before_panel)*(u*u*(3-2*u))[:,None]
                        proposal[u==1]=panel_fit[u==1]
                        chk=panel_pairs(proposal)
                        unsafe=chk[~np.isin(encoded(chk),encoded(newpairs))]
                        if not len(unsafe):break
                        u[np.unique(tri[unsafe])]=1.
                    def face_normals(x):
                        a,b,c=x[tri].transpose(1,0,2)
                        return np.cross(b-a,c-a)
                    if len(chk)<len(newpairs) and np.isin(encoded(chk),encoded(newpairs)).all() and not np.any((face_normals(proposal)*face_normals(panel_fit)).sum(1)<0):
                        panel_fit=proposal
            high['position']=panel_fit
            panel.base[panel.free]=panel_fit[panel.free]
        twin_count = align_twins(high, features, features.get("waistPins", ()))
        neutral_moves = restore_assemblies(high, zones, high["position"])
        if waist:
            waist.project(high["position"])
        mark("adaptive_reconstruction")

        if index_maps is None:
            index_maps = load_index_maps(config)
        try:
            position, prefit, fit_report = fit_with_drape(high, features, zones, source, atlas, rings, index_maps)
            position = preserve_upper_fit(high, prefit, position, fit_report)
            break
        except DivergentContact as exc:
            if strict_reverse:
                # A divergent follower must not take its carrier through a fold.
                # Refit on independent native panels with the same anchors.
                print("Retrying divergent overlay with native drape", exc, flush=True)
                position, prefit, fit_report = fit_with_drape(
                    high, dict(features, sourceDrapePairs=[]), zones, source, atlas, rings, index_maps)
                position = preserve_upper_fit(high, prefit, position, fit_report)
                fit_report["nativeDrapeRetry"] = True
                break
            print("Rebuilding divergent shared panels with native aliases", exc, flush=True)
            geometry.rename(output / "v4-divergent")
            atlas.pop("waist", None)
            config = {k: v for k, v in config.items() if k != "waistAddresses"}
            mark("divergent_contact")
            stages["first_reconstruction"] = stages.pop("adaptive_reconstruction")
    relationships.accept(fit_report["shared_groups"])
    fit_report["relationships"] = relationships.report()
    fit_report["strictReverseRetry"] = strict_reverse
    position, fit_report["attachments"] = transport(high, position, prefit, zones, atlas, fit_report, relationships)
    from v4_supported_overlap import transport_overlaps
    if fit_report.get("driver",{}).get("automatic_handoff",{}).get("original_driver"):
        fit_report["attachments"]["overlap"]=[]
    else:
        position, fit_report["attachments"]["overlap"] = transport_overlaps(high, position, zones, fit_report)
    position = recover_folded_regions(high, position, fit_report)
    fit_report["sharedReversePositions"] = twin_count
    fit_report["index_map_slots"] = sorted(index_maps)
    if waist:
        waist.project(position)
        fit_report["waistSegments"] = len(waist.segments)
    mark("rings_and_drape")
    from v4_overlap import apply, face_zones
    from linked_panels import resolve
    original, original_fit = high, position
    handoff = (fit_report.get('drape') or {}).get('automaticHandoff')

    from gap_trial import rebind

    def close(surface, fitted):
        if high is not original:
            rebind(surface, features)
        # Both topologies must reach the same boundary state before comparing
        # orientation. Otherwise rejecting the overlay silently drops the
        # waist handoff and assembly clearance from the saved fit.
        if handoff and panels and surface is original:
            proposed = panel.handoff(surface['position'], fitted, handoff['preserve_above_source_y_mm'],
                                   handoff['full_drape_below_source_y_mm'])
            # Keep the shared driver's existing transition when smoothing
            # across the waist would pull separate panels through each other.
            if proposed is not fitted:
                from v4_ring_contact import new_layer_pairs
                rest, tri = surface['position'], surface['triangles']
                weld = np.unique(np.c_[surface['flatPosition'],rest].round(4),axis=0,
                                 return_inverse=True)[1].ravel()[tri]
                changed = np.flatnonzero(np.any(proposed[tri]!=fitted[tri],axis=(1,2)))
                def contacts(x):
                    return len(new_layer_pairs(x,tri,weld,rest,rest,changed))
                before, after = contacts(fitted), contacts(proposed)
                fit_report['waistHandoffContacts'] = [before, after]
                if after <= before and orientation_count(surface,proposed) <= orientation_count(surface,fitted):
                    fitted = proposed
        fitted = resolve(surface, fitted, zones, features, atlas, fit_report)
        moved = restore_assemblies(surface, zones, fitted)
        model = {key: surface[key] for key in ("triangles", "sourceFace", "sourceBarycentric", "uv")}
        model["position"], seams = compute_seams(surface, dict(position=fitted, triangles=model["triangles"]))
        if waist:
            waist.check(model["triangles"])
            waist.project(model["position"])
        if atlas.get("slot") == "_sho":
            # The seam owner can be on a different side of a narrow strap.
            # Test the actual joined positions, keeping aliases on one step.
            from v4_ring_contact import limit_folds
            from v4_deformation import normals
            t = model["triangles"]
            ref = surface["position"]
            model["position"] = limit_folds(ref,model["position"],t,normals(ref[t]),seams[1][t])
        return model, seams, moved

    high, position, overlay = apply(high, position, prefit, zones, fit_report)
    mesh, links, fitted_moves = close(high, position)
    if high is not original:
        flags = orientation_count(high, mesh["position"])
        if flags:
            base, base_links, base_moves = close(original, original_fit)
            previous_flags = orientation_count(original, base["position"])
            if flags > previous_flags:
                overlay = dict(skipped="orientation regression", attempted=overlay,
                               original_flags=previous_flags, refined_flags=flags)
                high, mesh, links, fitted_moves = original, base, base_links, base_moves
            else:
                rebind(high, features)
    fit_report['sharedReconstruction'] = bool(panels)
    fit_report["overlay"] = overlay
    fit_report["assembly_clearance"] = dict(neutral=neutral_moves, fitted=fitted_moves)
    if overlay.get("coupled_fallback"):
        from v4_layer_barrier import guard
        skin = np.array([features['materialRoles'][str(int(key))]['role']=='skin'
                         for key in high['sourceMaterial']])[high['sourceFace']]
        mesh["position"] = guard(high, mesh["position"], face_zones(high,zones), fit_report, links[1], skin)
        if waist:
            waist.project(mesh["position"])
    mark("overlap_and_seam_closure")
    validate_mesh(mesh, high, links[2])
    # The audit and local search must see the same model-space precision
    # as the exported draw, including intersections introduced by rounding.
    packed_mesh = {**mesh, "position": packed(mesh["position"])}
    gapfile=geometry/'reconstruction/source-gap.json'
    if gapfile.exists() and not panels:
        support = json.loads(gapfile.read_bytes()).get('assemblySupport', [])
        fit_report['retainedAssemblyRows'] = retain_assembly_spacing(original, high, support)
    if high is original and audit_rest is not None:
        high['auditWeldPosition'] = audit_rest
    report, addresses = audit(packed_mesh, high, features, zones, atlas, with_addresses=True)
    mark("seams_and_exterior_audit")
    audited = packed_mesh["position"]
    # Only pay for a displacement field when independent patch work
    # would have to resolve a cluster. Small contacts use the existing solve.
    if report['exterior_cloth']+report['orientation_flags'] >= 5:
        fixed=[i for item in relationships.rigid for i in item['members']]
        trial=coherent_patch(high,mesh,links,addresses,atlas,np.isin(face_zones(high,zones),fixed))
        if trial is not mesh['position']:
            proposal=dict(mesh,position=packed(trial))
            try:
                validate_mesh(proposal,high,links[2])
            except ValueError as exc:
                fit_report['coherentPatchSkip']=str(exc)
            else:
                check,ids=audit(proposal,high,features,zones,atlas,with_addresses=True)
                # A folded lining may initially trade cloth contacts for skin
                # contacts. Only score the combined move if the ordinary patch
                # removes every exposed contact without losing clearance.
                if (report['exterior_skin'] and check['exterior_skin']>report['exterior_skin']
                        and check['exterior_cloth']+check['exterior_skin'] < .25*report['exterior_cloth']
                        and not relationships.rigid):
                    from residual_patch import improves, propose
                    trial0=proposal['position']
                    fixed_ids=waist.ids if waist else []
                    joint=propose(high,zones,features,trial0,ids,[],atlas)
                    if joint is not trial0:
                        if waist:
                            joint[waist.ids]=trial0[waist.ids]
                        joint=seam_patch(trial0,joint,links[1],links[2],fixed_ids)
                        joint=preserve_packed_faces(trial0,packed(joint),high,links[1])
                        combined=dict(mesh,position=joint)
                        try:
                            validate_mesh(combined,high,links[2])
                        except ValueError as exc:
                            fit_report['coherentPatchSkip']=str(exc)
                        else:
                            measured,identified=audit(combined,high,features,zones,atlas,with_addresses=True)
                            if (not any(measured[k] for k in ('exterior_cloth','exterior_skin','orientation_flags'))
                                    and improves(check,ids,measured,identified)):
                                fit_report['beforeJointContact']=check
                                proposal,check,ids=combined,measured,identified
                ok=(check['exterior_cloth']<=report['exterior_cloth']
                    and check['exterior_skin']<=report['exterior_skin']
                    and check['orientation_flags']<=report['orientation_flags']
                    and check['open_seams']==0 and check['all_crossings']<=report['all_crossings']
                    and check['deepest_body_probe_mm']<=report['deepest_body_probe_mm']+.001
                    and ids['body_centres']<=addresses['body_centres']
                    and (check['exterior_cloth']<report['exterior_cloth'] or check['orientation_flags']<report['orientation_flags']))
                fit_report['coherentPatch']=dict(before=report,after=check,accepted=bool(ok),body=[int(addresses['body_centres']),int(ids['body_centres'])])
                if ok:
                    mesh,report,addresses=proposal,check,ids
                    audited=proposal['position']
    repaired_position, repaired_report, repaired_ids = repair(mesh, high, features, zones, atlas, report, addresses, links, fit_report, include_addresses=True)
    if waist and np.any(np.linalg.norm(repaired_position[waist.ids]-waist.fixed,axis=1)>.0002):
        waist.project(repaired_position)
        repaired_report, repaired_ids = audit(dict(mesh,position=packed(repaired_position)), high, features, zones, atlas, with_addresses=True)
    repaired = {**mesh, "position": repaired_position}
    try:
        validate_mesh(repaired, high, links[2])
    except ValueError as error:
        fit_report["repairRejection"] = str(error)
    else:
        if repaired_report is not report:
            audited = packed(repaired_position)
        mesh, report, addresses = repaired, repaired_report, repaired_ids
    mark("bounded_contact")
    fit_report["rigid_shells"] = []
    for item in relationships.rigid:
        proposed, detail = rigid_shell.place(high, zones, item, mesh["position"])
        fit_report["rigid_shells"].append(dict(**item, **detail))
        print("Rigid placement",detail,flush=True)
        if "skipped" not in detail:
            mesh = dict(mesh, position=proposed)
    if waist:
        waist.project(mesh["position"])
    mark("rigid_placement")
    validate_mesh(mesh, high, links[2])
    safe = packing_safe(mesh["position"],high,links[1],waist.ids if waist else [])
    if safe is not mesh["position"]:
        mesh = dict(mesh,position=safe)
        validate_mesh(mesh,high,links[2])
    current = packed(safe)
    # Reuse the accepted contact audit only at identical export precision.
    before = addresses
    if not np.array_equal(current,audited):
        report, before = audit(dict(mesh, position=current), high, features, zones, atlas, with_addresses=True)
    mark("verification")
    from residual_patch import improves, propose
    ids = [i for item in fit_report['rigid_shells'] if 'skipped' not in item for i in item['members']]
    candidate = propose(high,zones,features,current,before,ids,atlas)
    mark("local_solve")
    if waist and candidate is not current:
        candidate[waist.ids] = current[waist.ids]
    if candidate is not current and not np.array_equal(candidate,current):
        candidate = seam_patch(current,candidate,links[1],links[2],waist.ids if waist else [])
        if 'assemblySpacing' in high:
            from v4_local_contact import assembly_projection
            P=assembly_projection(high,links,before['skin_faces'],atlas)
            if P is not None:
                candidate=current+(P@(candidate-current)[links[0]])[links[1]]
        candidate = preserve_packed_faces(current, packed(candidate), high, links[1])
        validate_mesh(dict(mesh, position=candidate), high, links[2])
        after, adr = audit(dict(mesh,position=candidate),high,features,zones,atlas,with_addresses=True)
        if improves(report, before, after, adr):
            mesh = dict(mesh,position=candidate)
            fit_report['before_patch']=report
            report, before = after, adr
    if 0 < report['orientation_flags'] <= 32:
        # Only unresolved folds reach this path. Reuse the accepted audit.
        from residual_patch import restore_slivers
        original = packed(mesh['position'])
        fixed = before['skin_faces'] | np.isin(face_zones(high,zones), ids)
        frozen = np.isin(links[1], links[1][high['triangles'][fixed]])
        if waist:
            frozen[waist.ids] = True
        restored = restore_slivers(high, original, before['orientation'], frozen)
        remaining = before
        if restored is not original:
            _, remaining = audit(dict(mesh,position=restored),high,features,zones,atlas,with_addresses=True)
        trial = propose(high,zones,features,restored,remaining,ids,atlas,recovery=restored is original)
        if trial is not original:
            # The restored sliver has two intentionally distinct corners.
            # Constrain subsequent contact motion against that restored shape.
            trial = seam_patch(restored,trial,links[1],links[2],waist.ids if waist else [])
            trial = packed(trial)
            proposal = dict(mesh,position=trial)
            try:
                validate_mesh(proposal, high, links[2])
            except ValueError as exc:
                fit_report['foldRecoverySkip'] = str(exc)
            else:
                after, adr = audit(proposal,high,features,zones,atlas,with_addresses=True)
                if improves(report,before,after,adr):
                    fit_report['beforeFoldRecovery'] = report
                    mesh, report, before = proposal, after, adr
    mark("local_verification")
    visited=fit_report.get("contact_search",{}).pop("visited",[])
    if 'assemblySpacing' in high and report['exterior_cloth'] and visited:
        extra=dict(fit_report)
        record=fit_report['extension']=dict(before=report,accepted=False)
        pos,score,addr=repair(mesh, high, features, zones, atlas, report, before, links, extra, include_addresses=True,resume=visited)
        record['search']=extra.get('contact_search',{})
        if score is report:
            record['reason']='no accepted contact proposal'
        else:
            trial=packed(pos)
            proposal=dict(mesh,position=trial)
            reasons=[]
            try:validate_mesh(proposal,high,links[2])
            except ValueError as exc:reasons.append(str(exc))
            if waist and np.any(np.linalg.norm(trial[waist.ids]-waist.fixed,axis=1)>.0002): reasons.append('waist')
            if ids:
                fixed=np.unique(high['triangles'][np.isin(face_zones(high,zones),ids)])
                if np.any(trial[fixed]!=packed(mesh['position'])[fixed]):reasons.append('rigid')
            if not improves(report,before,score,addr):reasons.append('residual safety')
            if not reasons:
                mesh,report,before=proposal,score,addr
                record['accepted']=True
            else: record['reason']=reasons
    mark("extension")
    review = surface_review(high, zones, packed(mesh["position"]))
    report["surface_review"] = review
    from shared_panel import review as source_review
    report['source_review'] = source_review(high, packed(mesh['position']), fit_report['rigid_shells'])
    report["review_required"] = bool(review or report['source_review'])
    if review:
        print("V4 REVIEW: newly buried surfaces", json.dumps(review), flush=True)
    mark("surface_review")
    np.savez(output / "candidate.npz", **mesh)
    result = dict(quality=report, fit=fit_report, stages=stages)
    result["bodyBinding"] = stage_native(config, output, source, zones, high, high["position"], mesh, features)
    if movement is not None:
        movement.update(analysis=zones, geometry=source_geometry,
                        relationships=relationships)
    mark("native_staging")
    result["seconds"] = perf_counter() - start
    (output / "v4-candidate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
