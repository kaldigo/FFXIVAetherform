"""Bind analyzed attachments to a shared V4 drape carrier before transport."""
import numpy as np

from compare_af_bases import closest_surface
from v4_deformation import normals, positional_pairs
from v4_shared_drape import fade, infer_transition


def frames(triangles):
    along = triangles[:, 1] - triangles[:, 0]
    along /= np.linalg.norm(along, axis=1)[:, None]
    normal = normals(triangles)
    return np.stack((along, np.cross(normal, along), normal), axis=1)


def bind_attachments(topo, zones, analysis, drape_zones, host_zones, resolve_seams, canonical, sheet_zones=frozenset()):
    triangles, source = topo['triangles'], topo['position']
    labels = zones[topo['sourceFace']]
    attachments = {}
    for zone in analysis['zones']:
        parent = zone.get('carrier', {}).get('zone')
        if parent in drape_zones and zone["id"] not in sheet_zones:
            attachments[zone['id']] = parent
    active_carrier = np.isin(labels, tuple(drape_zones))
    candidates = np.unique(triangles[active_carrier])
    indexed_carrier = np.zeros(len(source), bool)
    indexed_carrier[candidates] = True
    distance = np.full(len(source), np.inf)
    selected = np.full(len(source), -1)
    address_faces = np.zeros((len(source), 3), int)
    barycentric = np.zeros((len(source), 3))
    all_attachments = set()
    for carrier in sorted(set(attachments.values())):
        children = [zone for zone, parent in attachments.items() if parent == carrier]
        indices = np.unique(triangles[np.isin(labels, children)])
        all_attachments.update(indices)
        free = indices[~indexed_carrier[indices]]
        if not len(free):
            continue
        if canonical and carrier not in host_zones:
            # The lining also samples this outer driver. Use its physical
            # outer surface address for both faces of a layered attachment.
            carrier_faces = triangles[np.isin(labels, host_zones)]
        else:
            carrier_faces = triangles[labels == carrier]
        lengths, index, bary = closest_surface(source[free], source[carrier_faces])

        use = lengths < distance[free]
        selected[free[use]] = carrier
        distance[free[use]] = lengths[use]
        address_faces[free[use]] = carrier_faces[index[use]]
        barycentric[free[use]] = bary[use]
    all_attachments = np.array(sorted(all_attachments),dtype=int)
    assert len(all_attachments) == int((selected >= 0).sum() + indexed_carrier[all_attachments].sum())
    print('Attachment vertices already indexed by drape:', int(indexed_carrier[all_attachments].sum()), flush=True)
    if resolve_seams:
        # A sewn copy can be classified under the lining on one side and
        # the outer drape on the other. Bind the source seam as one address
        # before transport, with each copy retaining its own source offset.
        seams = positional_pairs(source, topo['flat']).indices.reshape(-1, 2)
        seams = seams[(selected[seams] >= 0).all(axis=1)]
        seams = seams[selected[seams[:, 0]] != selected[seams[:, 1]]]
        groups = {}
        for vertex, group in seams:
            groups.setdefault(group, [group]).append(vertex)
        for group in groups.values():
            index = min(group, key=lambda vertex: (distance[vertex], vertex))
            address_faces[group] = address_faces[index]
            barycentric[group] = barycentric[index]
            selected[group] = selected[index]
        print('Cross-carrier seam copies assigned a shared address:', len(seams), flush=True)
    bound = []
    for carrier in sorted(set(attachments.values())):
        children = [zone for zone, parent in attachments.items() if parent == carrier]
        free = np.flatnonzero(selected == carrier)
        faces = address_faces[free].copy()
        bary = barycentric[free].copy()
        # Keep source-coincident copies on one carrier at an identical address.
        _, first, inverse = np.unique(topo['flat'][free].round(4), axis=0,
                                      return_index=True, return_inverse=True)
        common = np.linalg.norm(source[free] - source[free[first[inverse]]], axis=1) <= .045
        faces[common] = faces[first[inverse[common]]]
        bary[common] = bary[first[inverse[common]]]
        rest_cells = source[faces]
        base = np.einsum('ni,nij->nj', bary, rest_cells)
        offset = frames(rest_cells) @ (source[free] - base)[:, :, None]
        bound.append((free, faces, bary, offset, children))
    return bound, attachments


def move_attachments(base_position, binding, mode, settled):
    position = base_position.copy()
    per_group = []
    for ids, faces, bary, offset, children in binding:
        fitted_cells = base_position[faces]
        fitted_frame = frames(fitted_cells)
        center = np.einsum('ni,nij->nj', bary, fitted_cells)
        if mode == 'incremental':
            old_cells = settled[faces]
            old_center = np.einsum('ni,nij->nj', bary, old_cells)
            offset = frames(old_cells) @ (settled[ids] - old_center)[:, :, None]
        position[ids] = center + (fitted_frame.transpose(0, 2, 1) @ offset)[:, :, 0]
        actual = fitted_frame @ (position[ids] - center)[:, :, None]
        per_group.append(dict(zones=children, bound_vertices=len(ids),
                              max_local_offset_error_mm=float(abs(actual - offset).max(initial=0.))))
    return position, per_group


def ordinary_bindings(topo, zones, analysis, groups, hanging, routed=()):
    # A sheet may have a support on another assembly. It already received
    # its deformation from its own driver and must not be transported twice.
    used={z for g in groups for z in g['host_zones']+g['follower_zones']}
    excluded = used.union(routed)
    all_bindings=[]
    attachments={}
    for group in groups:
        host=set(group['host_zones'])
        assembly=host|set(group['follower_zones'])
        if not any(row['id'] not in excluded and row.get('carrier',{}).get('zone') in assembly for row in analysis['zones']):
            continue
        all_bind, attached=bind_attachments(topo,zones,analysis,assembly,sorted(host),True,True,excluded)
        attachments.update(attached)
        if all_bind:
            all_bindings.append((sorted(host),all_bind))
    for z in sorted(set(hanging)-used):
        if not any(row['id'] not in excluded and row.get('carrier',{}).get('zone') == z for row in analysis['zones']):
            continue
        all_bind,attached=bind_attachments(topo,zones,analysis,{z},[z],True,True,excluded)
        attachments.update(attached)
        if all_bind:
            all_bindings.append(([z],all_bind))
    return all_bindings,attachments


def apply_ordinary(body, topo, baseline, prefit, bindings, store, zones, analysis):
    pos=baseline['position'].copy()
    rest=topo['position']
    saved={}
    for hosts, group in bindings:
        handoff=store.get('automatic_handoff',{})
        if handoff and any(set(hosts)&set(g['host_zones']) for g in store['draped_groups']):
            high,low=handoff['preserve_above_source_y_mm'],handoff['full_drape_below_source_y_mm']
        else:
            support=np.concatenate([np.asarray(analysis['zones'][z]['support']['points']).reshape(-1,3)
                                    for z in hosts])
            ht=topo['triangles'][np.isin(zones[topo['sourceFace']],hosts)]
            if not len(support):
                support=rest[ht].reshape(-1,3)
            try:
                transition=infer_transition(topo["flat"],ht,body,support[:,1])
                if transition is None:
                    raise ValueError("No sampled hanging transition")
                high,low,_=transition
            except (IndexError,ValueError):
                high=float(np.median(support[:,1]))
                low=high-40.
        target,stats=move_attachments(baseline['position'],group,'source',prefit)
        fitted, _=move_attachments(baseline['position'],group,'incremental',prefit)
        for ids, faces, _, _, children in group:
            blend=fade((high-rest[ids,1])/(high-low))
            caster_motion=np.linalg.norm((baseline['position']-prefit)[faces],axis=2).max(axis=1)
            blend[caster_motion<1e-9]=0.
            pos[ids]=fitted[ids]+blend[:,None]*(target[ids]-fitted[ids])
        saved[str(hosts)]=dict(handoff_source_y_mm=[float(high),float(low)],bindings=stats)
    return pos,dict(method='shared analyzed surface' if store.get('had_shared') else 'analyzed surface',
                    groups=saved,attachment_offset_reference='source below the handoff, fitted above')


def transport(mesh, fit, prefit, analysis, atlas, report, relationships=None):
    groups = report["shared_groups"]
    store = report.get("driver", {"had_shared": False, "draped_groups": []})
    if groups:
        store = {"had_shared": True, **store}
    zones = np.full(len(mesh["sourcePosition"]), -1, dtype=int)
    for zone in analysis["zones"]:
        zones[zone["sourceFaces"]] = zone["id"]
    topo = dict(position=mesh["position"], flat=mesh["flatPosition"], triangles=mesh["triangles"],
                uv=mesh["uv"], sourceFace=mesh["sourceFace"], sourceBarycentric=mesh["sourceBarycentric"])
    carriers = (set(relationships.carriers.values()) if relationships is not None else
                {z["carrier"]["zone"] for z in analysis["zones"] if z.get("carrier")})
    # The ordinary drape already moves routed children and resolves
    # contact for them. Rebinding those children discards that solution.
    # The waist handoff uses a separate transition for trim offsets.
    routed = report["drape"].get("routedZones", ())
    if store.get("automatic_handoff"):
        # Preserve the host-specific handoff only for children in its own
        # assembly. Other routed sheets already received their displacement.
        own = set(store["automatic_handoff"].get("assembly_zones", ()))
        routed = sorted(set(routed) | own)
    bindings, _ = ordinary_bindings(topo, zones, analysis, groups, carriers, routed)
    hanging = report["drape"]["hangingZones"]
    handled = {z for group in groups for z in group["host_zones"]+group["follower_zones"]}
    live = {tuple(sorted(group["host_zones"])) for group in store["draped_groups"]}
    live.update((zone,) for zone in hanging if zone not in handled)
    bindings = [(hosts, entries) for hosts, entries in bindings if tuple(hosts) in live]
    body = atlas["vanilla"]
    return apply_ordinary(body, topo, {"position": fit}, prefit, bindings, store, zones, analysis)
