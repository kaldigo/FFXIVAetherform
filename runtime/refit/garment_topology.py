"""Position aliases with separate orientation sheets for double-sided cloth."""
import numpy as np
from reference_surface import weld


def preserve_nonzero_primitives(source_position,vertices,triangles):
    """Do not let the positional alias tolerance collapse an authored cell."""
    original=np.asarray(source_position);flat=original.reshape(-1,3)
    source_active=np.linalg.norm(np.cross(original[:,1]-original[:,0],original[:,2]-original[:,0]),axis=1)>2e-10
    vertices=vertices.copy();triangles=triangles.copy()
    while True:
        p=vertices[triangles]
        bad=source_active&(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)<=2e-10)
        if not bad.any():return vertices,triangles
        buckets=np.unique(triangles[bad]);new_vertices=vertices.tolist();changed=False
        for vertex in buckets:
            corners=np.flatnonzero(triangles.ravel()==vertex)
            points,group=np.unique(flat[corners],axis=0,return_inverse=True)
            if len(points)==1 and np.array_equal(points[0],vertices[vertex]):continue
            changed=True;new_vertices[vertex]=points[0].tolist();indices=[int(vertex)]
            for point in points[1:]:indices.append(len(new_vertices));new_vertices.append(point.tolist())
            triangles.ravel()[corners]=np.asarray(indices)[group]
        if not changed:raise ValueError('Native nonzero primitive could not retain its source corners')
        vertices=np.asarray(new_vertices)


def coalesce_nonrendering_aliases(vertices,triangles):
    """Drop only duplicate point aliases used exclusively by zero-area cells."""
    p=vertices[triangles]
    active=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)>2e-10
    used=np.unique(triangles[active]);unused=np.setdiff1d(np.arange(len(vertices)),used)
    if not len(used) or not len(unused):return vertices,triangles
    lookup={tuple(vertices[i]):int(i) for i in used};owner=np.arange(len(vertices))
    for i in unused:
        # Exact positional identity only: no nearest point or movement of skin,
        # cloth, rims, or a nonzero-area primitive is permitted here.
        if tuple(vertices[i]) in lookup:owner[i]=lookup[tuple(vertices[i])]
    keep=np.unique(owner[triangles]);compact=np.full(len(vertices),-1,int);compact[keep]=np.arange(len(keep))
    return vertices[keep],compact[owner[triangles]]


def opposite_faces(triangles, domains):
    """Find unambiguous reverse copies, excluding zero-area index triples."""
    order = np.argsort(triangles, axis=1)
    ids = np.take_along_axis(triangles, order, axis=1)
    keys = np.column_stack((domains, ids))
    _, first, inverse, counts = np.unique(keys, axis=0, return_index=True,
                                          return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    last = np.zeros(len(counts), dtype=int)
    np.maximum.at(last, inverse, np.arange(len(triangles)))
    a, b = first[counts == 2], last[counts == 2]
    direction = (order[:, 1] - order[:, 0]) % 3
    keep = (direction[a] != direction[b]) & (np.diff(ids[a], axis=1) > 0).all(1)
    return a[keep], b[keep], order


def joins_independent_panels(sheets, positions, a, b, strict, driver=None):
    """Do not create a substantial new inter-sheet bond by proximity alone."""
    pair = np.sort(sheets[np.column_stack((a, b))], axis=1)
    usable = (pair[:, 0] >= 0) & (pair[:, 0] != pair[:, 1])
    if not np.any(usable & ~strict):
        return False
    keys, inverse = np.unique(pair[usable], axis=0, return_inverse=True)
    ids = inverse.ravel()
    p, q, r = positions.transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(q-p, r-p), axis=1)
    total = np.bincount(sheets+1, weights=area)
    smaller = total[keys+1].min(axis=1)
    matched = np.bincount(ids, weights=area[a[usable]])
    anchored = np.bincount(ids, weights=strict[usable])
    if driver is not None:
        host, follower, count = driver
        main = (keys == np.sort([host, follower])).all(axis=1)
        if main.any():
            k = int(np.argmax(main))
            # Keep the primary driver's independent area when a proximity
            # weld would change its role. A completely coincident single
            # sheet can move as one, but a multi-driver solve also needs
            # its independent knots for the other hanging groups.
            exact = area[a[usable][(ids == k) & strict[usable]]].sum()
            size = total[follower + 1]
            complete = np.isclose(matched[k], size, rtol=1e-6)
            if complete and count > 1 and not np.isclose(exact, size, rtol=1e-6):
                return True
            # A mixed lining must reach the shared-panel coverage minimum
            # independently of the soft weld, or its overhang can be hidden.
            if not complete and exact < .70*size <= matched[k]:
                return True
    # Match the drape analysis panel floor and its 30% overhang allowance.
    return bool(np.any((anchored == 0) & (matched >= 10000.) & (matched > .30*smaller)))


def share_junctions(source,physical):
    """Use one subdivision edge where three or more cloth faces meet."""
    if not source.get('sharedReverseFaces',False) or 'clothReverseEligible' not in source:
        return physical
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    src=source['sourcePosition']
    eligible=source['clothReverseEligible']
    _,ids=np.unique(src.reshape(-1,3),axis=0,return_inverse=True)
    corner=ids.reshape(-1,3)[eligible]
    t=physical[eligible]
    if not len(t):return physical
    edges=np.stack([corner,np.roll(corner,-1,axis=1)],axis=2).reshape(-1,2)
    refined=np.stack([t,np.roll(t,-1,axis=1)],axis=2).reshape(-1,2)
    swap=edges[:,0]>edges[:,1]
    edges[swap]=edges[swap,::-1]
    refined[swap]=refined[swap,::-1]
    _,first,key,count=np.unique(edges,axis=0,return_index=True,return_inverse=True,return_counts=True)
    key=key.ravel()
    # Two ordinary seams can be colocated without sharing a physical
    # junction. Require a through edge plus a higher-valence branch,
    # never a lone open flap or two independent two-face panels.
    copies=np.sort(refined,axis=1)
    _,index,incidence=np.unique(copies,axis=0,return_inverse=True,return_counts=True)
    valence=incidence[index.ravel()]
    low=np.full(len(count),len(edges)+1)
    high=np.zeros(len(count),int)
    np.minimum.at(low,key,valence)
    np.maximum.at(high,key,valence)
    use=(low[key]>=2)&(high[key]>2)&(edges[:,0]!=edges[:,1])
    a=refined[use].ravel()
    b=refined[first[key[use]]].ravel()
    if np.array_equal(a,b):return physical
    n=physical.max()+1
    _,comp=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)),directed=False)
    leader=np.full(n,n)
    np.minimum.at(leader,comp,np.arange(n))
    remapped=leader[comp[physical]]
    def collapsed(q):
        return np.any(np.diff(np.sort(q,axis=1),axis=1)==0,axis=1)
    if np.any(collapsed(remapped)&~collapsed(physical)):return physical
    return remapped


def share_reverse_corners(source, triangles, aliases, tolerance=.002):
    # Share physical motion only. Normal and UV corners remain independent.
    if not source.get('sharedReverseFaces', False):
        return triangles
    pos = source['sourcePosition']
    domains = np.column_stack((source['sourceMesh'], source['sourceMaterial']))
    # Rounded position keys can split a reverse copy on either side of
    # a quantisation boundary. Pair only unique reverse triangles that
    # have at least one common source knot. Cross-draw copies must match
    # at all three corners within native coordinate precision.
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, unique, inverse = np.unique(pos.reshape(-1,3), axis=0, return_index=True, return_inverse=True)
    corners = pos.reshape(-1,3)[unique]
    links = cKDTree(corners).query_pairs(tolerance,output_type='ndarray')
    graph = coo_matrix((np.ones(len(links)),links.T), shape=(len(unique),)*2)
    _, near = connected_components(graph,directed=False)
    # Material splits may duplicate a single two-sided fabric surface.
    # Only join unambiguous opposite copies at native export precision.
    extra = None
    if "clothReverseEligible" in source:
        eligible = source["clothReverseEligible"]
        left,right,order = opposite_faces(near[inverse].reshape(-1,3),np.zeros(len(pos),int))
        span = np.linalg.norm(pos[left[:,None],order[left]] - pos[right[:,None],order[right]],axis=2)
        strict_retry = bool(source.get("strictReverse", False))
        # Opposite cloth copies in separate draws can differ by a few
        # coordinate rounding units. Require a unique full-face match.
        different_draw = source["sourceMesh"][left] != source["sourceMesh"][right]
        limit = .0001 if strict_retry else np.where(different_draw, .0003, .0001)
        keep = eligible[left] & eligible[right] & (span.max(1) <= limit)
        cross = keep & different_draw
        if not strict_retry and cross.any():
            corners = np.take_along_axis(triangles, order, axis=1)
            extra = corners[left[cross]], corners[right[cross]]
        domains[right[keep]] = domains[left[keep]]
    a, b, order = opposite_faces(near[inverse].reshape(-1,3), domains)
    if not len(a) and extra is None:
        return triangles
    area = np.cross(pos[a,1]-pos[a,0], pos[a,2]-pos[a,0])

    lhs = pos[a[:, None], order[a]]
    rhs = pos[b[:, None], order[b]]
    delta = np.linalg.norm(lhs - rhs, axis=2)
    valid = ((np.linalg.norm(area, axis=1) > 2.e-10) &
             (delta.min(1) <= 1.e-4) & (delta.max(1) <= tolerance))
    if "reverseSheets" in source or source.get("strictReverse", False):
        keys = np.take_along_axis(aliases, order, axis=1)
        strict = (keys[a] == keys[b]).all(1) & (delta.max(1) <= 1.e-4)
        if source.get("strictReverse", False) or joins_independent_panels(
                source["reverseSheets"], pos, a[valid], b[valid], strict[valid],
                source.get("reverseDriver")):
            # A repeated two-sided sheet can have a rounded third corner.
            # Require an exact edge on every candidate. Mixed same-sheet
            # matches are ambiguous at branches, so keep the strict graph.
            if not source.get("strictReverse", False) and "clothReverseEligible" in source:
                cloth = source["clothReverseEligible"]
                twin = valid & ~strict & cloth[a] & cloth[b]
                twin &= ((delta <= 1.e-5).sum(axis=1) >= 2) & (delta.max(1) < .001)
                sheets = source["reverseSheets"]
                # A single opposite face on separate sheets can be an
                # incidental contact. Require adjacent rounded copies.
                pairs = np.sort(np.column_stack((sheets[a[twin]], sheets[b[twin]])),axis=1)
                corners = np.sort(aliases[a[twin]],axis=1)
                edges = np.concatenate([np.column_stack((pairs,corners[:,idx]))
                                        for idx in ([0,1],[1,2],[0,2])])
                repeated = len(edges) > len(np.unique(edges,axis=0))
                if repeated and np.all(sheets[a[twin]] != sheets[b[twin]]):
                    valid &= strict | twin
                else:
                    twin = None
            else:
                twin = None
            if twin is None:
                # Use one consistent alias graph throughout refinement and reconstruction.
                a, b, order = opposite_faces(aliases, domains)
                lhs = pos[a[:, None], order[a]]
                rhs = pos[b[:, None], order[b]]
                area = np.cross(pos[a,1]-pos[a,0], pos[a,2]-pos[a,0])
                span = np.linalg.norm(lhs-rhs, axis=2).max(axis=1)
                match = span <= 1.e-4
                # Native rounding can split the two sides of a single sheet.
                # All three welded addresses already match here. Keep independent
                # sheets, skin, material splits and the strict retry unchanged.
                if not source.get('strictReverse', False) and 'clothReverseEligible' in source:
                    sheets = source['reverseSheets']
                    cloth = source['clothReverseEligible']
                    same = (sheets[a] == sheets[b]) & (sheets[a] >= 0)
                    same &= source['sourceMesh'][a] == source['sourceMesh'][b]
                    same &= source['sourceMaterial'][a] == source['sourceMaterial'][b]
                    # Resolve only isolated rounding errors. Every face at the
                    # suspect address must have a reverse mate, with the other
                    # two corners already coincident. Never merge a partial fan.
                    delta = np.linalg.norm(lhs-rhs, axis=2)
                    suspect = (same & cloth[a] & cloth[b] & (span <= 2.e-4)
                               & ((delta > 1.e-4).sum(axis=1) == 1))
                    if suspect.any():
                        corner = np.argmax(delta[suspect], axis=1)
                        addresses = aliases[a[suspect], order[a[suspect], corner]]
                        total = np.bincount(aliases.ravel())
                        paired = np.bincount(addresses, minlength=len(total))
                        match[suspect] = (2*paired[addresses] == total[addresses])
                valid = (np.linalg.norm(area, axis=1) > 2.e-10) & match
    ordered = np.take_along_axis(triangles, order, axis=1)
    owner = np.arange(triangles.max()+1)
    first, second = ordered[a[valid]], ordered[b[valid]]
    if extra is not None:
        first = np.vstack((first, extra[0]))
        second = np.vstack((second, extra[1]))
    for left, right in zip(first.ravel(), second.ravel()):
        while owner[left] != left:
            left = owner[left]
        while owner[right] != right:
            right = owner[right]
        owner[max(left, right)] = min(left, right)
    while np.any(owner != owner[owner]):
        owner = owner[owner]
    remapped = owner[triangles]
    if np.any((np.diff(np.sort(remapped,axis=1),axis=1)==0).any(1) &
              (np.diff(np.sort(triangles,axis=1),axis=1)>0).all(1)):
        return triangles
    return remapped


def weld_garment(source):
    v,t=weld(source['sourcePosition']);v,t=preserve_nonzero_primitives(source['sourcePosition'],v,t)
    n=source['sourceNormal'].reshape(-1,3);ids=t.ravel();result=t.copy().ravel();vertices=v.tolist()
    tri=source['sourcePosition'];g=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);g/=np.maximum(np.linalg.norm(g,axis=1),1e-12)[:,None]
    _,inverse,count=np.unique(np.sort(t,axis=1),axis=0,return_inverse=True,return_counts=True);double=count[inverse]>1
    tags=np.where(np.sum(np.repeat(g,3,axis=0)*n,axis=1)>=0,1,-1)
    # Keep native corner order without scanning every triangle per vertex.
    by_vertex=np.argsort(ids,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(ids,minlength=len(v)))]
    for vertex in range(len(v)):
        corners=by_vertex[offsets[vertex]:offsets[vertex+1]];ns=n[corners];opposed=(ns@ns.T<-.5).any();mixed_duplicate=double[corners//3].any() and np.ptp(tags[corners])>0
        if not opposed and not mixed_duplicate:continue
        clusters=[]
        for corner in corners:
            choices=[k for k,(normal,tag,_) in enumerate(clusters) if normal@n[corner]>=-.05 and (not mixed_duplicate or tag==tags[corner])]
            if choices:k=choices[0]
            else:
                index=vertex if not clusters else len(vertices)
                if clusters:vertices.append(v[vertex].tolist())
                clusters.append((n[corner],tags[corner],index));k=len(clusters)-1
            result[corner]=clusters[k][2]
    physical = share_reverse_corners(source, result.reshape(t.shape), t)
    # Two reverse copies can differ by up to twice the native address
    # tolerance if their common point lies midway between the two.
    vertices = np.array(vertices)
    if np.any(np.abs(vertices[physical]-tri) > .001):
        lower = np.full_like(vertices, np.inf)
        upper = np.full_like(vertices, -np.inf)
        np.minimum.at(lower,physical,tri)
        np.maximum.at(upper,physical,tri)
        move = np.unique(physical[np.any(np.abs(vertices[physical]-tri) > .001,axis=2)])
        if np.all(upper[move]-lower[move] < .002):
            vertices[move] = (lower[move]+upper[move])*.5
        else:
            physical = share_reverse_corners(source, result.reshape(t.shape), t, .001)
    return coalesce_nonrendering_aliases(vertices, share_junctions(source,physical))


def native_vertex_ids(native_triangles,control,count):
    bc=control['sourceBarycentric'].reshape(-1,3);corners=np.argmax(bc,axis=1);valid=bc.max(1)>1-1e-10;parent=np.repeat(control['sourceFace'],3)
    native=native_triangles[parent[valid],corners[valid]];refined=control['triangles'].ravel()[valid];lookup=np.full(count,-1,int);np.maximum.at(lookup,native,refined)
    if (lookup<0).any() or not np.array_equal(lookup[native],refined):raise ValueError('Native vertex aliases disagree with refinement lineage')
    return lookup


def physical_reverse_faces(source):
    t = source['triangles']
    domains = source['sourceMesh'][source['sourceFace']].copy()
    if 'clothReverseEligible' in source:
        domains[source['clothReverseEligible'][source['sourceFace']]] = -1
    _, reverse, _ = opposite_faces(t, domains)
    return reverse


def physical_directions(source, position, authored):
    # Opposite render sides both supply height constraints but their
    # normals cancel if we count both when choosing the displacement axis.
    from reference_surface import areas, unit
    t = source['triangles']
    area = areas(position[t])
    reverse = np.empty(0, dtype=int)
    if source.get('sharedReverseFaces', False):
        reverse = physical_reverse_faces(source)
        area[reverse] = 0
    direction = np.zeros_like(position)
    for k in range(3):
        np.add.at(direction, t[:, k], authored[:, k]*area[:, None])
    # At a folded or double-sided junction equally weighted normals can
    # cancel. Use a consistent incident face, never an arbitrary world axis.
    missing = np.linalg.norm(direction, axis=1) < 1.e-12
    if missing.any():
        face, corner = np.nonzero(missing[t])
        valid = area[face] > 0
        face, corner = face[valid], corner[valid]
        order = np.argsort(-area[face], kind='stable')
        ids, index = np.unique(t[face[order], corner[order]], return_index=True)
        f = face[order[index]]
        a, b, c = position[t[f]].transpose(1,0,2)
        direction[ids] = np.cross(b-a,c-a)
        sign = np.sum(direction[ids]*authored[f,corner[order[index]]],axis=1)
        direction[ids[sign<0]] *= -1
    return unit(direction), reverse


def physical_corner_normals(position, triangles, reverse):
    from clean_reference import normals
    if not len(reverse):
        return normals(position, triangles, corner_fallback=True)
    # Split shading indices only. Keep a single position for both sides.
    shading = triangles.copy()
    shading[reverse] += len(position)
    used, index = np.unique(shading, return_inverse=True)
    index = index.reshape(triangles.shape)
    return normals(position[used % len(position)], index, corner_fallback=True)
