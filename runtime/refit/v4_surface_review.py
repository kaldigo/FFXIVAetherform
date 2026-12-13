"""Source-relative checks for buried garment surfaces."""
import numpy as np
from scipy.spatial import cKDTree
from compare_af_bases import closest_surface
from v4_quality import first_cover
from v4_overlap import face_zones


def source_geometry(mesh):
    return mesh['sourceBarycentric'] @ mesh['sourcePosition'][mesh['sourceFace']]


def camera(axis, sign):
    view = np.eye(3)[[(axis+1)%3, (axis+2)%3, axis]]
    view[2] *= sign
    return view


def restore_assemblies(mesh, zones, position):
    """Keep detached decoration outside its source carrier, respecting shared roots."""
    changes = []
    if not zones.get('detectedAssemblies'):
        return changes
    tri = mesh['triangles']
    labels = face_zones(mesh, zones)
    source = source_geometry(mesh)
    rest = np.zeros_like(position)
    rest[tri] = source
    for group in zones['detectedAssemblies']:
        members = group['members']
        children = [i for g in zones.get('nestedAssemblies', ())
                    if g['parentMembers'] == members for i in g['members']]
        parent = labels == group['carrier']
        part = np.isin(labels, members)
        entire = np.isin(labels, members + children)
        ids = np.unique(tri[entire])
        root = np.unique(tri[part])
        if not len(root) or not parent.any():
            continue
        dist, face, bary = closest_surface(rest[root], source[parent])
        gap = rest[root] - np.einsum('ij,ijk->ik', bary, source[parent][face])
        direction = (gap / np.maximum(.001, dist[:, None])).mean(axis=0)
        axis = np.argmax(abs(direction))
        if abs(direction[axis]) < .65:
            continue
        view = camera(axis, np.sign(direction[axis]))
        samples = np.array([[i,j,4-i-j] for i in range(5) for j in range(5-i)]) / 4.
        original = (samples @ source[part]).reshape(-1,3)
        current = (samples @ position[tri[part]]).reshape(-1,3)
        old, _ = first_cover(source[parent], original, view)
        depth, _ = first_cover(position[tri[parent]], current, view)
        buried = ~np.isfinite(old) & np.isfinite(depth) & (depth < 5.)
        if not buried.any():
            continue
        # Spread the measured depth spatially across both sides of the accessory
        # and nested details. Anchor copies of any seam to unrelated geometry.
        points = original[buried]
        move = np.zeros(len(ids))
        tree = cKDTree(rest[ids])
        for start in range(0, len(points), 128):
            nearby = tree.sparse_distance_matrix(cKDTree(points[start:start+128]), 32., output_type='coo_matrix')
            weight = np.clip((32.-nearby.data)/18., 0., 1.)
            lift = (depth[buried][start+nearby.col]+.28)*weight*weight*(3.-2.*weight)
            np.maximum.at(move, nearby.row, lift)
        fixed = np.unique(tri[~entire])
        anchor = cKDTree(rest[fixed]).query(rest[ids], distance_upper_bound=.09)[0] < .09
        if anchor.any():
            blend = np.clip(cKDTree(rest[ids[anchor]]).query(rest[ids])[0]/12.,0.,1.)
            move *= blend*blend*(3.-2.*blend)
        proposed = position.copy()
        proposed[ids] += move[:,None]*view[2]
        def normals(p):
            a,b,c = p[tri[entire]].transpose(1,0,2)
            return np.cross(b-a, c-a)
        before = normals(position)
        if (np.sum(before*normals(proposed),axis=1) < .2*np.sum(before*before,axis=1)).any():
            changes.append(dict(members=members, skipped='orientation risk'))
            continue
        position[ids] = proposed[ids]
        changes.append(dict(members=members, carrier=group['carrier'], maxMoveMm=float(move.max()),
                            samples=int(buried.sum()), anchored=int(anchor.sum())))
    return changes

def surface_review(mesh, zones, position):
    """Compare corresponding source and output face centres from dominant views.

    Report estimated source area whose outside layer is now covered by another
    zone. Count each sampled face at most once, even for double-sided cloth.
    """
    src = source_geometry(mesh)
    dst = position[mesh['triangles']]
    labels = face_zones(mesh, zones)
    cloth = ~np.isin(labels, [-1] + [row['id'] for row in zones['zones']
                                    if row.get('effectiveModel', row['model']) == 'skin'])
    normal = np.cross(src[:,1]-src[:,0], src[:,2]-src[:,0])
    area = .5*np.linalg.norm(normal,axis=1)
    dominant = np.argmax(abs(normal), axis=1)
    visible = np.zeros(len(labels),bool)
    depth = np.zeros(len(labels))
    blocker = np.full(len(labels),-1)
    native = mesh['sourcePosition']
    native_zones = np.full(len(native),-1)
    for row in zones['zones']:
        native_zones[row['sourceFaces']] = row['id']
    for axis in range(3):
        faces = np.flatnonzero(cloth & (dominant == axis) & (area > 1.e-6))
        if not len(faces):
            continue
        for sign in (-1,1):
            view = camera(axis, sign)
            old, _ = first_cover(mesh['sourcePosition'], src[faces].mean(1), view)
            ids = faces[~np.isfinite(old)]
            visible[ids] = True
            if not len(ids):
                continue
            cover, hit = first_cover(dst, dst[ids].mean(1), view)
            use = (cover > .1) & (cover <= 8.) & (labels[hit] != labels[ids]) & (cover > depth[ids])
            # A silhouette sliding over another piece is not evidence of a
            # layer reversal. Require the covering zone to have been behind
            # this same material point in vanilla. Ignore coincident layers.
            for other in np.unique(labels[hit[use]]):
                sel = np.flatnonzero(use & (labels[hit] == other))
                points = src[ids[sel]].mean(1)
                gap, _ = first_cover(native[native_zones == other], points, view, tolerance=-20.)
                reversed_order = (gap < -.1) & np.isfinite(gap)
                chosen = sel[reversed_order]
                depth[ids[chosen]] = cover[chosen]
                blocker[ids[chosen]] = other
    rows = []
    for zone in np.unique(labels[depth > 0]):
        lost = (labels == zone) & (depth > 0)
        mm2 = area[lost].sum()
        fraction = mm2 / area[visible & (labels == zone)].sum()
        if lost.sum() < 3 or (mm2 < 100. and (mm2 < 10. or fraction < .02)):
            continue
        rows.append(dict(zone=int(zone), coveredBy=np.unique(blocker[lost]).tolist(),
                         estimatedAreaMm2=round(float(mm2),2), visibleLossPercent=round(float(100*fraction),2),
                         maxViewDepthMm=round(float(depth[lost].max()),3), samples=int(lost.sum()),
                         locationMm=dst[lost].mean((0,1)).round(2).tolist()))
    return sorted(rows, key=lambda r: -r['estimatedAreaMm2'])

