"""Native trim and stitch constraints for V4 ring fitting."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from compare_af_bases import point_triangle


def uv_charts(position, uv):
    _, vertices = np.unique(np.concatenate((position, uv), axis=2).reshape(-1, 5).round(5),
                            axis=0, return_inverse=True)
    vertices = vertices.reshape(-1, 3)
    edge = np.sort(vertices[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
    _, ids, counts = np.unique(edge.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(ids)
    common = ids[order[1:]] == ids[order[:-1]]
    linked = sparse.coo_matrix((np.ones(common.sum()), (order[1:][common]//3, order[:-1][common]//3)),
                               shape=(len(position), len(position)))
    _, charts = connected_components(linked, directed=False)
    return charts, vertices, counts[ids].reshape(-1, 3) == 1


def paths(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    used = set()
    for start in graph:
        if len(graph[start]) == 2:
            continue
        for neighbor in graph[start]:
            line = [start, neighbor]
            while True:
                a, b = line[-2:]
                edge = tuple(sorted((a, b)))
                if edge in used:
                    break
                used.add(edge)
                if len(graph[b]) != 2:
                    yield line
                    break
                line.append(next(c for c in graph[b] if c != a))


def strip_rails(position, uv, charts, vertices, boundary, pixels, material):
    # UV charts can unroll a curved strip. The world-space length filter avoids
    # promoting tiny skinny charts, and both sides must have a long rail.
    for chart in np.unique(charts):
        faces = np.flatnonzero((charts == chart) & (material >= 0))
        if len(faces) < 4:
            continue
        labels, corners = np.unique(vertices[faces], return_index=True)
        q = uv[faces].reshape(-1, 2)[corners]*pixels
        p = position[faces].reshape(-1, 3)[corners]
        _, width, frame = np.linalg.svd(q-q.mean(0), full_matrices=False)
        axis = frame[0]
        physical_span = np.linalg.norm(np.ptp(p, axis=0))
        if np.ptp(q@axis) < 1.75*np.ptp(q@frame[1]) or physical_span < 55:
            continue
        local,k = np.where(boundary[faces])
        edge_faces = faces[local]
        j = (k+1)%3
        uv1 = (uv[edge_faces,k]*pixels) @ frame.T
        uv2 = (uv[edge_faces,j]*pixels) @ frame.T
        low,high = np.min(q@axis),np.max(q@axis)
        slices = np.linspace(low,high,max(8,int(physical_span/5)+1))
        completed, active = [], [[],[]]
        for s in slices[1:-1]:
            hit = np.flatnonzero((np.minimum(uv1[:,0],uv2[:,0])<=s) &
                                 (s<np.maximum(uv1[:,0],uv2[:,0])))
            if len(hit):
                f = (s-uv1[hit,0])/(uv2[hit,0]-uv1[hit,0])
                across = uv1[hit,1]+f*(uv2[hit,1]-uv1[hit,1])
            for side in range(2):
                new = []
                if len(hit):
                    extreme = across.min() if side == 0 else across.max()
                    for h,fraction in zip(hit[np.abs(across-extreme)<.65],f[np.abs(across-extreme)<.65]):
                        face = edge_faces[h]
                        b = (1-fraction)*np.eye(3)[k[h]] + fraction*np.eye(3)[j[h]]
                        p3 = b@position[face]
                        if all(np.linalg.norm(p3-q3)>.2 for _,_,q3 in new):
                            new.append((face,b,p3))
                linked = []
                remaining = set(range(len(new)))
                for track in active[side]:
                    if remaining:
                        nearest = min(remaining,key=lambda i:np.linalg.norm(track[-1][2]-new[i][2]))
                        if np.linalg.norm(track[-1][2]-new[nearest][2]) <= 22:
                            linked.append(track+[new[nearest]])
                            remaining.remove(nearest)
                            continue
                    completed.append(track)
                active[side] = linked + [[new[i]] for i in sorted(remaining)]
        completed.extend(active[0]+active[1])
        for line in completed:
            if len(line) >= 8:
                f,b,_ = zip(*line)
                yield "trim", chart, np.array(f), np.array(b)


def texture_paths(index):
    rows = np.rint(index[:, :, 2]/17).astype(int)
    for row in np.unique(rows):
        labels, _ = ndimage.label(rows == row)
        sizes = np.bincount(labels.ravel())
        marks, direction, lengths = [], [], []
        for i, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None or not 5 <= sizes[i] <= 420:
                continue
            y,x = np.nonzero(labels[box] == i)
            shape = np.c_[x,y]
            _, lengths2, vectors = np.linalg.svd(shape-shape.mean(0),full_matrices=False)
            if lengths2[0] < 1.7*max(lengths2[1], .25):
                continue
            marks.append(shape.mean(0)+[box[1].start+.5,box[0].start+.5])
            direction.append(vectors[0])
            lengths.append(np.ptp(shape@vectors[0])+1)
        if len(marks) < 6:
            continue
        p,d,L = map(np.asarray, (marks,direction,lengths))
        near = cKDTree(p).query_ball_point(p, 42.)
        links = np.full((len(p),2), -1,int)
        for i, candidates in enumerate(near):
            for j in set(candidates)-{i}:
                edge = p[j]-p[i]
                gap = np.linalg.norm(edge)
                align = edge@d[i]/gap
                if not (.65*max(L[i], L[j]) <= gap <= 3.3*max(L[i], L[j]) and
                        .45 < L[i]/L[j] < 2.2 and abs(align) > .76 and
                        abs(edge@d[j]/gap) > .76):
                    continue
                s = int(align>0)
                last = links[i,s]
                if last < 0 or gap < np.linalg.norm(p[last]-p[i]):
                    links[i,s] = j
        edges = [(i,j) for i in range(len(p)) for j in links[i] if j>i and i in links[j]]
        for chain in paths(edges):
            if len(chain) >= 5:
                yield p[chain]/[index.shape[1],index.shape[0]]


def texture_curves(uv, charts, face_material, textures):
    for material, index in textures.items():
        owned = np.flatnonzero(face_material == material)
        if not len(owned):
            continue
        local = uv[owned]
        low, high = local.min(axis=1), local.max(axis=1)
        origin = local[:,2]
        axes = np.stack((local[:,0]-origin,local[:,1]-origin),axis=-1)
        good = np.abs(np.linalg.det(axes)) > 1e-12
        inverse = np.zeros_like(axes)
        inverse[good] = np.linalg.inv(axes[good])
        tiles = np.floor(local.reshape(-1,2)).astype(int)
        offsets = np.array(list({tuple(k) for k in tiles}))
        for chain in texture_paths(index):
            for offset in offsets:
                by_chart = {}
                for index_in_chain, point in enumerate(chain+offset):
                    ids = np.flatnonzero(good & np.all((point>=low)&(point<=high),axis=1))
                    b = np.einsum("fij,fj->fi",inverse[ids],point-origin[ids])
                    b = np.c_[b,1-b.sum(axis=1)]
                    for j in np.flatnonzero(b.min(axis=1)>=-1e-7):
                        f=owned[ids[j]]
                        by_chart.setdefault(charts[f],{})[index_in_chain]=(f,b[j])
                for chart, mapped in by_chart.items():
                    indices = np.array(sorted(mapped))
                    for connected in np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1):
                        if len(connected) >= 5:
                            f,b = zip(*(mapped[i] for i in connected))
                            yield "stitch", chart, np.asarray(f), np.asarray(b)


def project_native_points(gear, parent, bary):
    tri = gear["triangles"]
    output_faces = np.empty(len(parent), int)
    output_bary = np.empty_like(bary)
    for face in np.unique(parent):
        selected = np.flatnonzero(parent == face)
        refined = np.flatnonzero(gear["sourceFace"] == face)
        # Native barycentric coordinates lie in a three-dimensional plane. Address
        # projection avoids confusing nearby but physically separate garment layers.
        d, bc = point_triangle(bary[selected, None], gear["sourceBarycentric"][refined])
        local = d.argmin(axis=1)
        if np.max(d[np.arange(len(local)), local]) > 1e-7:
            raise ValueError("Seam witness missing from the current refinement")
        output_faces[selected] = refined[local]
        output_bary[selected] = bc[np.arange(len(local)), local]
    mat = sparse.coo_matrix((output_bary.ravel(), (np.repeat(np.arange(len(parent)), 3),
                             tri[output_faces].ravel())), shape=(len(parent), len(gear["position"]))).tocsr()
    return mat, output_faces, output_bary


def constraints(gear, curves, baseline):
    rest = gear["position"]
    operators, values, metrics, contour_points = [], [], [], []
    # Non-rendering native primitives have no refined descendants. Break
    # the rail at that address instead of connecting unrelated endpoints.
    represented = np.zeros(len(gear['sourcePosition']), bool)
    represented[gear['sourceFace']] = True
    def supported_segments():
        for kind, chart, faces, bary in curves:
            ids = np.flatnonzero(represented[faces])
            for part in np.split(ids, np.flatnonzero(np.diff(ids) > 1)+1):
                if len(part) >= 2:
                    yield kind, chart, np.asarray(faces)[part], np.asarray(bary)[part]
    for kind, chart, faces, bary in supported_segments():
        P, _, _ = project_native_points(gear, faces, bary)
        ref = P @ rest
        offset = P @ baseline-ref
        segments = np.linalg.norm(np.diff(ref, axis=0),axis=1)
        if (segments < .05).any() or segments.sum() < 45 or segments.max() > 36:
            continue
        length = np.r_[0, np.cumsum(segments)]
        along = length[None,:]-length[:,None]
        weight = np.exp(-.5*(along/20)**2)
        # Local linear regression preserves translation and linear motion,
        # including near a curve end, while rejecting short oscillations.
        m0 = weight.sum(1)
        m1 = (weight*along).sum(1)
        m2 = (weight*along**2).sum(1)
        W = weight*(m2[:,None]-m1[:,None]*along)/(m0*m2-m1**2)[:,None]
        low_pass = W @ offset
        eye = np.eye(len(ref))
        ratio = segments[:-1,None]/(segments[:-1,None]+segments[1:,None])
        bending = eye[1:-1] - ((1-ratio)*eye[:-2]+ratio*eye[2:])
        # A light anchor distributes small corrections into the surrounding
        # surface. The stronger shape term protects the curve's local bends.
        shape = ref+low_pass
        operators.extend((2.0*P, 10.0*sparse.csr_matrix(bending) @ P))
        values.extend((2.0*shape, 10.0*bending @ shape))
        metrics.append((kind, int(chart), P, bending, shape, W))
        contour_points.append((kind, ref))
    system = (sparse.vstack(operators, format="csr"), np.vstack(values)) if operators else None
    return system, metrics, contour_points
