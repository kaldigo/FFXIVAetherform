"""Restore close chest contact after support-linked garment motion."""
import numpy as np
from compare_af_bases import closest_surface


def follow_chest(data, body):
    movement = data.get('movement')
    if not movement:
        return 0
    bones = list(map(str, body['bones']))
    chest = [i for i, name in enumerate(bones) if 'mune' in name]
    if not chest:
        return 0
    pos, weights = body['positions'], body['weights']
    mass = weights[:, chest].sum(axis=1)
    active = pos[mass > 0]
    if not len(active):
        return 0
    # Only physical groups selected for movement conversion are writable.
    points = {c['group']: c['positionMm'] for draw in data['meshes'] if not draw['skin']
              for face in draw['faces'] for c in face['corners'] if c['group'] in movement}
    if not points:
        return 0
    ids = np.array(list(points))
    x = np.asarray(list(points.values()))
    near = ((x >= active.min(0)-12) & (x <= active.max(0)+12)).all(axis=1)
    if not near.any():
        return 0
    ids = ids[near]
    tri = body['triangles']
    d, f, b = closest_surface(x[near], pos[tri])
    mix = np.clip((12-d)/7, 0, 1)
    mix *= np.clip((b*mass[tri[f]]).sum(axis=1)/.15, 0, 1)
    keep = mix > 0
    if not keep.any():
        return 0
    ids = ids[keep]
    names = bones + sorted({name for i in ids for name in movement[i]} - set(bones))
    index = {name: j for j, name in enumerate(names)}
    w = np.zeros((len(ids), len(names)))
    for j, i in enumerate(ids):
        for name, value in movement[i].items():
            w[j, index[name]] = value / 255
    w *= 1-mix[keep, None]
    w[:, :len(bones)] += mix[keep, None]*np.einsum('ij,ijk->ik', b[keep], weights[tri[f[keep]]])
    order = np.argsort(-w, axis=1, kind='stable')[:, :8]
    selected = np.take_along_axis(w, order, axis=1)
    selected *= 255/selected.sum(axis=1, keepdims=True)
    packed = np.floor(selected).astype(int)
    rank = np.argsort(np.argsort(-(selected-packed), axis=1), axis=1)
    packed += rank < (255-packed.sum(axis=1, keepdims=True))
    for i, cols, row in zip(ids, order, packed):
        movement[int(i)] = {names[c]: int(v) for c, v in zip(cols, row) if v}
    # Only race conversion can separate these bindings in the saved rest
    # pose. Stock chest influences can coexist with AF secondary bones.
    model = str(data.get('source', '')).replace('\\', '/').rsplit('/', 1)[-1]
    if model.startswith('c') and model[1:5].isdigit() and model[1:5] not in ('0101', '0201'):
        share_trim_motion(points, movement, set(bones) | {'j_mune_l', 'j_mune_r'})
    return len(ids)


def share_trim_motion(points, movement, body_bones):
    """Keep isolated pairs of close trim vertices on one chest binding."""
    from scipy.spatial import cKDTree
    if len(points) < 2:
        return
    keys = list(points)
    xyz = np.asarray(list(points.values()))
    # A third point inside the radius makes this association ambiguous.
    # Fixed-size queries also bound memory on coincident high-detail meshes.
    distance, index = cKDTree(xyz).query(xyz, k=3, distance_upper_bound=.3)
    isolated = np.isfinite(distance[:, 1]) & ~np.isfinite(distance[:, 2])
    for i in np.flatnonzero(isolated):
        j = index[i, 1] if index[i, 0] == i else index[i, 0]
        # Ambiguous clusters, fixed joins and non-chest attachments keep
        # their original driver. Only reconcile substantial weight jumps.
        if j <= i or not isolated[j]:
            continue
        a, b = movement[keys[i]], movement[keys[j]]
        bones = a.keys() | b.keys()
        if len(bones) > 8 or not bones <= body_bones or not any(k.startswith('iv_c_mune_') for k in bones):
            continue
        if sum(abs(a.get(k, 0)-b.get(k, 0)) for k in bones) <= 2 * .075 * 255:
            continue
        total = {k: a.get(k, 0)+b.get(k, 0) for k in sorted(bones)}
        row = {k: v//2 for k, v in total.items()}
        odd = sorted(k for k, v in total.items() if v % 2)
        for k in odd[:len(odd)//2]:
            row[k] += 1
        shared = {k: v for k, v in row.items() if v}
        movement[keys[i]] = shared
        movement[keys[j]] = shared.copy()
