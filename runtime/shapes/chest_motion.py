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
    return len(ids)
