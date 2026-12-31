import numpy as np


def readdress(cut, bindings, result, profile, slot):
    from causal import uniform
    from continuous_skin import region
    from independent import racepos
    from v4_skin_export import closest_surface

    dist, face, bary = result
    live = dist <= 0.06
    pending = np.flatnonzero(~live)
    if not len(pending):
        return dist, face, bary, live
    points = np.asarray(list(bindings))[pending]
    rows = list(bindings.values())
    names = sorted({key for i in pending for key in rows[i]})
    weights = np.array([[rows[i].get(key, 0) for key in names] for i in pending]) / 255.0
    if not np.allclose(weights.sum(1), 1.0):
        raise ValueError("Invalid pin weight sum")
    body = uniform(profile)
    required = region(profile, slot)
    uncut = body["x"][body["t"][required]]
    posed = racepos(points, weights, names)
    miss, index, uv = closest_surface(posed, uncut)
    # Reuse the exact material address within the correct AF parent.
    # Split corners near a shared cuff/boot ring must remain immovable.
    for n in np.flatnonzero(miss < 0.001):
        i = pending[n]
        ids = np.flatnonzero(cut["parent"] == index[n])
        if not len(ids):
            continue
        part = cut["bary"][ids]
        local = np.linalg.solve(part.transpose(0, 2, 1), np.broadcast_to(uv[n, :, None], (len(ids), 3, 1)))[
            :, :, 0
        ]
        best = np.argmax(local.min(1))
        v = local[best]
        if v.min() <= 1.0e-6:
            continue
        cell = ids[best]
        box = cut["position"][cell]
        offset = np.linalg.norm(points[n] - v @ box)
        edge = np.linalg.norm(np.roll(box, 1, axis=0) - np.roll(box, -1, axis=0), axis=1)
        area = np.linalg.norm(np.cross(box[1] - box[0], box[2] - box[0]))
        radius = (area * v / edge.clip(1.0e-9)).min()
        # Limit this to verified small band and quantization changes.
        # No extension over a seam, onto another cell or onto an edge.
        if offset > 0.25 or radius < max(0.08, 2.0 * offset):
            continue
        face[i] = cell
        bary[i] = v
        live[i] = True
    return dist, face, bary, live
