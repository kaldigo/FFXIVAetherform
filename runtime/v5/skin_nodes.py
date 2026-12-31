import numpy as np
from scipy.spatial import cKDTree


def collar(mask, chart, xyz, bindings, shared_edge=False):
    """Continue the source skin boundary only as far as its fitted seam.

    Add local strips in the unfolded UV chart, before the normal cut. Leave
    the native ownership and render UV lookup on the original source. Never
    span a disconnected UV island to reach a nearer point in space.
    """
    from v4_skin_export import closest_surface, project_uv

    if not bindings:
        return mask
    distance, face, bc = closest_surface(np.array(list(bindings)), xyz)
    dest = np.einsum("ij,ijk->ik", bc, chart[face])
    edge, src = project_uv(dest, mask)
    start = np.einsum("ij,ijk->ik", src, mask[edge])
    if shared_edge:
        from skin_side import choose

        start, dest = choose(mask, chart, xyz, np.array(list(bindings)), distance, face, dest, start)
    delta = dest - start
    size = np.linalg.norm(delta, axis=1)
    use = (distance <= 0.06) & (size > 0.0014) & (size < 0.025)
    if not use.any():
        return mask
    a = start[use]
    b = dest[use]
    # Continue a roughly constant-width hem across gaps between sampled
    # anchors. Limit the lateral growth to the existing loose-edge margin.
    along = delta[use][:, ::-1] * [1, -1] / size[use, None]
    half = np.minimum(0.007, 0.002 + 0.5 * size[use, None]) * along
    first = np.stack([a - half, b - half, b + half], axis=1)
    other = np.stack([a - half, b + half, a + half], axis=1)
    return np.concatenate((mask, first, other))


def pins(z, x):
    idx = z["skinPins"]
    if not len(idx):
        return {}
    addresses = z["sample"][idx, z["sw"][idx].argmax(1)]
    if np.any(z["sw"][idx].max(1) < 0.999999):
        raise ValueError("Expected preserved skin vertices at material pins")
    weights = {}
    for i in addresses:
        xyz = tuple(x[i].round(6))
        w = {str(name): int(value) for name, value in zip(z["names"], z["w"][i]) if value}
        if xyz in weights and weights[xyz] != w:
            raise ValueError("Conflicting cloth pin support")
        weights[xyz] = w
    return weights


def visible_targets(z, x, ref):
    """Only source edges shared by two live draws constrain their mask."""
    if not len(ref["skin_t"]):
        return np.empty((0, 3))
    idx = z["skinPins"]
    idx = idx[np.isin(idx, ref["t"][ref["active"]])]
    live = np.unique(ref["skin_t"])
    ok = cKDTree(ref["skin_x"][live]).query(ref["x"][idx])[0] < 0.01
    idx = idx[ok]
    vertex = z["sample"][idx, z["sw"][idx].argmax(1)]
    if z.get("reboundMask", False):
        # Inserted samples have no index in the original garment. Their
        # supporting cells determine whether this variant uses them.
        extra = z["skinPins"][z["skinPins"] >= len(ref["x"])]
        added = z["sample"][extra, 0]
        vertex = np.r_[vertex, added[np.isin(added, z["t"][z["active"]])]]
    return np.unique(x[vertex], axis=0)


def propagate_visibility(x, owners, visible, targets):
    """Carry a visible source region up to its displaced seam.

    Connect via shared edges only. Do not grow another disconnected
    patch on the other limb or reassign the rest of the hidden region.
    """
    from v4_skin_export import closest_surface

    active = visible[owners]
    if not len(targets) or active.all() or not active.any():
        return owners
    need = closest_surface(targets, x[active])[0] > 0.06
    if not need.any():
        return owners
    distance, faces, _ = closest_surface(targets[need], x)
    starts = np.unique(faces[distance <= 0.06])
    if not len(starts):
        return owners
    rev = np.unique(x.reshape(-1, 3).round(5), axis=0, return_inverse=True)[1].reshape(-1, 3)
    pairs = rev[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, edge, count = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True)
    edge = edge.ravel()
    idx = np.argsort(edge, kind="stable")
    adjacent = idx[count[edge[idx]] == 2].reshape(-1, 2) // 3
    neighbours = {}
    for a, b in adjacent:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    result = owners.copy()
    centre = x.mean(1)
    for start in starts:
        queue = [start]
        prev = {start: None}
        for j in queue:
            if active[j]:
                parent = owners[j]
                while prev[j] is not None:
                    j = prev[j]
                    result[j] = parent
                break
            for n in neighbours.get(j, ()):
                if n not in prev and np.linalg.norm(centre[n] - centre[start]) < 18.0:
                    prev[n] = j
                    queue.append(n)
    return result


def insert(cut, bindings, *, fitting_domain=None, bands=None):
    """Split the actual cut skin, preserving all AF chart and mask addresses.

    Both sides of an internal edge are split. An uncovered point must be
    resolved by the fitting stage, never by stretching a skin triangle.
    """
    from v4_skin_export import closest_surface

    if not bindings:
        return cut, {}, np.arange(len(cut["position"]))
    x = cut["position"]
    target = np.array(list(bindings))
    nearest = closest_surface(target, x)
    if fitting_domain is None:
        dist, face, bary = nearest
        live = dist <= 0.06
    else:
        from pin_domain import readdress

        dist, face, bary, live = readdress(cut, bindings, nearest, *fitting_domain)
    vtx, back = np.unique(x.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    back = back.reshape(-1, 3)
    near, which = cKDTree(vtx).query(target)
    bound = {}
    # Index only actual topological edges. A UV island on the other
    # side of the body is not an adjacent face.
    children = {}
    identity = np.eye(3)
    for j in np.argsort(dist, kind="stable"):
        if not live[j]:
            continue
        point = target[j]
        key = tuple(point)
        if near[j] < 0.0001:
            bound[tuple(vtx[which[j]])] = bindings[key]
            continue
        if near[j] < 0.065:
            continue
        k = face[j]
        # Convert the perpendicular distance to an edge to a barycentric
        # tolerance in this triangle. Avoid producing sliver faces.
        u = x[k]
        opposite = np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)
        altitude = np.linalg.norm(np.cross(u[1] - u[0], u[2] - u[0])) / np.linalg.norm(opposite, axis=1).clip(
            1.0e-12
        )
        side = bary[j] * altitude < 0.04
        if side.sum() > 1:
            continue
        splits = []
        if side.any():
            a, b = back[k, ~side]
            ids = np.where((back == a).any(1) & (back == b).any(1))[0]
            if len(ids) != 2:
                continue
            if bands is not None and bands[ids[0]] != bands[ids[1]]:
                # Either neighbour can disappear under a different glove
                # or boot. Keep the original straight edge in both files.
                # A near-edge anchor belongs to its own face only.
                if bary[j].min() <= 1.0e-8:
                    continue
                splits.append((k, bary[j]))
            else:
                v = vtx[b] - vtx[a]
                t = (point - vtx[a]) @ v / (v @ v)
                if not 0.0 < t < 1.0:
                    continue
                for f in ids:
                    splits.append((f, (back[f] == a) * (1.0 - t) + (back[f] == b) * t))
        else:
            splits.append((k, bary[j]))
        replace = {}
        for f, coords in splits:
            before = children.get(f, [(identity, x[f])])
            after = []
            changed = False
            for B, X in before:
                l = np.linalg.solve(B.T, coords)
                if l.min() < -1.0e-8:
                    after.append((B, X))
                    continue
                # Only an exact edge point can omit a child. Dropping a
                # small but nonzero wedge leaves one unpaired interior
                # edge, even if the area error is below the area tolerance.
                # Reject the complete insertion, keeping both sides intact.
                if np.any((np.abs(l) > 1.0e-12) & (l <= 1.0e-8)):
                    break
                if l.max() > 1.0 - 1.0e-7:
                    break
                for i in np.flatnonzero(l > 1.0e-8):
                    bn = B.copy()
                    xn = X.copy()
                    bn[i] = coords
                    xn[i] = point
                    if np.linalg.det(bn) < 1.0e-8:
                        break

                    def normal(p):
                        return np.cross(p[1] - p[0], p[2] - p[0])

                    n = normal(X)
                    if normal(xn) @ n <= 0.05 * l[i] * (n @ n):
                        break
                    after.append((bn, xn))
                else:
                    changed = True
                    continue
                break
            else:
                if changed:
                    replace[f] = after
                    continue
            break
        if len(replace) == len(splits):
            children.update(replace)
            bound[key] = bindings[key]
    if not children:
        return cut, bound, np.arange(len(x))
    keep = np.setdiff1d(np.arange(len(x)), list(children))
    rows = [(f, B, X) for f, parts in children.items() for B, X in parts]
    parent = np.array([row[0] for row in rows])
    M = np.array([row[1] for row in rows])
    owners = np.r_[keep, parent]
    result = dict(
        cut,
        parent=cut["parent"][owners],
        position=np.concatenate([x[keep], np.array([row[2] for row in rows])]),
    )
    for key in ("normal", "uv", "bary"):
        result[key] = np.concatenate([cut[key][keep], M @ cut[key][parent]])
    return result, bound, owners
