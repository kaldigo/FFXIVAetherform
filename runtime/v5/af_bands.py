import json
from functools import lru_cache
import numpy as np
from continuous_skin import region
from continuous_skin import verify_domain
from body_inputs import layout
import leg_boundaries as bands

labels = {"_top": ("atr_ude", "atr_hij"), "_dwn": ("atr_hiz", "atr_sne")}


def slices(dist):
    """Split only crossing triangles, keeping the source-face order in each band."""
    dist = dist.copy()
    dist[abs(dist) < 0.0001] = 0.0
    if not np.isfinite(dist).all():
        raise ValueError("Invalid boundary distance")
    mixed = ((dist.min(1) < 0.0) & (dist.max(1) > 0.0)).any(1)
    whole = np.flatnonzero(~mixed)
    band = (dist[whole].mean(1) < 0).sum(1)
    basis = np.eye(3)

    def cross(u, v, f, k):
        return u + f * (v - u)

    parts = [
        (i, s, a) for i in np.flatnonzero(mixed) for s, a in bands.split(basis, dist[i], (True, True), cross)
    ]
    parent = np.r_[whole, [a[0] for a in parts]].astype(int)
    slot = np.r_[band, [a[1] for a in parts]].astype(int)
    bc = np.concatenate(
        [np.tile(basis, (len(whole), 1, 1)), np.asarray([a[2] for a in parts]).reshape(-1, 3, 3)]
    )
    order = np.lexsort((np.arange(len(slot)), parent, slot))
    verify_domain(np.arange(len(dist)), parent, bc)
    return parent[order], bc[order], slot[order]


@lru_cache(maxsize=6)
def chart(w, slot):
    from independent import get

    folder = get(w) / slot
    base = np.fromfile(folder / "positions.bin", "u1").reshape(-1, 28)
    tri = np.fromfile(folder / "indices.bin", "<u2").reshape(-1, 3)
    xyz = base[:, :12].view("<f4").astype(float) * 1000.0
    ref = region(w, slot)
    with np.load(folder.parent / "body.npz") as body:
        positions = body["positions"][body["triangles"][ref]]
        if np.max(abs(positions - xyz[tri])) > 0.00021:
            raise ValueError("Wrong unposed AF domain")
    dist = (bands.arm_distances if slot == "_top" else bands.distances)(xyz, layout(w))
    parent, bc, group = slices(dist[tri])
    # Exercise the original bare-body generator, including its edge reuse
    # and packing, on the exact same input. Verify every triangle address.
    stream, parts, _ = bands._streams(folder, layout(w), slot == "_top")
    target = np.concatenate(parts).reshape(-1, 3)
    count = np.bincount(group, minlength=3) * 3
    if not np.array_equal(count, list(map(len, parts))):
        raise ValueError("Different bare body bands")
    pos = stream[:, :12].view("<f4").astype(float) * 1000.0
    if np.max(abs(pos[target] - bc @ xyz[tri[parent]])) > 0.00021:
        raise ValueError("Different bare body boundary")
    for a in (parent, bc, group):
        a.flags.writeable = False
    return parent, bc, group


@lru_cache(maxsize=6)
def rims(w, slot):
    from independent import get, req

    folder = get(w) / slot
    stream, parts, _ = bands._streams(folder, layout(w), slot == "_top")
    ids = np.concatenate(parts).reshape(-1, 3)
    original = (folder / "positions.bin").stat().st_size // 28
    xyz = stream[:, :12].view("<f4").astype(float)
    names = json.loads((folder / "layout.json").read_bytes())["Bones"]
    weights = np.zeros((len(stream), len(names)), np.uint8)
    np.add.at(weights, (np.arange(len(stream))[:, None], stream[:, 20:]), stream[:, 12:20])
    if not np.all(weights.sum(1) == 255):
        raise ValueError("Invalid reference mass")
    mat = req(w)["matrices"]
    if mat:
        # A split point is packed before applying the baked pose. Applying
        # the same pose to the two endpoints and interpolating afterwards
        # would create a second, slightly different rim.
        transform = (weights / 255.0 @ np.array([mat[k] for k in names])).reshape(-1, 4, 3)
        xyz = np.einsum("ij,ijk->ik", np.c_[xyz, np.ones(len(stream))], transform)
    return ids, original, xyz * 1000.0, weights, names


def sample(w, slot):
    """Compact fitting vertices on the source chart, including split points."""
    from independent import load, pack
    from causal import uniform

    f = load(w)[1]
    u = uniform(w)
    parent, bc, group = chart(w, slot)
    tri = f["triangles"][region(w, slot)[parent]]
    # Keys describe a location on an edge of the fitting mesh. UV copies
    # keep independent addresses even where positions coincide.
    highest = bc.argmax(2)
    lower = bc.argsort(2)[:, :, 1]
    i = np.take_along_axis(tri, highest, axis=1)
    j = np.take_along_axis(tri, lower, axis=1)
    g = np.take_along_axis(bc, lower[:, :, None], axis=2).squeeze(2)
    j = np.where(g == 0.0, i, j)
    key = np.stack((np.minimum(i, j), np.maximum(i, j), np.where(i <= j, g, 1.0 - g).round(11)), axis=2)
    _, select, reverse = np.unique(key.reshape(-1, 3), axis=0, return_index=True, return_inverse=True)
    t = reverse.reshape(-1, 3)
    k, l = divmod(select, 3)

    def interpolate(x):
        return np.einsum("ij,ijk->ik", bc[k, l], x[tri[k]])

    x = interpolate(f["positions"])
    n = interpolate(f["normals"])
    uv = interpolate(f["uv"])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(0.00001)
    mass = pack(interpolate(u["w"]))
    if np.max(abs(x[t] - bc @ f["positions"][tri])) > 0.00001:
        raise ValueError("Aliased AF address")
    bare, size, positions, weights, names = rims(w, slot)
    edges = bare[k, l] >= size
    match = bare[k[edges], l[edges]]
    if np.unique(match).size != len(positions) - size:
        raise ValueError("Missing joint split")
    x[edges] = positions[match]
    mass[edges] = weights[match][:, [names.index(name) for name in u["names"]]]
    if not np.all(mass.sum(1) == 255):
        raise ValueError("Unknown boundary weight")
    return dict(x=x, t=t, w=mass, n=n, uv=uv, names=u["names"], parent=parent, bc=bc, band=group)


def intact(w, slot, mask, aligned, position, normals, uv, cloth):
    parent, bc, _ = chart(w, slot)
    x = bc @ position[parent]
    bare, size, positions, _, _ = rims(w, slot)
    x[bare >= size] = positions[bare[bare >= size]]
    return dict(parent=parent, bary=bc, position=x, normal=bc @ normals[parent], uv=bc @ uv[parent], fitted=x)


def exact_weights(w, slot, assigned):
    # The template contains the display body's weights. Use the fitting
    # chart's packed weights, including the shared arm and leg rings.
    q = sample(w, slot)
    names = q["names"].tolist()
    for key0, row in zip(q["x"].round(6), q["w"]):
        key = tuple(key0)
        mass = {names[i]: int(row[i]) for i in np.flatnonzero(row)}
        if key in assigned and assigned[key] != mass:
            raise ValueError("Attachment conflicts with AF surface support")
        assigned[key] = mass
