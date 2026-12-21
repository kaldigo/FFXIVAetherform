"""V4 movement transfer on physical garment vertices, before support linking."""
import numpy as np

AF_ONLY_MM = 5.0
VANILLA_MM = 15.0


def af_fraction(distance_mm, supported):
    """Supported panels keep their original base falloff before driver transfer."""
    d = np.asarray(distance_mm, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Expected nonnegative skin distances in mm")
    regular = (VANILLA_MM - d) / (VANILLA_MM - AF_ONLY_MM)
    return np.clip(np.where(supported, (12.0 - d) / 9.0, regular), 0, 1)


def preserve_leg_side(native, mixed, names, source_mm):
    """A nearest-surface query at a leg opening can sample the other thigh."""
    side = np.array([1 if n.endswith("_l") else -1 if n.endswith("_r") else 0
                     for n in names])
    legs = np.array([n.startswith(("j_asi_", "iv_daitai", "ya_daitai", "iv_shiri", "ya_shiri"))
                     for n in names], dtype=bool)
    balance = side * legs
    if not balance.any():
        return mixed
    original = native @ balance
    reversed_side = (abs(original) > .25) & (original * (mixed @ balance) < 0)
    if not reversed_side.any():
        return mixed
    from scipy.spatial import cKDTree
    # The original cloth positions keep the falloff independent of body shape.
    # Restore the native mix within 3 mm and taper to the AF mix at 16 mm.
    distance = cKDTree(source_mm[reversed_side]).query(source_mm)[0]
    amount = np.clip((16. - distance) / 13., 0., 1.) * np.minimum(abs(original) / .25, 1.)
    return mixed + amount[:, None] * (native - mixed)


def movement_weights(native, body, distance_mm, triangles, face_sheets, zones, *,
                     names=None, source_mm=None):
    """Use aligned bone columns and a single blend for shared vertex groups."""
    if native.shape != body.shape or len(native) != len(distance_mm):
        raise ValueError("Movement inputs must share vertices and bone columns")
    if len(triangles) != len(face_sheets):
        raise ValueError("Missing garment sheet assignments")
    sheets = {z["sheet"] for z in zones
              if z.get("effectiveModel", z["model"]) == "supported-sheet"}
    supported = np.zeros(len(native), dtype=bool)
    supported[triangles[np.isin(face_sheets, list(sheets))]] = True
    fraction = af_fraction(distance_mm, supported)[:, None]
    mixed = native + fraction * (body - native)
    if names is not None and source_mm is not None:
        mixed = preserve_leg_side(native, mixed, names, source_mm)
    ids = np.argsort(-mixed, axis=1, kind="stable")[:, :8]
    values = np.take_along_axis(mixed, ids, axis=1)
    mass = values.sum(axis=1, keepdims=True)
    if not np.isfinite(mass).all() or (mass <= 0).any() or (values < 0).any():
        raise ValueError("Invalid movement influences")
    values *= 255 / mass
    packed = np.floor(values)
    rank = np.argsort(np.argsort(-(values - packed), axis=1), axis=1)
    packed += rank < (255 - packed.sum(axis=1))[:, None]
    result = np.zeros_like(mixed)
    np.put_along_axis(result, ids, packed / 255, axis=1)
    return result
