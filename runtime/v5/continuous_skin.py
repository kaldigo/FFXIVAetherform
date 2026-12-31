import numpy as np


def region(w, slot):
    from independent import get

    with np.load(get(w) / "atlas.npz") as atlas:
        return np.flatnonzero(atlas["bodyRegion"] == ("top" if slot == "_top" else "legs"))


def verify_domain(required, parent, bc):
    if np.any(~np.isfinite(bc)) or np.any(bc < -0.00001) or np.any(np.abs(bc.sum(2) - 1.0) > 1.0e-6):
        raise ValueError("Malformed skin address")
    weights = np.linalg.det(bc)
    if not np.all(weights > 0.0):
        raise ValueError("Reversed or empty skin triangle")
    if not np.array_equal(np.unique(parent), required):
        raise ValueError("Missing or foreign AF faces")
    total = np.bincount(parent, weights=weights)
    if not np.allclose(total[required], 1.0, atol=1.0e-6, rtol=0.0):
        raise ValueError("Partial or duplicate skin coverage")
