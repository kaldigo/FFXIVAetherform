import numpy as np


def covered(z, rig, classes):
    if not classes:
        return {}
    joints = dict(zip(rig["rigNames"], rig["bind"][:, :3, 3]))
    names = list(z["names"])
    t = z["t"][z["active"]]
    result = {}
    for side, kind in classes.items():
        palm = "j_te_" + side
        wrist = "n_hte_" + side
        thumb = "j_oya_b_" + side
        centre = "j_naka_a_" + side
        if any(k not in joints for k in (palm, thumb, centre)):
            continue
        if any(k not in names for k in (palm, wrist)):
            continue
        direction = joints[centre] - joints[palm]
        length2 = direction @ direction
        if length2 < 1.0e-4:
            continue
        v = joints[thumb] - joints[palm]
        reach = np.linalg.norm(v - direction * (direction @ v) / length2)
        offset = z["x"] - joints[palm]
        station = (offset @ direction) / length2
        mass = z["w"][:, names.index(palm)].astype(float) + z["w"][:, names.index(wrist)]
        # At least a full edge of the live cuff must reach mid-palm.
        # Ignore isolated spikes and supported but hidden variant trims.
        strong = (station >= 0.5) & (mass > 127.0)
        band = np.unique(t[strong[t].sum(1) >= 2])
        if not len(band):
            continue
        radial = np.linalg.norm(offset[band] - station[band, None] * direction, axis=1)
        if np.median(radial) <= reach:
            result[side] = kind
    return result
