import json
import numpy as np


def analyse(folder, slot):
    import free_response, cuff_response, equipment_motion

    with np.load(folder / "reference.npz") as data:
        ref = {k: data[k] for k in ("x", "t", "active", "names", "w")}
    channels, classes = equipment_motion.regions(ref)
    labels = dict(
        panels=free_response.measure(ref),
        cuffs=cuff_response.analyse(ref) if slot == "_top" else {},
        channels=channels,
        classes=classes.tolist() if channels else [],
    )
    return json.dumps(labels, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def read(folder):
    info = json.loads((folder / "broad/material9.json").read_bytes())
    if info["channels"]:
        field = np.asarray(info["classes"], dtype=int)
        if field.ndim != 2 or field.shape[1] != len(info["channels"]) or np.any((field < 0) | (field > 5)):
            raise ValueError("Invalid equipment classes")
        info["classes"] = field
    return info
