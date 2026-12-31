"""Build the missing skin draw from the same AF surface used during fitting."""

import json
import numpy as np
import af_bands, terminal_input


def contract(w, slot):
    q = af_bands.sample(w, slot)
    return dict(
        Faces=q["t"].tolist(),
        X=q["x"].tolist(),
        N=q["n"].tolist(),
        Uv=q["uv"].tolist(),
        Names=q["names"].tolist(),
        Weights=q["w"].tolist(),
        Slot=slot,
        Counts=np.bincount(q["band"]).tolist(),
        Parent=q["parent"].tolist(),
        Bary=q["bc"].tolist(),
    )


def section(e, out, filename="section.json"):
    if e["slot"] in ("_glv", "_sho"):
        transport = terminal_input.contract(e)
    else:
        transport = contract(e["profile"], e["slot"])
    (out / filename).write_text(json.dumps(transport, separators=(",", ":"), allow_nan=False))
