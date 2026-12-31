from pathlib import Path
import numpy as np
from body_inputs import selected as req, stock_triangles
import shape_prototype as sp

stock = stock_triangles(req()["stock"])


def load(who):
    p = Path(req(who)["body"])
    body, fit = [dict(np.load(p / (k + ".npz"))) for k in ("body", "fitting")]
    if req(who).get("matrices"):
        for m in (body, fit):
            sp.transform(m, req(who)["matrices"])
    return body, fit
