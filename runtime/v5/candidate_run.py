from make import generate_case as do_cut
from attached_solver import generate
from race import racepos
from pathlib import Path
import json
import os
import contextlib
import numpy as np
import body_inputs
import scoring as score
import shape_prototype as sp
from body import stock
from v4_adaptive_source import body_guide
import v4_deformation as vd
from body import load
from native_fit import localized
from scipy.spatial import cKDTree
import check_contact as c


@contextlib.contextmanager
def job_dir(directory):
    original = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(original)


def stat(x, t, X):
    A = x[t]
    h = c.hits(A, A)
    h = h[h[:, 0] < h[:, 1]]
    a, b = h[:, :2].astype(int).T
    dep = np.minimum(score.audit.span(A[a], A[b]), score.audit.span(A[b], A[a]))
    valid = dep > 0.1
    n = score.audit.normal(X[t])
    return np.array(
        [
            h[valid, 2].sum(),
            h[valid & (h[:, 3] > 0), 2].sum(),
            np.sum(((n * score.audit.normal(A)).sum(1) < 0) & (np.linalg.norm(n, axis=1) > 0.01)),
        ]
    )


def shared_pins(ref, j):
    # Both ends of a shared material edge, both attached to the same
    # source skin position and the same skin support. Do not alias nearby
    # folds or opposite layers on the basis of proximity alone.
    from edge_lock import common, groups

    ids = j["vertices"]
    if not len(ids):
        return None
    a, b = common(ref)
    addr = np.full(len(ref["x"]), -1, int)
    addr[ids] = np.arange(len(ids))
    i, k = addr[a], addr[b]
    ok = (i >= 0) & (k >= 0)
    i = i[ok]
    k = k[ok]
    keep = (np.linalg.norm(j["positions"][i] - j["positions"][k], axis=1) < 0.00025) & np.all(
        j["weights"][i] == j["weights"][k], axis=1
    )
    if not keep.any():
        return None
    g = groups(np.c_[i[keep], k[keep]], len(ids))
    return np.unique(g, return_index=True)[1][g]


def basic(e, d, w, canonical=False):
    p = d / "broad"
    j = dict(np.load(p / "skin9.npz"))
    h = dict(np.load(p / "case9.npz"))
    g = np.load(p / "zone9.npz")
    ref = dict(np.load(d / "reference.npz"))
    if canonical:
        from edge_lock import groups

        # Resolve seams before projecting to the fitting body. The source is
        # unchanged on disk and UV copies keep separate indices.
        a, c = cKDTree(h["x"]).query_pairs(0.00025, output_type="ndarray").T
        eq = np.all(ref["w"][a] == ref["w"][c], axis=1)
        ids = groups(np.c_[a[eq], c[eq]], len(h["x"]))
        representatives = np.unique(ids, return_index=True)[1]
        h["x"] = h["x"][representatives[ids]]
    field = json.loads((p / "field9.json").read_text())
    zones = json.loads((p / "zones9.json").read_text())
    details = json.loads((p / "routed9.json").read_text())
    b = dict(np.load(body_inputs.bank_path(w, e["slot"])))
    # No garment weights pass through the analysis boundary. Base transform and targets use rig and skin.
    _, fit = load(w)
    dst = fit["positions"][fit["triangles"]]
    from bank_info import get

    atlas = np.load(get(w) / "atlas.npz")
    matched = atlas["mappedPosition"][atlas["bodyTriangles"]]
    rings, _ = sp.rings(stock, dst, body_inputs.layout(w))
    if matched.shape != dst.shape:
        raise ValueError("The atlas does not address this fitting surface")
    X = h["x"]
    T = h["t"]
    guide = body_guide(X, sp.predict(X, rings, 60.0, "lateral")[0], matched, dst)
    stock_surface = stock
    for slot in [e["slot"], *body_inputs.selected().get("embedded", ())]:
        if slot not in ("_glv", "_sho"):
            continue
        from terminal_input import extend_guide

        guide, stock_surface = extend_guide(dict(e, slot=slot), X, guide, stock_surface)
    plain = vd.arap(X, T, guide, vd.positional_pairs(X, X))[0]
    with job_dir(d):
        candidate = localized(9, X, T, guide)
    initial, localized_cost = stat(plain, T, X), stat(candidate, T, X)
    use = bool(localized_cost[0] < initial[0] and (localized_cost[1:] <= initial[1:]).all())
    base = candidate if use else plain
    return dict(
        b=b,
        dst=dst,
        h=h,
        base=base,
        j=j,
        field=field,
        labels=g["zone"],
        zones=zones,
        details=details,
        stock=stock_surface,
        anchorMap=shared_pins(ref, j),
        active=ref["active"],
        local=use,
    )
