import numpy as np
import json


def resolve(folder, e, z, body, report, panels=None, *, cuffs=None):
    from adjacent_motion import inspect
    from support_band import subdivide
    from support_basis import project, owned
    from unbend import matrices

    routes = json.loads((folder / "broad/routed9.json").read_bytes())
    original = z
    steps = []
    with np.load(folder / "broad/case9.npz") as source:
        h = {
            k: source[k]
            for k in source.files
            if k in ("kind", "support", "legSide", "island", "x", "t", "uv")
        }
    if e["slot"] in ("_dwn", "_sho") and "legSide" not in h:
        raise ValueError("Missing limb ownership")
    active = z["parent"][z["source"][z["active"]]]
    if len(active) and (active.min() < 0 or active.max() >= len(h["support"])):
        raise ValueError("Missing support address for a fitted panel")
    z = subdivide(z, body, h, routes, report=steps, panel=True, cuffs=cuffs if e["slot"] == "_top" else None)
    # Slicing an existing plane is shape neutral. Check the actual
    # source orientation against the new corners before using them.
    if steps:
        with np.load(folder / "reference.npz") as ref:
            flags = matrices(z, ref, z["skinPins"])[6]
        if flags.any():
            z = original
            report["rejectedSamples"] = int(flags.sum())
            steps = []
    query = inspect(z, h, body, routes)
    result = project(z, query, "sheet", 25.0, digits=e["slot"] == "_glv")
    if e["slot"] == "_dwn":
        result = owned(result, h, body, routes, tubes=True)
    pins = z["skinPins"]
    locks = z["sample"][pins][z["sw"][pins] > 1.0e-8]
    if not np.array_equal(result["w"][locks], original["w"][locks]):
        raise ValueError("Motion solve moved a skin attachment")
    report["movementSupport"] = dict(added=steps, vertices=int(np.any(result["w"] != z["w"], axis=1).sum()))
    # Only conform a raised matching panel when its original UV cells
    # can be preserved and the registered layers improve at rest.
    from coincident_cells import trials

    with np.load(folder / "reference.npz") as ref:
        result, links = trials(result, h, ref, body=body)
        if links:
            flags = matrices(result, ref, pins)[6]
            count = len(result["t"])
            report["residual"] = [int(flags[:count].sum()), int(flags[count:].sum())]
            report["afFaces"] = int((result["typ"] > 0).sum())
            report["sharedCells"] = links
    # Movement is synthesized once on the final cells. Rebuild addresses
    # after pressure and any topological replacement before pooling layers.
    from bound_motion import apply

    field = inspect(result, h, body, routes)
    hand = None
    if e["slot"] == "_top" and cuffs:
        from end_surface import distal
        from terminal_support import wrist

        hand = wrist(result, field, distal(e["profile"], "hands"), cuffs)
    revised = apply(result, field, h, panels, e["slot"], report, lift=0.15, hinge=1.0, hand=hand)
    from sheet_curvature import resolve as fair_sheet

    field = inspect(revised, h, body, routes)
    revised = fair_sheet(revised, field, e["slot"], report, h)
    if e["slot"] == "_sho":
        from side_support import boot_ownership

        revised = boot_ownership(revised, field, h["legSide"], report)
    protected = np.r_[pins, result.get("slotPins", np.empty(0, int))]
    locked = result["sample"][protected][result["sw"][protected] > 1.0e-8]
    if not np.array_equal(revised["w"][locked], result["w"][locked]):
        raise ValueError("Shared material changed an attachment")
    return revised
