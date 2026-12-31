"""Build matching AF fitting and native charts in a private worker directory."""

from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
import body_inputs as bi
from fixed_connections import outline, limb_loops, connect, PARENT, REGION, bank, canonical_waist
from profile_geometry import compile_surface


def global_pose(rel, parents):
    world = rel.copy()
    for j, p in enumerate(parents):
        if p >= j:
            raise ValueError("The skeleton must be in parent order")
        if p >= 0:
            world[..., j, :, :] = world[..., p, :, :] @ rel[..., j, :, :]
    return world


def read_rig(file):
    rig = json.loads(Path(file).read_bytes())
    raw = np.array(rig["Pose"]).reshape(-1, 12)
    rel = np.tile(np.eye(4), (len(raw), 1, 1))
    rel[:, :3, 3] = 1000 * raw[:, :3]
    rel[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix() * raw[:, None, 8:11]
    parents = np.asarray(rig["Parents"], int)
    return rig["Names"], parents, global_pose(rel, parents)


def array(path):
    with np.load(path) as data:
        return dict(data)


def prepare(cfg, item):
    """Build the neutral chart first. Apply Customize+ once in the selected rig."""
    import streams
    import terminal_input

    extra = terminal_input.embedded(item)
    if extra:
        cfg["embedded"] = extra
    root, source = Path(cfg["cache"]), Path(cfg["geometry"])
    root.mkdir(exist_ok=True)
    folder = root / "surface"
    folder.mkdir(exist_ok=True)
    cfg.update(
        body=str(folder),
        ends={},
        bank=str(root / "uniform.npz"),
        rig=str(root / "rig.npz"),
        skin=str(root / "source.npz"),
    )
    body, fit, atlas = compile_surface(*(array(source / (k + ".npz")) for k in ("body", "fitting", "atlas")))
    report = {"waist": canonical_waist(body, fit, atlas)}
    for key, data in (("body", body), ("fitting", fit), ("atlas", atlas)):
        np.savez(folder / (key + ".npz"), **data)
    streams.target_reference(folder, cfg["layout"], body, atlas["bodyRegion"])
    stock = {s: next(m for m in bi.decode(cfg["stock"][s]) if m["skin"]) for s in bi.SLOTS}
    np.savez(cfg["skin"], zone=np.vstack([m["positions"][m["triangles"]] for m in stock.values()]))
    for slot, host in PARENT.items():
        part = array(source / ("hands.npz" if slot == "_glv" else "feet.npz"))
        core = dict(fit, triangles=fit["triangles"][atlas["bodyRegion"] == REGION[host]])
        loops = limb_loops(core["positions"], core["triangles"], outline(stock[host], stock[slot]))
        part, report[slot] = connect(part, core, loops)
        if slot == "_sho" and (item["slot"] == slot or slot in extra):
            from footwear import adapt

            # Derive the worn foot in neutral space. The same AF mesh then
            # receives Customize+ once, for both clearance and export.
            part, last = adapt(part, cfg["snapshot"], item)
            if last is not None:
                cfg["shoeLast"] = report["shoeLast"] = last
        live = part["weights"].any(0)
        part.update(weights=part["weights"][:, live], bones=part["bones"][live])
        cfg["ends"][slot] = str(folder / (slot + ".npz"))
        np.savez(cfg["ends"][slot], **part)

    names, parents, bind = read_rig(cfg["skeleton"])
    # Translations use the same joint groups as MotionBinding.Bind. Rotation
    # and scale are already present in the baked body.
    deltas = cfg.get("pivotDeltas", {})
    bind[:, :3, 3] += 1000 * np.asarray([deltas.get(n, [0.0, 0.0, 0.0]) for n in names])
    np.savez(cfg["rig"], names=names, pivots=bind[:, :3, 3])
    from body import load

    posed = load(cfg["profile"])[1]
    live = posed["weights"].any(0)
    bones = posed["bones"][live]
    if set(bones) - set(names):
        raise ValueError("Missing body joints in the AF rig")
    np.savez(
        cfg["bank"],
        x=posed["positions"],
        t=posed["triangles"],
        names=bones,
        w=posed["weights"][:, live].astype(float),
        rigNames=names,
        parents=parents,
        bind=bind,
    )
    cfg["targets"] = {slot: str(folder / (slot + ".mdl")) for slot in ("_top", "_dwn")}
    if item["slot"] in PARENT:
        terminal_input.build(cfg, streams, item)
        report["limb"] = terminal_input.coverage(item)
    elif extra:
        if any(slot in PARENT for slot in extra):
            terminal_input.build(cfg, streams, item, extra)
        report["embedded"] = extra
        # Full geometry remains in the fit bank and the bone-bounds table.
        # An EQP-hidden model on its own is not another visible skin draw.
        report["embeddedSkin"] = cfg["embeddedSkin"] = terminal_input.supplied_skin(item, cfg, extra, stock)
    return report
