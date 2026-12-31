def part_for(slot):
    return {"_top": "hands", "_dwn": "feet"}[slot]


def parent(name, part, names):
    if name in names:
        return name
    side = name.rsplit("_", 1)[-1]
    digit = {
        "hands": (
            "j_oya_",
            "j_hito_",
            "j_naka_",
            "j_kusu_",
            "j_ko_",
            "iv_oya_",
            "iv_hito_",
            "iv_naka_",
            "iv_kusu_",
            "iv_ko_",
        ),
        "feet": ("iv_asi_", "j_asi_e_"),
    }[part]
    if side not in ("l", "r") or not name.startswith(digit):
        raise ValueError("Unmodelled distal channel " + name)
    anchor = ("j_te_" if part == "hands" else "j_asi_d_") + side
    if anchor not in names:
        raise ValueError("Missing anchor " + anchor)
    return anchor


def distal(profile, part):
    # A profile name can be reused after its body or bind changes.
    # Read the same current geometry that the movement key identifies.
    from body_inputs import end
    from candidate_run import racepos

    shape = end(profile, {"hands": "_glv", "feet": "_sho"}[part])
    active = shape["weights"].any(0)
    names = shape["bones"][active]
    w = shape["weights"][:, active].astype(float)
    w /= w.sum(1, keepdims=True)
    return dict(x=racepos(shape["positions"], w, list(names)), w=w, names=names, t=shape["triangles"])
