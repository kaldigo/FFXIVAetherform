import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from shell_fit import unique
from warp_field import graph
from material_stencil import stencil
from fit import pack
import v4_deformation as vd


def ramp(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def pressure(
    q,
    pin,
    b,
    gain=0.32,
    reach=54.0,
    hip=0.0,
    anchored=False,
    *,
    transition=None,
    contact=0.0,
    fidelity=0.0,
    fairness=0.0,
    leg_share=0.0,
    upper=0.0,
    torso=None,
    collar=False,
    spread=0.0,
):
    skirt = np.array([k.startswith("j_sk_") for k in q["names"]])
    if not skirt.any() and not contact:
        return q
    idx, rev = unique(np.c_[q["x"].round(6), q["w"]])
    x = q["x"][idx]
    W = q["w"][idx] / 255.0
    active = rev[q["t"][q["active"]]]
    fixed = np.zeros(len(idx), bool)
    fixed[rev[q["sample"][pin][q["sw"][pin] > 1.0e-8]]] = True
    mass = W[:, skirt].sum(1)
    mobile = np.flatnonzero(~fixed & (mass > 0.01))
    if not len(mobile) and not contact:
        return q
    body = b["x"][b["t"]]
    dist, f, bc, point, ns, gap = vd.surface(x, body, vd.normals(body))
    target = np.zeros_like(W)
    target[:, [list(q["names"]).index(k) for k in b["names"]]] = np.einsum(
        "ij,ijk->ik", bc, b["w"][b["t"][f]]
    )
    # Infer upper support from the generated pelvis transition, independently
    # of the length or mesh density of the free lower panels.
    pelvis = np.array([n.startswith(("j_kosi", "j_sebo", "iv_shiri", "ya_shiri")) for n in q["names"]])
    root = np.array([n.startswith(("j_sk_f_a", "j_sk_s_a", "j_sk_b_a")) for n in q["names"]])
    coverage = ramp((W[:, root].sum(1) + target[:, pelvis].sum(1) - 0.08) / 0.72)
    influence = (
        gain * ramp((reach - dist) / (0.82 * reach)) * ramp((gap + 2.0) / 4.0) * ramp(mass / 0.4) * coverage
    )
    if transition:
        # Locate the upper sheet from the actual rig. Taper the transfer to
        # zero well before knee height so it cannot pull on a hanging hem.
        pivots = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
        leg = np.mean([pivots["j_asi_a_" + k][1] for k in "lr"])
        knee = np.mean([pivots["j_asi_b_" + k][1] for k in "lr"])
        band = ramp((x[:, 1] - leg) / max(leg - knee, 1.0) / 0.4 + 1.0)
        influence *= band
        if transition == "shared":
            # An outer panel and its return share the same driver. Blend
            # their displacement rather than clipping each weight channel.
            mobile = np.flatnonzero(~fixed & (band > 0.0) & (mass > 0.005))
            influence = (
                gain
                * band
                * ramp((reach - dist) / (0.82 * reach))
                * ramp((gap + 6.0) / 7.0)
                * ramp(mass / 0.22)
            )
        elif transition != "upper":
            raise ValueError(transition)
    if anchored:
        # The upper edge is restrained by the pelvis where it is sewn
        # to the waist. Do not add joint drag to the free lateral hem.
        influence *= ramp((W[:, pelvis].sum(1) + 0.15 * target[:, pelvis].sum(1)) / 0.27)
    if contact:
        # Close returns have very little free skirt support. Use the
        # same projected response for those and the fabric over them.
        # Preserve sleeve and free-hanging movement outside leg supports.
        legs = np.array(
            [
                n.startswith(("j_asi", "iv_daitai", "ya_daitai", "iv_shiri", "ya_shiri", "j_kosi"))
                for n in q["names"]
            ]
        )
        related = (target[:, legs].sum(1) + W[:, legs].sum(1) + mass) * 0.5
        fitted = ramp((related - 0.5) / 0.4) * ramp((contact - dist) / (0.68 * contact))
        if upper:
            # Close torso and sleeve regions share the underlying joint chain.
            # Require agreement on that chain before trusting a closest face
            # at a folded armpit or a free panel alongside the wrist.
            family = (
                "j_sebo",
                "j_ude",
                "j_sako",
                "j_mune",
                "iv_mune",
                "ya_mune",
                "iv_nitou",
                "n_hkata",
                "n_hhiji",
                "j_kubi",
            )
            if torso is not None:
                family = ("j_sebo", "iv_c_mune")
            top = np.array([n.startswith(family) for n in q["names"]])
            same = np.minimum(W[:, top], target[:, top]).sum(1)
            trust = ramp((same - 0.25) / 0.45) * ramp((upper - dist) / (0.8 * upper))
            if collar:
                # Keep the change on the upper spine to clavicle transition.
                # Neither a free shoulder detail nor the sleeve below the
                # deltoid should acquire torso movement from a nearby fold.
                chain = np.array(
                    [n.startswith(("j_sebo_c", "j_kubi", "j_sako", "n_hkata")) for n in q["names"]]
                )
                agreement = np.minimum(W[:, chain].sum(1), target[:, chain].sum(1))
                trust *= ramp((agreement - 0.08) / 0.55)
            if torso is not None:
                # The material classification belongs to original faces.
                # Recover it across cuts and taper at trim and hanging seams.
                follow = torso[q["parent"][q["source"][q["active"]]]]
                area = np.linalg.norm(
                    np.cross(x[active[:, 1]] - x[active[:, 0]], x[active[:, 2]] - x[active[:, 0]]), axis=1
                )

                def at_vertices(v):
                    return np.bincount(active.ravel(), weights=np.repeat(v, 3), minlength=len(x))

                fraction = at_vertices(area * follow) / np.maximum(at_vertices(area), 1.0e-8)
                trust *= ramp(fraction) * ramp(
                    (np.minimum(W[:, top].sum(1), target[:, top].sum(1)) - 0.5) / 0.45
                )
            fitted = np.maximum(fitted, trust)
        influence = np.maximum(influence, fitted)
        mobile = np.flatnonzero(~fixed & ((mass > 0.01) | (fitted > 0.0)))
        if spread:
            if not upper or not collar:
                raise ValueError("A shoulder band is required")
            # Avoid clamping the adjustment at the last skin-facing vertex.
            # The two adjacent rings have zero target and allow a gradual
            # return to the generated response even across very thin cells.
            blend = trust > 0.0
            for _ in range(2):
                blend[active[blend[active].any(1)]] = True
            mobile = np.union1d(mobile, np.flatnonzero(blend & ~fixed))
        coverage = np.maximum(coverage, fitted)
    if fairness:
        mobile = np.setdiff1d(np.unique(active), np.where(fixed)[0])
    if not len(mobile) or (not fairness and not (influence[mobile] > 0.001).any()):
        return q
    target *= 1.0 - hip
    if hip:
        target[:, list(q["names"]).index("j_kosi")] += hip
    desired = influence[:, None] * (target - W)
    if leg_share:
        # The free front panel straddles both thighs. Individual nearest
        # points pick opposite legs at the centre. Build a common support
        # from the two joint axes and the available standoff instead.
        pivots = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
        upper = np.array([pivots["j_asi_a_" + k] for k in "lr"])
        lower = np.array([pivots["j_asi_b_" + k] for k in "lr"])
        station = (upper[:, 1].mean() - x[:, 1]) / max(1.0, (upper - lower)[:, 1].mean())
        support = ramp((station - 0.20) / 0.42) * ramp((1.42 - station) / 0.52)
        width = np.linalg.norm(upper[0] - upper[1]) * 0.70
        share = ramp(0.5 + 0.5 * x[:, 0] / max(width, 1.0))
        forward = ramp((x[:, 2] - upper[:, 2].mean() + 20.0) / 105.0)
        gain = leg_share * forward * support * ramp((125.0 - dist) / 85.0) * mass
        goal = np.zeros_like(W)
        for suffix, side in zip("lr", (share, 1.0 - share)):
            knee = ramp((station - 0.80) / 0.47)
            for joint, mix in zip("ab", (1.0 - knee, knee)):
                goal[:, list(q["names"]).index("j_asi_" + joint + "_" + suffix)] = side * mix
        desired += ((1.0 - influence) * gain)[:, None] * (goal - W)
    # Filter the correction only. Preserve authored/generated bend rates
    # in remote regions and make duplicate chart rows share the adjustment.
    ties = stencil(x, active)
    L = graph(x, active) + 1.25 * ties
    if spread:
        from gradient_support import stiffness

        L += spread * stiffness(x, active[blend[active].any(1)])
    if transition == "shared":
        from gradient_support import stiffness

        L += 0.28 * stiffness(x, active)
    diagonal = 1.0 + (1.0 - coverage) * 2.0
    if contact and fidelity:
        # One solve for both cases. Matching points nearest the underlying
        # limb outranks fairing their support into a free-moving panel.
        weight = fidelity * fitted**3
        diagonal += weight
        desired *= 1.0 + weight[:, None]
    M = diags(diagonal) + 13.0**2 * L
    if fairness:
        # Penalise jumps in final support across a triangle, including
        # the transition from a body contact to a free panel. A penalty
        # on the correction alone preserves pre-existing discontinuities.
        from gradient_support import stiffness

        S = fairness**2 * (stiffness(x, active) + 2.0 * ties)
        M += S
        desired -= S @ W
    d = splu(M.tocsc()[mobile][:, mobile]).solve(desired[mobile])
    new = q["w"][idx].copy()
    new[mobile] = pack((W[mobile] + d).clip(0.0, 1.0))
    return dict(q, w=new[rev])
