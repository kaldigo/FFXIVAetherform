import numpy as np
from panel_support import unique
from panel_support import vd


def fraction(t, area, prop, n):
    def accumulate(a):
        return np.bincount(t.ravel(), np.repeat(a, 3), minlength=n)

    return accumulate(area * prop) / accumulate(area).clip(1.0e-7)


def family(names, body=None):
    def label(n):
        side = n[-1] if n.endswith(("_l", "_r")) else ""
        if n.startswith(("j_ude", "n_hhiji", "j_te", "n_hte", "iv_nitou", "n_hkata")):
            return "arm" + side
        if n.startswith(("j_asi", "iv_daitai", "ya_daitai")):
            return "leg" + side
        if n.startswith(("j_sk_",)):
            return "panel"
        if n.startswith(("j_sebo", "j_sako", "iv_c_mune", "j_kubi")):
            return "upper"
        if n.startswith(("j_kosi", "iv_shiri", "ya_shiri", "iv_fukubu", "ya_fukubu")):
            return "lower"
        return "extra"

    if body is None or "parents" not in body:
        return np.array([label(k) for k in names])
    # Only inherit for actual body joints. For example, a finger inherits
    # the hand's motion family but a weapon attached to the hand stays free.
    skeleton = list(body["rigNames"])
    owner = dict(zip(skeleton, body["parents"]))
    supports = set(body["names"])

    def group(k):
        section = label(k)
        if section != "extra" or k not in supports:
            return section
        visited = set()
        while k in owner and owner[k] >= 0:
            if k in visited:
                raise ValueError("Cycle in support hierarchy")
            visited.add(k)
            k = skeleton[owner[k]]
            section = label(k)
            if section != "extra":
                return section
        return "extra"

    return np.asarray([group(k) for k in names])


def inspect(z, h, b, routes=()):
    head, alias = unique(np.c_[z["x"].round(6), z["w"]])
    x = z["x"][head]
    w = z["w"][head].astype(float) / 255.0
    t = alias[z["t"][z["active"]]]
    connected = np.unique(t)
    pins = np.r_[z["skinPins"], z.get("slotPins", np.empty(0, int))]
    fixed = alias[z["sample"][pins][z["sw"][pins] > 1.0e-8]]
    free = np.zeros(len(x), bool)
    free[connected] = True
    free[fixed] = False
    body = b["x"][b["t"]]
    dist, i, bc, hit, normal, gap = vd.surface(x, body, vd.normals(body))
    target = np.zeros_like(w)
    cols = [list(z["names"]).index(k) for k in b["names"]]
    target[:, cols] = np.einsum("ij,ijk->ik", bc, b["w"][b["t"][i]])
    if not np.allclose(target.sum(1), 1.0, atol=0.00001):
        raise ValueError("AF support missing")
    groups = family(z["names"], b)
    _, labels = np.unique(groups, return_inverse=True)
    block = np.eye(labels.max() + 1)[labels]
    a = w @ block
    c = target @ block
    joint = np.minimum(w, target).sum(1)
    chain = np.minimum(a, c).sum(1)
    hanging = w[:, groups == "panel"].sum(1)
    equipment = w[:, groups == "extra"].sum(1)
    original = z["parent"][z["source"][z["active"]]]
    p = x[t]
    size = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    driven = fraction(t, size, h["support"][original] == 0, len(x))
    hold = np.zeros(len(h["support"]), bool)
    for r in routes:
        if r["kind"] == "rigid-shell":
            hold[r["faces"]] = True
    rigid = fraction(t, size, hold[original], len(x))
    pivot = dict(zip(b["rigNames"], b["bind"][:, :3, 3]))
    return dict(
        x=x,
        t=t,
        w=w,
        goal=target,
        free=free,
        head=head,
        alias=alias,
        dist=dist,
        gap=gap,
        body=b,
        cols=cols,
        normal=normal,
        pivots=np.array([pivot.get(k, np.zeros(3)) for k in z["names"]]),
        joint=joint,
        chain=chain,
        hanging=hanging,
        extra=equipment,
        driven=driven,
        rigid=rigid,
        region=groups,
    )
