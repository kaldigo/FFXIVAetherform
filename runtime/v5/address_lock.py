import numpy as np
from layer_pairs import groups


def support_patches(h, ref, pin):
    comp, layer, pairs = groups(h, ref)
    fixed = np.bincount(comp[pin[pin < len(comp)]], minlength=comp.max() + 1)
    count = np.bincount(layer)
    for (a, b, sign), links in pairs.items():
        if sign != 1 or len(links) < 2 or bool(fixed[a]) == bool(fixed[b]):
            continue
        forward = bool(fixed[a])
        if not forward:
            a, b = b, a
        if 2 * len(links) < count[b]:
            continue
        l, r = [np.fromiter((edge[k] for edge in links), int) for k in (0, 1)]
        if len(np.unique(l)) != len(l) or len(np.unique(r)) != len(r):
            continue
        yield (l, r) if forward else (r, l)
