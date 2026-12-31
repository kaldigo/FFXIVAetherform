import numpy as np


def analyse(ref):
    # The only data returned from vanilla weights is a categorical label per
    # original face. A mixed support means the generator retains full control.
    w = ref["w"]
    names = ref["names"]
    t = ref["t"]
    mass = np.array(
        [w[:, [k.startswith("j_asi_") and k.endswith(side) for k in names]].sum(1) for side in ("_l", "_r")]
    )
    L, R = mass[:, t]
    one = lambda a, b: (a.min(1) > 0.5) & (b.max(1) < 0.005)
    return np.select([one(L, R), one(R, L)], [1, -1], 0).astype(np.int8)
