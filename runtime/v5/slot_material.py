import numpy as np
from slot_lock import apply
from fit import pack


def place(q, r, pin, b, slot, radius=16.0):
    staged, stats = apply(dict(q, skinPins=pin), r, b, slot, radius)
    if not stats.get("vertices"):
        return q, pin, stats
    if stats["unresolved"]:
        raise ValueError("Missing slot support on source sheet")
    # The cutter indexes the entire input point list and emits a sample
    # for each point, including auxiliary material splits. Explicitly use
    # those addresses for the AF route instead of a second index domain.
    count = len(staged["x"])
    addresses = staged["slotVertex"]
    staged.update(
        slotPins=addresses,
        sample=np.repeat(np.arange(count)[:, None], 3, axis=1),
        sw=np.tile([1.0, 0.0, 0.0], (count, 1)),
    )
    pins = np.union1d(pin, addresses)
    return staged, pins, stats


def recover(z, b, addresses, targets, *, movement, shared=()):
    # Material cutting can give the same chart corner a different
    # vertex number. Only the original sample address is persistent.
    if not len(addresses):
        return z, {}
    a = z["sample"][addresses]
    w = z["sw"][addresses]
    if not np.all(w.max(1) > 0.9999999):
        raise ValueError("Lost attachment at cell cut")
    i = a[np.arange(len(a)), w.argmax(1)]
    error = np.linalg.norm(z["x"][i] - b["x"][targets], axis=1)
    if error.max() > 0.001:
        raise ValueError(("Slot moved", float(error.max())))
    if len(np.unique(np.column_stack([i, targets]), axis=0)) != len(np.unique(i)):
        raise ValueError("Multiple AF addresses on the same garment point")
    cols = [list(z["names"]).index(k) for k in b["names"]]
    W = z["w"].copy()
    W[i] = 0
    W[np.ix_(i, cols)] = pack(b["w"][targets])
    X = z["x"].copy()
    X[i] = b["x"][targets]
    pins = z.get("skinPins")
    if pins is not None and movement:
        pins = pins[~np.isin(pins, addresses) | np.isin(pins, shared)]
    report = dict(errorMm=float(error.max()), rebound=int(np.sum(np.any(W[i] != z["w"][i], 1))))
    return dict(z, x=X, w=W, slotVertex=i, slotAF=targets, slotPins=addresses, skinPins=pins), report
