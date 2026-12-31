from race import racepos
import numpy as np
import matrix_audit as audit


def measure(A, B, pitch, thigh=None, diagnostic=None):
    H = audit.c.contacts(A, B)[1]
    ai, k = H[:, :2].astype(int).T
    skin = k >= len(A)
    other = np.vstack((A, B))[k]
    deep = np.minimum(audit.span(A[ai], other), audit.span(other, A[ai])) > 0.1
    if diagnostic is not None:
        diagnostic["contacts"] = H[deep]
        diagnostic["patches"] = []
    exposure = np.zeros(16)
    region = np.zeros(16)
    if skin.any():
        raw = audit.render(A, B, H[skin, 4:7], pitch)
        pixels = np.column_stack((np.zeros(len(raw)), raw))
        pixels = pixels[audit.mask(pixels)]
        for v in np.unique(pixels[:, 1]).astype(int):
            sel = pixels[pixels[:, 1] == v]
            visible = audit.patches(sel, pitch) >= 25
            exposure[v] = np.count_nonzero(visible) * pitch**2
            if diagnostic is not None and visible.any():
                diagnostic["patches"].append(sel[visible])
            if thigh is not None:
                region[v] = np.count_nonzero(thigh[sel[visible, 5].astype(int)]) * pitch**2
    result = [
        float(exposure.mean()),
        float(exposure.max()),
        int(exposure.argmax()),
        float(H[deep & skin, 2].sum()),
        float(H[deep & ~skin, 2].sum()),
        int((deep & skin).sum()),
        int((deep & ~skin).sum()),
    ]
    if thigh is not None:
        result.extend([float(region.mean()), float((exposure - region).mean())])
    return result
