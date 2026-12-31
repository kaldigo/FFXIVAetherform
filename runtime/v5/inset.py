import numpy as np
import v4_deformation as vd


def evidence(x, body):
    # Use true source distances. The direction at a near tangency may be
    # unreliable, so do not classify shallow (sub-2mm) contacts as linings.
    d, _, _, _, _, gap = vd.surface(x, body, vd.normals(body))
    return np.where((gap < -2.0) & (d <= 65.0), gap, 0.0)
