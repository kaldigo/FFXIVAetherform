import numpy as np


def route(details, dist, x, t):
    routed = []
    for item in details:
        rec = item.copy()
        if rec["kind"] == "seam-supported":
            ids = rec["faces"]
            p = x[t[ids]]
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            if area.sum() > 0 and np.isfinite(dist[ids]).all():
                rec["nearFraction"] = float(np.average(dist[ids] <= 6.0, weights=area))
                if rec["nearFraction"] >= 2 / 3:
                    rec["kind"] = "body-following"
        routed.append(rec)
    return routed
