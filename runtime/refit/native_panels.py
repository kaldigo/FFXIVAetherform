"""Choose a reconstruction path using native sheet coverage and the measured layer gap."""
import numpy as np


def eligible(mesh, zones, groups):
    if len(groups) != 1:
        return False, 'no unique driver'
    import v4_overlap as ov
    src = mesh['sourcePosition']
    group = groups[0]
    labels = np.full(len(src), -1)
    for z in zones['zones']:
        labels[z['sourceFaces']] = z['id']
    # Use the seam coincidence threshold and the overlay's area criterion.
    if group['p95_attachment_distance_mm'] <= .08:
        return False, 'coincident native panels'
    matched = list(ov.pair_native(mesh, labels, group))
    for zone in group['follower_zones']:
        faces = np.flatnonzero(labels == zone)
        area = ov.triangle_areas(src[faces])
        if area[np.isin(faces, matched)].sum() < .9*area.sum():
            return True, 'partial source overlap'
    return False, 'native overlap already supported'
