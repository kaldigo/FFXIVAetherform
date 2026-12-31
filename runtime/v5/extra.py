import numpy as np
from body_inputs import selected


def shared_hosts(roots, names, weights, joints, parents):
    """Find each detached equipment tree's anchor on the normalized body.

    Only consider native body joints painted on the same vertices as the
    equipment tree. Never absorb the equipment channels into those hosts.
    """
    parent = dict(zip(joints, parents))
    out = {}
    for root in sorted(set(roots.values())):
        members = [k for k in names if roots.get(k) == root]
        rows = weights[:, np.isin(names, members)].any(axis=1)
        hosts = [n for n in names[weights[rows].any(axis=0)] if n in parent]
        if not hosts:
            continue
        chains = []
        for joint in hosts:
            chain = []
            while joint in parent and joint not in chain:
                chain.append(joint)
                index = parent[joint]
                if index < 0:
                    break
                joint = joints[index]
            chains.append(chain)
        shared = set.intersection(*(set(c) for c in chains))
        host = next((k for k in chains[0] if k in shared), None)
        if host is not None:
            out.update({str(k): str(host) for k in members})
    return out


def bindings(e, names):
    return dict(parents=selected().get("equipmentParents", {}))
