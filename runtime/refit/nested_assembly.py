"""Second-level attachment inference on unresolved physical sheets."""
from collections import defaultdict
import numpy as np


def detect_nested(analysis, source, parents, closest_surface):
    if not parents:
        return []
    rows = analysis['zones']
    zones = {z['id']: z for z in rows}
    sheets = defaultdict(list)
    for z in rows:
        sheets[z['sheet']].append(z)
    tolerance = analysis['attachmentAudit']['contactToleranceMm']
    tri = source.position[source.triangles]

    def faces(members):
        return np.concatenate([zones[i]['sourceFaces'] for i in members])

    hosts = [(item, faces(item['members'])) for item in parents]
    result = []
    for group in sheets.values():
        if len(group) < 2 or any(z.get('carrier') or z['model'] != 'supported-sheet'
                                 or z['models'].get('formedSupportedPanel') for z in group):
            continue
        ids = {z['id'] for z in group}
        links = {z['id']: set(z['support']['neighbourZones']) for z in group}
        if any(not neighbours or neighbours - ids for neighbours in links.values()):
            continue
        seen, queue = set(), [min(ids)]
        while queue:
            i = queue.pop()
            if i not in seen:
                seen.add(i)
                queue.extend(links[i] - seen)
        if seen != ids:
            continue
        fi = faces(sorted(ids))
        points = np.unique(tri[fi].reshape(-1, 3), axis=0)
        area = sum(z['areaMm2'] for z in group)
        options = []
        for parent, pf in hosts:
            members = parent['members']
            if ids.intersection(members) or min(zones[i]['areaMm2'] for i in members) < 2*area:
                continue
            geom = tri[pf]
            lo = geom.min((0, 1))
            hi = geom.max((0, 1))
            if np.any(points.min(0) > hi + tolerance) or np.any(points.max(0) < lo - tolerance):
                continue
            dist, hit, _ = closest_surface(points, geom)
            near = dist <= tolerance
            if near.sum() < 3 or np.ptp(points[near], axis=0).max() <= 2*tolerance:
                continue
            if np.median(dist) > 4*tolerance:
                continue
            similarity = 1 - .5*np.abs(source.weights[fi].mean(0) -
                                         source.weights[pf[hit[near]]].mean(0)).sum()
            if similarity < .8:
                continue
            # Attach to the assembly. The principal member supplies graph ordering.
            counts = {i: int(np.isin(pf[hit[near]], zones[i]['sourceFaces']).sum()) for i in members}
            carrier = max(sorted(members), key=counts.get)
            options.append(dict(members=sorted(ids), parentMembers=members, carrier=carrier,
                                contactLocations=int(near.sum()), contactSpanMm=float(np.ptp(points[near], axis=0).max()),
                                medianGapMm=float(np.median(dist)), weightAgreement=float(similarity),
                                confidence=parent['confidence']))
        if len(options) == 1:
            result.append(options[0])
    return result


def attach_nested(analysis, source, parents, closest_surface):
    matches = detect_nested(analysis, source, parents, closest_surface)
    zones = {z['id']: z for z in analysis['zones']}
    relations = analysis['carrierRelations']
    for item in matches:
        for i in item['members']:
            z = zones[i]
            relation = dict(id=len(relations), child=i, carrier=item['carrier'],
                            kind='applied-carrier', confidence=item['confidence'],
                            assembly=item['members'], parentMembers=item['parentMembers'],
                            evidence=['distributed source contacts', 'compatible source weights'],
                            provesMechanicalFastening=False)
            relations.append(relation)
            z.update(model='carrier-relative', independentModel=z['model'],
                     effectiveModel='supported-sheet', uncertain=True,
                     carrier=dict(zone=item['carrier'], feature=relation['id'],
                                  kind=relation['kind'], confidence=item['confidence']))
    analysis['resolvedCarrierAudit']['resolved'] = len(relations)
    analysis['nestedAssemblies'] = matches
    return matches

