"""Infer multi-zone attachments from existing vanilla analysis, without mesh searches."""
from collections import defaultdict


def detect(analysis):
    """Return connected assemblies with one corroborated external carrier."""
    zones = {row['id']: row for row in analysis['zones']}
    features = {row['id']: row for row in analysis['attachmentFeatures']}
    links = defaultdict(set)
    for i, row in zones.items():
        if row['model'] != 'supported-sheet' or row.get('carrier'):
            continue
        for j in row['support'].get('neighbourZones', ()):
            other = zones[j]
            if i != j and row['sheet'] == other['sheet']:
                links[i].add(j)
                links[j].add(i)

    seen = set()
    result = []
    for start in sorted(links):
        if start in seen:
            continue
        ids = set()
        stack = [start]
        while stack:
            i = stack.pop()
            if i not in ids:
                ids.add(i)
                stack.extend(links[i] - ids)
        seen.update(ids)
        members = [zones[i] for i in sorted(ids)]
        if any(m['model'] != 'supported-sheet' or m.get('carrier')
               or m['models'].get('formedSupportedPanel')
               or set(m['support'].get('neighbourZones', ())) - ids for m in members):
            continue
        # The existing hypotheses already require contact and compatible weights.
        # The internal join is evidence of membership, never an external anchor.
        votes = [{h['zone']: h for h in m.get('carrierHypotheses', ())
                  if h['zone'] not in ids and h['weightAgreement'] >= .8}
                 for m in members]
        common = set.intersection(*(set(v) for v in votes))
        if len(common) != 1:
            continue
        parent = common.pop()
        host = zones[parent]
        if (host['sheet'] == members[0]['sheet'] or host.get('carrier')
                or host['model'] != 'supported-sheet'
                or host['areaMm2'] < 2 * sum(m['areaMm2'] for m in members)):
            continue
        # A single shared vertex can vote for every member at a seam.
        # Require contact at separate physical locations on the proposed carrier.
        points = set()
        for feature in {v[parent]['feature'] for v in votes}:
            for w in features[feature].get('witnesses', ()):
                if ((w['hostZone'] == parent and ids.intersection(w['sourceZones']))
                        or (w['hostZone'] in ids and parent in w['sourceZones'])):
                    points.add(tuple(round(x, 4) for x in w['point']))
        tolerance = analysis['attachmentAudit']['contactToleranceMm']
        if not points or max(max(axis) - min(axis) for axis in zip(*points)) <= tolerance:
            continue
        result.append(dict(members=sorted(ids), carrier=parent,
                           features=sorted({v[parent]['feature'] for v in votes}),
                           contactLocations=len(points),
                           weightAgreement=[v[parent]['weightAgreement'] for v in votes],
                           confidence=min(v[parent]['confidence'] for v in votes)))
    return result


def attach(analysis):
    """Register the members together for the existing shared drape and trim logic."""
    candidates = detect(analysis)
    relations = analysis['carrierRelations']
    zones = {row['id']: row for row in analysis['zones']}
    for item in candidates:
        for i in item['members']:
            child = zones[i]
            relation = dict(id=len(relations), child=i, carrier=item['carrier'],
                            kind='applied-carrier', confidence=item['confidence'],
                            assembly=item['members'], evidence=item['features'],
                            provesMechanicalFastening=False)
            relations.append(relation)
            child.update(model='carrier-relative', independentModel=child['model'],
                         effectiveModel='supported-sheet', uncertain=True,
                         carrier=dict(zone=item['carrier'], feature=relation['id'],
                                      kind=relation['kind'], confidence=item['confidence']))
    analysis['resolvedCarrierAudit']['resolved'] = len(relations)
    analysis['detectedAssemblies'] = candidates
    return candidates

