"""Route analyzed body-following and support-driven regions after surface cleanup.

Construction intent belongs to outfit analysis. The solver consumes reviewed
domain selectors and native-lineage operations, never garment names.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from garment_analysis import digest
from garment_pipeline import export, read_analysis, validate_analysis_mesh, validate_topology, stats
from supported_panel_guide import guide
from transfer_support_analysis import transfer, components


def classify(operations):
    operations = np.asarray(operations)
    body = (operations & (1 | 2 | 32)) != 0
    return body, ((operations & 4) != 0) & ~body


def classify_with_policy(operations,regions,policy):
    body,supported=classify(operations)
    hanging=np.isin(regions,policy.get('hangingSourceRegions',[]))&((np.asarray(operations)&32)==0)
    body=body&~hanging
    return body,(supported|hanging)&~body


def select_domain(source, triangles, supported, regions, spec):
    eligible = supported & np.isin(regions, spec['sourceRegions'])
    labels, parts = components(source, triangles, eligible)
    if 'componentLabels' in spec:parts=[p for p in parts if p['label'] in spec['componentLabels']]
    if 'centroidHalfspace' in spec:
        h = spec['centroidHalfspace']
        normal = np.asarray(h['normal'], float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
            raise ValueError('Invalid construction halfspace')
        parts = [p for p in parts if np.dot(p['centroid'], normal) >= h.get('offsetMm', 0.)]
    if not parts:
        raise ValueError('Reviewed support domain has no eligible components: ' + spec['id'])
    threshold = float(spec.get('minimumRelativeArea', 0.))
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid relative component area')
    largest = max(p['areaMm2'] for p in parts)
    selected = [p for p in parts if p['areaMm2'] > threshold * largest]
    return eligible & np.isin(labels, [p['label'] for p in selected]), selected


def route(source, triangles, current, uv_fixed, operations, regions, policy):
    body, supported = classify_with_policy(operations,regions,policy)
    if body.shape != (len(triangles),) or regions.shape != body.shape:
        raise ValueError('Construction analysis face count differs')
    body_vertex = np.zeros(len(source), bool)
    body_vertex[np.unique(triangles[body])] = True
    occupied = np.zeros(len(triangles), bool)
    new = current.copy()
    anchors=np.zeros(len(source),bool);anchors[np.asarray(policy.get('supportAnchorVertices',[]),int)]=True
    reports = []
    for spec in policy.get('supportDomains', []):
        domain, parts = select_domain(source, triangles, supported, regions, spec)
        if np.any(occupied & domain):
            raise ValueError('Reviewed support domains overlap')
        occupied |= domain
        outside = np.zeros(len(source), bool)
        outside[np.unique(triangles[~domain])] = True
        fixed = outside | uv_fixed | body_vertex | anchors
        orientation = spec.get('orientation', 'support-footprint')
        if orientation == 'same-bind-pose':
            rotation = np.eye(3)
        elif orientation == 'support-footprint':
            rotation = None
        else:
            raise ValueError('Unknown support orientation policy')
        new, meta = guide(source, triangles, new, domain, fixed,
                          spec.get('bendingLengthMm', 25.), rotation)
        reports.append(dict(id=spec['id'], components=parts, guide=meta['frame']))
    # Every vertex belonging to another face is an interface, not a free panel
    # interior. These checks also catch coupling between adjacent domain solves.
    outside = np.zeros(len(source), bool)
    outside[np.unique(triangles[~occupied])] = True
    fixed = outside | uv_fixed | body_vertex | anchors
    if not np.array_equal(new[fixed], current[fixed]):
        raise ValueError('Construction routing changed protected attachments')
    move = np.linalg.norm(new-current, axis=1)
    report = dict(domains=reports, supportedFaces=int(supported.sum()),
                  routedSupportFaces=int(occupied.sum()),
                  unresolvedSupportFaces=int((supported & ~occupied).sum()),
                  bodyFollowingFaces=int(body.sum()),
                  unclassifiedFaces=int((~body & ~supported).sum()),
                  movementMm=stats(move), protectedMovementMm=stats(move[fixed]),
                  geometryAccepted=False,
                  note='Shape candidate; collision acceptance remains separate. Unreviewed support/detail regions retain the incoming result and are reported, not inferred to be loose cloth.')
    return new, dict(domainFace=occupied, bodyFollowingFace=body,
                     supportedFace=supported, fixedVertex=fixed, movementMm=move), report


def run(reference_path, mesh_path, attachments_path, analysis_path, policy_path, output):
    out = Path(output)
    if out.exists():
        raise ValueError('Use a new construction-deformation output directory')
    policy = json.loads(Path(policy_path).read_text())
    analysis = read_analysis(analysis_path)
    source = np.load(reference_path)
    mesh = dict(np.load(mesh_path))
    validate_topology(mesh, source)
    validate_analysis_mesh(mesh, analysis)
    operations, replay = transfer(reference_path, policy['compiled'], policy['denseSource'])
    if replay['unmappedFaces']:
        raise ValueError('Construction lineage has unmapped faces')
    # Replaying legacy centroid classification can leave cells on an operation
    # boundary. Keep that uncertainty visible in the manifest.
    attachments = np.load(attachments_path)
    uv = attachments['uvBackedVertex'].astype(bool)
    if 'contactFixedVertex' in attachments:uv=uv|attachments['contactFixedVertex']
    if uv.shape != (len(mesh['position']),):
        raise ValueError('Attachment vertex count differs')
    position, masks, report = route(source['position'], mesh['triangles'], mesh['position'],
                                   uv, operations['operations'], operations['sourceRegion'], policy)
    from garment_transfer_clearance import unpack,enforce
    clearance=unpack(attachments)
    if clearance is not None:
        w,direction,fixed=clearance
        position,report['transferClearance']=enforce(source['position'],mesh['triangles'],position,w,direction,fixed|masks['fixedVertex'])
        masks['movementMm']=np.linalg.norm(position-mesh['position'],axis=1)
        report['movementMm']=stats(masks['movementMm'])
    paths = [reference_path, mesh_path, attachments_path, analysis_path, policy_path]
    report.update(inputHashes={str(p):digest(p) for p in paths}, sourceAnalysis=replay)
    out.mkdir(parents=True)
    mesh['position'] = position
    export(out, mesh)
    np.savez_compressed(out/'construction.npz', **operations, **masks)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    return mesh, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['reference', 'mesh', 'attachments', 'analysis', 'policy', 'output']:
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    run(args.reference, args.mesh, args.attachments, args.analysis, args.policy, args.output)
