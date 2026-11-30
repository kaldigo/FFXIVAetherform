"""Replay only rejected reductions to inspect missing locked-vertex aliases."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from garment_simplification import prepare_vertices


def run(study, output):
    study, out = Path(study), Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for job in json.loads((study/'study.json').read_text())['jobs']:
        case = Path(job['folder'])
        result = json.loads((case/'result.json').read_text())
        if result.get('error') != 'Simplifier removed a locked feature vertex':
            continue
        if any(k.startswith('reduce-') and k!='reduce-1' for k in result['timings']):
            raise ValueError('Only first-pass failures can be replayed without saved later locks')
        geometry = case/'geometry'
        high = np.load(geometry/'reconstruction/normal-map-reference.npz')
        mesh = np.load(result['finalHighMesh'])
        attachments = np.load(geometry/'refit/attachments.npz')
        analysis = json.loads((geometry/'analysis.json').read_text())
        data, features = prepare_vertices(high,mesh,attachments,analysis)
        work = out/job['model']
        work.mkdir()
        for key,name,kind in [('position','positions','<f4'),('triangles','indices','<u4'),('attributes','attributes','<f4'),('locks','locks','u1')]:
            data[key].astype(kind).tofile(work/(name+('.u8' if kind=='u1' else '.u32' if kind=='<u4' else '.f32')))
        config = json.loads((case/'reduction/backend-1/input.json').read_text())
        (work/'input.json').write_text(json.dumps(config))
        subprocess.run(['node',str(Path('tools/density-reduction/simplify.mjs').resolve()),str(work)],check=True)
        tri = np.fromfile(work/'indices-reduced.u32','<u4').reshape(-1,3)
        kept = np.unique(tri)
        used = np.zeros(len(data['position']),bool)
        used[kept]=True
        missing = np.flatnonzero(data['locks'].astype(bool)&~used)
        tree = cKDTree(data['position'][kept])
        distances, nearest = tree.query(data['position'][missing])
        details = []
        for vertex,distance,near in zip(missing,distances,nearest):
            candidates = kept[tree.query_ball_point(data['position'][vertex],1e-8)]
            domain = [int(k) for k in candidates if np.array_equal(data['domain'][vertex],data['domain'][k])]
            equivalent = [k for k in domain if all(np.allclose(data[key][vertex],data[key][k],rtol=0,atol=1e-10)
                                                  for key in ['uv','shadingUv','normal','weights'])]
            details.append(dict(attributeVertex=int(vertex),sourceHighVertex=int(data['originalVertex'][vertex]),
                nearestRetainedDistanceMm=float(distance),nearestRetainedVertex=int(kept[near]),
                exactPositionSameDomainAliases=domain,exactPositionFullPayloadAliases=equivalent))
        record = dict(model=job['model'],missingLockedVertices=len(missing),
            exactPositionSameDomainAliases=sum(bool(d['exactPositionSameDomainAliases']) for d in details),
            exactPositionFullPayloadAliases=sum(bool(d['exactPositionFullPayloadAliases']) for d in details),
            maximumNearestRetainedDistanceMm=float(distances.max()) if len(distances) else 0.,details=details,
            scope='Read-only first-pass backend replay. Same-position aliases may explain strict identity validation failures; source lineage and binding equivalence need separate validation before changing protection policy. Original timed result remains failed and unchanged.')
        np.savez_compressed(work/'retained-indices.npz',indices=tri,missingLocked=missing)
        (work/'report.json').write_text(json.dumps(record,indent=2))
        records.append(record)
        print(job['model'],len(missing),record['exactPositionFullPayloadAliases'],record['maximumNearestRetainedDistanceMm'],flush=True)
        for name in ['positions.f32','indices.u32','attributes.f32','locks.u8','indices-reduced.u32']:
            target=work/name
            if not target.resolve().is_relative_to(out):raise ValueError('Scratch path escaped audit')
            target.unlink()
    (out/'summary.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    run(a.study,a.output)
