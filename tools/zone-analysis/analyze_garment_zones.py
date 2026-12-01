"""Read-only source zone analysis and review artifact writer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'runtime/refit'))
from zone_surfaces import read_source
from garment_zones import analyze,read_body_map


def run(snapshot,body_map,output,bundle_root=None,max_zones=6):
    out=Path(output)
    if out.exists():raise ValueError('Use a new analysis output directory')
    source=read_source(snapshot,bundle_root);before=source.position.copy();start=time.perf_counter()
    result,arrays=analyze(source,read_body_map(body_map),max_zones=max_zones)
    if not np.array_equal(before,source.position):raise AssertionError('Analysis changed source geometry')
    result['seconds']=time.perf_counter()-start;result['bodyReferenceSha256']=hashlib.sha256(Path(body_map).read_bytes()).hexdigest()
    out.mkdir(parents=True);np.savez_compressed(out/'zones.npz',**arrays)
    (out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'attachments.json').write_text(json.dumps(dict(schema=1,sourceHash=source.source_hash,features=result['attachmentFeatures'],carrierRelations=result['carrierRelations'],audit=result['attachmentAudit'],resolvedCarrierAudit=result['resolvedCarrierAudit']),indent=2)+'\n')
    from render_garment_zones import render
    render(out)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',required=True);p.add_argument('--body-map',required=True);p.add_argument('--bundle-root');p.add_argument('--output',required=True);p.add_argument('--max-zones',type=int,default=6);a=p.parse_args()
    report=run(a.snapshot,a.body_map,a.output,a.bundle_root,a.max_zones)
    print(json.dumps(dict(zones=len(report['zones']),attachments=len(report['attachments']),seconds=report['seconds'],sheets=report['surfaceRecovery']['sheets'],recoveredSeamEdges=report['surfaceRecovery']['recoveredSeamEdges'],ambiguousBoundaries=len(report['surfaceRecovery']['ambiguousCoincidentBoundaries'])),indent=2))
