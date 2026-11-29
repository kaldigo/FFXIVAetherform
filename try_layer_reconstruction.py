"""Reconstruct source layer clearance on a frozen normal-reconstruction candidate."""
import argparse,json
from pathlib import Path
import numpy as np
from garment_analysis import digest
from reference_surface import write_obj
from reconstruct_gear_normals import GearNormalField
from reconstruction_layers import reconstruct_layers,gaps


def run(base,output,witness_cache=None):
    base=Path(base);out=Path(output)
    if out.exists():raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    ref=base/'reconstruction/normal-map-reference.npz';control=base/'prepared/control.npz';ap=base/'analysis.json';config_path=base.parent/'config.json'
    s=dict(np.load(ref));flat=np.load(control)['position'];t=s['triangles'];a=json.loads(ap.read_text());config=json.loads(config_path.read_text())
    field=GearNormalField(s,config['snapshot'],config['assets'])
    w=dict(np.load(witness_cache)) if witness_cache else None
    if w is not None and not np.allclose(gaps(flat,t,w),w['sourceGapMm'],atol=1e-8,rtol=0):
        raise ValueError('Cached source witnesses fail original geometry replay')
    s,report=reconstruct_layers(s,flat,a,field,out,witness_data=w)
    report.update(inputHashes={str(p):digest(p) for p in [ref,control,ap,config_path]+([] if witness_cache is None else [witness_cache])})
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(out/'normal-map-reference.npz',**s)
    write_obj(out/'layered-reconstruction.obj',s['position'],t,s['normal'],s['uv'],s['group'])
    print(json.dumps(report,indent=2),flush=True)
    return s,report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--output',required=True);p.add_argument('--witness-cache');args=p.parse_args();run(args.base,args.output,args.witness_cache)
