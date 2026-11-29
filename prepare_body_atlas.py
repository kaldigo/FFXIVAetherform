"""Normalize existing body correspondence resources for arbitrary garment binding.

The native UV resource must supply per-triangle `uv` and boolean `valid` arrays
on the source-body triangle order. UV preparation belongs to the body resource,
not to individual outfit code. Region names are carried as data from the bodies.
"""
import argparse,json
from pathlib import Path
import numpy as np
from garment_analysis import digest


def prepare(source_body,target_body,correspondence,native_uv,output):
    out=Path(output)
    if out.exists():raise ValueError('Use a new body atlas output directory')
    s=np.load(source_body);a=np.load(target_body);b=np.load(correspondence);u=np.load(native_uv)
    if not np.array_equal(a['triangles'],b['triangles']):raise ValueError('Body correspondence topology differs')
    if u['uv'].shape!=(len(s['triangles']),3,2) or u['valid'].shape!=(len(s['triangles']),):raise ValueError('Native body UV resource has incompatible shape')
    if not np.isfinite(u['uv']).all():raise ValueError('Native body UV coordinates must be finite')
    # Body group labels may include rendering suffixes; explicit region arrays
    # take precedence, otherwise use their first underscore-delimited segment.
    sr=s['region'] if 'region' in s else np.array([x.split('_')[0] for x in s['group']])
    br=a['region'] if 'region' in a else a['group']
    out.mkdir(parents=True);np.savez_compressed(out/'atlas.npz',sourcePosition=s['position'],sourceTriangles=s['triangles'],sourceUv=u['uv'],sourceUvValid=u['valid'].astype(bool),sourceRegion=sr,mappedPosition=b['mappedPosition'],bodyTriangles=b['triangles'],targetPosition=a['position'],targetNormal=a['normal'],alignedUv=b['alignedUv'],targetUv=a['uv'],bodyRegion=br)
    (out/'manifest.json').write_text(json.dumps(dict(inputHashes={str(p):digest(p) for p in [source_body,target_body,correspondence,native_uv]},regions=np.unique(br).tolist()),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source-body','target-body','correspondence','native-uv','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args();prepare(a.source_body,a.target_body,a.correspondence,a.native_uv,a.output)
