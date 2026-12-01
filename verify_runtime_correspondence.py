"""Exercise baked morph resources through the actual C# NativeMorph consumer."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from compare_af_bases import load_af


def run(mapping,library,bridge,output):
    mapping=Path(mapping);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    binding=np.load(mapping/'binding.npz');bodies=Path('../.work/resolver-preparation-20261118/bodies')
    n=len(binding['sourcePosition']);rest=binding['sourcePosition'];host=binding['hostFace'];weights=binding['hostBarycentric'];residual=binding['cleanupResidualModelUnits']
    changed=np.flatnonzero(np.linalg.norm(residual,axis=1)>.0001)
    selected=np.unique(np.r_[np.linspace(0,n-1,192,dtype=int),changed[np.linspace(0,len(changed)-1,min(128,len(changed)),dtype=int)]])
    cases=[]
    for ci,chest in enumerate(['XS','Small','Medium','Large']):
        for li,legs in [(4,'Medium - B'),(1,'Large - B')]:
            top_path=bodies/f'af_top_{ci:02}.json';leg_path=bodies/f'af_dwn_{li:02}.json';top=load_af(top_path);leg=load_af(leg_path)
            native=np.concatenate([top['position'],leg['position']]);expected=np.einsum('ni,nij->nj',weights,native[host])+1000*residual
            targets={'_top':json.loads(top_path.read_text())['sourcePath'],'_dwn':json.loads(leg_path.read_text())['sourcePath']}
            cases.append(dict(chest=chest,legs=legs,targets=targets,probes=[dict(sourceMm=rest[i].tolist(),targetMm=expected[i].tolist()) for i in selected]))
    config=dict(library=str(Path(library).resolve()),report=str((out/'report.json').resolve()),cases=cases)
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    subprocess.run(['dotnet',str(Path(bridge).resolve()),'--verify-map',str((out/'config.json').resolve())],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mapping',default='outputs/runtime-correspondence-v3');p.add_argument('--library',default='tools/runtime-legacy/bin/Debug/net10.0-windows');p.add_argument('--bridge',default='tools/runtime-bridge/bin/Debug/net10.0-windows/Bridge.dll');p.add_argument('--output',required=True);a=p.parse_args();run(a.mapping,a.library,a.bridge,a.output)
