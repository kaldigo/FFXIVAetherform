"""Run actual-normal reconstruction with one reviewed normal-guided free rim."""
import argparse,json
from pathlib import Path
from garment_analysis import digest
from garment_pipeline import reconstruct,read_analysis
from diagnose_scorpion_reconstruction import BASE
from trace_scorpion_rim import ARC


def run(output):
    out=Path(output)
    if out.exists():raise ValueError('Use a new reconstruction trial folder')
    out.mkdir(parents=True);analysis=read_analysis(BASE/'analysis.json');analysis['reconstructionBoundaryCurves']=[dict(id='reviewed-right-shoulder-upper-rim',kind='free_silhouette',nativeVertices=ARC.tolist(),tangentPriorWeight=.01)]
    path=out/'analysis.json';path.write_text(json.dumps(analysis,indent=2)+'\n');config=json.loads((BASE.parent/'config.json').read_text());inputs=[BASE/'prepared/source-reference.npz',BASE/'prepared/control.npz',BASE/'analysis.json',BASE/'reconstruction/normal-map-reference.npz'];before={str(p):digest(p) for p in inputs}
    reconstruct(inputs[0],inputs[1],path,config['snapshot'],config['assets'],out/'reconstruction')
    assert all(digest(p)==sha for p,sha in before.items());(out/'trial-inputs.json').write_text(json.dumps(dict(inputHashes=before,analysis=str(path),source=BASE.as_posix(),scope='Normal-guided boundary position patches plus actual-normal integration and layer separation; no post-reconstruction smoothing'),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
