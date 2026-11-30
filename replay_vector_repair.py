"""Verify current vector repair on an immutable captured failure state."""
import argparse,json,time
from pathlib import Path
import numpy as np
from reconstruction_layer_vector import constrain


def run(capture,output):
    capture=Path(capture);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    data=dict(np.load(capture/'vector-input.npz'));settings=json.loads((capture/'vector-settings.json').read_text())
    settings.update({k:v for k,v in data.items() if not k.startswith('w_')})
    settings['w']={k[2:]:v for k,v in data.items() if k.startswith('w_')}
    start=time.perf_counter()
    try:
        result,w,report=constrain(**settings)
        fixed=settings['fixed'];report['fixedMovementMm']=float(np.linalg.norm(result[fixed]-settings['candidate'][fixed],axis=1).max()) if fixed.any() else 0.
        np.savez_compressed(out/'mesh.npz',position=result,triangles=settings['t'])
        report['status']='passed'
    except ValueError as e:report=dict(status='failed',error=str(e))
    report['wallSeconds']=time.perf_counter()-start
    report['scope']='Saved-state verification only; not a fresh first-use benchmark.'
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.capture,a.output)
