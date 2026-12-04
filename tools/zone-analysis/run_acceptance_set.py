"""Bounded-memory fresh runs; each garment's process is released on completion."""
import sys,subprocess,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent/'Aetherform Refit Tool/outputs'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cases',nargs='+',required=True);a.add_argument('--output',required=True);a.add_argument('--deferred-root',type=Path);v=a.parse_args();out=Path(v.output);out.mkdir(parents=True,exist_ok=True)
    for case in v.cases:
        dest=out/case/'medium';log=out/(case+'.log')
        command=[sys.executable,str(ROOT/'tools/zone-analysis/zone_refit.py'),'refit','--prepared',str(BASE/'zone-constraint-refits-v5'/case/'prepared-source'),'--atlas',str(BASE/'runtime-body-medium-v1/atlas.npz'),'--output',str(dest)]
        if v.deferred_root and (policy:=v.deferred_root/(case+'.json')).exists():command+=['--deferred-regions',str(policy)]
        with log.open('w') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'{case}: {r.returncode}; see {log}')
        d=json.loads((dest/'result.json').read_text());print(case,round(d['seconds'],2),d['declineReasons'],flush=True)
