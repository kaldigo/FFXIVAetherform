"""Profile source-only analysis without render/export work."""
import sys,json,cProfile,time,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_surfaces import read_source
from garment_zones import analyze,read_body_map
BASE=ROOT.parent/'Aetherform Refit Tool'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--case',required=True);a.add_argument('--label',required=True);v=a.parse_args();folder=BASE/'outputs/performance-optimisation-v1';snapshot=BASE/'outputs/zone-constraint-refits-v5'/v.case/'input/snapshot.json';body=BASE/'resources/runtime-correspondence/NativeMorph.map.gz';old=json.loads((BASE/'outputs/zone-constraint-refits-v5'/v.case/'prepared-source/zones.json').read_text());assert hashlib.sha256(body.read_bytes()).hexdigest()==old['bodyReferenceSha256'];source=read_source(snapshot);prof=cProfile.Profile();start=time.perf_counter();prof.enable();report,arrays=analyze(source,read_body_map(body));prof.disable();seconds=time.perf_counter()-start;prof.dump_stats(str(folder/(v.case+'-analysis-'+v.label+'.prof')));report['seconds']=seconds;(folder/(v.case+'-analysis-'+v.label+'.json')).write_text(json.dumps(report,indent=2));print(v.case,seconds,len(report['zones']),flush=True)
