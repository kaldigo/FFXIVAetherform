"""Serial cold-per-outfit analysis, preparation and static fitting benchmark."""
import sys,json,time,argparse,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent/'Aetherform Refit Tool'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='+',required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--engine-dir',type=Path,default=Path(__file__).parent);args=parser.parse_args();sys.path[:0]=[str(args.engine_dir.resolve()),str(ROOT/'runtime/refit')]
    from zone_surfaces import read_source
    from garment_zones import analyze,read_body_map
    from zone_refit import prepare_source,refit
    args.output.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        folder=args.output/case;folder.mkdir(exist_ok=False);original=BASE/'outputs/zone-constraint-refits-v5'/case/'prepared-source';snapshot=original.parent/'input/snapshot.json';assets=original.parent/'input/materials';old=json.loads((original/'zones.json').read_text());config=json.loads((original/'prepare-report.json').read_text());density=json.loads((original/'prepared/density-report.json').read_text());density_reference=next(Path(k).resolve() for k in config['inputs'] if k.endswith('.npz'));body=BASE/'resources/runtime-correspondence/NativeMorph.map.gz';assert hashlib.sha256(body.read_bytes()).hexdigest()==old['bodyReferenceSha256'];start=time.perf_counter();source=read_source(snapshot);load_seconds=time.perf_counter()-start;phase=time.perf_counter();zones,arrays=analyze(source,read_body_map(body));analysis_seconds=time.perf_counter()-phase;zones.update(seconds=analysis_seconds,bodyReferenceSha256=old['bodyReferenceSha256']);(folder/'analysis.json').write_text(json.dumps(zones,indent=2));phase=time.perf_counter();prepared=folder/'prepared-source';prep_report=prepare_source(snapshot,assets,density_reference,zones,prepared,factor=1.,groups=density['densityReferenceGroups']);prepare_seconds=time.perf_counter()-phase
        a=dict(np.load(original/'source.npz'));b=dict(np.load(prepared/'source.npz'));topology=np.array_equal(a['triangles'],b['triangles']);source_delta=float(np.linalg.norm(a['position']-b['position'],axis=1).max(initial=0)) if a['position'].shape==b['position'].shape else None
        assert topology and source_delta is not None and source_delta<1e-7,(case,'cold preparation differs',source_delta)
        policy=BASE/'outputs/remaining-acceptance-v1/deferred-regions'/(case+'.json');deferred=()
        if policy.exists():
            doc=json.loads(policy.read_text());assert doc['sourceHash']==zones['sourceHash'];deferred=doc['nativeFaceRegions']
        result=refit(prepared,BASE/'outputs/runtime-body-medium-v1/atlas.npz',folder/'medium',deferred_regions=deferred);total=time.perf_counter()-start;timing=dict(case=case,loadSeconds=load_seconds,analysisSeconds=analysis_seconds,prepareSeconds=prepare_seconds,refitSeconds=result['seconds'],totalSeconds=total,geometryAcceptance=result['geometryAcceptance'],declineReasons=result['declineReasons'],freshDensityAndReconstruction=not prep_report['verifiedSourceReconstructionReused'],sourceTopologyMatchesAccepted=topology,maximumSourcePositionDifferenceMm=source_delta,analysisZonesMatchAccepted=zones['zones']==old['zones'],engineDirectory=str(args.engine_dir.resolve()),scope='Fresh native source analysis + neutral 1x reconstruction/density + static base fit, internal validation and diagnostic exports. Excludes movement conversion and native mod packaging.')
        (folder/'timing.json').write_text(json.dumps(timing,indent=2));print(json.dumps(timing),flush=True)
