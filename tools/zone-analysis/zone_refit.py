"""Fresh experimental zone refit: native source -> neutral 1x -> zone solve.

No legacy construction labels, garment selectors, game writes or publication.
Saved analysis is hash-verified; only body correspondences are reusable assets.
"""
import argparse,json,time,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'runtime/refit'))
from zone_surfaces import read_source
from zone_constraints import compile_constraints
from zone_solve import solve
from zone_layers import enforce_layers,crossing_audit,hard_controls
from zone_cloth_contacts import cloth_contacts
from zone_shell_coherence import detect as detect_shells,conform as conform_shells
from zone_layer_crossings import separation_rows
from mesh_crossings import crossing_pairs
from scipy.sparse import vstack
from zone_support_symmetry import support_pairs
from garment_analysis import analyze as geometry_features,save_analysis,digest
from prepare_garment import prepare
from garment_pipeline import reconstruct,export
from garment_binding import bind
from clean_reference import normals


def prepare_source(snapshot,assets,density_reference,zones,output,factor=1.,groups=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    source=read_source(snapshot)
    if zones['sourceHash']!=source.source_hash:raise ValueError('Analysis native hash mismatch')
    if zones.get('materialMetadataHash')!=source.material_metadata_hash:raise ValueError('Analysis material metadata mismatch')
    reused=(out/'prepared/density-report.json').exists()
    if reused:
        cached=json.loads((out/'prepared/density-report.json').read_text())
        if cached['factor']!=factor or cached['densityReferenceGroups']!=groups:raise ValueError('Cached density settings differ')
        if digest(density_reference) not in cached['inputHashes'].values():raise ValueError('Cached density reference differs')
    if not (out/'prepared/density-report.json').exists():prepare(snapshot,assets,density_reference,out/'prepared',factor,groups)
    native=out/'prepared/source-reference.npz';control=out/'prepared/control.npz'
    features=geometry_features(np.load(native),np.load(control),json.loads((Path(assets)/'materials.json').read_text()))
    save_analysis(out/'geometry-features.json',features,native,control)
    reconstruction=out/'reconstruction'
    if reconstruction.exists() and not (reconstruction/'normal-map-reference.npz').exists():
        # Preserve the failed attempt for diagnosis; reconstruction requires a new folder.
        attempt=1
        while (out/f'reconstruction-failed-{attempt}').exists():attempt+=1
        reconstruction.rename(out/f'reconstruction-failed-{attempt}')
    if not (reconstruction/'normal-map-reference.npz').exists():reconstruct(native,control,out/'geometry-features.json',snapshot,assets,reconstruction,normal_input='neutral')
    high=dict(np.load(out/'reconstruction/normal-map-reference.npz'))
    mesh,graph,lineage=compile_constraints(source,zones,high)
    mesh['normal']=normals(mesh['position'],mesh['triangles'])[mesh['triangles']]
    np.savez_compressed(out/'source.npz',**mesh)
    np.savez_compressed(out/'constraint-graph.npz',faceZone=graph['faceZone'],oldVertex=graph['oldVertex'],order=graph['order'])
    (out/'graph.json').write_text(json.dumps(dict(roots={str(k):v.tolist() for k,v in graph['roots'].items()},order=graph['order'],lineage=lineage),indent=2)+'\n')
    (out/'zones.json').write_text(json.dumps(zones,indent=2)+'\n')
    info=dict(sourceHash=source.source_hash,seconds=time.perf_counter()-start,neutralReconstruction=True,densityFactor=factor,verifiedSourceReconstructionReused=reused,legacyConstructionLabelsUsed=False,sourceHashVerified=True,sourcePath=str(snapshot),inputs={str(p):digest(p) for p in [snapshot,Path(assets)/'materials.json',density_reference]})
    (out/'prepare-report.json').write_text(json.dumps(info,indent=2)+'\n');return info


def load_graph(folder):
    folder=Path(folder);a=dict(np.load(folder/'constraint-graph.npz'));j=json.loads((folder/'graph.json').read_text());a.update(roots={int(k):np.asarray(v,int) for k,v in j['roots'].items()},order=j['order']);return a


def refit(prepared,atlas,output,uv_convention='ffxiv-mirrored-skin',check_crossings=True):
    folder=Path(prepared);out=Path(output);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    mesh=dict(np.load(folder/'source.npz'));p=mesh['position'];t=mesh['triangles'];zones=json.loads((folder/'zones.json').read_text());graph=load_graph(folder)
    # The shared UV binder needs only skin membership and hashed cell lineage.
    skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    analysis=dict(skinFace=np.flatnonzero(skin).tolist(),inputHashes={str(folder/'source.npz'):digest(folder/'source.npz')})
    binding,meta=bind(mesh,analysis,np.load(atlas),uv_convention)
    initial=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],p-binding['sourceAnchor'])
    np.savez_compressed(out/'bindings.npz',**binding)
    result=dict(status='running',productionReady=False,runtimeRoute='existing-handler',sourceHash=zones['sourceHash'],analysisHash=digest(folder/'zones.json'),atlasHash=digest(atlas),bodyBinding=meta,seconds=0.,fallback='existing-handler',geometryAcceptance=False,solverCodeHashes={f.name:digest(f) for f in Path(__file__).parent.glob('zone_*.py')})
    candidate=initial.copy()
    try:
        graph['pairedSupports']=support_pairs(mesh,zones)
        candidate,result['solve']=solve(p,t,initial,binding['bodyRotation'],binding['uvBackedVertex'],zones,graph)
        shell_pairs,evidence=detect_shells(mesh,graph['faceZone'],zones)
        controls=hard_controls(t,graph['faceZone'],zones,binding['uvBackedVertex'])
        candidate,result['shellCoherence']=conform_shells(p,candidate,binding['bodyRotation'],shell_pairs,controls)
        result['shellCoherence']['sourceEvidence']=evidence
        np.savez_compressed(out/'source-shell-coherence.npz',pairs=shell_pairs)
        supported=candidate.copy()
        cloth=cloth_contacts(mesh,graph['faceZone'],zones,paired_sheets=[e['sheets'] for e in evidence]);np.savez_compressed(out/'cloth-layer-witnesses.npz',**cloth)
        result['clothLayerDetection']=dict(witnesses=len(cloth['childFace']),sourceAddressed=True,carrierRequired=False,createsFastenings=False,maximumSourceDistanceMm=80.,candidateSearch='nearest 128 face centres, exact sample projection, nearest per independent sheet; not exhaustive')
        candidate,result['layers']=enforce_layers(p,t,candidate,initial,binding['bodyRotation'],binding['uvBackedVertex'],zones,graph,cloth=cloth,shell_pairs=shell_pairs)
        # Native-cell samples identify broad order. Actual triangle crossings
        # add local constraints so a crossing between samples cannot escape.
        cf=np.flatnonzero(~skin);extra=[];extra_bound=[];seen=set();history=[]
        source_cross=cf[crossing_pairs(p[t[cf]],p[t[cf]],self_faces=t[cf])]
        native=mesh['sourceFace'];inherited={tuple(sorted(map(int,row))) for row in native[source_cross]}
        for iteration in range(4):
            pairs=crossing_pairs(candidate[t[cf]],candidate[t[cf]],self_faces=t[cf]);pairs=cf[pairs]
            pairs=np.array([pair for pair in pairs if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in inherited],int).reshape(-1,2)
            fresh=np.array([pair for pair in pairs if tuple(pair) not in seen],int).reshape(-1,2)
            seen.update(map(tuple,fresh));data,audit=separation_rows(p,candidate,t,fresh,result['solve']['assemblyFrame']);history.append(dict(iteration=iteration,crossingPairs=len(pairs),**audit))
            if data is not None:extra.append(data[0]);extra_bound.append(data[1])
            if not extra:break
            combined=(vstack(extra,format='csr'),np.concatenate(extra_bound))
            if data is None and float(np.maximum(combined[1]-combined[0]@candidate.ravel(),0).max(initial=0))<=1e-3:break
            repair=np.unique(combined[0].indices//3)
            for _ in range(2):repair=np.unique(t[np.isin(t,repair).any(1)])
            if len(shell_pairs):repair=np.union1d(repair,shell_pairs[np.isin(shell_pairs,repair).any(1)].ravel())
            candidate,result['layers']=enforce_layers(p,t,candidate,initial,binding['bodyRotation'],binding['uvBackedVertex'],zones,graph,cloth=cloth,shell_pairs=shell_pairs,separation=combined,repair_vertices=repair)
        result['triangleLayerRepair']=dict(passes=history,sourceOrderPreserved=True)
        roots=np.unique(np.concatenate(list(graph['roots'].values())))
        result['driverRootAdjustmentMm']=float(np.linalg.norm(candidate[roots]-supported[roots],axis=1).max(initial=0))
        result['supportResidualMm']=float(np.linalg.norm(candidate[controls]-supported[controls],axis=1).max(initial=0))
        cross=lambda q:np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        source_n=cross(p);base_n=cross(initial);target_n=cross(candidate);valid=np.linalg.norm(source_n,axis=1)>1e-9
        novel=(np.sum(target_n*base_n,axis=1)<=0)&valid
        protected=float(np.linalg.norm(candidate[binding['uvBackedVertex']]-initial[binding['uvBackedVertex']],axis=1).max(initial=0))
        result['audit']=dict(nonfiniteValues=int((~np.isfinite(candidate)).sum()),novelReversedFaces=int(novel.sum()),protectedErrorMm=protected,minimumAreaRatio=float((np.linalg.norm(target_n[valid],axis=1)/np.linalg.norm(source_n[valid],axis=1)).min(initial=1.)),sharedGeometryVertices=True)
        delta=np.linalg.norm(candidate-initial,axis=1);result['movementFromBodyFieldMm']=dict(maximum=float(delta.max(initial=0)),rms=float(np.sqrt(np.mean(delta**2))),p95=float(np.percentile(delta,95)))
        if check_crossings:result['crossings']=crossing_audit(p,candidate,t,mesh['sourceFace'])
        uncertain=sum(z['areaMm2'] for z in zones['zones'] if z['uncertain'])/max(sum(z['areaMm2'] for z in zones['zones']),1e-12)
        result['uncertainAreaFraction']=uncertain
        reasons=[]
        if not result['layers'].get('accepted',True):reasons.append('layer-constraints-unsatisfied')
        if novel.any():reasons.append('novel-triangle-reversal')
        if protected>1e-6:reasons.append('trusted-UV-attachment-moved')
        if result['supportResidualMm']>1e-6:reasons.append('support-controls-moved')
        if result.get('crossings',{}).get('novelNativeCrossingPairCount',0):reasons.append('new-intersection-region')
        if not check_crossings:reasons.append('crossing-audit-not-run')
        if uncertain>.15:reasons.append('analysis-confidence-insufficient')
        if meta['uvConflictVertices']:reasons.append('conflicting-UV-attachments')
        if not np.isfinite(candidate).all():reasons.append('nonfinite-candidate')
        result.update(geometryAcceptance=not reasons,status='experimental-geometry-pass' if not reasons else 'declined-use-existing-handler',declineReasons=reasons,confidencePolicy='provisional experimental 15% uncertain-area ceiling; not production calibration')
    except Exception as error:result.update(status='declined-use-existing-handler',declineReasons=[str(error)],errorType=type(error).__name__)
    for name,position in [('initial-body-field',initial),('zone-candidate',candidate)]:
        data={**mesh,'position':position,'normal':normals(position,t)[t],'uv':binding['uv']};export(out/name,data)
    result.update(seconds=time.perf_counter()-start,nativeGameExportAvailable=False,alternateShapeCoverage='base geometry only; alternate native variants require existing handler',movementAcceptance=False)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--snapshot',required=True);a.add_argument('--assets',required=True);a.add_argument('--density-reference',required=True);a.add_argument('--zones',required=True);a.add_argument('--output',required=True);a.add_argument('--factor',type=float,default=1.);a.add_argument('--groups',nargs='+')
    a=sub.add_parser('refit');a.add_argument('--prepared',required=True);a.add_argument('--atlas',required=True);a.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='prepare':r=prepare_source(a.snapshot,a.assets,a.density_reference,json.loads(Path(a.zones).read_text()),a.output,a.factor,a.groups)
    else:r=refit(a.prepared,a.atlas,a.output)
    print(json.dumps(r,indent=2))
