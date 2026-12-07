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
from zone_layers import hard_controls,build_layer_context
from zone_cloth_contacts import cloth_contacts
from zone_shell_coherence import detect as detect_shells
from zone_support_symmetry import support_pairs
from zone_clothing_clearance import apply as clothing_clearance
from zone_native_shells import detect as detect_native_shells
from zone_shell_contacts import classifier as shell_classifier
from zone_final_acceptance import source_orientation,finite_clearance,contacts,analysis_readiness
from garment_analysis import analyze as geometry_features,save_analysis,digest
from prepare_garment import prepare
from garment_pipeline import reconstruct,export
from zone_binding import bind
from clean_reference import normals


def prepare_source(snapshot,assets,density_reference,zones,output,factor=1.,groups=None,source_interfaces=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    source=read_source(snapshot)
    if zones['sourceHash']!=source.source_hash:raise ValueError('Analysis native hash mismatch')
    if zones.get('materialMetadataHash')!=source.material_metadata_hash:raise ValueError('Analysis material metadata mismatch')
    reused=(out/'prepared/density-report.json').exists()
    if reused:
        cached=json.loads((out/'prepared/density-report.json').read_text())
        if cached['factor']!=factor or cached['densityReferenceGroups']!=groups:raise ValueError('Cached density settings differ')
        if digest(density_reference) not in cached['inputHashes'].values():raise ValueError('Cached density reference differs')
        interface_hash=hashlib.sha256(np.asarray(source_interfaces,dtype='<f8').tobytes()).hexdigest() if source_interfaces is not None and len(source_interfaces) else None
        if cached.get('sharedSourceInterfaceHash')!=interface_hash:raise ValueError('Cached source body interfaces differ')
    if not (out/'prepared/density-report.json').exists():prepare(snapshot,assets,density_reference,out/'prepared',factor,groups,source_interfaces=source_interfaces)
    native=out/'prepared/source-reference.npz';control=out/'prepared/control.npz'
    features=geometry_features(np.load(native),np.load(control),json.loads((Path(assets)/'materials.json').read_text()))
    sheets=np.full(len(source.triangles),-1,int)
    for zone in zones['zones']:sheets[np.asarray(zone['sourceFaces'],int)]=zone['sheet']
    features['sourceSheets']=sheets.tolist()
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


def refit(prepared,atlas,output,uv_convention='ffxiv-mirrored-skin',check_crossings=True,deferred_regions=()):
    folder=Path(prepared);out=Path(output);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    stage_seconds={};last_stage=start
    def mark(name):
        nonlocal last_stage
        now=time.perf_counter();stage_seconds[name]=now-last_stage;last_stage=now
    mesh=dict(np.load(folder/'source.npz'));p=mesh['position'];t=mesh['triangles'];zones=json.loads((folder/'zones.json').read_text());graph=load_graph(folder)
    # The shared UV binder needs only skin membership and hashed cell lineage.
    skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']])
    analysis=dict(bodyRelativeFace=np.flatnonzero([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model']) in ('body-relative','articulated-shell') for z in graph['faceZone']]).tolist(),skinFace=np.flatnonzero(skin).tolist(),inputHashes={str(folder/'source.npz'):digest(folder/'source.npz')})
    mark('load')
    binding,meta=bind(mesh,analysis,np.load(atlas),uv_convention)
    initial=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],binding.get('offsetSourcePosition',p)-binding['sourceAnchor'])
    if 'boundarySpacingVertex' in mesh:
        from garment_boundary_spacing import project as project_spacing,rotated_offsets
        verts=mesh['boundarySpacingVertex'];weights=mesh['boundarySpacingWeight']
        from native_attachment_spacing import reference_offsets
        source_offsets,native_contact_rows=reference_offsets(mesh)
        spacing=dict(vertices=verts,weights=weights,offset=source_offsets)
        fixed=binding['uvBackedVertex'].copy();fixed[np.unique(t[skin])]=True
        desired=rotated_offsets(p,spacing,binding['bodyRotation'],fixed=fixed,target=initial)
        from garment_skin_guides import coherent_guides as skin_guides
        body_cloth=np.array([zones['zones'][z]['model']=='body-relative' for z in graph['faceZone']])
        # Clothing must follow the actual refitted skin even when authored
        # skin relief is disabled. The shaping policy does not remove the
        # physical skin/cloth relationship, including disconnected materials.
        guides=skin_guides(p,t,initial,skin,body_cloth,fixed)
        corrected,spacing_report=project_spacing(p,t,initial,spacing,fixed,desired,point_guides=guides)
        binding['effectiveTargetAnchor']+=corrected-initial;initial=corrected
        meta['boundarySpacingContacts']=spacing_report['contacts'];meta['boundarySpacingMaximumErrorMm']=spacing_report['maximumSpacingErrorMm']
        meta['skinContactGuides']=spacing_report.get('skinContactGuides',0)
        spacing_report['nativeContactReferenceRows']=native_contact_rows.tolist()
        (out/'boundary-spacing-report.json').write_text(json.dumps(spacing_report,indent=2)+'\n')
    np.savez_compressed(out/'bindings.npz',**binding)
    mark('binding')
    result=dict(status='running',productionReady=False,runtimeRoute='existing-handler',sourceHash=zones['sourceHash'],analysisHash=digest(folder/'zones.json'),atlasHash=digest(atlas),bodyBinding=meta,seconds=0.,fallback='existing-handler',geometryAcceptance=False,solverCodeHashes={f.name:digest(f) for f in Path(__file__).parent.glob('zone_*.py')})
    candidate=initial.copy()
    try:
        graph['pairedSupports']=support_pairs(mesh,zones)
        candidate,result['solve']=solve(p,t,initial,binding['bodyRotation'],binding['uvBackedVertex'],zones,graph)
        mark('support_solve')
        shell_pairs,evidence=detect_shells(mesh,graph['faceZone'],zones,partial_zone_patches=True)
        native_shells=detect_native_shells(mesh,zones)
        shell_contact=shell_classifier(mesh,graph['faceZone'],shell_pairs,native_shells)
        controls=hard_controls(t,graph['faceZone'],zones,binding['uvBackedVertex'])
        from zone_stage_geometry import prepare as prepare_stage
        from zone_shared_support import apply as shared_support,waist_field
        with np.load(atlas) as selected_body:
            graph['sharedWaistSupportDriver']=waist_field(selected_body)
            candidate,result['sharedWaistSupport']=shared_support(mesh,candidate,binding,zones,graph,selected_body,driver=graph['sharedWaistSupportDriver'])
        candidate,source_reference,result['shellCoherence'],result['orientationRepair']=prepare_stage(mesh,candidate,binding,zones,graph,result['solve'],shell_pairs,controls=controls)
        result['shellCoherence']['sourceEvidence']=evidence
        np.savez_compressed(out/'source-shell-coherence.npz',pairs=shell_pairs)
        mark('shell_detection_and_alignment')
        supported=candidate.copy()
        cloth=cloth_contacts(mesh,graph['faceZone'],zones,paired_sheets=[e['sheets'] for e in evidence])
        keep=np.array([not shell_contact(int(a),int(b)) for a,b in np.c_[cloth['childFace'],cloth['hostFace']]],bool);cloth={k:v[keep] for k,v in cloth.items()}
        np.savez_compressed(out/'cloth-layer-witnesses.npz',**cloth)
        result['clothLayerDetection']=dict(witnesses=len(cloth['childFace']),sourceAddressed=True,carrierRequired=False,createsFastenings=False,maximumSourceDistanceMm=80.,candidateSearch='nearest 128 face centres, exact sample projection, nearest per independent sheet; not exhaustive')
        # One coupled finite-surface operator owns skin and cloth clearance.
        # Earlier independent infinite-plane repairs created contradictory
        # targets and seeded folds before the final operator could run.
        result['triangleLayerRepair']=dict(policy='unified final source-aware coupled clearance')
        result['primarySupportResidualMm']=float(np.linalg.norm(candidate[controls]-supported[controls],axis=1).max(initial=0))
        before_clearance=candidate.copy()
        mark('cloth_layer_detection')
        layer_context=build_layer_context(p,t,graph['faceZone'],zones,skin,native=mesh['sourceFace'])
        mark('source_measurements')
        candidate,result['clothingClearance']=clothing_clearance(mesh,candidate,initial,binding,zones,graph,cloth,result['solve']['assemblyFrame'],source_reference_normals=source_reference,context=layer_context,shell_evidence=(shell_pairs,evidence,native_shells))
        trial=result['clothingClearance']
        if not trial['adopted'] or trial['remainingNovelSkinClothPairs'] or trial['remainingClothingPairs']:
            from zone_continuation import advance
            continued,continued_audit,result['continuation']=advance(mesh,initial,binding,zones,graph,cloth,(shell_pairs,evidence,native_shells),layer_context)
            if continued is not None:
                candidate=continued;result['clothingClearance']=continued_audit
        np.savez_compressed(out/'stage-trace.npz',supported=supported,beforeCoupledClearance=before_clearance,final=candidate)
        mark('coupled_clearance')
        clothing=result['clothingClearance'];adopted=clothing['adopted'];clearance=clothing
        result['skinClearance']={k:clothing[k] for k in ('initialNovelSkinClothPairs','remainingNovelSkinClothPairs','introducedSkinNativeRegions','adopted')}
        result['skinClearance']['policy']='part of unified coupled clearance'
        result['layers']=dict(accepted=True,policy='final finite geometry audit is authoritative')
        if clothing['adopted'] and clothing['passes'] and 'solve' in clothing['passes'][-1]:result['layers']=clothing['passes'][-1]['solve']
        result['bodyRelativeClearanceAdjustmentMm']=float(np.linalg.norm(candidate[controls]-before_clearance[controls],axis=1).max(initial=0))
        roots=np.unique(np.concatenate(list(graph['roots'].values())))
        result['driverRootAdjustmentMm']=float(np.linalg.norm(candidate[roots]-supported[roots],axis=1).max(initial=0))
        exact=binding['uvBackedVertex'].copy();exact[np.unique(t[skin])]=True
        result['supportResidualMm']=float(np.linalg.norm(candidate[exact]-supported[exact],axis=1).max(initial=0))
        result['supportControlsPolicy']='Skin and UV attachments are exact; estimated support roots are stiff shape targets during local coupled clearance'
        cross=lambda q:np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        source_n=cross(p);base_n=cross(initial);target_n=cross(candidate);valid=np.linalg.norm(source_n,axis=1)>1e-9
        novel=(np.sum(target_n*base_n,axis=1)<=0)&valid
        protected=float(np.linalg.norm(candidate[binding['uvBackedVertex']]-initial[binding['uvBackedVertex']],axis=1).max(initial=0))
        result['audit']=dict(nonfiniteValues=int((~np.isfinite(candidate)).sum()),novelReversedFaces=int(novel.sum()),protectedErrorMm=protected,minimumAreaRatio=float((np.linalg.norm(target_n[valid],axis=1)/np.linalg.norm(source_n[valid],axis=1)).min(initial=1.)),sharedGeometryVertices=True)
        result['sourceOrientation']=source_orientation(mesh,candidate,binding,zones,graph,result['solve']['assemblyFrame'],result['solve']['zones'])
        result['finalFiniteClearance']=finite_clearance(mesh,candidate,initial,binding,zones,graph,cloth,deferred_regions,context=layer_context)
        result['analysisReadiness']=analysis_readiness(zones,graph,result['solve'])
        delta=np.linalg.norm(candidate-initial,axis=1);result['movementFromBodyFieldMm']=dict(maximum=float(delta.max(initial=0)),rms=float(np.sqrt(np.mean(delta**2))),p95=float(np.percentile(delta,95)))
        if check_crossings:result['crossings']=contacts(mesh,candidate,shell_contact,deferred_regions,context=layer_context)
        uncertain=sum(z['areaMm2'] for z in zones['zones'] if z['uncertain'])/max(sum(z['areaMm2'] for z in zones['zones']),1e-12)
        result['uncertainAreaFraction']=uncertain
        reasons=[]
        if result['finalFiniteClearance']['unsatisfiedRows']:reasons.append('finite-layer-order-unsatisfied')
        if result['sourceOrientation']['opposedFaces']:reasons.append('source-frame-triangle-reversal')
        if result['sourceOrientation'].get('collapsedFaces'):reasons.append('collapsed-triangle')
        if protected>1e-6:reasons.append('trusted-UV-attachment-moved')
        if result['supportResidualMm']>1e-6:reasons.append('support-controls-moved')
        if result['primarySupportResidualMm']>1e-6:reasons.append('primary-support-controls-moved')
        if not adopted:reasons.append('local-clearance-regression-rejected')
        if result.get('crossings',{}).get('independentPenetrations'):reasons.append('independent-surface-penetration')
        if not check_crossings:reasons.append('crossing-audit-not-run')
        if not result['analysisReadiness']['ready']:reasons.append('analysis-support-unsolved')
        if meta['uvConflictVertices']:reasons.append('conflicting-UV-attachments')
        if not np.isfinite(candidate).all():reasons.append('nonfinite-candidate')
        result.update(geometryAcceptance=not reasons,status='experimental-geometry-pass' if not reasons else 'declined-use-existing-handler',declineReasons=reasons,confidencePolicy=result['analysisReadiness']['confidencePolicy'])
        mark('final_validation')
    except Exception as error:
        # Attribute a failed solve to its own stage before timing export. The
        # diagnostic meshes still export, but must not inherit minutes of
        # clearance work when that work raises before its usual mark().
        order=['load','binding','support_solve','shell_detection_and_alignment','cloth_layer_detection','source_measurements','coupled_clearance','final_validation']
        completed=next(reversed(stage_seconds));failed=order[order.index(completed)+1]
        mark('failed_'+failed)
        result.update(status='declined-use-existing-handler',declineReasons=[str(error)],errorType=type(error).__name__,failedStage=failed)
    for name,position in [('initial-body-field',initial),('zone-candidate',candidate)]:
        data={**mesh,'position':position,'normal':normals(position,t)[t],'uv':binding['uv']};export(out/name,data)
    mark('mesh_export')
    result.update(seconds=time.perf_counter()-start,stageSeconds=stage_seconds,nativeGameExportAvailable=False,alternateShapeCoverage='base geometry only; alternate native variants require existing handler',movementAcceptance=False)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--snapshot',required=True);a.add_argument('--assets',required=True);a.add_argument('--density-reference',required=True);a.add_argument('--zones',required=True);a.add_argument('--output',required=True);a.add_argument('--factor',type=float,default=1.);a.add_argument('--groups',nargs='+')
    a=sub.add_parser('refit');a.add_argument('--prepared',required=True);a.add_argument('--atlas',required=True);a.add_argument('--output',required=True);a.add_argument('--deferred-regions',type=Path)
    a=p.parse_args()
    if a.command=='prepare':r=prepare_source(a.snapshot,a.assets,a.density_reference,json.loads(Path(a.zones).read_text()),a.output,a.factor,a.groups)
    else:
        deferred=()
        if a.deferred_regions:
            doc=json.loads(a.deferred_regions.read_text());source_hash=json.loads((Path(a.prepared)/'zones.json').read_text())['sourceHash']
            if doc['sourceHash']!=source_hash:raise ValueError('Deferred regions belong to another source')
            deferred=doc['nativeFaceRegions']
        r=refit(a.prepared,a.atlas,a.output,deferred_regions=deferred)
    print(json.dumps(r,indent=2))
