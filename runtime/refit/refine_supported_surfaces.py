"""Refine every analyzed drape after the ordinary coupled fit is complete.

The ordinary fit supplies immutable context for skin and other garment regions.
Supported surfaces restart from their support solve and clear that context with
smooth, physically shared motion. No garment selectors or hand-painted masks.
"""
from pathlib import Path
import sys,json,time
import numpy as np

def restore_fixed_roundoff(candidate,reference,fixed):
    """Undo arithmetic roundoff on immutable controls; reject actual drift."""
    actual=candidate[fixed];expected=reference[fixed]
    tolerance=8*np.finfo(np.result_type(actual.dtype,expected.dtype)).eps*np.maximum(1,np.abs(expected))
    if not np.all(np.isfinite(actual)) or np.any(np.abs(actual-expected)>tolerance):
        raise AssertionError('Physical preparation moved immutable refinement controls')
    candidate[fixed]=expected
    np.testing.assert_array_equal(candidate[fixed],expected)

def mesh_with_refined_geometry(source,finished,position,skin):
    """Retain completed UV/movement channels and the unchanged skin shading."""
    from garment_shading import corner_normals
    normal=corner_normals(source,position,~skin)
    previous=finished['normal']
    if previous.ndim==2:previous=previous[finished['triangles']]
    if previous.shape!=normal.shape:raise ValueError('Finished shading layout does not match the refined surface')
    normal=normal.astype(previous.dtype,copy=False);normal[skin]=previous[skin]
    result=dict(finished,position=position,normal=normal)
    for name in finished:
        if name not in ['position','normal']:np.testing.assert_array_equal(result[name],finished[name])
    np.testing.assert_array_equal(result['normal'][skin],previous[skin])
    return result

def refine(mesh,position,before_clearance,initial,binding,zones,graph,solved,cloth,output,*,finished_mesh,allow_existing_contact_motion=False,seed_fraction=1.):
    import zone_layers,zone_skin_clearance,quadratic_feasibility
    from zone_stage_geometry import prepare
    from zone_layers import build_layer_context
    from zone_clothing_clearance import apply
    from zone_shell_coherence import detect
    from zone_native_shells import detect as native_shells
    from zone_final_acceptance import source_orientation,carrier_reference_field
    from supported_sheet_clearance import install as smooth_clearance
    from supported_carrier_soft_coherence import install as carrier_stiffness
    from carried_attachment_constraints import refinement_domain,Attachments,install as carry_attachments
    from refinement_contact_history import install as finite_contact_history
    t=mesh['triangles'];fz=graph['faceZone'];allowed,skin,selected,dependent,roots=refinement_domain(mesh,zones,graph,binding)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if not allowed.any():return position.copy(),dict(skipped=True,reason='No analyzed free supported surface',existingFitsChanged=False)
    if not 0<seed_fraction<=1:raise ValueError('Refinement seed fraction must be in (0, 1]')
    fixed=~allowed;seed=position.copy()
    seed[allowed]=before_clearance[allowed] if seed_fraction==1 else position[allowed]+seed_fraction*(before_clearance[allowed]-position[allowed])
    pairs,evidence=detect(mesh,fz,zones,partial_zone_patches=True);native=native_shells(mesh,zones)
    seed,_,_,preparation=prepare(mesh,seed,dict(binding,uvBackedVertex=binding['uvBackedVertex']|fixed),zones,graph,solved,pairs,controls=fixed,exact=fixed)
    restore_fixed_roundoff(seed,position,fixed)
    original_enforce=zone_layers.enforce_layers;original_code=original_enforce.__code__;original_skin=zone_skin_clearance.enforce_layers;old_polish=quadratic_feasibility.feasible_polish
    missing=object();temporary_names=['supported_sheet_bending_length','carrier_clearance_operator','carrier_clearance_children','carrier_clearance_parents','carrier_clearance_bary'];previous_attributes={name:getattr(zone_layers,name,missing) for name in temporary_names}
    start=time.perf_counter();restore_attachments=None;restore_history=None;last_solve_end=start;solve_events=[]
    try:
        policy=smooth_clearance(mesh,zones,graph);coherence=carrier_stiffness(mesh,zones,graph,allowed);attachments=Attachments(mesh,zones,graph,selected,reference_position=seed);underlying=zone_skin_clearance.enforce_layers
        def enforce(p,t,q,initial,rotation,trusted,zones,graph,*args,**kwargs):
            nonlocal last_solve_end
            kwargs['clearance_controls']=fixed.copy();kwargs['repair_vertices']=np.flatnonzero(allowed)
            kwargs['soft_controls']=roots
            entered=time.perf_counter();result=underlying(p,t,q,initial,rotation,np.asarray(trusted)|fixed,zones,graph,*args,**kwargs);finished=time.perf_counter();solve=result[1]
            event=dict(step=len(solve_events),betweenSolvesSeconds=entered-last_solve_end,solveSeconds=finished-entered,maximumDeficitMm=solve.get('maximumDeficitMm'),solverError=solve.get('solverError'),requiresSmallerMorphStep=solve.get('requiresSmallerMorphStep'))
            solve_events.append(event);last_solve_end=finished
            with (output/'contact-solve-progress.jsonl').open('a') as file:file.write(json.dumps(event)+'\n')
            print(json.dumps(dict(refinementContactSolve=event)),flush=True)
            return result
        zone_skin_clearance.enforce_layers=enforce
        contact_history,restore_history=finite_contact_history(mesh,position,proposal_output=output/'proposals',allow_existing_contact_motion=allow_existing_contact_motion)
        _,reference=source_orientation(mesh,seed,binding,zones,graph,solved['assemblyFrame'],solved['zones'],return_reference=True);reference=carrier_reference_field(mesh,zones,graph,reference,solved['zones']);context=build_layer_context(mesh['position'],t,fz,zones,skin,native=mesh['sourceFace']);context['refinementGapReferencePosition']=position.copy()
        candidate,audit=apply(mesh,seed,initial,binding,zones,graph,cloth,solved['assemblyFrame'],source_reference_normals=reference,context=context,shell_evidence=(pairs,evidence,native))
        np.testing.assert_array_equal(candidate[fixed],position[fixed])
        from geometric_gap_spacing import GapRows
        gap_factory=GapRows(mesh,graph)
        def measure_gaps(position):
            gap_rows,gap_targets,gap_audit=gap_factory.build(position,binding['uvBackedVertex']|fixed,binding['bodyRotation']);gap_values=np.asarray(gap_rows@position.ravel());paired=np.asarray([record[0] for record in gap_factory.pairs],int)
            return float(np.maximum(gap_targets-.002-gap_values,0).max(initial=0)),float(np.maximum(gap_values[paired]-gap_targets[paired]-.002,0).max(initial=0)),gap_audit
        lower_deficit,upper_deficit,gap_audit=measure_gaps(candidate)
        if audit['adopted'] and audit['remainingNovelSkinClothPairs']==0 and audit['remainingClothingPairs']==0 and (max(lower_deficit,upper_deficit)>1e-3 or gap_audit['wrongSideContacts']):
            preceding=dict(maximumLowerDeficitMm=lower_deficit,maximumContourUpperDeficitMm=upper_deficit,wrongSideContacts=gap_audit['wrongSideContacts'])
            candidate,audit=apply(mesh,candidate,initial,binding,zones,graph,cloth,solved['assemblyFrame'],source_reference_normals=reference,context=dict(context,refinementRelinearizeFiniteGaps=True),shell_evidence=(pairs,evidence,native))
            np.testing.assert_array_equal(candidate[fixed],position[fixed])
            lower_deficit,upper_deficit,gap_audit=measure_gaps(candidate);audit['finiteGapFinalRepair']=dict(attempted=True,precedingGapVerification=preceding,originalContactHistoryRetained=True)
        audit['actualFiniteGapVerification']=dict(maximumLowerDeficitMm=lower_deficit,maximumContourUpperDeficitMm=upper_deficit,deficitToleranceMm=1e-3,**gap_audit)
        accepted=bool(audit['adopted'] and audit['remainingNovelSkinClothPairs']==0 and audit['remainingClothingPairs']==0 and max(lower_deficit,upper_deficit)<=1e-3 and gap_audit['wrongSideContacts']==0)
        result=candidate if accepted else position.copy()
        report=dict(accepted=accepted,seconds=time.perf_counter()-start,seedFraction=seed_fraction,analysisSelectedVertices=int(allowed.sum()),allOtherVerticesByteExact=True,skinUvBodySupportsByteExact=True,carriedAttachments=attachments.summary,attachmentConstraintPolicy='Body-bound supports fixed; dependent supports coupled through parent-relative soft stiffness',clearance=audit,policy=policy,carrierCoherence=coherence,existingFitsChanged=False)
        report['finiteContactHistory']=contact_history.report()
        report['properContactMaskCache']=contact_history.properMaskCacheReport()
        report['finiteContactHistory']['nativeJoinSource']='Original native barycentric surface, not curved reconstruction'
        packed=mesh_with_refined_geometry(mesh,finished_mesh,result,skin) if accepted else dict(finished_mesh);report.update(finishedUvAndMovementChannelsPreserved=True,unchangedSkinNormalsPreserved=True)
        folder=output/'output/zone-candidate';folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'mesh.npz',**packed);(output/'report.json').write_text(json.dumps(report,indent=2));return result,report
    finally:
        if restore_history is not None:restore_history()
        if restore_attachments is not None:restore_attachments()
        original_enforce.__code__=original_code;zone_layers.enforce_layers=original_enforce;zone_skin_clearance.enforce_layers=original_skin
        for name,value in previous_attributes.items():
            if value is missing:
                if hasattr(zone_layers,name):delattr(zone_layers,name)
            else:setattr(zone_layers,name,value)
        current=quadratic_feasibility.feasible_polish
        if current is not old_polish:
            for module in list(sys.modules.values()):
                for name,value in list(vars(module).items()):
                    if value is current:setattr(module,name,old_polish)
