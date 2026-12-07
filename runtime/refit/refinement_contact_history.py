"""Do not exempt a new contact merely because its native parents once touched."""
import inspect,linecache,json
from pathlib import Path
import numpy as np
from bounded_contact_history import ContactHistory

def install(mesh,baseline,bound_cloth=True,bound_skin=False,proposal_output=None,allow_existing_contact_motion=False):
    import zone_skin_clearance
    triangles=mesh['triangles'];packed=lambda p:(p/1000).astype(np.float32).astype(float)*1000
    flat=np.einsum('fci,fij->fcj',mesh['sourceBarycentric'],mesh['sourcePosition'][mesh['sourceFace']])
    native_positions=mesh.get('nativeFlatPosition')
    if native_positions is None:
        native_positions=np.zeros_like(mesh['position']);vertices,first=np.unique(triangles.ravel(),return_index=True);native_positions[vertices]=flat.reshape(-1,3)[first]
    history=ContactHistory(packed(baseline[triangles]),[flat])
    if allow_existing_contact_motion:
        if bound_skin:raise ValueError('Sliding cloth policy must not replace skin contact checks')
        from refinement_contact_policy import SlidingClothHistory
        history=SlidingClothHistory(packed(baseline[triangles]),[flat])
    original=zone_skin_clearance.repair;previous=original.__code__;source=inspect.getsource(original)
    marker="        return np.array([pair for pair in cloth_pairs(v) if native[pair[0]]!=native[pair[1]] and tuple(sorted(map(int,native[pair]))) not in cloth_baseline],int).reshape(-1,2)"
    if bound_cloth:
        assert source.count(marker)==1
        source=source.replace(marker,"        found=cloth_pairs(v);found=found[proper_mask(v,t,found,source=p)]\n        return refinement_finite_history.filter((v[t]/1000).astype(np.float32).astype(float)*1000,found)")
        marker='    configure_inherited_cache(pair_cache,native[cf],cloth_source)'
        assert source.count(marker)==1
        source=source.replace(marker,"    if hasattr(pair_cache,'inheritedNativeFaces'):raise ValueError('A parent-filtered cache cannot certify bounded contact history')")
    if bound_skin:
        marker="        pairs=np.array([pair for pair in pairs if tuple(map(int,native[pair])) not in inherited],int).reshape(-1,2)\n        return pairs[proper_mask(v,t,pairs,source=p)]"
        assert source.count(marker)==1
        source=source.replace(marker,"        pairs=pairs[proper_mask(v,t,pairs,source=p)]\n        return refinement_finite_history.filter((v[t]/1000).astype(np.float32).astype(float)*1000,pairs)")
    proposal_sentinel=object();old_recorder=getattr(zone_skin_clearance,'refinement_record_proposal',proposal_sentinel)
    if proposal_output is not None:
        destination=Path(proposal_output);destination.mkdir(parents=True,exist_ok=True)
        def record(position,skin_pairs,cloth_pairs,strategy,passes):
            from bounded_contact_history import footprint,depth,inside
            from zone_contact_geometry import barycentric
            from native_precision_contact_neighborhood import uncertainty
            q=packed(position[triangles]);details=[]
            for a,b in cloth_pairs:
                stored,maximum,samples=history.cache[(int(a),int(b))];grid=2*max(uncertainty(q[a]),uncertainty(q[b]));current=depth(q[a],q[b]);translated=True;side_records=[];points=footprint(q[a],q[b])
                for side,face in enumerate([a,b]):
                    bar=np.array([barycentric(x,q[face])[1:] for x in points]);h=stored[side]
                    if not len(bar) or not len(h):translated=False;continue
                    shift=(bar.min(0)+bar.max(0)-h.min(0)-h.max(0))/2;edge=np.linalg.norm(np.roll(q[face],-1,axis=0)-q[face],axis=1).max();area=np.linalg.norm(np.cross(q[face,1]-q[face,0],q[face,2]-q[face,0]));tolerance=2*grid/max(area/max(edge,1e-15),1e-15);contained=inside(bar-shift,h,tolerance);translated&=contained
                    side_records.append(dict(centredFootprintContained=bool(contained),barycentricShift=shift.tolist(),historySpan=(h.max(0)-h.min(0)).tolist(),candidateSpan=(bar.max(0)-bar.min(0)).tolist()))
                reason='new-finite-pair' if not samples else 'depth-growth' if current>maximum+grid else 'bounded-footprint-translation' if translated else 'footprint-deformation-or-growth'
                details.append(dict(faces=[int(a),int(b)],reason=reason,depthMm=current,maximumHistoryDepthMm=maximum,baselineSamples=samples,sides=side_records))
            np.savez_compressed(destination/(strategy+'.npz'),position=position,skinPairs=skin_pairs,clothPairs=cloth_pairs)
            (destination/(strategy+'.json')).write_text(json.dumps(dict(skinPairs=len(skin_pairs),clothPairs=len(cloth_pairs),records=details,passes=passes,proposalOnly=True,adopted=False),indent=2))
        zone_skin_clearance.refinement_record_proposal=record
        marker='\n    return result,dict(initialNovelSkinClothPairs='
        assert source.count(marker)==1
        source=source.replace(marker,'\n    refinement_record_proposal(result,final,independent,contact_strategy,history)'+marker)
    sentinel=object();old=getattr(zone_skin_clearance,'refinement_finite_history',sentinel);zone_skin_clearance.refinement_finite_history=history
    name='<bounded original contacts during supported refinement>';linecache.cache[name]=(len(source),None,source.splitlines(True),name);exec(compile(source,name,'exec'),zone_skin_clearance.__dict__);original.__code__=zone_skin_clearance.repair.__code__;zone_skin_clearance.repair=original
    previous_proper_mask=zone_skin_clearance.proper_mask
    from contact_predicate_cache import ContactPredicateCache
    source_proven_proper_mask=ContactPredicateCache(previous_proper_mask,triangles,native_positions)
    history.properMaskCacheReport=source_proven_proper_mask.report
    zone_skin_clearance.proper_mask=source_proven_proper_mask
    def restore():
        original.__code__=previous;zone_skin_clearance.repair=original
        zone_skin_clearance.proper_mask=previous_proper_mask
        if old is sentinel:delattr(zone_skin_clearance,'refinement_finite_history')
        else:zone_skin_clearance.refinement_finite_history=old
        if proposal_output is not None:
            if old_recorder is proposal_sentinel:delattr(zone_skin_clearance,'refinement_record_proposal')
            else:zone_skin_clearance.refinement_record_proposal=old_recorder
    return history,restore
