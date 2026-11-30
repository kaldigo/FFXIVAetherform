"""Separate paired-correspondence trial on original neutral 2B bindings."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import garment_pipeline as stages
import garment_transfer_clearance as clearance_module
from reconstruction_layers import fixed_join_clearance
from garment_correspondence_transition import transition
from garment_donor_evidence import collect as collect_donors,apply_to_binding
from donor_surface_lookup import DonorLookup
import build_hybrid_uv_map as hybrid
from compare_af_bases import region as body_region
from garment_geometry import body_rotations
from garment_analysis import digest
from garment_deformation import run as deform
from review_garment_batch import proposed_correction,bounds_for
from review_current_outfits import contacts
from diagnose_2b_initial_transfer import geometric_face_normals,edge_pairs
from diagnose_2b_anchor_boundary import replay_uv
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from surface_diagnostics import raster
from clean_reference import normals


def render(folder,s,analysis,cfg,variants,titles,prefix):
    t=s['triangles'];c=s['position'][t].mean(1);roi=(c[:,1]>790)&(c[:,1]<965)&(abs(c[:,0])<190)&(abs(c[:,2])<135);faceids=np.flatnonzero(roi)
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);points=np.concatenate([v[np.unique(t[roi])] for v in variants])
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);samplers=[MaterialSampler(s,field,material_frames(v,t,s,field,signs)[0]) for v in variants];geon=[normals(v,t)[t] for v in variants]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for mapped in [True,False]:
        image=Image.new('RGB',(500*len(variants),1440),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['front','back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,v in enumerate(variants):
                def sample(f,bary):return samplers[col].sample(faceids[f],bary)
                layer,_,_=raster(v[t[roi]],view,bounds,(500,390),vertex_normals=geon[col][roi],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True)
                image.paste(layer,(col*500,row*440+38));draw.text((col*500+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
        draw.text((12,1328),'Original normal maps ON, unchanged source UV sampling.' if mapped else 'Maps OFF; fresh geometric smooth normals.',font=font,fill='white')
        draw.text((12,1362),'Trusted UV-backed source/target anchors and rotations fixed. Existing meshes unchanged.',font=font,fill='white')
        draw.text((12,1396),'Separate correspondence trial; no post-transfer surface smoothing added.',font=font,fill='white')
        image.save(folder/(prefix+('-mapped.png' if mapped else '-geometry.png')))


def run(output,mode='direct-donor'):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh trial directory')
    folder.mkdir();base=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');root=base/'run';cfg=json.loads((base/'config.json').read_text())
    paths=[root/'reconstruction/normal-map-reference.npz',root/'bindings/bindings.npz',root/'analysis.json',root/'refit/attachments.npz',root/'deformation/mesh.npz',Path(cfg['bodyAtlas']),Path('outputs/fixed-corner-wrap-v1/mapping.npz'),base/'config.json',Path('outputs/donor-lookup-v1/boundary-donors.npz'),Path('outputs/uv-boundary-alignment-v1/registered-donors.npz'),Path('outputs/constrained-donor-map-v5/report.json')]
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);b=np.load(paths[1]);analysis=stages.read_analysis(paths[2]);atlas=np.load(paths[5]);mapping=np.load(paths[6]);t=s['triangles'];p=s['position'];trusted=b['uvBackedVertex'].astype(bool)
    code=folder/'code';code.mkdir()
    for name in ['garment_correspondence_transition.py','garment_donor_evidence.py','try_correspondence_transition.py','donor_surface_lookup.py','garment_binding.py','garment_geometry.py','garment_pipeline.py','garment_transfer_clearance.py','garment_deformation.py','diagnose_2b_anchor_boundary.py']:shutil.copy2(name,code/name)
    lookup,conflict=replay_uv(s,analysis,b,atlas,cfg['skinUvConvention'])
    atlas_position=np.einsum('ni,nij->nj',b['bodyBary'],atlas['targetPosition'][atlas['bodyTriangles'][b['bodyFace']]])
    labels=np.full(len(p),'',dtype='<U40');slots=atlas['bodyRegion'][b['bodyFace']]
    for slot in np.unique(slots):labels[slots==slot]=body_region(atlas_position[slots==slot],str(slot))
    priority=json.loads(paths[10].read_text())['regionalPriority']
    donor=collect_donors(s,b,atlas,lookup,DonorLookup(np.load(hybrid.VF)),priority,labels)
    np.savez_compressed(folder/'donor-source-evidence.npz',**donor)
    print('DONOR SOURCE EVIDENCE',json.dumps(dict(vertices=int(donor['known'].sum()),markedVertex1441=dict(found=bool(donor['known'][1441]),owner=str(donor['owner'][1441]),sourcePoint=donor['sourcePoint'][1441].tolist()))),flush=True)
    start=time.perf_counter()
    if mode=='direct-donor':new,data,meta=apply_to_binding(s,b,atlas,analysis,donor)
    else:new,data,meta=transition(s,b,atlas,analysis,mapping,lookup,donor_evidence=donor)
    meta['seconds']=time.perf_counter()-start
    original_initial=np.load(paths[3])['initialBodyRotationPosition'];new_initial=new['effectiveTargetAnchor']+np.einsum('nij,nj->ni',new['bodyRotation'],p-new['sourceAnchor'])
    np.savez_compressed(folder/'transition.npz',**data);np.savez_compressed(folder/'candidate-bindings.npz',**new)
    payload={k:s[k] for k in ['triangles','uv','weights','boneNames','group','sourceFace','sourceBarycentric']}
    for name,position in [('old-initial',original_initial),('new-initial',new_initial)]:stages.export(folder/name,dict(payload,position=position))
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;edge,pairs=edge_pairs(t,skin);center=p[t[[1713,1927]]].mean((0,1));local=pairs[np.linalg.norm(p[edge].mean(1)-center,axis=1)<25]
    def metrics(v,comparison):
        n=geometric_face_normals(v,t);angles=np.degrees(np.arccos(np.clip(np.sum(n[local[:,0]]*n[local[:,1]],axis=1),-1,1)));marked=np.degrees(np.arccos(np.clip(n[1713]@n[1927],-1,1)))
        cross=lambda x:np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
        return dict(markedEdgeTurnDegrees=float(marked),localP95TurnDegrees=float(np.percentile(angles,95)),newReversedAgainstComparison=int((np.sum(cross(v)*cross(comparison),axis=1)<=0).sum()),skinClothContactPairs=len(contacts(v,t,skin)))
    report=dict(inputHashes=hashes,codeHashes={x.name:digest(x) for x in code.iterdir()},transition=meta,initial=dict(old=metrics(original_initial,original_initial),candidate=metrics(new_initial,original_initial)),stages={},adoptedAsDefault=False)
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('INITIAL',json.dumps(report['transition']),json.dumps(report['initial']),flush=True)
    old_final=np.load(paths[4])['position'];finals={}
    for name,binding_path in [('control',paths[1]),('candidate',folder/'candidate-bindings.npz')]:
        out=folder/name;out.mkdir();guard=stages.safe_correction;clearance_guard=clearance_module.enforce
        def trial_clearance(source,triangles,candidate,w,direction,fixed,**kwargs):
            adjusted,compatibility=fixed_join_clearance(w,candidate,triangles,fixed,kwargs.get('tolerance',1e-4))
            result,details=clearance_guard(source,triangles,candidate,adjusted,direction,fixed,**kwargs)
            details['trialFixedJoinCompatibility']=compatibility
            return result,details
        try:
            # Same bounded shape-preview correction used by the original ten
            # garment review; retain clearance enforcement and audit outputs.
            stages.safe_correction=proposed_correction
            clearance_module.enforce=trial_clearance
            stages.refit(paths[0],binding_path,paths[2],out/'refit',binding_path)
            stages.postprocess(out/'refit/mesh.npz',paths[0],out/'refit/attachments.npz',paths[2],out/'postprocess')
            deform(paths[0],out/'postprocess/mesh.npz',out/'refit/attachments.npz',paths[2],cfg['constructionAnalysis'],out/'deformation')
            mesh=np.load(out/'deformation/mesh.npz');v=mesh['position'];finals[name]=v;details=metrics(v,old_final)
            expected=original_initial if name=='control' else new_initial
            details['trustedPositionMaximumChangeFromInitialMm']=float(np.linalg.norm(v[trusted]-expected[trusted],axis=1).max())
            details['maximumChangeFromSavedWorkingMeshMm']=float(np.linalg.norm(v-old_final,axis=1).max())
            details['payloadUnchanged']={k:np.array_equal(mesh[k],np.load(paths[4])[k]) for k in ['triangles','weights','boneNames','group','sourceFace','sourceBarycentric']}
            report['stages'][name]=details
        except (ValueError,AssertionError) as error:
            report['stages'][name]=dict(stopped=True,error=str(error));print(name,'STOPPED',str(error),flush=True)
        finally:
            stages.safe_correction=guard;clearance_module.enforce=clearance_guard
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    render(folder,s,analysis,cfg,[p,original_initial,new_initial],['Source reconstruction','Old initial transfer','Paired correspondence'],'initial-comparison')
    if 'candidate' in finals:
        variants=[old_final,finals.get('control',old_final),finals['candidate']];titles=['Saved working refit','Current pipeline control','New correspondence refit']
        render(folder,s,analysis,cfg,variants,titles,'full-comparison')
    assert all(digest(p)==sha for p,sha in hashes.items());report['existingInputHashesVerifiedUnchanged']=True
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Paired correspondence trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>2B consistent correspondence trial</h1><p>Trusted UV-backed bindings fixed; original meshes unchanged. Source, target and rotations follow continued body addresses. Confidence-aware hints remain soft. See report for any stopped downstream stage.</p><a href="report.json">Measurements</a><img src="initial-comparison-mapped.png"><img src="initial-comparison-geometry.png">'+('<img src="full-comparison-mapped.png"><img src="full-comparison-geometry.png">' if 'candidate' in finals else ''),encoding='utf-8')
    print(json.dumps(report['stages'],indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--mode',choices=['direct-donor','continued'],default='direct-donor');args=parser.parse_args();run(args.output,args.mode)
