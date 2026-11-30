"""Compare common-body transfer fields through the current shared refit stages."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import garment_pipeline as stages
from garment_body_field import bindings
from garment_analysis import digest
from garment_deformation import run as deform
from review_garment_batch import proposed_correction,bounds_for
from review_current_outfits import contacts
from render_garment_materials import calibration,material_frames
from reconstruct_gear_normals import GearNormalField
from compare_rebuilt_material_normals import MaterialSampler
from clean_reference import normals
from surface_diagnostics import raster
from garment_transfer_clearance import unpack
from reconstruction_layers import gaps


def run(model,output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a new trial folder')
    folder.mkdir();base=Path('outputs/ten-neutral-mapped-v1')/model;root=base/'run'
    cfg=json.loads((base/'config.json').read_text());paths=[root/'reconstruction/normal-map-reference.npz',root/'bindings/bindings.npz',root/'analysis.json',root/'deformation/mesh.npz',Path(cfg['bodyAtlas'])]
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);b=np.load(paths[1]);a=stages.read_analysis(paths[2]);atlas=np.load(paths[4]);previous=np.load(paths[3]);t=s['triangles']
    code=folder/'code';code.mkdir()
    for name in ['garment_body_field.py','garment_pipeline.py','garment_transfer_clearance.py','garment_deformation.py','try_body_field.py']:shutil.copy2(name,code/name)
    reports={};meshes={};skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    for mode in ['control','consistent-pn','mls']:
        tick=time.perf_counter();out=folder/mode;out.mkdir()
        if mode=='control':new={k:b[k] for k in b.files};meta=dict(mode='control')
        else:new,meta=bindings(s,b,atlas,mode=mode)
        np.savez_compressed(out/'bindings.npz',**new)
        (out/'field-report.json').write_text(json.dumps(meta,indent=2)+'\n')
        guard=stages.safe_correction
        try:
            stages.safe_correction=proposed_correction
            stages.refit(paths[0],out/'bindings.npz',paths[2],out/'refit',out/'bindings.npz')
            stages.postprocess(out/'refit/mesh.npz',paths[0],out/'refit/attachments.npz',paths[2],out/'postprocess')
            deform(paths[0],out/'postprocess/mesh.npz',out/'refit/attachments.npz',paths[2],cfg['constructionAnalysis'],out/'deformation')
        finally:stages.safe_correction=guard
        final=np.load(out/'deformation/mesh.npz');meshes[mode]=final['position']
        attachment=np.load(out/'refit/attachments.npz');w,_,_=unpack(attachment)
        uv=new['uvBackedVertex'].astype(bool);cross=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        paired=contacts(final['position'],t,skin)
        report=dict(field=meta,seconds=time.perf_counter()-tick,skinClothContactPairs=len(paired),maximumClearanceDeficitMm=float(max(0,(w['sourceGapMm']-gaps(final['position'],t,w)).max())),uvTargetsLockedAfterEvaluationMaximumDriftMm=float(np.linalg.norm(final['position'][uv]-attachment['constrainedBodyRotationPosition'][uv],axis=1).max()),payloadUnchanged={k:np.array_equal(final[k],previous[k]) for k in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric']},newReversedAgainstPrevious=int((np.sum(cross(final['position'])*cross(previous['position']),axis=1)<=0).sum()),maximumChangeAgainstPreviousMm=float(np.linalg.norm(final['position']-previous['position'],axis=1).max()),p95ChangeAgainstPreviousMm=float(np.percentile(np.linalg.norm(final['position']-previous['position'],axis=1),95)))
        reports[mode]=report;(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(mode,json.dumps(report),flush=True)
    render(folder,s,a,cfg,previous['position'],meshes)
    assert all(digest(Path(p))==sha for p,sha in hashes.items())
    report=dict(model=model,inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},cases=reports,oldInputsHashVerifiedUnchanged=True,adoptedAsDefault=False)
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Common body field trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}a{color:skyblue}</style><h1>Common body deformation field</h1><p>All candidates use current clearance constraints, cleanup and support routing. UV addresses are unchanged; corrected targets become hard pins after field evaluation. Same source gear offsets and rotations; original normal maps unchanged.</p><a href="report.json">Measurements</a><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')


def render(folder,s,a,cfg,previous,meshes):
    t=s['triangles'];center=s['position'][t].mean(1)
    # Review crop only. The field and solver never see this box.
    roi=(center[:,1]>790)&(center[:,1]<965)&(abs(center[:,0])<190)&(abs(center[:,2])<135);ids=np.flatnonzero(roi)
    variants=[previous,meshes['control'],meshes['consistent-pn'],meshes['mls']]
    titles=['Saved result','Current pipeline control','Consistent source / PN','Common body / guided MLS']
    points=np.concatenate([v[np.unique(t[roi])] for v in variants]);skin=np.zeros(len(t),bool);skin[a['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);frames=[material_frames(v,t,s,field,signs)[0] for v in variants];samplers=[MaterialSampler(s,field,f) for f in frames];geon=[normals(v,t)[t] for v in variants];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for mapped in [True,False]:
        image=Image.new('RGB',(2000,1000),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,v in enumerate(variants):
                def sample(f,bary):return samplers[col].sample(ids[f],bary)
                layer,_,_=raster(v[t[roi]],view,bounds,(500,390),vertex_normals=geon[col][roi],normal_sampler=sample if mapped else None,face_colors=colors[roi],tight_bounds=True)
                image.paste(layer,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
        draw.text((12,888),'Original normal maps ON, unchanged strengths.' if mapped else 'Normal maps OFF; fresh geometric smooth normals.',font=font,fill='white')
        draw.text((12,922),'Field neighbourhoods use body topology, not garment identity. No garment offsets are smoothed; targets lock after evaluation.',font=font,fill='white')
        draw.text((12,956),'Separate trials; saved bodies, geometry, bindings, UV correspondences and normal maps remain intact.',font=font,fill='white')
        image.save(folder/('comparison-mapped.png' if mapped else 'comparison-geometry.png'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',default='c0201e0649_dwn');parser.add_argument('--output',required=True);args=parser.parse_args();run(args.model,args.output)
