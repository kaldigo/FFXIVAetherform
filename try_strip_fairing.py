"""Review 20/40 mm surface strips on the original neutral 2B refit."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_strip_fairing import strip_average,audit_normals
from garment_pipeline import export,read_analysis
from garment_analysis import digest
from reconstruct_gear_normals import GearNormalField
from reference_surface import unit
from render_garment_materials import material_frames,calibration
from compare_rebuilt_material_normals import MaterialSampler
from review_current_outfits import contacts
from try_field_smoothing import render


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh trial folder')
    folder.mkdir();root=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');run=root/'run'
    paths=[run/'reconstruction/normal-map-reference.npz',run/'deformation/mesh.npz',run/'analysis.json',root/'config.json']
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);base=np.load(paths[1]);analysis=read_analysis(paths[2]);cfg=json.loads(paths[3].read_text())
    t=s['triangles'];skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;faces=np.flatnonzero(skin);ids=np.unique(t[skin]);p=s['position'];q=base['position']
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    weight=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
    def accumulate(corners):
        out=np.zeros_like(p)
        for k in range(3):np.add.at(out,t[skin,k],corners[:,k]*weight[skin,None])
        out[ids]=unit(out[ids]);return out
    reference=accumulate(field.sample(np.repeat(s['sourceFace'][skin],3),s['sourceBarycentric'][skin].reshape(-1,3)).reshape(-1,3,3))
    def mapped(position):
        sampler=MaterialSampler(s,field,material_frames(position,t,s,field,signs)[0])
        return accumulate(sampler.sample(np.repeat(faces,3),np.tile(np.eye(3),(len(faces),1))).reshape(-1,3,3))
    before_normal=mapped(q);np.savez_compressed(folder/'normal-references.npz',sourceMapped=reference,beforeMapped=before_normal)
    code=folder/'code';code.mkdir()
    for name in ['garment_strip_fairing.py','try_strip_fairing.py','try_field_smoothing.py']:shutil.copy2(name,code/name)
    beforepairs=set(map(tuple,contacts(q,t,skin).tolist()));variants=[q];titles=['Before / original neutral refit'];reports={}
    for length in [20.,40.]:
        tick=time.perf_counter();name=f'length-{int(length)}';out=folder/name;out.mkdir()
        v,data,report=strip_average(p,q,t,skin,reference,before_normal,length=length)
        after_normal=mapped(v);after_detail=audit_normals(data,after_normal);before_detail=data['trialNormalDetail'];source_detail=data['sourceNormalDetail'];allowance=source_detail+np.deg2rad(.25)
        rms=lambda x:float(np.sqrt(np.mean(x*x))) if len(x) else 0.
        data['afterNormalDetail']=after_detail
        pairs=set(map(tuple,contacts(v,t,skin).tolist()));cross=lambda pos:np.cross(pos[t[:,1]]-pos[t[:,0]],pos[t[:,2]]-pos[t[:,0]])
        final={k:base[k] for k in base.files};final['position']=v
        report.update(seconds=time.perf_counter()-tick,newSkinClothContactPairs=len(pairs-beforepairs),skinClothContactPairs=len(pairs),newReversedTriangles=int((np.sum(cross(q)*cross(v),axis=1)<=0).sum()),
                      mappedStripExcessRmsBefore=rms(np.maximum(before_detail-allowance,0)),mappedStripExcessRmsAfter=rms(np.maximum(after_detail-allowance,0)),
                      mappedStripDetailRmsBefore=rms(before_detail),mappedStripDetailRmsAfter=rms(after_detail),
                      activeStripsWorsenedOverOneDegree=int((after_detail-before_detail>np.deg2rad(1)).sum()),
                      detectedCompressionRidgeMaximumMovementMm=float(data['movementMm'][data['sourceFeatureVertex']].max()) if data['sourceFeatureVertex'].any() else 0.,
                      payloadUnchanged={k:np.array_equal(final[k],base[k]) for k in base.files if k!='position'},adoptedAsDefault=False)
        export(out,final);np.savez_compressed(out/'strips.npz',**data);(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        reports[name]=report;variants.append(v);titles.append(f'After / {int(length)} mm strips');print(name,json.dumps(report),flush=True)
    render(folder,s,analysis,cfg,variants,titles)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for name in ['comparison-mapped.png','comparison-geometry.png']:
        image=Image.open(folder/name);draw=ImageDraw.Draw(image);draw.rectangle((0,1354,image.width,image.height),fill='#18202a')
        draw.text((12,1364),'Full strip lengths: 20 / 40 mm. Overlapping curve fits solved together. Broad shape resisted.',font=font,fill='white')
        draw.text((12,1398),'Garment joins and source compression ridges fixed. Original working mesh unchanged.',font=font,fill='white');image.save(folder/name)
    assert all(digest(p)==sha for p,sha in hashes.items())
    (folder/'report.json').write_text(json.dumps(dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},cases=reports,adoptedAsDefault=False),indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Surface strip trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>Original neutral refit / 20 mm / 40 mm strips</h1><p>Source and final normal maps included in the scalar smoothness test. Cubic own-surface strip fits overlap in one solve. Original meshes preserved.</p><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
