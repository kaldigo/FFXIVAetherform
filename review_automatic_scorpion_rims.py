"""Matched normal-map comparison and audit of automatically detected rims."""
import json,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from diagnose_scorpion_reconstruction import BASE,load_stages
from compare_rebuilt_material_normals import MaterialSampler,rebuilt_frames
from reconstruct_gear_normals import GearNormalField
from clean_reference import normals
from reference_surface import unit,areas
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from review_scorpion_reconstructed_rim import local_crossings


def run(root):
    out=Path(root)/'c0201e6063_top';s,p,_=load_stages(BASE);new=np.load(out/'reconstruction/normal-map-reference.npz')['position'];t=s['triangles'];old=p['separated'];flat=p['linear'];line=np.load('outputs/scorpion-rim-diagnosis-v1/rim-lineage.npz');rim=line['refinedArcVertex'];manual=np.load('outputs/scorpion-reconstructed-rim-v1/reconstruction/normal-map-reference.npz')['position'];reg=np.load('outputs/scorpion-reconstruction-stages-v1/source-analysis.npz')['sourceRegion']
    movement=np.linalg.norm(new-old,axis=1);changed=np.flatnonzero((movement[t]>1e-6).any(1));pairs,proper=local_crossings(new,t,changed);_,previous=local_crossings(old,t,changed)
    report=dict(manualAcceptedUpperRimReplayMaximumMm=float(np.linalg.norm(new[rim]-manual[rim],axis=1).max()),maximumMovementMm=float(movement.max()),minimumAreaMm2=float(areas(new[t]).min()),changedFaces=len(changed),properCrossingPairsBefore=len(previous),properCrossingPairsAfter=len(proper),newProperCrossings=sorted(set(map(tuple,proper.tolist()))-set(map(tuple,previous.tolist()))))
    (out/'shape-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);mat=s['sourceMaterial'][s['sourceFace']];signs={int(k):v['axisSigns'] for k,v in json.loads(Path('outputs/scorpion-material-normal-check-v1/report.json').read_text())['sourceFrameCalibration'].items()};samplers=[None,MaterialSampler(s,field,rebuilt_frames(old,t,s['uv'],mat,signs)),MaterialSampler(s,field,rebuilt_frames(new,t,s['uv'],mat,signs))]
    region=flat[t[reg==6]];lo=region.min((0,1))-15;hi=region.max((0,1))+15;selected=np.all(flat[t].max(1)>=lo,axis=1)&np.all(flat[t].min(1)<=hi,axis=1);ids=np.flatnonzero(selected);points=np.r_[flat[np.unique(t[selected])],old[np.unique(t[selected])],new[np.unique(t[selected])]];a=json.loads((BASE/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[np.asarray(a['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(1560,950),'#18202a');draw=ImageDraw.Draw(image)
    for row,view in enumerate(['side','front']):
        bounds=bounds_for(points,view)
        for col,(title,q) in enumerate([('Original + normal map',flat),('Previous reconstruction',old),('Detected rims / reconstruction',new)]):
            def sample(face,bc):
                f=ids[face]
                if col:return samplers[col].sample(f,bc)
                return field.sample(s['sourceFace'][f],np.einsum('ni,nij->nj',bc,s['sourceBarycentric'][f]))
            layer,_,_=raster(q[t[selected]],view,bounds,(520,390),vertex_normals=normals(q,t)[t[selected]],normal_sampler=sample,face_colors=colors[selected],tight_bounds=True);image.paste(layer,(col*520,row*440+38));draw.text((col*520+8,row*440+7),view.title()+' / '+title,font=font,fill='white')
    draw.text((12,890),'Free rims detected from garment construction. Actual normal map guides position patches before integration.',font=font,fill='white');draw.text((12,922),'Same source texture and strength in all columns; same camera and light. No post-process rim smoothing.',font=font,fill='white');image.save(out/'automatic-rim-comparison.png');print(json.dumps({**{k:v for k,v in report.items() if k!='newProperCrossings'},'newProperCrossingPairCount':len(report['newProperCrossings'])},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);a=p.parse_args();run(a.root)
