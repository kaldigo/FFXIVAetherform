"""Read-only paired-layer and binding ablation for the saved Etoile refit."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from diagnose_neutral_transfer import load,OUT
from compare_af_bases import closest_surface
from reconstruct_normal_map import geometric
from garment_analysis import digest
from garment_geometry import operator


def main():
    model='c0201e0694_top'
    folder,root,s,a,attachment,q,paths=load(model)
    binding_path=root/'bindings/bindings.npz';b=np.load(binding_path)
    paths['binding']=binding_path
    hashes={str(p):digest(p) for p in paths.values()}
    t=s['triangles'];p=q['neutral'];skin=np.asarray(a['skinFace'],int)
    prior=json.loads((OUT/model/'stage-report.json').read_text())
    faces=np.flatnonzero(np.isin(s['sourceFace'],prior['selectedNativeClothFaces']))
    bc=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3])
    R=b['bodyRotation'];offset=p-b['sourceAnchor'];rotated=np.einsum('nij,nj->ni',R,offset)
    variants=dict(neutral=p,currentInitial=q['body'],unsmoothedTarget=b['targetAnchor']+rotated,noOffsetRotation=b['effectiveTargetAnchor']+offset)
    report=dict(scope='All saved final-flagged source cloth faces outside original native contact-pair regions; seven samples per refined face. Ablations diagnose causes, not accepted fits.',variants={})
    saved={}
    for name,v in variants.items():
        points=np.einsum('ci,fij->fcj',bc,v[t[faces]]).reshape(-1,3)
        _,hit,sb=closest_surface(points,v[t[skin]])
        feet=np.einsum('ni,nij->nj',sb,v[t[skin[hit]]])
        gap=np.sum((points-feet)*geometric(v,t[skin])[hit],axis=1)
        depth=np.where(sb.min(1)>1e-6,np.maximum(-gap,0),0)
        worst=int(depth.argmax());saved[name]=(worst,hit,sb)
        report['variants'][name]=dict(maximumInteriorDepthMm=float(depth.max()),samplesBehindOver01Mm=int((depth>.1).sum()))
    worst,hit,sb=saved['currentInitial'];cf=int(faces[worst//len(bc)]);cb=bc[worst%len(bc)];sf=int(skin[hit[worst]]);skinb=sb[worst]
    def sample(v,face,bary):return bary@v[t[face]]
    pair={}
    fields=dict(position=p,sourceAnchor=b['sourceAnchor'],rawTargetAnchor=b['targetAnchor'],effectiveTargetAnchor=b['effectiveTargetAnchor'],anchorDisplacement=b['effectiveTargetAnchor']-b['sourceAnchor'],smoothingCorrection=b['effectiveTargetAnchor']-b['targetAnchor'],offsetRotation=rotated-offset,movement=q['body']-p)
    for name,v in fields.items():
        c=sample(v,cf,cb);k=sample(v,sf,skinb)
        pair[name]=dict(cloth=c.tolist(),skin=k.tolist(),clothMinusSkin=(c-k).tolist())
    cn=geometric(q['body'],t[[sf]])[0]
    sn=geometric(p,t[[sf]])[0]
    report['worstInitialPair']=dict(refinedClothFace=cf,refinedSkinFace=sf,nativeClothFace=int(s['sourceFace'][cf]),nativeSkinFace=int(s['sourceFace'][sf]),clothBary=cb.tolist(),skinBary=skinb.tolist(),clothVertexIds=t[cf].tolist(),skinVertexIds=t[sf].tolist(),clothUvBacked=b['uvBackedVertex'][t[cf]].tolist(),skinUvBacked=b['uvBackedVertex'][t[sf]].tolist(),sourcePairDistanceMm=float(np.linalg.norm(np.array(pair['position']['clothMinusSkin']))),sourcePairSignedGapMm=float(np.dot(pair['position']['clothMinusSkin'],sn)),targetPairSignedGapMm=float(np.dot(sample(q['body'],cf,cb)-sample(q['body'],sf,skinb),cn)),relativeMovementAlongTargetNormalMm=float(np.dot(np.array(pair['movement']['clothMinusSkin']),cn)),relativeSmoothingAlongTargetNormalMm=float(np.dot(np.array(pair['smoothingCorrection']['clothMinusSkin']),cn)),relativeOffsetRotationAlongTargetNormalMm=float(np.dot(np.array(pair['offsetRotation']['clothMinusSkin']),cn)),fields=pair)
    report['worstInitialPair']['clothVertexMovementMm']=np.linalg.norm(q['body'][t[cf]]-p[t[cf]],axis=1).tolist()
    report['worstInitialPair']['skinVertexMovementMm']=np.linalg.norm(q['body'][t[sf]]-p[t[sf]],axis=1).tolist()
    L,_=operator(p,t);_,labels=connected_components(L,directed=False)
    components={}
    for vertex in np.r_[t[cf],t[sf]]:
        label=int(labels[vertex])
        if label in components:continue
        ids=np.flatnonzero(labels==label)
        components[label]=dict(vertices=len(ids),uvBackedVertices=int(b['uvBackedVertex'][ids].sum()),containsWorstCloth=bool(np.any(labels[t[cf]]==label)),containsWorstSkin=bool(np.any(labels[t[sf]]==label)))
    report['smoothingGraphComponents']=components
    render(s,a,q,variants,folder,OUT/model)
    assert all(digest(Path(path))==sha for path,sha in hashes.items())
    report['inputHashes']=hashes
    out=OUT/model/'paired-layer-diagnosis.json';out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='inputHashes'},indent=2))


def render(s,a,q,variants,folder,out):
    from PIL import Image,ImageDraw,ImageFont
    from reconstruct_gear_normals import GearNormalField
    from render_garment_materials import calibration,material_frames
    from compare_rebuilt_material_normals import MaterialSampler
    from surface_diagnostics import raster
    from review_garment_batch import bounds_for
    t=s['triangles'];center=q['original'][t].mean(1)
    roi=np.all(center>=[85,1180,-100],axis=1)&np.all(center<=[265,1425,100],axis=1);ids=np.flatnonzero(roi)
    cfg=json.loads((folder/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    skin=np.zeros(len(t),bool);skin[a['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    selected=['neutral','currentInitial','unsmoothedTarget'];titles=['Neutral reconstruction','Current / smoothed transfer','Diagnostic / unsmoothed transfer']
    points=np.concatenate([variants[k][np.unique(t[roi])] for k in selected])
    image=Image.new('RGB',(1500,980),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for col,key in enumerate(selected):
        frames,_=material_frames(variants[key],t,s,field,signs);sampler=MaterialSampler(s,field,frames)
        for row,view in enumerate(['back','side']):
            bounds=bounds_for(points,view)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            def sample(f,bary):return sampler.sample(ids[f],bary)
            picture,_,_=raster(variants[key][t[roi]],view,bounds,(500,390),vertex_normals=frames[0][roi],normal_sampler=sample,face_colors=colors[roi],tight_bounds=True)
            image.paste(picture,(500*col,row*440+38));draw.text((500*col+8,row*440+8),view.title()+' / '+titles[col],font=font,fill='white')
    draw.text((12,888),'Full original normal maps, same source crop and cameras. Right column isolates binding smoothing only.',font=font,fill='white')
    draw.text((12,920),'Diagnostic ablation, not an accepted fit. Existing reconstruction and refit files are unchanged.',font=font,fill='white')
    image.save(out/'smoothing-ablation-mapped.png')


if __name__=='__main__':main()
