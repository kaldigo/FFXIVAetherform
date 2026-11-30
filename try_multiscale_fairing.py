"""Review iterative multiscale smoothness on the original neutral 2B refit."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_multiscale_fairing import average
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
    t=s['triangles'];skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;faces=np.flatnonzero(skin);ids=np.unique(t[skin]);p=s['flatPosition'];q=base['position']
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field)
    weights=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
    def accumulate(corners):
        out=np.zeros_like(p)
        for k in range(3):np.add.at(out,t[skin,k],corners[:,k]*weights[skin,None])
        out[ids]=unit(out[ids]);return out
    source_corners=field.sample(np.repeat(s['sourceFace'][skin],3),s['sourceBarycentric'][skin].reshape(-1,3)).reshape(-1,3,3)
    reference=accumulate(source_corners)
    def mapped(position):
        sampler=MaterialSampler(s,field,material_frames(position,t,s,field,signs)[0])
        values=sampler.sample(np.repeat(faces,3),np.tile(np.eye(3),(len(faces),1))).reshape(-1,3,3)
        return accumulate(values)
    code=folder/'code';code.mkdir()
    for name in ['garment_multiscale_fairing.py','try_multiscale_fairing.py','try_field_smoothing.py']:shutil.copy2(name,code/name)
    start=time.perf_counter();v,data,report=average(p,q,t,skin,reference,mapped)
    beforepairs=set(map(tuple,contacts(q,t,skin).tolist()));afterpairs=set(map(tuple,contacts(v,t,skin).tolist()))
    cross=lambda pos:np.cross(pos[t[:,1]]-pos[t[:,0]],pos[t[:,2]]-pos[t[:,0]])
    final={k:base[k] for k in base.files};final['position']=v
    report.update(seconds=time.perf_counter()-start,newSkinClothContactPairs=len(afterpairs-beforepairs),skinClothContactPairs=len(afterpairs),newReversedTriangles=int((np.sum(cross(q)*cross(v),axis=1)<=0).sum()),
                  payloadUnchanged={k:np.array_equal(final[k],base[k]) for k in base.files if k!='position'},adoptedAsDefault=False)
    export(folder/'candidate',final);np.savez_compressed(folder/'candidate/fairing.npz',**data);np.savez_compressed(folder/'source-normal-reference.npz',normal=reference)
    (folder/'candidate/report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    render(folder,s,analysis,cfg,[q,v],['Before / original neutral refit','After / multiscale averaging'])
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for name in ['comparison-mapped.png','comparison-geometry.png']:
        image=Image.open(folder/name);draw=ImageDraw.Draw(image);draw.rectangle((0,1354,image.width,image.height),fill='#18202a')
        draw.text((12,1364),'Mapped-normal smoothness budget; broad trends removed at 16, 28 and 44 mm.',font=font,fill='white')
        draw.text((12,1398),'Own-surface averaging. Fixed clothing edges. Original working mesh unchanged.',font=font,fill='white');image.save(folder/name)
    assert all(digest(p)==sha for p,sha in hashes.items())
    (folder/'report.json').write_text(json.dumps(dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},result=report,adoptedAsDefault=False),indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Multiscale fairing trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>Original neutral refit / iterative surface averaging</h1><p>Source and final normal maps included in the smoothness measurements. Detrended normal variation at three scales provides magnitude budgets only. Original meshes preserved.</p><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
