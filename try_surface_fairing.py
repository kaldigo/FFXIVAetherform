"""Separate final-surface fairing with source normal smoothness budgets."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from garment_surface_fairing import fair
from garment_pipeline import export,read_analysis
from garment_analysis import digest
from reconstruct_gear_normals import GearNormalField
from reference_surface import unit
from review_current_outfits import contacts
from try_field_smoothing import render


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh output directory')
    folder.mkdir();root=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');run=root/'run'
    paths=[run/'reconstruction/normal-map-reference.npz',run/'deformation/mesh.npz',run/'analysis.json',root/'config.json']
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);baseline=np.load(paths[1]);a=read_analysis(paths[2]);cfg=json.loads(paths[3].read_text())
    p=s['position'];q=baseline['position'];t=s['triangles'];skin=np.zeros(len(t),bool);skin[a['skinFace']]=True
    field=GearNormalField(s,cfg['snapshot'],cfg['assets'])
    corners=field.sample(np.repeat(s['sourceFace'],3),s['sourceBarycentric'].reshape(-1,3)).reshape(-1,3,3)
    reference=np.zeros_like(p);weights=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
    for k in range(3):np.add.at(reference,t[skin,k],corners[skin,k]*weights[skin,None])
    skin_vertices=np.unique(t[skin]);reference[skin_vertices]=unit(reference[skin_vertices]);np.savez_compressed(folder/'source-normal-reference.npz',normal=reference)
    code=folder/'code';code.mkdir()
    for name in ['garment_surface_fairing.py','try_surface_fairing.py','try_field_smoothing.py']:shutil.copy2(name,code/name)
    oldpairs=set(map(tuple,contacts(q,t,skin).tolist()));variants=[q];titles=['Before / original neutral refit'];reports={}
    for fidelity in [4.,8.]:
        tick=time.perf_counter();name=f'average-{int(fidelity)}';out=folder/name;out.mkdir()
        v,data,report=fair(p,q,t,skin,reference,fidelity=fidelity)
        pairs=set(map(tuple,contacts(v,t,skin).tolist()));cross=lambda x:np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]])
        report.update(seconds=time.perf_counter()-tick,newSkinClothContactPairs=len(pairs-oldpairs),skinClothContactPairs=len(pairs),
                      newReversedTriangles=int((np.sum(cross(v)*cross(q),axis=1)<=0).sum()),adoptedAsDefault=False)
        final={k:baseline[k] for k in baseline.files};final['position']=v;report['payloadUnchanged']={k:np.array_equal(final[k],baseline[k]) for k in baseline.files if k!='position'}
        export(out,final);np.savez_compressed(out/'fairing.npz',**data);(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        reports[name]=report;variants.append(v);titles.append('Surface averaging / '+('gentle' if fidelity==4 else 'stronger'))
        print(name,json.dumps(report),flush=True)
    render(folder,s,a,cfg,variants,titles)
    # Replace the displacement-filter caption inherited from the common renderer.
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20)
    for name in ['comparison-mapped.png','comparison-geometry.png']:
        image=Image.open(folder/name);draw=ImageDraw.Draw(image);draw.rectangle((0,1354,image.width,image.height),fill='#18202a')
        draw.text((12,1364),'Source normal map supplies smoothness magnitude only; no target normal direction transferred.',font=font,fill='white')
        draw.text((12,1398),'Broad shape resisted; clothing/open/material edges exact. Existing meshes unchanged.',font=font,fill='white');image.save(folder/name)
    assert all(digest(p)==sha for p,sha in hashes.items())
    (folder/'report.json').write_text(json.dumps(dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},cases=reports,adoptedAsDefault=False),indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>Surface smoothness budget trial</title><style>body{background:#18202a;color:white;font:18px system-ui}img{width:100%}</style><h1>2B surface smoothness budget</h1><p>Original neutral refit, gentle averaging, stronger averaging. Actual source normal-mapped normals supply smoothness magnitude, not target shape or directions. Broad shape and fixed interfaces protected. Separate candidates.</p><img src="comparison-mapped.png"><img src="comparison-geometry.png">',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
