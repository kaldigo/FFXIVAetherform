"""Render a rejected current layer proposal without presenting it as a refit."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from review_garment_batch import bounds_for
from surface_diagnostics import raster
from reference_surface import areas
from mesh_crossings import crossing_pairs


def audit_orientation(root,flat,before,proposed,t):
    root=Path(root);cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    f=cross(flat);old=cross(before);new=cross(proposed);flag=np.sum(old*new,axis=1)<=0;old_bad=np.sum(f*old,axis=1)<=0;new_bad=np.sum(f*new,axis=1)<=0
    record=dict(flaggedComparedWithIncoming=int(flag.sum()),flaggedOldAlreadyOpposedToNative=int((flag&old_bad).sum()),flaggedNewOpposedToNative=int((flag&new_bad).sum()),flaggedOldOpposedToNativeThenCorrected=int((flag&old_bad&~new_bad).sum()),flaggedBothAlignedToNative=int((flag&~old_bad&~new_bad).sum()),newNativeOrientationFlags=int((new_bad&~old_bad).sum()))
    (root/'orientation-reference-audit.json').write_text(json.dumps(record,indent=2)+'\n')
    ids=np.flatnonzero(flag);sets={};arrays={}
    for label,v in [('original',flat),('incoming',before),('proposed',proposed)]:
        hit=crossing_pairs(v[t[ids]],v[t]);pairs=np.c_[ids[hit[:,0]],hit[:,1]];shared=np.any(t[pairs[:,0],:,None]==t[pairs[:,1],None,:],axis=(1,2));pairs=np.unique(np.sort(pairs[~shared],axis=1),axis=0);sets[label]=set(map(tuple,pairs.tolist()));arrays[label+'Pairs']=pairs
    report=dict(scope='52 relative-orientation flags against complete mesh, shared-vertex neighbors excluded; contacting/coplanar pairs included. No new crossing here does not certify the whole garment.',flaggedFaces=ids.tolist(),originalPairs=sorted(sets['original']),incomingPairs=sorted(sets['incoming']),proposedPairs=sorted(sets['proposed']),newVsIncoming=sorted(sets['proposed']-sets['incoming']),newVsOriginal=sorted(sets['proposed']-sets['original']),newNativeOrientationFlags=int((new_bad&~old_bad).sum()))
    (root/'flagged-triangle-intersection-audit.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(root/'flagged-triangle-intersection-audit.npz',**arrays)
    return record,report


def run(folder):
    folder=Path(folder);root=folder/'run';manifest=json.loads((root/'run.json').read_text());base=Path(manifest['case']['base']);config=json.loads((folder/'config.json').read_text())
    old=np.load(base/'reconstruction/normal-map-reference.npz');d=np.load(root/'reconstruction/coupling.npz');flat=np.load(root/'prepared/control.npz')['position'];t=old['triangles'];q=d['before']+d['displacement'];a=json.loads((root/'analysis.json').read_text());skin=np.zeros(len(t),bool);skin[np.array(a['skinFace'],int)]=True
    cross=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    bad=np.sum(cross(q)*cross(d['before']),axis=1)<=0
    audit_orientation(root,flat,d['before'],q,t)
    field=GearNormalField(old,config['snapshot'],config['assets']);colors=np.where(skin[:,None],[111,173,195],[220,180,115]);flags=colors.copy();flags[bad]=[255,65,85]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(1500,1200),'#18202a');draw=ImageDraw.Draw(image);points=np.r_[flat,q];parent=old['sourceFace'];bary=old['sourceBarycentric']
    def sampler(ids,bc):return field.sample(parent[ids],np.einsum('ni,nij->nj',bc,bary[ids]))
    for row,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        for col,(title,v,c) in enumerate([('Original + normal map',flat,colors),('LATEST proposal — REJECTED',q,colors),('Reversal flags in red',q,flags)]):
            layer,_,_=raster(v[t],view,bounds,(500,340),vertex_normals=None if col==0 else normals(v,t)[t],normal_sampler=sampler if col==0 else None,face_colors=c,tight_bounds=True);image.paste(layer,(col*500,50+row*375));draw.text((col*500+8,20+row*375),view.title()+' / '+title,font=font,fill='white')
    draw.text((10,1155),'Current reconstruction failed its geometry guard. Refit was not run. No baseline image is substituted.',font=font,fill='white');image.save(folder/'rejected-current-reconstruction.png')
    records=[]
    for mesh in np.unique(old['sourceMesh'][parent[bad]]):
        ids=np.flatnonzero(bad&(old['sourceMesh'][parent]==mesh));patch=flat[t[ids]]
        records.append(dict(sourceMesh=int(mesh),triangles=len(ids),skinTriangles=int(skin[ids].sum()),sourceFaces=np.unique(parent[ids]).tolist(),sourceBoundsMm=[patch.min((0,1)).tolist(),patch.max((0,1)).tolist()],sourceCentresMm=patch.mean(1).tolist()))
    report=dict(status='Rejected current reconstruction; no current refit',reversalTriangles=int(bad.sum()),skinReversals=int((skin&bad).sum()),clothReversals=int((~skin&bad).sum()),beforeAreaMm2=float(areas(d['before'][t[bad]]).sum()),afterAreaMm2=float(areas(q[t[bad]]).sum()),regions=records,inputHashes={str(p):digest(p) for p in [root/'reconstruction/coupling.npz',base/'reconstruction/normal-map-reference.npz',root/'prepared/control.npz']})
    (root/'rejected-geometry-review.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(root/'rejected-failure-locations.npz',reversedFace=np.flatnonzero(bad),proposedPosition=q)
    print(json.dumps({k:report[k] for k in ['reversalTriangles','skinReversals','clothReversals','beforeAreaMm2','afterAreaMm2']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');a=p.parse_args();run(a.folder)
