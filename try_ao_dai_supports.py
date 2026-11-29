"""Isolated Ao Dai rear-panel trial using historical source operations."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from garment_pipeline import stats
from supported_panel_guide import guide
from reference_surface import areas,write_obj
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for

BASE=Path('outputs/ten-piece-generic-v2/c0201e6043_top/run')
ANALYSIS=Path('outputs/ao-dai-support-analysis-v2')
OUT=Path('outputs/ao-dai-supported-skirt-v1')


def render(source,old,new,t,domain,move):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);palette=np.full((len(t),3),[220,180,115]);selection=np.unique(t[domain]);height=1450
    im=Image.new('RGB',(1800,height),'#18202a');draw=ImageDraw.Draw(im)
    common=np.r_[source,old,new];rows=[('back',bounds_for(common,'back'),'Full rear',430),('back',(-290,290,450,1080),'Rear panel close-up',430),('side',bounds_for(common,'side'),'Side',430)];y=0
    for view,bounds,label,h in rows:
        for col,(title,v) in enumerate([('Reconstructed vanilla',source),('Current AF',old),('Support-driven rear',new)]):
            layer,_,_=raster(v[t],view,bounds,(600,h),vertex_normals=normals(v,t)[t],face_colors=palette,tight_bounds=True);im.paste(layer,(600*col,y+35));draw.text((600*col+10,y+7),label+' / '+title,font=font,fill='white')
        y+=h+35
    draw.text((12,1405),'Waist, skin and all vertices outside the selected rear domains remain exactly fixed.',font=font,fill='white');im.save(OUT/'rear-support-comparison.png')
    im=Image.new('RGB',(1200,1020),'#18202a');draw=ImageDraw.Draw(im)
    support=np.zeros(len(move),bool);support[selection]=True;colors=palette.copy();colors[domain]=[111,173,195]
    scale=float(np.ceil(move.max()/10)*10)
    for col,(label,view,bounds) in enumerate([('Rear','back',bounds_for(common,'back')),('Side','side',bounds_for(common,'side'))]):
        layer,face,bc=raster(new[t],view,bounds,(600,920),vertex_normals=normals(new,t)[t],face_colors=colors,tight_bounds=True);pixels=np.array(layer);valid=face>=0;u=np.clip(np.sum(bc[valid]*move[t[face[valid]]],axis=1)/scale,0,1);pixels[valid]=np.c_[40+215*u,80+100*(1-u),220*(1-u)+30*u].astype(np.uint8);im.paste(Image.fromarray(pixels),(600*col,40));draw.text((600*col+10,8),label+' movement: blue 0 / red '+str(int(scale))+' mm',font=font,fill='white')
    draw.text((12,980),'Position difference from the current AF result; unlit displacement colors.',font=font,fill='white');im.save(OUT/'movement-map.png')


def run(orientation='footprint'):
    if OUT.exists():raise ValueError('Use a new trial folder')
    OUT.mkdir(parents=True);paths=[BASE/'reconstruction/normal-map-reference.npz',BASE/'postprocess/mesh.npz',BASE/'refit/attachments.npz',BASE/'analysis.json',ANALYSIS/'analysis.npz',ANALYSIS/'transfer-report.json'];hashes={str(p):digest(p) for p in paths}
    s=np.load(paths[0]);g=dict(np.load(paths[1]));attachments=np.load(paths[2]);analysis=np.load(paths[4]);report=json.loads(paths[5].read_text());t=g['triangles'];p=s['position'];old=g['position'];parts=report['supportedComponents']
    # Per-outfit selection of the two large posterior supported sheets,
    # recorded explicitly. Their boundaries, not a waist-height cutoff,
    # define the fixed support interface.
    rear=[x for x in parts if x['centroid'][2]<0 and x['areaMm2']>.5*parts[0]['areaMm2']];labels=[x['label'] for x in rear]
    if len(labels)!=2:raise ValueError('Review posterior supported domains before continuing')
    domain=analysis['supportedFace']&np.isin(analysis['panelComponent'],labels);active=np.zeros(len(p),bool);active[np.unique(t[domain])]=True;outside=np.zeros(len(p),bool);outside[np.unique(t[~domain])]=True
    fixed=outside|attachments['uvBackedVertex'];body=np.zeros(len(p),bool);body[np.unique(t[(analysis['operations']&(1|2|32))!=0])]=True;fixed|=body
    new,meta=guide(p,t,old,domain,fixed,orientation_rotation=np.eye(3) if orientation=='bind-pose' else None);move=np.linalg.norm(new-old,axis=1);g['position']=new
    np.savez_compressed(OUT/'mesh.npz',**g);np.savez_compressed(OUT/'guide.npz',before=old,displacement=new-old,movementMm=move,fixedVertex=fixed,domainFace=domain,bodyDrivenVertex=body,activeVertex=meta['activeVertex'],rigidRotation=meta['rigidRotation'],rigidTranslation=meta['rigidTranslation'])
    name='Ao-Dai-supported-rear-bind-pose.obj' if orientation=='bind-pose' else 'Ao-Dai-support-driven-rear.obj'
    write_obj(OUT/name,new,t,normals(new,t)[t],g['uv'],g['group'])
    edge=np.unique(np.sort(t[domain][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);rest=np.linalg.norm(p[edge[:,1]]-p[edge[:,0]],axis=1)
    strain={name:stats(abs(np.linalg.norm(v[edge[:,1]]-v[edge[:,0]],axis=1)/rest-1)) for name,v in [('current',old),('supportDriven',new)]}
    n0=np.cross(old[t[:,1]]-old[t[:,0]],old[t[:,2]]-old[t[:,0]]);n1=np.cross(new[t[:,1]]-new[t[:,0]],new[t[:,2]]-new[t[:,0]])
    out=dict(status='Separate source-supported rear-skirt shape trial; not collision-certified',inputHashes=hashes,selectedDomains=rear,guide=meta['frame'],fixedVertices=int(fixed.sum()),fixedMovementMm=stats(move[fixed]),uvAttachmentPositionMovementMm=stats(move[attachments['uvBackedVertex']]),bodyFollowingAndSkinMovementMm=stats(move[body]),movementAllMm=stats(move),movementPanelMm=stats(move[active]),edgeRelativeLengthError=strain,collapsedTriangles=int((areas(new[t])<1e-9).sum()),orientationChangesFromCurrent=int((np.sum(n0*n1,axis=1)<=0).sum()),intersectionAudit='Deferred in this shape-focused trial',note='Historical operations select supported domains; their shared boundary with the unchanged garment supplies the support footprint. Full historical seam/contact/attachment stencil execution is outside this isolated guide trial.')
    (OUT/'report.json').write_text(json.dumps(out,indent=2)+'\n');assert all(digest(p)==sha for p,sha in hashes.items());print(json.dumps(out,indent=2),flush=True);render(p,old,new,t,domain,move)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output');parser.add_argument('--orientation',choices=['footprint','bind-pose'],default='footprint');args=parser.parse_args()
    if args.output:OUT=Path(args.output)
    run(args.orientation)
