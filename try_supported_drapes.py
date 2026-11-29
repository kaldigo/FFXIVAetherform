"""Per-outfit rear-domain selection feeding the shared supported-panel guide."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_analysis import digest
from garment_pipeline import stats
from supported_panel_guide import guide
from transfer_support_analysis import components
from reference_surface import areas,write_obj
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for


def render(out,title,source,current,new,t,domain,movement,source_material,analysis):
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);palette=np.full((len(t),3),[220,180,115]);palette[np.asarray(analysis['skinFace'],int)]=[111,173,195];points=np.r_[source,current,new]
    im=Image.new('RGB',(1500,1010),'#18202a');draw=ImageDraw.Draw(im)
    for row,view in enumerate(['back','side']):
        bounds=bounds_for(points,view)
        for col,(label,v) in enumerate([('Reconstructed vanilla',source),('Current AF',current),('Support-driven rear',new)]):
            layer,_,_=raster(v[t],view,bounds,(500,430),vertex_normals=normals(v,t)[t],face_colors=palette,tight_bounds=True);im.paste(layer,(col*500,35+row*475));draw.text((col*500+10,7+row*475),view.title()+' / '+label,font=font,fill='white')
    draw.text((12,965),title+' — source hanging direction retained; all outside regions fixed.',font=font,fill='white');im.save(out/'rear-support-comparison.png')
    im=Image.new('RGB',(1000,1010),'#18202a');draw=ImageDraw.Draw(im);maximum=max(1.,float(np.ceil(movement.max()/10)*10))
    for col,view in enumerate(['back','side']):
        layer,face,bc=raster(new[t],view,bounds_for(points,view),(500,920),vertex_normals=normals(new,t)[t],face_colors=palette,tight_bounds=True);pixels=np.array(layer);valid=face>=0;u=np.clip(np.sum(bc[valid]*movement[t[face[valid]]],axis=1)/maximum,0,1);pixels[valid]=np.c_[40+215*u,80+100*(1-u),220*(1-u)+30*u].astype(np.uint8);im.paste(Image.fromarray(pixels),(col*500,40));draw.text((col*500+10,8),view.title()+' / movement 0–'+str(int(maximum))+' mm',font=font,fill='white')
    draw.text((12,980),'Unlit position difference from current AF. Blue 0; red '+str(int(maximum))+' mm.',font=font,fill='white');im.save(out/'movement-map.png')
    # Selection map separates review scope from the displacement magnitude.
    colors=palette.copy();colors[domain]=[92,205,187];im=Image.new('RGB',(1000,560),'#18202a');draw=ImageDraw.Draw(im)
    for col,view in enumerate(['back','side']):
        layer,_,_=raster(current[t],view,bounds_for(points,view),(500,470),vertex_normals=normals(current,t)[t],face_colors=colors,tight_bounds=True);im.paste(layer,(col*500,35));draw.text((col*500+10,7),view.title()+' / selected rear cloth in green',font=font,fill='white')
    draw.text((12,525),'Selection comes from historical source regions and supported-panel operations.',font=font,fill='white');im.save(out/'selected-domains.png')


def run(config_path):
    config_path=Path(config_path);config=json.loads(config_path.read_text());base=Path(config['base']);analysis_root=Path(config['analysis']);out=Path(config['output'])
    if out.exists():raise ValueError('Use a new output directory')
    out.mkdir(parents=True);paths=[config_path,base/'reconstruction/normal-map-reference.npz',base/'postprocess/mesh.npz',base/'refit/attachments.npz',base/'analysis.json',analysis_root/'analysis.npz',analysis_root/'transfer-report.json'];hashes={str(p):digest(p) for p in paths}
    s=np.load(paths[1]);g=dict(np.load(paths[2]));a=np.load(paths[3]);analysis=json.loads(paths[4].read_text());support=np.load(paths[5]);p=s['position'];old=g['position'];t=g['triangles']
    if not config.get('sameBindPoseOrientation'):raise ValueError('This trial requires explicit unchanged source/target bind-pose orientation')
    eligible=support['supportedFace']&np.isin(support['sourceRegion'],config['sourceRegions']);labels,parts=components(p,t,eligible);posterior=[part for part in parts if part['centroid'][2]<0];largest=max(part['areaMm2'] for part in posterior);selected=[part for part in posterior if part['areaMm2']>.5*largest]
    if len(selected)!=2:raise ValueError('Review dominant rear sheet selection: '+str(len(selected)))
    domain=eligible&np.isin(labels,[part['label'] for part in selected]);active=np.zeros(len(p),bool);active[np.unique(t[domain])]=True;outside=np.zeros(len(p),bool);outside[np.unique(t[~domain])]=True;body=np.zeros(len(p),bool);body[np.unique(t[(support['operations']&(1|2|32))!=0])]=True;fixed=outside|a['uvBackedVertex']|body
    new,meta=guide(p,t,old,domain,fixed,orientation_rotation=np.eye(3));move=np.linalg.norm(new-old,axis=1);g['position']=new
    np.savez_compressed(out/'mesh.npz',**g);np.savez_compressed(out/'guide.npz',before=old,displacement=new-old,movementMm=move,fixedVertex=fixed,domainFace=domain,bodyDrivenVertex=body,activeVertex=meta['activeVertex'],rigidRotation=meta['rigidRotation'],rigidTranslation=meta['rigidTranslation'])
    write_obj(out/'support-driven-rear.obj',new,t,normals(new,t)[t],g['uv'],g['group'])
    edges=np.unique(np.sort(t[domain][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);rest=np.linalg.norm(p[edges[:,1]]-p[edges[:,0]],axis=1);strain={label:stats(abs(np.linalg.norm(v[edges[:,1]]-v[edges[:,0]],axis=1)/rest-1)) for label,v in [('current',old),('supportDriven',new)]};normal=lambda v:np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]);ns=normal(p)
    report=dict(status='Separate rear-drape shape trial; not collision-certified',title=config['title'],inputHashes=hashes,sourceRegions=config['sourceRegions'],selectedDomains=selected,unselectedSupportedParts=[part for part in parts if part not in selected],guide=meta['frame'],fixedVertices=int(fixed.sum()),fixedMovementMm=stats(move[fixed]),uvAttachmentMovementMm=stats(move[a['uvBackedVertex']]),bodyFollowingAndSkinMovementMm=stats(move[body]),movementAllMm=stats(move),movementPanelMm=stats(move[active]),edgeRelativeLengthError=strain,sourceRelativeRearOrientationDisagreements={label:int((np.sum(normal(v)*ns,axis=1)[domain]<=0).sum()) for label,v in [('current',old),('supportDriven',new)]},collapsedTriangles=int((areas(new[t])<1e-9).sum()),intersectionAudit='Deferred for shape-focused trial',note='Historical source-region semantics and supported-panel operations select the rear sheets. Shared interfaces are fixed at current positions; all other regions, including small disconnected details, remain unchanged. Full historical seam/contact/assembly stencil execution remains outside this pass.')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(digest(path)==sha for path,sha in hashes.items());print(json.dumps(report,indent=2),flush=True);render(out,config['title'],p,old,new,t,domain,move,s['sourceMaterial'],analysis)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);args=parser.parse_args();run(args.config)
