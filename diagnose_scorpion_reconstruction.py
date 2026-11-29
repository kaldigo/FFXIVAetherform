"""Trace current Scorpion armor shape through every reconstruction stage.

Only diagnostics are written. Source, working meshes and pipeline settings stay
unchanged. Historical part IDs are reviewed diagnostic regions, not solver rules.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,distance_transform_edt
from garment_analysis import digest
from clean_reference import normals
from reference_surface import unit,areas
from reconstruct_normal_map import geometric
from reconstruct_gear_normals import GearNormalField
from transfer_support_analysis import transfer
from surface_diagnostics import raster
from review_garment_batch import bounds_for

BASE=Path('outputs/nine-outfit-current-v1/c0201e6063_top/run')


def stats(x):
    x=np.asarray(x)
    return dict(maximum=float(x.max()),p95=float(np.percentile(x,95)),median=float(np.median(x)),rms=float(np.sqrt(np.mean(x*x))))


def load_stages(base):
    s=np.load(base/'reconstruction/normal-map-reference.npz');control=np.load(base/'prepared/control.npz');d=np.load(base/'reconstruction/coupling.npz')
    if not np.array_equal(control['triangles'],s['triangles']):raise ValueError('Stage topology differs')
    if not np.allclose(d['before']+d['displacement'],s['position'],atol=1e-12,rtol=0):raise ValueError('Current separation provenance failed')
    replay=np.einsum('fci,fij->fcj',s['sourceBarycentric'],s['sourcePosition'][s['sourceFace']])
    replay_error=float(np.linalg.norm(replay-control['position'][s['triangles']],axis=2).max())
    if replay_error>1e-3:raise ValueError('Linear stage fails native barycentric replay')
    return s,dict(linear=control['position'],curved=s['authoredCurveBaseline'],normalIntegrated=d['before'],separated=s['position']),replay_error


def region_metrics(s,positions,selected,analysis):
    t=s['triangles'];ids=np.unique(t[selected]);target=s['normalMapTarget'][selected];native=np.intersect1d(ids,s['fixedNativeVertex']);fixed=np.intersect1d(ids,np.asarray(analysis['reconstructionProtectedVertices'],int));report=dict(faces=int(selected.sum()),vertices=len(ids),nativeVertices=len(native),initialProtectedVertices=len(fixed),stages={})
    previous=positions['linear'];flat_n=geometric(positions['linear'],t)[selected]
    for name,v in positions.items():
        face_n=geometric(v,t)[selected];render_n=unit(normals(v,t)[t[selected]].mean(1))
        angle=lambda n:np.degrees(np.arccos(np.clip(np.sum(n*target,axis=1),-1,1)))
        delta=(v-positions['linear'])[t[selected]].mean(1);signed=np.sum(delta*flat_n,axis=1)
        report['stages'][name]=dict(movementFromPreviousMm=stats(np.linalg.norm((v-previous)[ids],axis=1)),movementFromLinearMm=stats(np.linalg.norm((v-positions['linear'])[ids],axis=1)),sourceFacePlaneDepartureMm=stats(abs(signed)),signedFaceDepartureMedianMm=float(np.median(signed)),geometricNormalErrorDegrees=stats(angle(face_n)),smoothRenderNormalErrorDegrees=stats(angle(render_n)),nativeMovementMm=stats(np.linalg.norm((v-positions['linear'])[native],axis=1)))
        previous=v
    delta=positions['normalIntegrated']-positions['curved'];point=int(ids[np.argmax(np.linalg.norm(delta[ids],axis=1))]);report['largestNormalIntegrationMove']=dict(vertex=point,positionsMm={name:v[point].tolist() for name,v in positions.items()},movementMm=float(np.linalg.norm(delta[point])))
    return report


def sampling_audit(s,field,selected):
    """Texture footprint and normal variation within refined shoulder faces."""
    uv=s['uv'][selected];material=int(s['sourceMaterial'][s['sourceFace'][selected]][0]);h,w=field.maps[material].shape[:2];px=uv*np.array([w,h]);e1=px[:,1]-px[:,0];e2=px[:,2]-px[:,0];area=abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])/2;edge=np.linalg.norm(px-np.roll(px,1,axis=1),axis=2)
    tris=np.eye(3)[None]
    for _ in range(2):
        a,b,c=tris[:,0],tris[:,1],tris[:,2];ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2;tris=np.concatenate([np.stack([a,ab,ca],1),np.stack([ab,b,bc],1),np.stack([ca,bc,c],1),np.stack([ab,bc,ca],1)])
    locations=tris.mean(1);parent=s['sourceFace'][selected];bary=s['sourceBarycentric'][selected];means=[];variation=[]
    for start in range(0,len(parent),1024):
        bc=np.einsum('ci,fij->fcj',locations,bary[start:start+1024]);n=field.sample(np.repeat(parent[start:start+1024],16),bc.reshape(-1,3)).reshape(-1,16,3);mean=unit(n.mean(1));means.append(mean);variation.append(np.degrees(np.arccos(np.clip(np.sum(n*mean[:,None],axis=2),-1,1))).max(1))
    mean=np.concatenate(means);variation=np.concatenate(variation);difference=np.degrees(np.arccos(np.clip(np.sum(mean*s['normalMapTarget'][selected],axis=1),-1,1)))
    report=dict(normalMapDimensions=[w,h],uvTexelAreaPerTriangle=dict(median=float(np.median(area)),p95=float(np.percentile(area,95))),edgeLengthTexels=dict(median=float(np.median(edge)),p95=float(np.percentile(edge,95))),maximumWithinFaceNormalVariationDegrees=dict(median=float(np.median(variation)),p95=float(np.percentile(variation,95)),facesOver20Degrees=int((variation>20).sum())),centroidVs16SampleMeanNormalDegrees=dict(median=float(np.median(difference)),p95=float(np.percentile(difference,95)),maximum=float(difference.max())),scope='Right shoulder, current 4x topology. Equal-area source-domain subtriangle samples; diagnostic of information missed by a single centroid sample, not a tested repair.')
    return report,dict(meanNormal16=mean,maximumNormalVariationDegrees=variation,centroidVsMeanDegrees=difference)


def render_comparison(out,name,columns,s,field,colors,selection,views,size):
    t=s['triangles'];ids=np.flatnonzero(selection);width,height=size;font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);image=Image.new('RGB',(width*len(columns),height*len(views)+95),'#18202a');draw=ImageDraw.Draw(image)
    points=np.concatenate([v[np.unique(t[selection])] for _,v,mode in columns])
    cache={id(v):normals(v,t)[t[selection]] for _,v,mode in columns if mode=='geometry'}
    for row,view in enumerate(views):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,(label,v,mode) in enumerate(columns):
            def sampler(face,bc):
                fi=ids[face];bary=np.einsum('ni,nij->nj',bc,s['sourceBarycentric'][fi]);return field.sample(s['sourceFace'][fi],bary,texture=mode!='authored')
            layer,_,_=raster(v[t[selection]],view,bounds,(width,height-42),vertex_normals=cache.get(id(v)),normal_sampler=None if mode=='geometry' else sampler,face_colors=colors[selection],tight_bounds=True)
            image.paste(layer,(col*width,row*height+36));draw.text((col*width+10,row*height+7),view.title()+' / '+label,font=font,fill='white')
    draw.text((12,height*len(views)+8),'Same camera, light and source region. Source column uses the actual normal map; geometry columns use fresh smooth normals.',font=font,fill='white')
    draw.text((12,height*len(views)+39),'Source-field probe replaces shading normals directly; it is a diagnostic, not a second application of the normal map.',font=font,fill='white')
    image.save(out/name)


def silhouette_comparison(out,s,positions,selected):
    t=s['triangles'];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19);width,height=560,450;im=Image.new('RGB',(3*width,height+80),'#18202a');draw=ImageDraw.Draw(im);records={}
    points=np.concatenate([v[np.unique(t[selected])] for v in positions.values()]);stages=[('linear',[232,235,239]),('curved',[55,205,225]),('normalIntegrated',[255,155,60])]
    for col,view in enumerate(['front','back','side']):
        bounds=bounds_for(points,view)
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        scale=min(width/(bounds[1]-bounds[0]),height/(bounds[3]-bounds[2]));rgb=np.full((height,width,3),[24,32,42],np.uint8);masks={};edges={}
        for key,color in stages:
            _,face,_=raster(positions[key][t[selected]],view,bounds,(width,height),tight_bounds=True);mask=face>=0;edge=mask&~binary_erosion(mask);masks[key]=mask;edges[key]=edge;rgb[edge]=color
        im.paste(Image.fromarray(rgb),(col*width,35));draw.text((col*width+12,7),view.title()+' / isolated right shoulder',font=font,fill='white');records[view]={}
        for key,_ in stages[1:]:
            dist=np.r_[distance_transform_edt(~edges['linear'])[edges[key]],distance_transform_edt(~edges[key])[edges['linear']]]/scale
            records[view][key]=dict(symmetricBoundaryDistanceMm=stats(dist),changedSilhouettePixels=int((masks[key]^masks['linear']).sum()))
    draw.text((12,height+42),'White: original geometry. Cyan: PN scaffold. Orange: normal integration. Separation overlaps orange.',font=font,fill='white');im.save(out/'shoulder-silhouette-overlay.png');return records


def run(output):
    out=Path(output)
    if (out/'report.json').exists():raise ValueError('Use a new diagnostic folder')
    out.mkdir(parents=True,exist_ok=True);s,positions,replay=load_stages(BASE);t=s['triangles'];analysis=json.loads((BASE/'analysis.json').read_text());config_path=BASE.parent/'config.json';config=json.loads(config_path.read_text());field=GearNormalField(s,config['snapshot'],config['assets'])
    if (out/'source-analysis.npz').exists():
        transfer_report=json.loads((out/'source-analysis-report.json').read_text())
        for path,sha in transfer_report['inputHashes'].items():
            if digest(path)!=sha:raise ValueError('Diagnostic analysis input changed: '+path)
        data=dict(np.load(out/'source-analysis.npz'))
    else:
        data,transfer_report=transfer(BASE/'reconstruction/normal-map-reference.npz','../.work/resolver-operations-20261118/compiled/c0201e6063_top','../.work/garment-source/af-density/c0201e6063_top-dense-input.npz');np.savez_compressed(out/'source-analysis.npz',**data);(out/'source-analysis-report.json').write_text(json.dumps(transfer_report,indent=2)+'\n')
    if transfer_report['unmappedFaces']:raise ValueError('Unmapped diagnostic regions')
    regions=data['sourceRegion'];skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115])
    report=dict(scope='Current reconstruction stages only, no AF refit. Diagnostic regions use verified previous source analysis.',linearNativeReplayMaximumMm=replay,regions={})
    for label,parts in [('shoulders',[4,6]),('rightShoulder',[6]),('hipGuards',[5,7]),('torso',[0])]:report['regions'][label]=region_metrics(s,positions,np.isin(regions,parts),analysis)
    sampling,detail=sampling_audit(s,field,regions==6);(out/'sampling-audit.json').write_text(json.dumps(sampling,indent=2)+'\n');np.savez_compressed(out/'sampling-audit.npz',**detail);report['samplingAudit']=sampling
    np.savez_compressed(out/'stages.npz',triangles=t,sourceFace=s['sourceFace'],sourceBarycentric=s['sourceBarycentric'],**positions)
    columns=[('Original + normal map',positions['linear'],'map'),('Linear split',positions['linear'],'geometry'),('Curved scaffold',positions['curved'],'geometry'),('Normal integration',positions['normalIntegrated'],'geometry'),('Separation pass',positions['separated'],'geometry')]
    report['inputHashes']={str(p):digest(p) for p in [BASE/'prepared/control.npz',BASE/'prepared/source-reference.npz',BASE/'analysis.json',BASE/'reconstruction/normal-map-reference.npz',BASE/'reconstruction/coupling.npz',config_path,Path(config['assets'])/'materials.json']}
    report['analysisRoles']=analysis['materialRoles'];report['normalIntegrationPositionWeight']=.0001;report['armorConstraints']='Native vertices and source boundary/profile pins are fixed; historical armor roles do not feed a plate-planarity or rigidity constraint into this reconstruction. Shader-derived armor material role is cloth.'
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Saved stage metrics',flush=True)
    render_comparison(out,'full-stage-comparison.png',columns,s,field,colors,np.ones(len(t),bool),['front','back','side'],(450,370));print('Rendered full stages',flush=True)
    shoulder=regions==6;v=positions['linear'][t[shoulder]];low=v.min((0,1))-15;high=v.max((0,1))+15;roi=np.all(positions['linear'][t].max(1)>=low,axis=1)&np.all(positions['linear'][t].min(1)<=high,axis=1)
    render_comparison(out,'shoulder-stage-comparison.png',columns,s,field,colors,roi,['front','back','side'],(450,385));print('Rendered shoulder stages',flush=True)
    hip=regions==7;v=positions['linear'][t[hip]];low=v.min((0,1))-10;high=v.max((0,1))+10;roi_hip=np.all(positions['linear'][t].max(1)>=low,axis=1)&np.all(positions['linear'][t].min(1)<=high,axis=1)
    render_comparison(out,'hip-guard-stage-comparison.png',columns,s,field,colors,roi_hip,['front','side'],(450,385));print('Rendered hip stages',flush=True)
    controls=[('Original + normal map',positions['linear'],'map'),('Source normals only',positions['linear'],'authored'),('Linear / geometric normals',positions['linear'],'geometry'),('Final / source-field probe',positions['separated'],'map')]
    render_comparison(out,'shoulder-shading-controls.png',controls,s,field,colors,roi,['front','back'],(520,420));print('Rendered shading controls',flush=True)
    report['shoulderSilhouettes']=silhouette_comparison(out,s,positions,shoulder)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(digest(path)==sha for path,sha in report['inputHashes'].items());print('Diagnostic complete; all inputs unchanged',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);args=p.parse_args();run(args.output)
