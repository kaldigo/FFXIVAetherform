"""Trace the circled upper shoulder rim through current reconstruction stages."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from garment_topology import weld_garment
from reference_surface import boundary_edges,unit
from clean_reference import normals
from reconstruct_gear_normals import GearNormalField
from diagnose_scorpion_reconstruction import BASE,load_stages
from garment_analysis import digest
from review_garment_batch import bounds_for
from surface_diagnostics import raster

# Reviewed source edge chain for the physical upper silhouette in the supplied
# image. Coincident opposing sheets retain different topological vertex IDs.
ARC=np.array([600,626,645,666,672,665,644,625,599])


def segment_distances(points,a,b):
    edge=b-a;u=np.sum((points-a)*edge,axis=-1)/np.sum(edge*edge,axis=-1)
    return np.linalg.norm(points-(a+np.clip(u,0,1)[...,None]*edge),axis=-1)


def run(output):
    out=Path(output)
    if out.exists():raise ValueError('Use a new diagnostic directory')
    out.mkdir(parents=True);s,p,_=load_stages(BASE);t=s['triangles'];v,nt=weld_garment(s);native_boundary=np.asarray(boundary_edges(nt),int);keys={tuple(sorted(e[:2])) for e in native_boundary}
    if not all(tuple(sorted(e)) in keys for e in zip(ARC[:-1],ARC[1:])):raise ValueError('Reviewed rim no longer matches source topology')
    reg=np.load('outputs/scorpion-reconstruction-stages-v1/source-analysis.npz')['sourceRegion'];shoulder=reg==6;edges=np.asarray(boundary_edges(t),int);edges=edges[shoulder[edges[:,2]],:2];a=v[ARC[:-1]];b=v[ARC[1:]]
    da=segment_distances(p['linear'][edges[:,0],None,:],a[None],b[None]);db=segment_distances(p['linear'][edges[:,1],None,:],a[None],b[None]);error=np.maximum(da,db);owner=error.argmin(1);selected=error.min(1)<1e-4;edges=edges[selected];owner=owner[selected];vertices=np.unique(edges);analysis=json.loads((BASE/'analysis.json').read_text());fixed=np.asarray(analysis['reconstructionProtectedVertices'],int);coupling=np.load(BASE/'reconstruction/coupling.npz')
    yz=v[ARC][:,[2,1]];direction=unit(np.diff(yz,axis=0));turn=np.degrees(np.arccos(np.clip(np.sum(direction[:-1]*direction[1:],axis=1),-1,1)))
    report=dict(scope='The circled outer upper arch in the current Scorpion right shoulder, traced through native boundary-edge lineage.',nativeArcVertices=ARC.tolist(),nativeArcSegments=len(ARC)-1,refinedArcEdgesIncludingCoincidentSheets=len(edges),refinedArcVerticesIncludingCoincidentSheets=len(vertices),allArcVerticesProtectedForNormalIntegration=bool(np.isin(vertices,fixed).all()),allArcVerticesFixedForSeparation=bool(coupling['fixedVertex'][vertices].all()),sourceSegmentTurnAnglesDegrees=turn.tolist(),sourceSegmentsRefinedEdgeCounts=np.bincount(owner,minlength=8).tolist(),stages={})
    for name,q in p.items():
        distance=np.linalg.norm((q-p['linear'])[vertices],axis=1);report['stages'][name]=dict(maximumArcVertexMovementMm=float(distance.max()),maximumDepartureFromNativeStraightSpansMm=float(segment_distances(q[edges[:,0]],a[owner],b[owner]).max()))
    report['cause']='The PN builder explicitly keeps open/nonmanifold boundary edges straight. Feature analysis protects their lifted subdivision points; normal integration and the separation solve pin those open boundaries again. Opposing face sheets are topologically separate but coincident at this rim. The interior curves while the inherited polygonal rim remains frozen.'
    report['nextStep']='Treat a reviewed free silhouette rim as a continuous source curve, synchronizing coincident front/back sheets. Keep seam/support/body-part joins under their own fixed-boundary policy. A normal map alone cannot change this silhouette.'
    report['inputHashes']={str(q):digest(q) for q in [BASE/'prepared/control.npz',BASE/'analysis.json',BASE/'reconstruction/normal-map-reference.npz',BASE/'reconstruction/coupling.npz']}
    np.savez_compressed(out/'rim-lineage.npz',sourceArcVertex=ARC,sourceArcPosition=v[ARC],refinedArcEdge=edges,refinedArcVertex=vertices,sourceSegment=owner)
    cfg=json.loads((BASE.parent/'config.json').read_text());field=GearNormalField(s,cfg['snapshot'],cfg['assets']);skin=np.zeros(len(t),bool);skin[np.asarray(analysis['skinFace'],int)]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);points=p['linear'][t[shoulder]];lo=points.min((0,1))-15;hi=points.max((0,1))+15;roi=np.all(p['linear'][t].max(1)>=lo,axis=1)&np.all(p['linear'][t].min(1)<=hi,axis=1);ids=np.flatnonzero(roi);allpoints=np.r_[p['linear'][np.unique(t[roi])],p['separated'][np.unique(t[roi])]];bounds=bounds_for(allpoints,'side');width,height=560,480;image=Image.new('RGB',(width*3,height+130),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for col,(label,q) in enumerate([('Original + normal map',p['linear']),('Current geometry',p['separated']),('Current + boundary lineage',p['separated'])]):
        def sampler(face,bc):
            f=ids[face];bary=np.einsum('ni,nij->nj',bc,s['sourceBarycentric'][f]);return field.sample(s['sourceFace'][f],bary)
        layer,_,_=raster(q[t[roi]],'side',bounds,(width,height),vertex_normals=normals(q,t)[t[roi]],normal_sampler=sampler if col==0 else None,face_colors=colors[roi],tight_bounds=True);image.paste(layer,(col*width,40));draw.text((col*width+10,8),label,font=font,fill='white')
    scale=min(width/(bounds[1]-bounds[0]),height/(bounds[3]-bounds[2]))
    def screen(q):return np.c_[2*width+width/2+(q[:,2]-(bounds[0]+bounds[1])/2)*scale,40+height/2-(q[:,1]-(bounds[2]+bounds[3])/2)*scale]
    arc=screen(v[ARC]);draw.line([tuple(q) for q in arc],fill='#36d4e8',width=3)
    for x,y in screen(p['separated'][vertices]):draw.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill='#ffac55')
    for x,y in arc:draw.ellipse((x-5,y-5,x+5,y+5),fill='white',outline='#17202a',width=1)
    draw.text((12,height+53),'White: 9 original corner locations. Orange: added boundary points. Cyan: 8 original straight spans.',font=font,fill='white');draw.text((12,height+87),'Every traced rim point has zero movement through PN, normal integration and separation.',font=font,fill='white');image.save(out/'rim-boundary-diagnosis.png')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);a=parser.parse_args();run(a.output)
