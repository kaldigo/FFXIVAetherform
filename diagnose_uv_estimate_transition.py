"""Separate gear coverage from estimated corners in the underlying AF map."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from garment_analysis import digest
from compare_af_bases import closest_surface
from reference_surface import patches,evaluate
from clean_reference import normals
from diagnose_2b_initial_transfer import geometric_face_normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for


def triangle_figure(folder,source_tri,target_tri,uv_bary,physical_bary,uv_target,physical_target):
    image=Image.new('RGB',(1300,720),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    labels=['7160 / estimated','7161 / donor','7162 / native'];colors=['#f0ad54','#77cf9b','#86baff']
    for col,(title,tri,points) in enumerate([('Wrapped source triangle 14066',source_tri,np.array([uv_bary@source_tri,physical_bary@source_tri])),('AF target evaluated at those addresses',target_tri,np.array([uv_target,physical_target]))]):
        u=tri[1]-tri[0];u/=np.linalg.norm(u);n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=np.linalg.norm(n);v=np.cross(n,u)
        coordinates=(np.r_[tri,points]-tri[0])@np.c_[u,v];lo=coordinates.min(0);hi=coordinates.max(0);span=np.maximum(hi-lo,1e-6);scale=min(440/span[0],380/span[1])
        screen=np.c_[col*650+100+(coordinates[:,0]-lo[0])*scale,500-(coordinates[:,1]-lo[1])*scale]
        draw.text((col*650+25,20),title,font=font,fill='white');draw.polygon([tuple(x) for x in screen[:3]],fill='#354b5c',outline='#85a8ba')
        for k,(x,y) in enumerate(screen[:3]):
            draw.ellipse((x-6,y-6,x+6,y+6),fill=colors[k]);draw.text((x-55,y+12),labels[k],font=small,fill=colors[k])
        a,b=screen[3:];draw.line((*a,*b),fill='#d2dae0',width=2)
        for point,color,label in [(a,'#ff6a79','UV selected'),(b,'#70dfbd','Donor geometric address')]:
            x,y=point;draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline='#172029');draw.text((x+10,y-24),label,font=small,fill=color,stroke_width=2,stroke_fill='#18202a')
        distance=np.linalg.norm(points[0]-points[1]);draw.text((col*650+40,585),f'3D separation: {distance:.3f} mm',font=font,fill='white')
    draw.text((25,635),'Same source triangle; the donor point is only 0.040 mm off its plane. No alternate face was selected.',font=font,fill='white')
    draw.text((25,671),'Diagnostic address comparison, not a proposed corrected fit. All mesh resources unchanged.',font=font,fill='white');image.save(folder/'same-triangle-addresses.png')


def coverage_figure(folder,s,working,analysis,gear_known,estimated_weight):
    p=s['position'];t=s['triangles'];center=p[t].mean(1);roi=(abs(center[:,0])<100)&(center[:,1]>805)&(center[:,1]<925)&(center[:,2]<-10)
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True
    knownface=gear_known[t].sum(1);left=np.full((len(t),3),[170,170,170]);left[skin&(knownface==3)]=[95,160,220];left[skin&(knownface==0)]=[225,157,69];left[skin&(knownface>0)&(knownface<3)]=[185,112,210]
    w=estimated_weight[t].mean(1);right=np.full((len(t),3),[170,170,170]);right[skin]=(1-w[skin,None])*np.array([95,160,220])+w[skin,None]*np.array([245,148,55]);right[skin&(knownface==0)]=[120,110,120]
    points=working[np.unique(t[roi])];bounds=bounds_for(points,'back');bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3]);n=normals(working,t)[t[roi]]
    image=Image.new('RGB',(1200,680),'#18202a');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for col,(title,colors) in enumerate([('Gear native + donor coverage',left),('AF source-map estimated-corner weight',right)]):
        layer,_,_=raster(working[t[roi]],'back',bounds,(600,480),vertex_normals=n,face_colors=colors[roi],tight_bounds=True);image.paste(layer,(600*col,45));draw.text((600*col+15,12),title,font=font,fill='white')
    draw.text((20,550),'Left: blue UV-observed, orange unobserved/conflicting, purple boundary triangles.',font=font,fill='white')
    draw.text((20,586),'Right: blue to orange = increasing estimated AF source-map corner weight; grey = clothing.',font=font,fill='white')
    draw.text((20,622),'Both overlays use the unchanged original working mesh. Weights indicate provenance, not error probability.',font=font,fill='white');image.save(folder/'two-coverage-levels.png')


def run(output):
    folder=Path(output)
    if folder.exists():raise ValueError('Use a fresh diagnostic folder')
    folder.mkdir();root=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run');trial=Path('outputs/2b-correspondence-transition-v6')
    paths=[root/'reconstruction/normal-map-reference.npz',root/'bindings/bindings.npz',root/'analysis.json',root/'deformation/mesh.npz',root/'refit/attachments.npz',trial/'candidate-bindings.npz',trial/'donor-source-evidence.npz',Path('outputs/fixed-corner-wrap-v1/mapping.npz'),Path('outputs/generic-body-atlas-v1/atlas.npz')]
    hashes={str(p):digest(p) for p in paths};s=np.load(paths[0]);old=np.load(paths[1]);analysis=json.loads(paths[2].read_text());working=np.load(paths[3])['position'];initial_old=np.load(paths[4])['initialBodyRotationPosition'];binding=np.load(paths[5]);evidence=np.load(paths[6]);mapping=np.load(paths[7]);atlas=np.load(paths[8]);p=s['position'];t=s['triangles']
    skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;skinvertex=np.zeros(len(p),bool);skinvertex[np.unique(t[skin])]=True
    known=old['uvBackedVertex'].astype(bool)|evidence['known'];estimated=skinvertex&~known
    edge=np.unique(np.sort(t[skin][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);length=np.linalg.norm(p[edge[:,0]]-p[edge[:,1]],axis=1)
    boundary=edge[known[edge[:,0]]!=known[edge[:,1]]];graph=coo_matrix((np.r_[length,length],(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(p),len(p))).tocsr();distance=dijkstra(graph,directed=False,indices=np.unique(boundary),min_only=True)
    bt=atlas['bodyTriangles'];face=binding['bodyFace'];bary=binding['bodyBary'];weight=np.sum(bary*mapping['wrappedFreeVertex'][bt[face]],axis=1)
    marked=np.array([1713,1927]);vertices=np.unique(t[marked]);records={}
    for i in vertices:
        f=int(face[i]);ids=bt[f]
        records[str(i)]=dict(gearNative=bool(old['uvBackedVertex'][i]),gearDonor=bool(evidence['known'][i]),gearEstimated=bool(estimated[i]),distanceToGearEstimatedBoundaryMm=float(distance[i]),bodyFace=f,bodyVertices=ids.tolist(),bodyBary=bary[i].tolist(),sourceNativeCorners=mapping['lockedNativeCornerVertex'][ids].tolist(),sourceDonorCorners=mapping['donorGuidedVertex'][ids].tolist(),sourceEstimatedCorners=mapping['wrappedFreeVertex'][ids].tolist(),estimatedBaryWeight=float(weight[i]))
    i=1441;f=int(face[i]);source_tri=atlas['mappedPosition'][bt[f]];target_tri=atlas['targetPosition'][bt[f]];donor=evidence['sourcePoint'][i]
    dist,_,physical_bary=closest_surface(donor[None],source_tri[None]);physical_bary=physical_bary[0]
    ctrl,_=patches(atlas['targetPosition'][bt],atlas['targetNormal'],bt);uv_target=evaluate(ctrl,np.array([f]),bary[i:i+1])[0];physical_target=evaluate(ctrl,np.array([f]),physical_bary[None])[0]
    source_mismatch=float(np.linalg.norm(bary[i]@source_tri-donor));target_mismatch=float(np.linalg.norm(uv_target-physical_target))
    current=binding['effectiveTargetAnchor']+np.einsum('nij,nj->ni',binding['bodyRotation'],p-binding['sourceAnchor']);probe=current.copy();probe[estimated]=initial_old[estimated]
    def turn(v):
        n=geometric_face_normals(v,t);return float(np.degrees(np.arccos(np.clip(n[1713]@n[1927],-1,1))))
    code=folder/'code';code.mkdir()
    for name in ['diagnose_uv_estimate_transition.py','diagnose_2b_initial_transfer.py']:shutil.copy2(name,code/name)
    mixed_native=old['uvBackedVertex'].astype(bool)&(weight>1e-8)
    report=dict(inputHashes=hashes,codeHashes={p.name:digest(p) for p in code.iterdir()},unobservedOrConflictingGearVertices=int(estimated.sum()),gearBoundaryEdges=len(boundary),sourceNativeUvPinsUsingEstimatedMapCorner=int(mixed_native.sum()),markedFaces=marked.tolist(),markedFacesAllGearUvObserved=bool(known[t[marked]].all()),markedVertices=records,
                donorSourcePoint=donor.tolist(),wrappedSourceTriangle=f,projectedDonorBary=physical_bary.tolist(),uvSelectedBary=bary[i].tolist(),donorDistanceToSameSourceTriangleMm=float(dist[0]),donorVsUvSelectedSourcePointMm=source_mismatch,afTargetAddressDifferenceMm=target_mismatch,
                estimatedGearOnlyProbe=dict(scope='Restore all remaining estimated gear vertices to the old initial positions in memory; keep all UV-observed vertices fixed. No candidate is exported.',beforeMarkedTurnDegrees=turn(current),afterMarkedTurnDegrees=turn(probe)),
                interpretation='Two distinct estimate boundaries exist. Marked faces are now fully native/donor UV-observed, but their AF source-map interpolation includes an estimated body-map corner. At 1441, the supported donor point is 0.04 mm from the same wrapped source triangle while the UV chart selects a point 2.47 mm away, producing a 5.15 mm AF target-address difference. This supports investigating the underlying UV parameterization across estimated source-map corners. Changing only estimated gear vertices cannot change this exact covered edge. Neither geometric projection nor this audit proves a corrected target; no fix is adopted.',existingMeshesUnchanged=True)
    np.savez_compressed(folder/'coverage-levels.npz',gearUvObserved=known,gearEstimated=estimated,gearEstimatedBoundary=edge[known[edge[:,0]]!=known[edge[:,1]]],estimatedBoundaryDistanceMm=distance,afEstimatedCornerBaryWeight=weight,nativeSourceUvWithEstimatedMapCorner=mixed_native)
    triangle_figure(folder,source_tri,target_tri,bary[i],physical_bary,uv_target,physical_target);coverage_figure(folder,s,working,analysis,known,weight)
    assert all(digest(p)==sha for p,sha in hashes.items());(folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (folder/'index.html').write_text('<meta charset="utf-8"><title>UV to estimated transition audit</title><style>body{background:#18202a;color:white;font:18px system-ui}img{max-width:100%}</style><h1>Gear estimates and underlying source-map estimates</h1><p>Read-only provenance and same-triangle address comparison. Existing meshes unchanged; no corrected fit proposed.</p><a href="report.json">Measurements</a><img src="same-triangle-addresses.png"><img src="two-coverage-levels.png">',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['markedFacesAllGearUvObserved','markedVertices','donorDistanceToSameSourceTriangleMm','donorVsUvSelectedSourcePointMm','afTargetAddressDifferenceMm','estimatedGearOnlyProbe']},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
