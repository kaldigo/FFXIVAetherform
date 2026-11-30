"""Read-only source-addressed diagnosis of the marked 2B reference-fit crease."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reference_surface import unit
from clean_reference import normals
from surface_diagnostics import raster
from review_garment_batch import bounds_for
from reconstruct_gear_normals import GearNormalField
from render_garment_materials import calibration,material_frames
from compare_rebuilt_material_normals import MaterialSampler
from garment_analysis import digest

OUT=Path('outputs/2b-reference-crease-diagnosis-v1')


def main():
    if OUT.exists():raise ValueError('Use a new diagnostic folder')
    OUT.mkdir();base=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn');root=base/'run'
    sourcepath=root/'reconstruction/normal-map-reference.npz';cappath=Path('outputs/2b-surface-reference-v3/authored/mesh.npz');newpath=Path('outputs/2b-surface-reference-unlimited-v1/authored/mesh.npz');fieldpath=Path('outputs/2b-body-field-v6/mls/deformation/mesh.npz');refpath=newpath.parent/'reference.npz';fitpath=newpath.parent/'fit.npz'
    bindingpath=Path('outputs/2b-body-field-v6/mls/bindings.npz')
    paths=[sourcepath,cappath,newpath,fieldpath,refpath,fitpath,bindingpath];hashes={str(p):digest(p) for p in paths}
    s=np.load(sourcepath);t=s['triangles'];cap=np.load(cappath)['position'];new=np.load(newpath)['position'];baseline=np.load(fieldpath)['position'];ref=np.load(refpath);fit=np.load(fitpath);analysis=json.loads((root/'analysis.json').read_text());cfg=json.loads((base/'config.json').read_text())
    center=s['position'][t].mean(1);roi=(center[:,1]>790)&(center[:,1]<965)&(abs(center[:,0])<190)&(abs(center[:,2])<135);ids=np.flatnonzero(roi)
    points=np.concatenate([p[np.unique(t[roi])] for p in [baseline,cap,new]]);bounds=bounds_for(points,'back');bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
    _,face,_=raster(new[t[roi]],'back',bounds,(500,390),vertex_normals=normals(new,t)[t[roi]],tight_bounds=True)
    yy,xx=np.indices(face.shape);marked=((xx-205)/46)**2+((yy-266)/25)**2<=1
    selected=ids[np.unique(face[marked&(face>=0)])];vertices=np.unique(t[selected])
    edges={}
    for f,tri in enumerate(t):
        for i,j in [(0,1),(1,2),(2,0)]:edges.setdefault(tuple(sorted(tri[[i,j]])),[]).append(f)
    pairs=[];edge_ids=[];selected_set=set(selected.tolist())
    for e,hits in edges.items():
        if len(hits)==2 and all(f in selected_set for f in hits):pairs.append(hits);edge_ids.append(e)
    pairs=np.array(pairs,int);edge_ids=np.array(edge_ids,int)
    cross=lambda p:unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
    fields=dict(sourceGeometry=cross(s['position']),currentBodyField=cross(baseline),cappedGeometry=cross(cap),uncappedGeometry=cross(new),referenceSlope=ref['faceGoalNormal'])
    angle=lambda n:np.degrees(np.arccos(np.clip(np.sum(n[pairs[:,0]]*n[pairs[:,1]],axis=1),-1,1)))
    angles={k:angle(v) for k,v in fields.items()};delta=angles['uncappedGeometry']-angles['cappedGeometry'];worst=np.argsort(delta)[-12:][::-1];fixed=fit['protectedVertex']
    reports=[]
    for i in worst:
        e=edge_ids[i];f=pairs[i]
        reports.append(dict(vertices=e.tolist(),faces=f.tolist(),sourceFaces=s['sourceFace'][f].tolist(),midpointMm=new[e].mean(0).tolist(),dihedralDegrees={k:float(v[i]) for k,v in angles.items()},edgeVertexFixed=fixed[e].tolist(),correctionHeightMm=fit['height'][e].tolist(),targetHeightMm=fit['heightTarget'][e].tolist(),validReferenceFaces=ref['validFace'][f].tolist(),fixedVerticesInAdjacentTriangles=fixed[t[f]].tolist()))
    binding=np.load(bindingpath);R=binding['bodyRotation'];rotate=lambda n:np.einsum('nij,nj->ni',R,n)
    a=rotate(ref['sourceBodyNormal']);nt=ref['bodyNormal'];v=np.cross(a,nt);c=np.sum(a*nt,axis=1);x=rotate(ref['sourceGearNormal'])
    aligned=unit(x+np.cross(v,x)+np.cross(v,np.cross(v,x))/np.maximum(1+c,1e-8)[:,None])
    components=dict(sourceGear=ref['sourceGearNormal'],sourceBody=ref['sourceBodyNormal'],targetBody=nt,rotatedGear=x,bodyAlignmentWithoutStretch=aligned,fullReference=ref['goalNormal'])
    worst_pair=pairs[worst[0]];component_angles={}
    for name,n in components.items():
        nn=unit(n[t[worst_pair]].mean(1));component_angles[name]=float(np.degrees(np.arccos(np.clip(nn[0]@nn[1],-1,1))))
    report=dict(selection='Visible faces picked from the user-marked ellipse in the uncapped back-view raster. Selection is diagnostic only.',selectedFaces=len(selected),selectedVertices=len(vertices),sourceBoundsMm=[s['position'][vertices].min(0).tolist(),s['position'][vertices].max(0).tolist()],targetBoundsMm=[new[vertices].min(0).tolist(),new[vertices].max(0).tolist()],fixedVertices=int(fixed[vertices].sum()),invalidReferenceFaces=int((~ref['validFace'][selected]).sum()),maximumUncappedMovementMm=float(fit['movementMm'][vertices].max()),dihedralSummary={k:dict(p95Degrees=float(np.percentile(v,95)),maximumDegrees=float(v.max())) for k,v in angles.items()},largestDihedralIncreases=reports,worstEdgeReferenceComponentAnglesDegrees=component_angles,inputHashes=hashes)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(OUT/'selection.npz',faces=selected,vertices=vertices,edge=edge_ids,adjacentFaces=pairs)
    render(s,t,analysis,cfg,selected,bounds,baseline,cap,new,ref)
    assert all(digest(Path(p))==sha for p,sha in hashes.items())
    print(json.dumps(report,indent=2))


def render(s,t,analysis,cfg,selected,bounds,baseline,cap,new,ref):
    field=GearNormalField(s,cfg['snapshot'],cfg['assets']);signs=calibration(s,field);skin=np.zeros(len(t),bool);skin[analysis['skinFace']]=True;colors=np.where(skin[:,None],[111,173,195],[220,180,115]);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    # Neighbouring geometry provides context around the selected faces.
    v=np.unique(t[selected]);low=new[v].min(0)-[12,8,12];high=new[v].max(0)+[12,8,12];c=new[t].mean(1);roi=np.all(c>=low,axis=1)&np.all(c<=high,axis=1);ids=np.flatnonzero(roi)
    points=np.r_[baseline[np.unique(t[roi])],cap[np.unique(t[roi])],new[np.unique(t[roi])]];b=bounds_for(points,'back');b=(-b[1],-b[0],b[2],b[3])
    variants=[baseline,cap,new,new];titles=['Before reference fit','2 mm reference fit','Uncapped reference fit','Desired slope / diagnostic']
    frames=[material_frames(p,t,s,field,signs)[0] for p in variants[:3]];samplers=[MaterialSampler(s,field,f) for f in frames]
    image=Image.new('RGB',(1600,940),'#18202a');draw=ImageDraw.Draw(image)
    for row,mapped in enumerate([True,False]):
        for col,p in enumerate(variants):
            def sample(f,bc):return samplers[col].sample(ids[f],bc)
            n=normals(p,t)[t] if col<3 else ref['goalNormal'][t]
            layer,_,_=raster(p[t[roi]],'back',b,(400,390),vertex_normals=n[roi],normal_sampler=sample if mapped and col<3 else None,face_colors=colors[roi],tight_bounds=True)
            image.paste(layer,(col*400,row*440+38));draw.text((col*400+6,row*440+8),titles[col],font=font,fill='white')
        draw.text((12,row*440+423),'Original normal maps ON; reference probe uses its target normal field.' if mapped else 'Normal maps OFF; fresh geometric normals. Reference probe is shading only, not geometry.',font=font,fill='white')
    image.save(OUT/'local-stage-comparison.png')


if __name__=='__main__':main()
