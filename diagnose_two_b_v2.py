"""Isolated reconstruction/frame ablations; never replaces the V2 trial."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from PIL import Image,ImageDraw,ImageFont
from redo_two_b_offsets import OUT as V2
from clean_reference import normals
from surface_diagnostics import raster
from mesh_crossings import crossing_pairs
from refit_two_b_trial import operator
import build_hybrid_uv_map as h

OUT=Path('outputs/two-b-v2-diagnosis')

def project_rotation(matrix):
    u,_,vt=np.linalg.svd(matrix);sign=np.ones((len(matrix),3));sign[:,2]=np.linalg.det(u@vt);return(u*sign[:,None,:])@vt

def run():
    OUT.mkdir(parents=True,exist_ok=True);g=np.load(V2/'reconstruction/normal-map-reference.npz');m=np.load(V2/'offset-refit.npz');a=np.load(V2/'attachments.npz');body=np.load('outputs/fixed-corner-wrap-v1/mapping.npz');af=np.load(h.AF)
    paths=[V2/'reconstruction/normal-map-reference.npz',V2/'offset-refit.npz',V2/'attachments.npz',h.AF,Path('outputs/fixed-corner-wrap-v1/mapping.npz')];hashes={str(path):h.sha(path)for path in paths}
    p=g['position'];t=g['triangles'];base=g['authoredCurveBaseline'];skin=np.zeros(len(p),bool);skin[np.unique(t[g['group']=='legs_skin'])]=True;cuff=skin&(g['nativeFlatControlPosition'][:,1]>815)&(g['nativeFlatControlPosition'][:,1]<855);fixed=np.zeros(len(p),bool);fixed[g['fixedProfileVertex']]=True
    # A rotation inferred from actual common-topology deformation, rather
    # than a pair of normals from differently reconstructed surfaces.
    bv=body['mappedPosition'];bt=body['triangles'];av=af['position'];edges=np.unique(np.sort(bt[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);i,j=edges.T;e=bv[j]-bv[i];f=av[j]-av[i];w=1/np.maximum(np.linalg.norm(e,axis=1),1e-5);cov=np.zeros((len(bv),3,3));outer=w[:,None,None]*f[:,:,None]*e[:,None,:];np.add.at(cov,i,outer);np.add.at(cov,j,outer)
    local=project_rotation(cov);L,mass=operator(bv,bt);smooth=spsolve((diags(mass)+18.**2*L).tocsc(),mass[:,None]*local.reshape(-1,9)).reshape(-1,3,3);smooth=project_rotation(smooth)
    vertex_rotation=np.einsum('ni,nijk->njk',a['afBary'],smooth[bt[a['afFace']]]);vertex_rotation=project_rotation(vertex_rotation)
    raw_offset=a['sourceOffset'];carried=np.einsum('nij,nj->ni',vertex_rotation,raw_offset);target=a['effectiveTargetAnchor'];no_rotation=target+raw_offset;body_rotation=target+carried
    np.savez_compressed(OUT/'ablations.npz',noRotation=no_rotation,bodyRotation=body_rotation,normalRotation=m['position'],bodyDerivedRotation=vertex_rotation)
    report=dict(role='Diagnostic ablations, not accepted replacement refits',inputHashes=hashes,exportedNormalsVsRecalculationMaxError=float(np.linalg.norm(normals(p,t)[t]-g['normal'],axis=2).max()),cuffFreeNormalReliefMm=h.stats(np.linalg.norm(p[~fixed&cuff]-base[~fixed&cuff],axis=1)),normalRotationMovementMm=h.stats(np.linalg.norm(a['transportedOffset']-raw_offset,axis=1)),bodyRotationMovementMm=h.stats(np.linalg.norm(carried-raw_offset,axis=1)),uvAnchorsUnchangedAcrossAblations=True,geometry={})
    for label,vertices in [('V2_normal_rotation',m['position']),('no_rotation_control',no_rotation),('body_rotation_control',body_rotation)]:
        pairs=crossing_pairs(vertices[t],vertices[t],self_faces=t);np.save(OUT/(label+'-crossings.npy'),pairs);report['geometry'][label]=dict(inclusiveIntersectionPairs=len(pairs));print(label,len(pairs),'inclusive pairs',flush=True)
    # Compare dihedral jumps on the same cuff edges, before and after relief.
    adjacency={}
    for f,tri in enumerate(t):
        for i,j in [(0,1),(1,2),(2,0)]:adjacency.setdefault(tuple(sorted(tri[[i,j]])),[]).append(f)
    pair=np.array([hits for edge,hits in adjacency.items()if len(hits)==2 and cuff[list(edge)].all()]);rough={}
    for label,vertices in [('authored_curve_baseline',base),('V2_reconstruction',p)]:
        q=vertices[t];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];angle=np.degrees(np.arccos(np.clip(np.sum(n[pair[:,0]]*n[pair[:,1]],axis=1),-1,1)));rough[label]=h.stats(angle)
    report['cuffAdjacentFacetAngleDegrees']=rough
    palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);color=palette[g['sourceMaterial'][g['sourceFace']]];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    panels=[('Authored curve / no normal relief',base),('V2 / normal relief + hard curves',p),('V2 AF / normal-based rotation',m['position']),('AF / body-derived rotation control',body_rotation)]
    im=Image.new('RGB',(2400,850),'#18202a');draw=ImageDraw.Draw(im)
    for row,view in enumerate(['front','back']):
        for col,(label,vertices)in enumerate(panels):
            layer,_,_=raster(vertices[t],view,(-180,180,795,1000),(600,370),vertex_normals=normals(vertices,t)[t],face_colors=color);im.paste(layer,(col*600,row*410+35));draw.text((col*600+12,row*410+6),view+' / '+label,font=font,fill='white')
    im.save(OUT/'reconstruction-and-frame-ablations.png');assert all(h.sha(path)==value for path,value in hashes.items());(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k]for k in report if k!='inputHashes'},indent=2),flush=True)

def focused_crotch():
    g=np.load(V2/'reconstruction/normal-map-reference.npz');m=np.load(V2/'offset-refit.npz');a=np.load(V2/'attachments.npz');trial=np.load(OUT/'ablations.npz');t=m['triangles'];p=m['position'];control=trial['bodyRotation'];vertex=307;target=a['targetAnchor'][vertex]
    palette=np.array([[111,173,195],[220,180,115],[83,111,151]]);colors=palette[g['sourceMaterial'][g['sourceFace']]];font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);im=Image.new('RGB',(1800,650),'#18202a');draw=ImageDraw.Draw(im);bounds=(-70,70,835,955);size=(600,515);scale=min(600/140,515/120)
    for col,(title,points)in enumerate([('Vanilla reconstruction',g['position']),('V2 / normal-based offset rotation',p),('Control / body-derived rotation',control)]):
        layer,_,_=raster(points[t],'front',bounds,size,vertex_normals=normals(points,t)[t],face_colors=colors);d=ImageDraw.Draw(layer)
        def xy(q):return 300+q[0]*scale,257.5-(q[1]-895)*scale
        if col:
            x,y=xy(target);gx,gy=xy(points[vertex]);d.line((x-7,y,x+7,y),fill='white',width=2);d.line((x,y-7,x,y+7),fill='white',width=2);d.line((x,y,gx,gy),fill='#ffc077',width=2);d.ellipse((gx-5,gy-5,gx+5,gy+5),fill='#ffc077')
        im.paste(layer,(col*600,45));draw.text((col*600+12,10),title,font=font,fill='white')
    draw.text((15,580),'White cross: identical UV-backed body attachment. Orange point: the same panty-edge vertex (307).',font=font,fill='white')
    draw.text((15,615),'Only the offset rotation changes between V2 and the control. The reconstruction is unchanged.',font=font,fill='white');im.save(OUT/'circled-crotch-rotation-comparison.png')
    se=set(map(tuple,np.sort(t[g['group']=='legs_skin'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));ce=set(map(tuple,np.sort(t[g['group']=='legs_gear_1'][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)));edge=np.array(sorted(se&ce));centre=p[edge].mean(1);ids=np.unique(edge[(abs(centre[:,0])<45)&(centre[:,1]>845)&(centre[:,1]<910)&(centre[:,2]>0)]);uv=ids[a['uvBackedVertex'][ids]]
    example=dict(vertex=vertex,uvBacked=bool(a['uvBackedVertex'][vertex]),sourcePositionMm=g['position'][vertex].tolist(),uvBodyTargetMm=target.tolist(),v2PositionMm=p[vertex].tolist(),bodyRotationControlPositionMm=control[vertex].tolist(),sourceOffsetMm=a['sourceOffset'][vertex].tolist(),normalBasedRotationDegrees=float(np.degrees(np.arccos(np.clip(a['sourceNormal'][vertex]@a['targetNormal'][vertex],-1,1)))),bodyDerivedRotationDegrees=float(np.degrees(np.arccos(np.clip((np.trace(trial['bodyDerivedRotation'][vertex])-1)/2,-1,1)))))
    evidence=dict(region='Shared skin/panty curve around the annotated lower front opening',sharedCurveVertices=len(ids),uvBackedVertices=len(uv),estimatedVertices=len(ids)-len(uv),uvBackedRotationOnlyMovementMm=h.stats(np.linalg.norm(p[uv]-control[uv],axis=1)),example=example)
    (OUT/'circled-region-trace.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence,indent=2),flush=True)

if __name__=='__main__':run();focused_crotch()
