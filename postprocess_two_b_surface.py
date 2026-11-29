"""Separate source-relative curvature post-process; V3 inputs remain immutable."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from PIL import Image, ImageDraw, ImageFont
from refit_two_b_trial import operator
from clean_reference import normals
from reference_surface import write_obj, areas
from mesh_crossings import crossing_pairs
from surface_diagnostics import raster
import build_hybrid_uv_map as h

SOURCE=Path('outputs/two-b-edge-refit-v3')
OUT=Path('outputs/two-b-surface-postprocess-v1')
RADIUS=12.0
FIDELITY_RADIUS=5.0

def curvature_system(p,t,q,rotation):
    L,mass=operator(p,t)
    # Source-coordinate differential vectors retain the reconstructed relief.
    # Smooth changes in differential shape (including intended AF stretch)
    # survive; only their local residual is offered for correction.
    expected=np.einsum('nij,nj->ni',rotation,L@p)
    defect=(L@q-expected)/mass[:,None]
    low=spsolve((diags(mass)+RADIUS**2*L).tocsc(),mass[:,None]*defect)
    excess=defect-low
    target=L@q-mass[:,None]*excess
    Q=L.T@diags(1/mass)@L+diags(mass/FIDELITY_RADIUS**4)
    rhs=L.T@((target-L@q)/mass[:,None])
    return L,mass,expected,low,excess,Q,rhs

def review(g,before,after,move,protected):
    t=g['triangles'];palette=np.array([[111,173,195],[220,180,115],[83,111,151]])
    material=np.where(g['group']=='legs_skin',0,np.where(g['group']=='legs_gear_1',1,2));color=palette[material]
    # Displacement scale is fixed in mm and stated on the figure.
    value=np.clip(move[t].mean(1)/2.,0,1)
    heat=np.c_[40+215*value,80+100*(1-value),220*(1-value)+30*value].astype(np.uint8)
    im=Image.new('RGB',(1800,1200),'#18202a');d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    for row,(view,label,bounds) in enumerate([('front','Front',(-180,180,790,1000)),('back','Rear',(-180,180,790,1000)),('side','Side',(-125,135,790,930))]):
        for col,(title,v,c) in enumerate([('Before',before,color),('After',after,color),('Movement: blue 0 / red 2 mm',after,heat)]):
            layer,face,bc=raster(v[t],view,bounds,(600,340),vertex_normals=normals(v,t)[t],face_colors=c)
            if col==2:
                pixels=np.array(layer);valid=face>=0
                mm=np.sum(bc[valid]*move[t[face[valid]]],axis=1);u=np.clip(mm/2.,0,1)
                pixels[valid]=np.c_[40+215*u,80+100*(1-u),220*(1-u)+30*u].astype(np.uint8)
                layer=Image.fromarray(pixels)
            im.paste(layer,(col*600,row*380+35));d.text((col*600+10,row*380+7),label+' / '+title,font=font,fill='white')
    d.text((12,1155),'UV points, panty edges, native controls and stocking profile curves fixed. Fresh geometry normals.',font=font,fill='white');im.save(OUT/'before-after-movement.png')

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[SOURCE/'refit.npz',SOURCE/'attachments.npz',SOURCE/'reconstruction/normal-map-reference.npz',h.AF,h.VF,Path('outputs/fixed-corner-wrap-v1/mapping.npz')]
    hashes={str(path):h.sha(path) for path in paths}
    g=dict(np.load(SOURCE/'refit.npz'));a=np.load(SOURCE/'attachments.npz');s=np.load(SOURCE/'reconstruction/normal-map-reference.npz')
    p=s['position'];q=g['position'];t=g['triangles'];pin=a['uvBackedVertex'].copy();pin[a['edgeVertex']]=True;pin[s['fixedProfileVertex']]=True
    edges=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);unique,count=np.unique(edges,axis=0,return_counts=True);pin[np.unique(unique[count==1])]=True
    # Also protect every material boundary, including the stocking rim.
    masks=[]
    for group in np.unique(g['group']):
        mask=np.zeros(len(q),bool);mask[np.unique(t[g['group']==group])]=True;masks.append(mask)
    pin[np.sum(masks,axis=0)>1]=True
    L,mass,expected,low,excess,Q,rhs=curvature_system(p,t,q,a['bodyRotation'])
    free=np.flatnonzero(~pin);c=np.zeros_like(q);c[free]=spsolve(Q[free][:,free].tocsc(),rhs[free]);maximum=float(np.linalg.norm(c,axis=1).max());cap=min(1.,2./max(maximum,1e-12))
    normal=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]);history=[];accepted=0.;result=q.copy()
    for alpha in [cap,cap*.5,cap*.25,cap*.125,0.]:
        trial=q+alpha*c;cross=np.cross(trial[t[:,1]]-trial[t[:,0]],trial[t[:,2]]-trial[t[:,0]]);bad=(np.sum(cross*normal,axis=1)<=0)|(np.linalg.norm(cross,axis=1)<1e-9)
        pairs=crossing_pairs(trial[t],trial[t],self_faces=t) if not bad.any() else []
        history.append(dict(fraction=alpha,reversedOrCollapsed=int(bad.sum()),intersections=len(pairs)))
        print(history[-1],flush=True)
        if not bad.any() and not len(pairs):result=trial;accepted=alpha;break
    displacement=result-q;movement=np.linalg.norm(displacement,axis=1);assert np.array_equal(result[pin],q[pin])
    # Frozen desired low-frequency morph is used for a before/after metric.
    energy=lambda v:float(np.sum(mass[:,None]*(((L@v-expected)/mass[:,None])-low)**2))
    g['position']=result;np.savez_compressed(OUT/'refit.npz',**g)
    np.savez_compressed(OUT/'postprocess.npz',before=q,displacement=displacement,movementMm=movement,protectedVertex=pin,uvBackedVertex=a['uvBackedVertex'],sourceExcessCurvature=excess,lowFrequencyMorphCurvature=low)
    write_obj(OUT/'2B-AF-surface-postprocessed.obj',result,t,normals(result,t)[t],g['uv'],g['group'])
    report=dict(status='Separate source-relative curvature review trial',inputHashes=hashes,referenceRadiusMm=RADIUS,fidelityRadiusMm=FIDELITY_RADIUS,protectedVertices=int(pin.sum()),freeVertices=len(free),fixedUvVertices=int(a['uvBackedVertex'].sum()),protectedMaximumMovementMm=float(movement[pin].max()),movementAllMm=h.stats(movement),movementFreeMm=h.stats(movement[free]),movedVerticesOver001Mm=int((movement>.01).sum()),excessCurvatureEnergyBefore=energy(q),excessCurvatureEnergyAfter=energy(result),acceptedFraction=accepted,lineSearch=history,minimumTriangleAreaMm2=float(areas(result[t]).min()),note='Post-process changes free surface positions; previous transported offset lengths are not an exact invariant there. Fixed UV attachments, opening curves, native controls and bulge profile vertices remain exact. Source-relative differential reference is approximate under nonuniform stretch, not a unique correct surface.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');review(g,q,result,movement,pin)
    assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
