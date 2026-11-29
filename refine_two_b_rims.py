"""Keep stocking-rim displacement smooth while following curved AF thigh sections."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from reference_surface import patches,evaluate,unit,write_obj
from clean_reference import normals
from compare_af_bases import closest_surface
from refine_hybrid_uv_map import plane_bind
from refit_two_b_trial import OUT,operator
from review_two_b_trial import loops
import build_hybrid_uv_map as h

def curved_af(af):
    t=af['triangles'];v=af['sourcePosition'];controls,_=patches(v[t],af['sourceNormal'],t)
    # Four patches per native AF triangle, evaluated from its authored-normal surface.
    bc=np.array([[[1,0,0],[.5,.5,0],[.5,0,.5]],[[.5,.5,0],[0,1,0],[0,.5,.5]],[[.5,0,.5],[0,.5,.5],[0,0,1]],[[.5,.5,0],[0,.5,.5],[.5,0,.5]]])
    source=np.repeat(np.flatnonzero(af['group']=='legs'),4);bary=np.tile(bc,(int((af['group']=='legs').sum()),1,1));tri=evaluate(controls,np.repeat(source,3),bary.reshape(-1,3)).reshape(-1,3,3)
    vp,inv=np.unique(tri.reshape(-1,3).round(8),axis=0,return_inverse=True)
    return controls,vp,inv.reshape(-1,3),source,bary

def run():
    g=np.load(OUT/'reconstruction/normal-map-reference.npz');f=np.load(OUT/'transfer-fields.npz');af=np.load(h.AF);body=np.load('outputs/fixed-corner-wrap-v1/mapping.npz');p=g['position'];t=g['triangles'];skin=f['skinVertex'];controls,vp,vt,parent,parent_bc=curved_af(af)
    ids=np.flatnonzero(skin);skin_initial=evaluate(controls,f['gearBodyFace'][ids],f['gearBodyBary'][ids]);skin_initial_all=np.zeros_like(p);skin_initial_all[ids]=skin_initial
    rimloops=[loop for loop in loops(f['stockingRimEdges'])if len(loop)>50 and abs(p[loop,0].mean())>50 and p[loop,1].max()<850];assert len(rimloops)==2
    L,mass=operator(p,t);system=diags(mass)+20.**2*L;cloth=np.flatnonzero(~skin)
    # Establish the raw control using the same curved AF skin target. This
    # isolates the field/rim-guide change from the earlier UV-island trial.
    report=dict(rimLoops=[loop.tolist()for loop in rimloops],method='Filter only rim displacement relative to the original curve, then bind to an exact Y section of the authored-normal AF surface. Continue over adjacent skin/cloth; do not smooth the garment geometry.',skinGeometry='Projection through the preserved vanilla-to-AF surface correspondence onto the curved AF body; the earlier direct-UV skin trial is retained as diagnostic history.',skinUvStatus='Provisional corner-sampled AF UVs; production atlas seam splitting and textured validation remain.',motionStatus='Original named weights preserved by source interpolation; animation, physics and in-game export not validated.')
    for label,base_name in [('geometry-raw','raw'),('geometry-filtered','filtered')]:
        old=np.load(OUT/(base_name+'-refit.npz'));target=skin_initial_all.copy();rim_target={}
        if label=='geometry-filtered':
            for loop in rimloops:
                curve=p[loop];edge=np.linalg.norm(np.roll(curve,-1,axis=0)-curve,axis=1);arc=np.r_[0,np.cumsum(edge)];u=np.linspace(0,arc[-1],256,endpoint=False);delta=skin_initial_all[loop]-curve
                sampled=np.stack([np.interp(u,arc,np.r_[delta[:,axis],delta[0,axis]])for axis in range(3)],axis=1);smooth=gaussian_filter1d(sampled,sigma=8,axis=0,mode='wrap');filtered_delta=np.stack([np.interp(arc[:-1],np.r_[u,arc[-1]],np.r_[smooth[:,axis],smooth[0,axis]])for axis in range(3)],axis=1);guess=curve+filtered_delta
                side=np.sign(curve[:,0].mean());allowed=np.flatnonzero(vp[vt].mean(1)[:,0]*side>0)
                # plane_bind operates on X; swap X/Y for exact horizontal sections.
                q,_,_=plane_bind(guess[:,[1,0,2]],vp[:,[1,0,2]],vt[allowed],np.full(len(allowed),'legs'));q=q[:,[1,0,2]];target[loop]=q;rim_target.update({int(i):row for i,row in zip(loop,q)})
            rim=np.concatenate(rimloops);free=np.setdiff1d(ids,rim);correction=np.zeros_like(p);correction[rim]=target[rim]-skin_initial_all[rim]
            correction[free]=spsolve(system[free][:,free].tocsc(),-system[free][:,rim]@correction[rim]);target[ids]=skin_initial_all[ids]+correction[ids]
            _,ff,bb=closest_surface(target[ids],vp[vt]);target[ids]=np.einsum('ni,nij->nj',bb,vp[vt[ff]])
            for i,q in rim_target.items():target[i]=q
        # Apply the same exact skin constraints to either field, extending
        # the correction smoothly onto its adjoining clothing components.
        q=old['position'].copy();correction=np.zeros_like(q);correction[ids]=target[ids]-q[ids];correction[cloth]=spsolve(system[cloth][:,cloth].tocsc(),-system[cloth][:,ids]@correction[ids]);q+=correction;q[ids]=target[ids]
        # UV values here are a geometry-trial candidate. Source cloth UVs are
        # untouched; a production skin atlas needs its seam splits validated.
        _,ff,bb=closest_surface(q[ids],vp[vt]);source_bc=np.einsum('ni,nij->nj',bb,parent_bc[ff]);skin_uv=np.einsum('ni,nij->nj',source_bc,af['uv'][parent[ff]]);vertex_uv=np.zeros((len(p),2));vertex_uv[ids]=skin_uv;uv=g['uv'].copy();skinface=g['group']=='legs_skin';uv[skinface]=vertex_uv[t[skinface]]
        np.savez_compressed(OUT/(label+'.npz'),position=q,triangles=t,uv=uv,originalUv=g['uv'],weights=g['weights'],boneNames=g['boneNames'],group=g['group'],skinVertex=skin,sourceFace=g['sourceFace'],sourceBarycentric=g['sourceBarycentric'])
        write_obj(OUT/(label+'.obj'),q,t,normals(q,t)[t],uv,g['group']);report[label]=dict(movementFromReconstructionMm=h.stats(np.linalg.norm(q-p,axis=1)),skinCurvedAfSurfaceErrorMm=h.stats(closest_surface(q[ids],vp[vt])[0]))
    np.savez_compressed(OUT/'af-curved-leg-guide.npz',position=vp,triangles=vt,parentAfFace=parent,parentAfBary=parent_bc)
    (OUT/'rim-guide-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({key:value for key,value in report.items()if key!='rimLoops'},indent=2),flush=True)

if __name__=='__main__':run()
