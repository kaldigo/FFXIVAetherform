"""Compare raw and filtered body-field refits of normal-reconstructed 2B gear."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from reference_surface import areas,unit,patches,evaluate,write_obj
from clean_reference import normals
from compare_af_bases import closest_surface
from compare_vanilla_bibo_uv import unfold
import build_hybrid_uv_map as h

OUT=Path('outputs/two-b-refit-v1')

def operator(v,t):
    tri=v[t];double=2*areas(tri);rows=[];cols=[];values=[];mass=np.zeros(len(v))
    for k in range(3):
        a=(k+1)%3;b=(k+2)%3;cot=np.clip(np.sum((tri[:,a]-tri[:,k])*(tri[:,b]-tri[:,k]),axis=1)/np.maximum(double,1e-12),0,100)*.5
        rows.extend([t[:,a],t[:,b]]);cols.extend([t[:,b],t[:,a]]);values.extend([cot,cot]);np.add.at(mass,t[:,k],double/6)
    a=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(v),len(v))).tocsr();return diags(np.asarray(a.sum(1)).ravel())-a,np.maximum(mass,1e-8)

def run():
    gear=np.load(OUT/'reconstruction/normal-map-reference.npz');source=np.load(OUT/'reconstruction/source-reference.npz');body=np.load('outputs/fixed-corner-wrap-v1/mapping.npz');af=np.load(h.AF)
    p=gear['position'];t=gear['triangles'];bv=body['mappedPosition'];bt=body['triangles'];av=af['position'];delta=av-bv;legs=af['group']=='legs';body_faces=np.flatnonzero(legs)
    paths=[OUT/'reconstruction/normal-map-reference.npz',h.AF,Path('outputs/fixed-corner-wrap-v1/mapping.npz')];hashes={str(path):h.sha(path)for path in paths}
    L,mass=operator(bv,bt);radius=18.;filtered=spsolve((diags(mass)+radius**2*L).tocsc(),mass[:,None]*delta)
    distance,face,bary=closest_surface(p,bv[bt[body_faces]]);face=body_faces[face];foot=np.einsum('ni,nij->nj',bary,bv[bt[face]]);offset=p-foot
    # Match skin through the shared native-UV correspondence, not by projecting
    # its gear-specific full seat onto the vanilla fit and retaining that offset.
    skinface=gear['group']=='legs_skin';skin=np.zeros(len(p),bool);skin[np.unique(t[skinface])]=True
    native_uv=unfold(source['sourceUv'],source['sourcePosition']);query=np.einsum('fci,fij->fcj',gear['sourceBarycentric'][skinface],native_uv[gear['sourceFace'][skinface]])
    af_faces,af_bary=h.addresses(body['alignedUv'][body_faces],query.reshape(-1,2));known_uv=af_faces>=0;af_faces[known_uv]=body_faces[af_faces[known_uv]]
    vertex=t[skinface].ravel()
    # UV coordinates on AF's hidden anatomy islands are not shared-skin
    # evidence. Use the saved local-grid surface correspondence there.
    supported=np.zeros(len(known_uv),bool);supported[known_uv]=body['lockedUvGuidedVertex'][bt[af_faces[known_uv]]].all(1);known_uv&=supported
    af_faces[~known_uv]=face[vertex[~known_uv]];af_bary[~known_uv]=bary[vertex[~known_uv]]
    controls,_=patches(af['sourcePosition'][bt],af['sourceNormal'],bt)
    skin_corner=evaluate(controls,af_faces,af_bary);skin_uv=np.einsum('ni,nij->nj',af_bary,af['uv'][af_faces]);skin_target=np.zeros_like(p);spread=[]
    for i in np.unique(vertex):
        hits=np.flatnonzero(vertex==i);trusted=hits[known_uv[hits]];selected=trusted if len(trusted)else hits;q=skin_corner[selected];spread.append(float(np.linalg.norm(q-q[0],axis=1).max()));skin_target[i]=q[0]
    conflicts=np.unique(vertex)[np.array(spread)>.02]
    if len(conflicts):
        print('Skin alias conflicts',len(conflicts),[(int(i),p[i].round(2).tolist(),round(spread[j],3))for j,i in enumerate(np.unique(vertex))if i in set(conflicts.tolist())][:30],flush=True)
        # These 2B crotch chart aliases are incompatible with one exact AF
        # UV target. Keep one explicit geometric estimate, never average targets.
        for i in conflicts:
            hits=np.flatnonzero(vertex==i);known_uv[hits]=False;af_faces[hits]=face[i];af_bary[hits]=bary[i]
            target=evaluate(controls,np.array([face[i]]),bary[i:i+1])[0];skin_target[i]=target;skin_corner[hits]=target;skin_uv[hits]=bary[i]@af['uv'][face[i]]
    uv=gear['uv'].copy();uv[skinface]=skin_uv.reshape(-1,3,2)
    # A screened extension of the exact skin join correction prevents a crack
    # while spreading its influence over the adjacent cloth instead of one row.
    gl,gm=operator(p,t);free=np.flatnonzero(~skin);fixed=np.flatnonzero(skin);system=diags(gm)+20.**2*gl
    original_normal=normals(bv,bt);source_n=unit(np.einsum('ni,nij->nj',bary,original_normal[bt[face]]));height=np.sum(offset*source_n,axis=1)
    variants={};diagnostics={}
    for label,field in [('raw',delta),('filtered',filtered)]:
        target=bv+field;tn=normals(target,bt);normal=unit(np.einsum('ni,nij->nj',bary,tn[bt[face]]));mapped=np.einsum('ni,nij->nj',bary,target[bt[face]])
        # Rotate the normal offset; preserve the residual along-surface offset.
        q=mapped+height[:,None]*normal+(offset-height[:,None]*source_n)
        correction=np.zeros_like(q);correction[skin]=skin_target[skin]-q[skin]
        correction[free]=spsolve(system[free][:,free].tocsc(),-system[free][:,fixed]@correction[fixed]);q+=correction;q[skin]=skin_target[skin]
        variants[label]=q
        np.savez_compressed(OUT/(label+'-refit.npz'),position=q,triangles=t,uv=uv,originalUv=gear['uv'],weights=gear['weights'],boneNames=gear['boneNames'],group=gear['group'],skinVertex=skin,sourceFace=gear['sourceFace'],sourceBarycentric=gear['sourceBarycentric'])
        write_obj(OUT/(label+'-refit.obj'),q,t,normals(q,t)[t],uv,gear['group'])
        diagnostics[label]=dict(movementMm=h.stats(np.linalg.norm(q-p,axis=1)),skinTargetErrorMm=h.stats(np.linalg.norm(q[skin]-skin_target[skin],axis=1)))
    # Locate the exposed-skin boundary nearest each stocking, and retain the
    # exact refined mesh edge IDs for subsequent curve and section diagnostics.
    edges=np.sort(t[skinface][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edges,count=np.unique(edges,axis=0,return_counts=True);rim=edges[(count==1)&(p[edges].mean(1)[:,1]<900)]
    np.savez_compressed(OUT/'transfer-fields.npz',bodyRawDelta=delta,bodyFilteredDelta=filtered,gearBodyFace=face,gearBodyBary=bary,gearNormalOffsetMm=height,skinTarget=skin_target,skinVertex=skin,stockingRimEdges=rim)
    report=dict(sourceItem='Original vanilla No.2 Type B Leggings / female Midlander / variant 1',inputHashes=hashes,filterRadiusMm=radius,method='Surface displacement field filtered before transfer; original reconstructed garment detail retained. Exposed skin uses shared UVs and the native AF authored-normal curved surface. Exact skin anchors continue into cloth through a screened join correction.',vertices=len(p),triangles=len(t),skinVertices=int(skin.sum()),skinCornersWithGeometricFallback=int((~known_uv).sum()),sourceSkinUvConflictVertices=conflicts.tolist(),sourceSkinAliasTargetSpreadBeforeFallbackMm=h.stats(spread),rimEdges=len(rim),variants=diagnostics)
    (OUT/'refit-report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':run()
