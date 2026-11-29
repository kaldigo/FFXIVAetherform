"""Wrap only unreferenced AF vertices to vanilla 4x with exact corner pins."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu,spsolve
import build_hybrid_uv_map as h
import refine_hybrid_uv_map as r
from reference_surface import write_obj
from mesh_crossings import crossing_pairs

OUT=Path('outputs/fixed-corner-wrap-v1')
SOURCE=Path('outputs/constrained-donor-map-v5/mapping.npz')

class SurfaceWrap:
    def __init__(self,m,af,vf):
        self.m=m;self.af=af;self.vf=vf;self.v=af['position'];self.t=af['triangles'];self.start=m['mappedPosition'];self.locked=m['lockedUvGuidedVertex'];self.free=~self.locked;self.ids=np.flatnonzero(self.free);self.pins=np.flatnonzero(self.locked)
        self.slots=np.full(len(self.v),'legs',dtype='<U4');self.slots[np.unique(self.t[af['group']=='top'])]='top'
        self.edges=np.unique(np.sort(self.t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);self.a,self.b=self.edges.T;self.e=self.v[self.a]-self.v[self.b];length=np.linalg.norm(self.e,axis=1);self.w=1/np.maximum(length,1e-6)
        rows=np.r_[self.a,self.b];cols=np.r_[self.b,self.a];A=coo_matrix((np.tile(self.w,2),(rows,cols)),shape=(len(self.v),len(self.v))).tocsr();self.L=diags(np.asarray(A.sum(1)).ravel())-A;self.solve=splu(self.L[self.ids][:,self.ids].tocsc());self.boundary=self.L[self.ids][:,self.pins]@self.start[self.pins]
        # Measured local scale comes only from edges between trusted corners.
        # Harmonic extension supplies the hidden region; face centres are not targets.
        trusted=self.locked[self.a]&self.locked[self.b];ratio=np.linalg.norm(self.start[self.a]-self.start[self.b],axis=1)/length
        count=np.bincount(np.r_[self.a[trusted],self.b[trusted]],weights=np.tile(self.w[trusted],2),minlength=len(self.v));total=np.bincount(np.r_[self.a[trusted],self.b[trusted]],weights=np.tile(self.w[trusted]*np.log(ratio[trusted]),2),minlength=len(self.v));known=np.flatnonzero(count>0);missing=np.flatnonzero(count==0);logscale=np.zeros(len(self.v));logscale[known]=total[known]/count[known]
        logscale[missing]=spsolve(self.L[missing][:,missing].tocsc(),-self.L[missing][:,known]@logscale[known]);self.scale=np.exp(logscale)
        _,self.mf,self.mb,_=h.bind(self.v[self.ids]*[-1,1,1],self.v,self.t,af['group'],self.slots[self.ids]);self.centre=m['centreConstrainedVertex'];self.free_centre=self.centre[self.free[self.centre]];meaningful=self.centre[self.locked[self.centre]&(abs(self.v[self.centre,0])>1)];self.centre_scale=float(np.median(self.start[meaningful,0]/self.v[meaningful,0]))
        self.surface_normals=h.safe_normals(vf['position'],vf['triangles']);self.last_face=m['vanillaFace'].copy();self.last_bary=m['vanillaBary'].copy()

    def rotations(self,p):
        ep=p[self.a]-p[self.b];outer=self.w[:,None,None]*ep[:,:,None]*self.e[:,None,:];cov=np.zeros((len(p),3,3));np.add.at(cov,self.a,outer);np.add.at(cov,self.b,outer)
        u,_,vt=np.linalg.svd(cov);fix=np.ones((len(p),3));fix[:,2]=np.linalg.det(u@vt);return(u*fix[:,None,:])@vt

    def energy(self,p):
        rot=self.rotations(p);ep=p[self.a]-p[self.b];ea=np.einsum('nij,nj->ni',rot[self.a],self.e)*self.scale[self.a,None];eb=np.einsum('nij,nj->ni',rot[self.b],self.e)*self.scale[self.b,None]
        return float(np.sum(self.w*(np.sum((ep-ea)**2,axis=1)+np.sum((ep-eb)**2,axis=1)))/2)

    def proposal(self,p):
        rot=self.rotations(p)*self.scale[:,None,None];edge=np.einsum('nij,nj->ni',(rot[self.a]+rot[self.b])/2,self.e)*self.w[:,None];rhs=np.zeros_like(p);np.add.at(rhs,self.a,edge);np.add.at(rhs,self.b,-edge);q=p.copy();q[self.ids]=self.solve.solve(rhs[self.ids]-self.boundary)
        return q

    def project(self,q):
        q=q.copy();q[self.locked]=self.start[self.locked]
        # Apply the same source-reflection field to both inferred halves.
        reflected=np.einsum('ni,nij->nj',self.mb,q[self.t[self.mf]])*[-1,1,1];q[self.ids]=.5*(q[self.ids]+reflected)
        q[self.ids],self.last_face[self.ids],self.last_bary[self.ids],_=h.bind(q[self.ids],self.vf['position'],self.vf['triangles'],self.vf['group'],self.slots[self.ids])
        q[self.free_centre,0]=self.centre_scale*self.v[self.free_centre,0];q[self.free_centre],self.last_face[self.free_centre],self.last_bary[self.free_centre]=r.plane_bind(q[self.free_centre],self.vf['position'],self.vf['triangles'],self.vf['group'])
        assert np.array_equal(q[self.locked],self.start[self.locked]);return q

    def invalid(self,q):
        normal=np.einsum('ni,nij->nj',self.last_bary,self.surface_normals[self.vf['triangles'][self.last_face]])
        facet=np.cross(q[self.t[:,1]]-q[self.t[:,0]],q[self.t[:,2]]-q[self.t[:,0]])
        return (np.sum(facet*normal[self.t].sum(1),axis=1)<-1e-8)|(np.linalg.norm(facet,axis=1)<1e-9)

    def run(self,iterations=30):
        p=self.start.copy();history=[];energy=self.energy(p)
        for iteration in range(iterations):
            proposal=self.proposal(p);accepted=False;fraction=np.ones(len(p));backtracks=0
            for backtracks in range(22):
                q=self.project(p+fraction[:,None]*(proposal-p));bad=self.invalid(q)
                if bad.any():
                    fraction[self.ids]*=.5;continue
                new_energy=self.energy(q)
                if new_energy>=energy-1e-9:fraction[self.ids]*=.5;continue
                step=float(np.linalg.norm(q[self.ids]-p[self.ids],axis=1).max());p=q;energy=new_energy;accepted=True;break
            history.append(dict(iteration=iteration+1,accepted=accepted,energy=energy,stepMm=step if accepted else 0.,localBacktracks=backtracks))
            print('Wrap',iteration+1,history[-1],flush=True)
            if not accepted or step<1e-4:break
        return p,history

def run():
    OUT.mkdir(parents=True,exist_ok=True);m=np.load(SOURCE);af=np.load(h.AF);vf=np.load(h.VF)
    paths=[SOURCE,h.AF,h.VF]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'));hashes={str(path):h.sha(path)for path in paths}
    solver=SurfaceWrap(m,af,vf);p,history=solver.run();locked=solver.locked;free=solver.free;t=solver.t
    face=m['vanillaFace'].copy();bary=m['vanillaBary'].copy();p[free],face[free],bary[free],_=h.bind(p[free],vf['position'],vf['triangles'],vf['group'],solver.slots[free]);assert np.array_equal(p[locked],m['mappedPosition'][locked])
    pairs=crossing_pairs(p[t],p[t],self_faces=t);previous_pairs=np.load(SOURCE.with_name('current-triangle-crossings.npy'));new=set(map(tuple,pairs.tolist()))-set(map(tuple,previous_pairs.tolist()))
    _,trace,_,_=r.centre_trace(solver.v,t,p,m['mode']);error=np.linalg.norm(p[t]-m['cornerTargetPosition'],axis=2);report=dict(role='Fixed-corner surface wrap of remaining local estimates',inputHashes=hashes,lockedVertices=int(locked.sum()),freeWrappedVertices=int(free.sum()),lockedPositionsBitwiseUnchanged=bool(np.array_equal(p[locked],m['mappedPosition'][locked])),lockedSurfaceAddressesBitwiseUnchanged=True,nativeCornerErrorMm=h.stats(error[m['cornerHasNativeReference']]),wrapMovementMm=h.stats(np.linalg.norm(p[free]-m['mappedPosition'][free],axis=1)),initialWrapEnergy=solver.energy(m['mappedPosition']),finalWrapEnergy=solver.energy(p),history=history,orientationScreenFlags=np.flatnonzero(r.defects(p,t,vf,af['group'])).tolist(),newIntersectionPairs=sorted(new),inclusiveIntersectionPairs=len(pairs),protectedCentreTraceMm=h.stats(abs(trace[:,0])),scope='Local scaled ARAP surface wrap of unreferenced vertices only. AF topology, original UVs, trusted native/donor targets, accepted meshes and existing wrap handoff unchanged.')
    replace=dict(mappedPosition=p,vanillaFace=face,vanillaBary=bary,cornerErrorMm=error);np.savez_compressed(OUT/'mapping.npz',**{k:m[k]for k in m.files if k not in replace},**replace,wrappedFreeVertex=free)
    write_obj(OUT/'AF-on-Vanilla-wrapped.obj',p,t,h.safe_normals(p,t)[t],af['uv'],af['group']);np.save(OUT/'triangle-crossings.npy',pairs);(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(h.sha(path)==value for path,value in hashes.items())
    print(json.dumps({k:report[k]for k in ['lockedVertices','freeWrappedVertices','wrapMovementMm','initialWrapEnergy','finalWrapEnergy','orientationScreenFlags','newIntersectionPairs','protectedCentreTraceMm']},indent=2),flush=True)

if __name__=='__main__':run()
