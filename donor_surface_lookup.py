"""Boundary-conforming donor UV continuation onto unobserved vanilla surface."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from shapely import union_all
from shapely.geometry import Polygon
import triangle
import build_hybrid_uv_map as h
from compare_af_bases import closest_surface
from refine_hybrid_uv_map import KEYS

OUT=Path('outputs/donor-lookup-v1')

def domain(uv):
    return union_all([Polygon(t)for t in uv if abs(np.linalg.det((t[1:]-t[0])))>1e-13],grid_size=1e-10)

def tessellate(poly,area=1e-6):
    allq=[];allt=[]
    parts=list(poly.geoms)if hasattr(poly,'geoms')else [poly]
    for part in parts:
        if part.area<1e-7:continue
        part=part.buffer(1e-8,join_style=2).buffer(-1e-8,join_style=2).simplify(1e-8,preserve_topology=True)
        vertices=[];segments=[];holes=[]
        for i,ring in enumerate([part.exterior,*part.interiors]):
            coords=np.array(ring.coords)[:-1];start=len(vertices);vertices.extend(coords)
            segments.extend([(start+j,start+(j+1)%len(coords))for j in range(len(coords))])
            if i:holes.append(list(Polygon(ring).representative_point().coords)[0])
        args=dict(vertices=np.array(vertices),segments=np.array(segments))
        if holes:args['holes']=np.array(holes)
        mesh=triangle.triangulate(args,f'pa{area:.9f}')
        allt.append(mesh['triangles']+sum(map(len,allq)));allq.append(mesh['vertices'])
    return np.concatenate(allq),np.concatenate(allt)

def build():
    OUT.mkdir(parents=True,exist_ok=True);vf=np.load(h.VF);data=np.load('outputs/uv-boundary-alignment-v1/registered-donors.npz')
    flat,uv,valid=h.native_material_surface(vf);valid&=(vf['originalWorkingFace']>=0)&np.char.endswith(vf['group'],'_skin')
    result={};report={};hashes={str(p):h.sha(p)for p in [h.VF,Path('outputs/uv-boundary-alignment-v1/registered-donors.npz')]}
    for slot in ['top','legs']:
        fs=np.flatnonzero(valid&(vf['group']==slot+'_skin'));native_domain=domain(uv[fs])
        for key in ['lunar_top','lunar_legs','sunset','socialite_top','socialite_legs','viera_top','viera_legs']:
            if ('legs' if 'legs' in key else 'top')!=slot:continue
            missing=domain(data[key+'_uv']).difference(native_domain)
            q,t=tessellate(missing);raw,ok=h.locate(data[key+'_uv'],q,data[key+'_p']);assert ok.all(),(key,int((~ok).sum()))
            target,known=h.locate(uv[fs],q,flat[fs]);delta=np.zeros_like(raw);delta[known]=target[known]-raw[known]
            edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
            w=1/np.maximum(np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1),1e-8);a=coo_matrix((np.tile(w,2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(q),len(q))).tocsr();L=diags(np.asarray(a.sum(1)).ravel())-a
            # A small prior keeps unsupported islands on the existing registered donor.
            free=np.flatnonzero(~known);fixed=np.flatnonzero(known);screen=.01
            delta[free]=spsolve((L[free][:,free]+screen*diags(np.ones(len(free)))).tocsc(),-L[free][:,fixed]@delta[fixed])
            corrected=raw+delta
            result[key+'_uv']=q[t];result[key+'_p']=corrected[t]
            _,label=connected_components(a,directed=False);unsupported=~np.isin(label,np.unique(label[known]))
            report[key]=dict(vertices=len(q),faces=len(t),nativeBoundaryPins=int(known.sum()),unsupportedVertices=int(unsupported.sum()),correctionMm=h.stats(np.linalg.norm(delta,axis=1)))
            print(key,report[key],flush=True)
    np.savez_compressed(OUT/'boundary-donors.npz',**result);(OUT/'report.json').write_text(json.dumps(dict(inputHashes=hashes,donors=report,scope='Estimated continuation, not independent native UV evidence. Tiny numerical polygon slivers below 1e-7 UV area are omitted; missing lookups fall through to another donor or the local grid.'),indent=2)+'\n')
    assert all(h.sha(p)==value for p,value in hashes.items())

class DonorLookup:
    """One physical donor sample has one canonical UV branch and one target.

    Native skin is never an admissible projection face. The caller must
    preserve direct native bindings and use this only for missing coverage.
    """
    def __init__(self,vf):
        self.vf=vf;self.data=np.load(OUT/'boundary-donors.npz');self.source=np.load('outputs/uv-boundary-alignment-v1/registered-donors.npz')
        self.flat,self.native_uv,self.native=h.native_material_surface(vf)
        self.native&=(vf['originalWorkingFace']>=0)&np.char.endswith(vf['group'],'_skin')
        self.allowed={slot:np.flatnonzero(np.char.startswith(vf['group'],slot)&~self.native)for slot in ['top','legs']}
        self.alias={}
        for key in KEYS[2:]:
            p=self.source[key+'_p'];uv=self.source[key+'_uv'];_,inv=np.unique(p.reshape(-1,3).round(6),axis=0,return_inverse=True);t=inv.reshape(-1,3);edges={};vertices={}
            for f in range(len(t)):
                for c in range(3):vertices.setdefault(int(t[f,c]),[]).append(uv[f,c])
                for i,j in [(0,1),(1,2),(2,0)]:
                    a,b=int(t[f,i]),int(t[f,j]);i,j=(i,j)if a<b else(j,i)
                    edges.setdefault(tuple(sorted((a,b))),[]).append(uv[f,[i,j]])
            self.alias[key]=(t,vertices,edges)

    def canonical(self,key,q):
        """Resolve UV seam aliases by shared donor edge identity, never XYZ means."""
        f,b=h.addresses(self.source[key+'_uv'],q);result=q.copy();t,vertices,edges=self.alias[key]
        for row in np.flatnonzero(f>=0):
            weights=b[row];source=t[f[row]];zero=np.flatnonzero(weights<1e-7)
            if len(zero)>=2:
                aliases=vertices[int(source[weights.argmax()])];result[row]=min(aliases,key=lambda x:tuple(x))
            elif len(zero)==1:
                ii=np.flatnonzero(weights>=1e-7);order=np.argsort(source[ii]);ii=ii[order];edge=tuple(source[ii]);fraction=weights[ii[1]]/weights[ii].sum()
                aliases=edges[edge];branch=min(aliases,key=lambda x:tuple(x.ravel()));result[row]=(1-fraction)*branch[0]+fraction*branch[1]
        return result

    def sample(self,key,q):
        canonical=self.canonical(key,q);p,found=h.locate(self.data[key+'_uv'],canonical,self.data[key+'_p'])
        return p,found,canonical

    def bind(self,key,p):
        slot='legs'if 'legs'in key else 'top';fs=self.allowed[slot]
        distance,face,bary=closest_surface(p,self.flat[fs]);face=fs[face]
        result=np.einsum('ni,nij->nj',bary,self.vf['position'][self.vf['triangles'][face]])
        assert not self.native[face].any()
        return result,face,bary,distance

if __name__=='__main__':build()
