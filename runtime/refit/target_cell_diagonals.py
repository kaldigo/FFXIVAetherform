"""Choose internal cell diagonals compatible with source and mapped skin shape."""
import numpy as np

def optimize(mesh,target,target_normal,faces):
    t=mesh['triangles'].copy();bary=mesh['sourceBarycentric'].copy();parent=mesh['sourceFace'];records=[]
    source=mesh['sourcePosition'];source_normal=mesh['sourceNormal']
    for f in faces:
        f=int(f);native=int(parent[f]);old=t[f].copy();candidates=[]
        native_cross=np.cross(source[native,1]-source[native,0],source[native,2]-source[native,0]);winding=np.sign(native_cross@source_normal[native].mean(0))
        for u,v in old[[[0,1],[1,2],[2,0]]]:
            neighbours=np.flatnonzero((t==u).any(1)&(t==v).any(1)&(np.arange(len(t))!=f)&(parent==native))
            if len(neighbours)!=1:continue
            other=int(neighbours[0]);x=int(old[(old!=u)&(old!=v)][0]);y=int(t[other][(t[other]!=u)&(t[other]!=v)][0])
            if len({x,y,int(u),int(v)})!=4:continue
            cells=np.array([[x,y,u],[y,x,v]])
            addresses={}
            for ff in [f,other]:
                for vertex,bc in zip(t[ff],bary[ff]):
                    if int(vertex) in addresses and not np.allclose(addresses[int(vertex)],bc,atol=1e-10,rtol=0):raise ValueError('Native cell vertex has inconsistent barycentric lineage')
                    addresses[int(vertex)]=bc
            cb=np.array([[addresses[int(vertex)] for vertex in cell] for cell in cells]);xy=cb[:,:,1:]
            signed=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,1,1]-xy[:,0,1])*(xy[:,2,0]-xy[:,0,0])
            if signed[0]<0:cells=cells[:,[0,2,1]];cb=cb[:,[0,2,1]];signed=-signed
            # Both native triangles must have consistent winding. Reject a
            # concave source quadrilateral instead of overlapping its cells.
            if (signed<=1e-12).any():continue
            oldbc=bary[[f,other],:,1:];oldarea=np.abs((oldbc[:,1,0]-oldbc[:,0,0])*(oldbc[:,2,1]-oldbc[:,0,1])-(oldbc[:,1,1]-oldbc[:,0,1])*(oldbc[:,2,0]-oldbc[:,0,0])).sum()
            if not np.isclose(signed.sum(),oldarea,atol=1e-10,rtol=0):continue
            normals=np.cross(target[cells[:,1]]-target[cells[:,0]],target[cells[:,2]]-target[cells[:,0]]);expected=winding*target_normal[cells].mean(1)
            cosine=np.einsum('ni,ni->n',normals,expected)/np.maximum(np.linalg.norm(normals,axis=1)*np.linalg.norm(expected,axis=1),1e-20)
            if (cosine<=.01).any():continue
            # Reconstructed source geometry must also keep its outward side.
            p=mesh['position'];pn=np.cross(p[cells[:,1]]-p[cells[:,0]],p[cells[:,2]]-p[cells[:,0]])
            if (pn@native_cross<=1e-10).any():continue
            candidates.append((float(cosine.min()),other,cells,cb))
        if not candidates:continue
        score,other,cells,cb=max(candidates,key=lambda row:row[0]);t[[f,other]]=cells;bary[[f,other]]=cb
        records.append(dict(faces=[f,other],nativeFace=native,minimumTargetCosine=score,sourceBarycentricAreaRetained=True))
    return t,bary,records
