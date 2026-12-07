"""Small exact triangle BVH for source/candidate layer exposure queries."""
import numpy as np

class TriangleRayTree:
    def __init__(self,triangles,leaf=16):
        self.tri=np.asarray(triangles,float);self.nodes=[]
        low=self.tri.min(1);high=self.tri.max(1);centres=(low+high)/2
        def build(ids):
            index=len(self.nodes);self.nodes.append(None);lo=low[ids].min(0);hi=high[ids].max(0)
            if len(ids)<=leaf:self.nodes[index]=(lo,hi,-1,-1,ids)
            else:
                axis=int(np.ptp(centres[ids],axis=0).argmax());order=ids[np.argsort(centres[ids,axis],kind='stable')];middle=len(order)//2
                a=build(order[:middle]);b=build(order[middle:]);self.nodes[index]=(lo,hi,a,b,None)
            return index
        self.root=build(np.arange(len(self.tri))) if len(self.tri) else -1
    def first(self,origin,direction,minimum=0.,maximum=np.inf,front_only=True):
        if self.root<0:return None
        o=np.asarray(origin,float);d=np.asarray(direction,float);best=float(maximum);hit=None;stack=[self.root]
        while stack:
            lo,hi,left,right,ids=self.nodes[stack.pop()];near=float(minimum);far=best
            for k in range(3):
                if abs(d[k])<1e-15:
                    if o[k]<lo[k]-1e-9 or o[k]>hi[k]+1e-9:far=-np.inf;break
                else:
                    a=(lo[k]-o[k])/d[k];b=(hi[k]-o[k])/d[k];near=max(near,min(a,b));far=min(far,max(a,b))
            if far<near-1e-9:continue
            if ids is None:stack.extend([left,right]);continue
            tri=self.tri[ids];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];h=np.cross(d,e2);det=np.sum(e1*h,axis=1)
            valid=abs(det)>1e-12
            if front_only:valid&=det<0
            inv=np.zeros(len(det));inv[valid]=1/det[valid];s=o-tri[:,0];u=np.sum(s*h,axis=1)*inv;c=np.cross(s,e1);v=c@d*inv;dist=np.sum(e2*c,axis=1)*inv
            valid&=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(dist>=minimum)&(dist<best)
            if valid.any():
                j=int(np.argmin(np.where(valid,dist,np.inf)));best=float(dist[j]);hit=(int(ids[j]),best,np.array([1-u[j]-v[j],u[j],v[j]]))
        return hit
