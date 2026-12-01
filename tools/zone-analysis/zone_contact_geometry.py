"""Distinguish finite triangle penetration from boundary-only contact.

Raw contact pairs remain available. A single touching point or coincident
boundary edge is not an intersection through either triangle's interior.
"""
import numpy as np

def barycentric(point,tri):
    a,b=tri[1]-tri[0],tri[2]-tri[0];v=point-tri[0];aa,ab,bb=a@a,a@b,b@b;det=aa*bb-ab*ab
    if det<=1e-24:return np.array([-1.,-1,-1])
    u=(v@a*bb-v@b*ab)/det;w=(v@b*aa-v@a*ab)/det
    return np.array([1-u-w,u,w])

def proper(a,b,tolerance=1e-6):
    n=np.cross(a[1]-a[0],a[2]-a[0]);m=np.cross(b[1]-b[0],b[2]-b[0]);ln,lm=np.linalg.norm(n),np.linalg.norm(m)
    if min(ln,lm)<=1e-12:return False
    n/=ln;m/=lm;da=(b-a[0])@n;db=(a-b[0])@m
    if np.linalg.norm(np.cross(n,m))<1e-9 and np.abs(da).max()<=tolerance:
        axes=[j for j in range(3) if j!=int(np.argmax(abs(n)))];polygon=list(a[:,axes]);clip=b[:,axes];orientation=np.cross(clip[1]-clip[0],clip[2]-clip[0])
        for i in range(3):
            start,end=clip[i],clip[(i+1)%3];edge=end-start;previous=polygon;polygon=[]
            if not previous:return False
            signed=lambda x:float(np.cross(edge,x-start))*np.sign(orientation)
            last=previous[-1];dl=signed(last)
            for point in previous:
                d=signed(point)
                if (d>=0)!=(dl>=0):polygon.append(last+(point-last)*(dl/(dl-d)))
                if d>=0:polygon.append(point)
                last,dl=point,d
        if len(polygon)<3:return False
        poly=np.asarray(polygon);poly=poly-poly[0];area=abs(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))/2
        return bool(area>tolerance**2)
    points=[]
    for tri,other,distance in [(a,b,db),(b,a,da)]:
        scale=max(float(np.linalg.norm(np.roll(other,-1,axis=0)-other,axis=1).max()),1e-12);eps=tolerance/scale
        for i in range(3):
            j=(i+1)%3;x,y=tri[i],tri[j];dx,dy=distance[i],distance[j]
            if abs(dx)<=tolerance and barycentric(x,other).min()>=-eps:points.append(x)
            if dx*dy<0:
                point=x+(y-x)*(dx/(dx-dy))
                if barycentric(point,other).min()>=-eps:points.append(point)
    if len(points)<2:return False
    points=np.asarray(points);distance=np.linalg.norm(points[:,None]-points[None,:],axis=2);i,j=np.unravel_index(distance.argmax(),distance.shape)
    if distance[i,j]<=tolerance:return False
    middle=(points[i]+points[j])/2
    ea=tolerance/max(float(np.linalg.norm(np.roll(a,-1,axis=0)-a,axis=1).max()),1e-12);eb=tolerance/max(float(np.linalg.norm(np.roll(b,-1,axis=0)-b,axis=1).max()),1e-12)
    return bool(barycentric(middle,a).min()>ea or barycentric(middle,b).min()>eb)

def proper_mask(p,t,pairs):
    return np.array([proper(p[t[a]],p[t[b]]) for a,b in pairs],bool)
