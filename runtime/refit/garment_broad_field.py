"""Bounded local broad-shaping fits in source millimetres."""
import numpy as np
from scipy.spatial import cKDTree

def local_quadratic(position,values,known,component,normal,mass,vertices,radius_mm=30.):
    result=np.zeros_like(values);fallback=0
    for label in np.unique(component[vertices]):
        ids=vertices[component[vertices]==label];samples=ids[known[ids]]
        if not len(samples):raise ValueError('Skin component has no native body correspondence')
        tree=cKDTree(position[samples])
        for i in ids:
            radius=radius_mm
            for attempt in range(3):
                local=np.asarray(tree.query_ball_point(position[i],radius),int);neighbors=samples[local];neighbors=neighbors[(normal[neighbors]@normal[i])>.35]
                if len(neighbors)>=8:break
                radius*=1.5
            if len(neighbors)<6:
                fallback+=1;_,near=tree.query(position[i],k=min(8,len(samples)));neighbors=samples[np.atleast_1d(near)]
            dp=(position[neighbors]-position[i])/radius;distance=np.linalg.norm(dp,axis=1);w=mass[neighbors]*np.maximum(1-distance,1e-3)**4;w/=w.max()
            axis=np.eye(3)[np.argmin(abs(normal[i]))];u=np.cross(normal[i],axis);u/=np.linalg.norm(u);v=np.cross(normal[i],u);x=dp@u;y=dp@v;A=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y];Aw=A*np.sqrt(w)[:,None];bw=values[neighbors]*np.sqrt(w)[:,None]
            if np.linalg.matrix_rank(Aw,tol=np.linalg.norm(Aw,2)*1e-5)<6:
                A=A[:,:3];Aw=A*np.sqrt(w)[:,None];fallback+=1
            if np.linalg.matrix_rank(Aw,tol=np.linalg.norm(Aw,2)*1e-5)<A.shape[1]:
                A=A[:,:1];Aw=A*np.sqrt(w)[:,None];fallback+=1
            coefficients=np.linalg.lstsq(Aw,bw,rcond=1e-7)[0]
            result[i]=np.clip(coefficients[0],values[neighbors].min(0),values[neighbors].max(0))
    return result,fallback

def interpolate_native_gaps(position,triangles,values,known,vertices):
    from garment_geometry import operator
    from scipy.sparse.linalg import spsolve
    L,_=operator(position,triangles);free=vertices[~known[vertices]];pins=vertices[known[vertices]];result=values.copy()
    if len(free):result[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,pins]@result[pins])
    if not np.isfinite(result[vertices]).all():raise ValueError('Native shaping has an unsupported reference gap')
    return result


def preserve_affine_moments(position,original,filtered,known,component,mass,vertices):
    result=filtered.copy()
    for label in np.unique(component[vertices]):
        ids=vertices[component[vertices]==label];valid=ids[known[ids]];centre=np.average(position[valid],axis=0,weights=mass[valid]);scale=max(float(np.linalg.norm(position[valid]-centre,axis=1).max()),1.)
        A=np.c_[np.ones(len(valid)),(position[valid]-centre)/scale];w=np.sqrt(mass[valid]);correction=np.linalg.lstsq(A*w[:,None],(original[valid]-result[valid])*w[:,None],rcond=1e-7)[0];result[ids]+=np.c_[np.ones(len(ids)),(position[ids]-centre)/scale]@correction
    return result
