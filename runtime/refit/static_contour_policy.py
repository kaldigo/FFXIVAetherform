"""Read source-proven static joins without merging UVs or movement fields."""
import json
import numpy as np

def policy_pairs(mesh):
    policy=json.loads(str(mesh['contactContourPolicy']));pairs=[]
    for curve in policy.get('pairs',[]):
        for skin,u in zip(curve['skinVertex'],curve['skinParameter']):
            matches=[cloth for cloth,v in zip(curve['clothVertex'],curve['clothParameter']) if abs(u-v)<1e-8]
            if len(matches)==1 and skin!=matches[0]:pairs.append([int(skin),int(matches[0])])
    return np.asarray(pairs,int).reshape(-1,2),policy

def skin_vertices(mesh):
    _,policy=policy_pairs(mesh);skin=np.isin(mesh['sourceFace'],policy['skinNativeFaces']);mask=np.zeros(len(mesh['position']),bool);mask[np.unique(mesh['triangles'][skin])]=True
    return mask
