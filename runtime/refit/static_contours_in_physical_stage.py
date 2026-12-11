"""Retain recorded static skin joins using the existing shared physical basis."""
import inspect,numpy as np
from static_contour_policy import policy_pairs,skin_vertices

def install(mesh,additional_pairs=None,graph=None):
    import zone_stage_geometry
    original=zone_stage_geometry.prepare
    cells=dict(zip(original.__code__.co_freevars,original.__closure__ or []))
    if 'active_groups' not in cells:raise ValueError('Expected configured shared-physical stage')
    pairs,_=policy_pairs(mesh);skin=skin_vertices(mesh);events=[]
    pairs=np.unique(np.sort(pairs,axis=1),axis=0)
    if additional_pairs is not None:pairs=np.unique(np.sort(np.r_[pairs,np.asarray(additional_pairs,int).reshape(-1,2)],axis=1),axis=0)
    near_pair_count=0
    if graph is not None:
        from geometric_gap_spacing import GapRows
        factory=GapRows(mesh,graph);rows=factory.near_endpoint_join_rows()
        a=factory.v[rows,factory.w[rows].argmax(1)];b=factory.v[rows,factory.w[rows].argmin(1)]
        previous=len(pairs);pairs=np.unique(np.sort(np.r_[pairs,np.c_[a,b]],axis=1),axis=0);near_pair_count=len(pairs)-previous
    def prepare(*args,**kwargs):
        groups=cells['active_groups'].cell_contents
        parent=np.arange(len(mesh['position']))
        def root(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
            return i
        for group in [*groups,*pairs]:
            a=root(int(group[0]))
            for value in group[1:]:
                b=root(int(value));parent[max(a,b)]=min(a,b);a=root(a)
        used=np.unique(np.concatenate([*groups,pairs.ravel()])) if groups or len(pairs) else np.empty(0,int)
        members={}
        for vertex in used:members.setdefault(root(int(vertex)),[]).append(int(vertex))
        merged=[]
        for values in members.values():
            if len(values)<2:continue
            values.sort(key=lambda v:(not skin[v],v));merged.append(np.asarray(values,int))
        groups[:]=merged
        result=original(*args,**kwargs)
        events.append(dict(verifiedStaticPairs=len(pairs),sourceScaledNearCornerPairsAdded=near_pair_count,sharedPhysicalGroups=len(groups),skinPreferredAsOffsetOwner=True))
        return result
    zone_stage_geometry.prepare=prepare
    return events
