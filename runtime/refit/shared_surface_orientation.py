"""Existing local orientation repair in shared physical-point coordinates."""
import numpy as np
from scipy.sparse import coo_matrix

def build(engine):
    from pathlib import Path
    source=(Path(engine)/'tools/zone-analysis/zone_orientation_repair.py').read_text()
    old='    free=patch[~fixed[patch]];local=np.flatnonzero(np.isin(t,free).any(1)&valid)'
    new='''    free=patch[~fixed[patch]]
    for group in physical_groups:
        if np.isin(group,free).any():
            if fixed[group].any():free=np.setdiff1d(free,group)
            else:free=np.union1d(free,group)
    local=np.flatnonzero(np.isin(t,free).any(1)&valid)'''
    assert source.count(old)==1;source=source.replace(old,new)
    marker='    index=np.full(len(p),-1,int);index[free]=np.arange(len(free));result=q.copy();history=[]'
    inserted='''    representative=np.arange(len(free))
    for group in physical_groups:
        local_group=np.searchsorted(free,group)
        if np.isin(group,free).all():representative[local_group]=local_group[0]
    _,columns=np.unique(representative,return_inverse=True)
    rows=np.arange(3*len(free));S=coo_matrix((np.ones(len(rows)),(rows,(columns[:,None]*3+np.arange(3)).ravel())),shape=(len(rows),3*(int(columns.max())+1))).tocsr()
    H=(S.T@H@S).tocsc()
'''
    assert source.count(marker)==1;source=source.replace(marker,inserted+marker)
    marker='        authority=np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel());used=authority>1e-10'
    assert source.count(marker)==1;source=source.replace(marker,'        A=A@S\n'+marker)
    source=source.replace('change=delta.reshape(-1,3)','change=np.asarray(S@delta).reshape(-1,3)')
    namespace={'physical_groups':[]};exec(compile(source,'shared-physical-orientation','exec'),namespace)
    def repair(p,t,q,reference,fixed,groups):
        namespace['physical_groups']=groups
        return namespace['repair'](p,t,q,reference,fixed)
    return repair
