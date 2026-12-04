"""Vectorized identical Cartesian shared-point basis; generic spaces unchanged."""
import numpy as np
from scipy.sparse import coo_matrix
from dense_physical_sheet_coherence_v7 import shared_basis as general_basis

def shared_basis(B,groups,frozen,position,offsets=None):
    if not groups:return B
    counts=np.diff(B.indptr);triples=counts.reshape(-1,3)
    cartesian=(B.nnz==B.shape[1] and np.array_equal(B.indices,np.arange(B.shape[1])) and np.all(B.data==1.) and np.all(triples<=1) and np.all(triples==triples[:,:1]))
    if not cartesian:return general_basis(B,groups,frozen,position,offsets)
    lengths=np.asarray([len(g) for g in groups]);starts=np.r_[0,np.cumsum(lengths[:-1])];flat=np.concatenate(groups);labels=np.repeat(np.arange(len(groups)),lengths);owner=np.full(len(position),-1,int);owner[flat]=labels
    translated=position if offsets is None else position-offsets;first=np.repeat(np.asarray([g[0] for g in groups]),lengths)
    if np.linalg.norm(translated[flat]-translated[first],axis=1).max(initial=0)>1e-7:raise ValueError('Physical copies separated before shared-motion solve')
    active=triples[:,0]>0;group_active=np.logical_or.reduceat(active[flat],starts)&~np.logical_or.reduceat(frozen[flat],starts)
    ordinary=np.flatnonzero(active&(owner<0));group_column=3*(len(ordinary)+np.cumsum(group_active)-1);base=np.full(len(position),-1,int);base[ordinary]=3*np.arange(len(ordinary));base[flat]=np.where(group_active[labels],group_column[labels],-1)
    shared=flat[group_active[labels]]
    rows=np.r_[(3*ordinary[:,None]+np.arange(3)).ravel(),np.broadcast_to(3*shared[:,None,None]+np.arange(3)[None,:,None],(len(shared),3,3)).ravel()]
    columns=np.r_[(base[ordinary,None]+np.arange(3)).ravel(),np.broadcast_to(base[shared,None,None]+np.arange(3)[None,None,:],(len(shared),3,3)).ravel()]
    # Keep even the generic SVD basis's explicit zero entries, so downstream
    # sparse patterns and solver warm starts see the identical matrix.
    values=np.r_[np.ones(3*len(ordinary)),np.broadcast_to(np.eye(3),(len(shared),3,3)).ravel()]
    return coo_matrix((values,(rows,columns)),shape=(B.shape[0],3*(len(ordinary)+int(group_active.sum())))).tocsr()
