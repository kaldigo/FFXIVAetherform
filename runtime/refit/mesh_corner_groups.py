"""Stable corner incidence without rescanning every corner for each vertex."""
import numpy as np


def corner_groups(vertex,mask=None):
    vertex=np.asarray(vertex)
    indices=np.arange(len(vertex)) if mask is None else np.flatnonzero(mask)
    if not len(indices):return
    order=indices[np.argsort(vertex[indices],kind='stable')]
    starts=np.r_[0,np.flatnonzero(np.diff(vertex[order]))+1,len(order)]
    for start,end in zip(starts[:-1],starts[1:]):
        hits=order[start:end]
        yield vertex[hits[0]],hits
