"""Reuse exact finite-contact decisions only while both triangles are unchanged."""
import numpy as np


class ContactPredicateCache:
    def __init__(self, predicate, triangles, native_source):
        self.predicate=predicate
        self.triangles=np.asarray(triangles).copy()
        self.source=np.asarray(native_source).copy()
        self.entries={}
        self.hits=0
        self.misses=0

    def __call__(self, position, triangles, pairs, source=None):
        if not np.array_equal(triangles,self.triangles):
            raise ValueError('Native join provenance belongs to another mesh')
        if source is not None and source.shape!=self.source.shape:
            raise ValueError('Native join source shape differs')
        pairs=np.asarray(pairs,int).reshape(-1,2)
        geometry=position[self.triangles[pairs]]
        output=np.empty(len(pairs),bool);missing=[];keys=[];signatures=[]
        for index,(pair,points) in enumerate(zip(pairs,geometry)):
            key=(source is not None,int(pair[0]),int(pair[1]))
            signature=(points.dtype.str,points.tobytes())
            previous=self.entries.get(key)
            keys.append(key);signatures.append(signature)
            if previous is not None and previous[0]==signature:
                output[index]=previous[1];self.hits+=1
            else:missing.append(index)
        if missing:
            indices=np.asarray(missing,int)
            result=self.predicate(position,triangles,pairs[indices],source=self.source if source is not None else None)
            self.misses+=len(indices)
            for index,value in zip(indices,result):
                output[index]=value
                self.entries[keys[index]]=(signatures[index],bool(value))
        return output

    def report(self):
        return dict(hits=self.hits,misses=self.misses,currentPairEntries=len(self.entries),
                    key='Exact coordinates of both triangles, dtype and source-proof mode',
                    predicatesAndTolerancesUnchanged=True)
