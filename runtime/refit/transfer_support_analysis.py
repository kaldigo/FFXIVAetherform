"""Transfer compiled source operations by native face/barycentric lineage."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from reference_surface import areas
from garment_analysis import digest


def transfer(reference,compiled,dense_source):
    g=np.load(reference);root=Path(compiled);w=np.load(root/'working.npz');facts=np.load(root/'facts.npz');old=np.load(dense_source);summary=json.loads((root/'summary.json').read_text())
    if str(g['sourceModelHash'])!=summary['sourceHash']:raise ValueError('Support analysis belongs to another source model')
    # The prepared source keeps native mesh faces in original index order.
    source_keys={};native=np.zeros(len(g['sourceMesh']),int)
    for mid in np.unique(g['sourceMesh']):
        ids=np.flatnonzero(g['sourceMesh']==mid)
        for local,face in enumerate(ids):source_keys[(int(mid),int(local*3))]=int(face)
    cell=w['factWorkingCell'];old_operations=w['operations'];old_parent=np.array([source_keys[(int(m),int(first))] for m,first in zip(w['mesh'][cell],w['first'][cell])])
    bary=np.einsum('fci,fij->fcj',w['factWorkingBary'],w['bary'][cell]);replayed=np.einsum('fci,fij->fcj',bary,g['sourcePosition'][old_parent])
    error=float(np.linalg.norm(replayed-old['t'],axis=2).max())
    if error>1e-6:raise ValueError('Historical native lineage failed replay: '+str(error))
    parent=g['sourceFace'];query=g['sourceBarycentric'].mean(1);hit=np.full(len(parent),-1,int);ambiguous=0
    for face in np.unique(parent):
        ids=np.flatnonzero(parent==face);candidates=np.flatnonzero(old_parent==face)
        if not len(candidates):continue
        tri=bary[candidates,1:,1:]-bary[candidates,:1,1:];det=tri[:,0,0]*tri[:,1,1]-tri[:,0,1]*tri[:,1,0];valid=abs(det)>1e-14;candidates=candidates[valid];tri=tri[valid];det=det[valid]
        if not len(candidates):continue
        for start in range(0,len(ids),512):
            chunk=ids[start:start+512];d=query[chunk,None,1:]-bary[candidates,0,1:]
            u=(d[:,:,0]*tri[None,:,1,1]-d[:,:,1]*tri[None,:,1,0])/det
            v=(tri[None,:,0,0]*d[:,:,1]-tri[None,:,0,1]*d[:,:,0])/det
            score=np.minimum(np.minimum(u,v),1-u-v);best=np.argmax(score,axis=1);ok=score[np.arange(len(chunk)),best]>=-1e-7;hit[chunk[ok]]=candidates[best[ok]]
            witness=score>=-1e-8;codes=old_operations[candidates][None,:]
            ambiguous+=int(np.sum(ok&(np.where(witness,codes,65535).min(1)!=np.where(witness,codes,0).max(1))))
    operations=np.zeros(len(parent),np.uint16);region=np.full(len(parent),-1,int);operations[hit>=0]=old_operations[hit[hit>=0]];region[hit>=0]=old['ids'][hit[hit>=0]]
    return dict(factRow=hit,operations=operations,sourceRegion=region),dict(sourceReplayMaximumMm=error,unmappedFaces=int((hit<0).sum()),boundaryOperationAmbiguities=ambiguous,inputHashes={str(p):digest(p) for p in [reference,root/'working.npz',root/'facts.npz',root/'summary.json',root/'source-relationships.json',dense_source]})


def components(position,triangles,selected):
    if not selected.any():return np.arange(len(triangles)),[]
    edges=np.sort(triangles[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);owner=np.repeat(np.arange(len(triangles)),3);order=np.lexsort((edges[:,1],edges[:,0]));e=edges[order];o=owner[order];same=np.all(e[1:]==e[:-1],axis=1);left=o[:-1][same];right=o[1:][same];take=selected[left]&selected[right];left=left[take];right=right[take]
    graph=coo_matrix((np.ones(2*len(left)),(np.r_[left,right],np.r_[right,left])),shape=(len(triangles),len(triangles))).tocsr();_,labels=connected_components(graph,directed=False)
    area=areas(position[triangles]);centres=position[triangles].mean(1);result=[]
    ids_all=np.flatnonzero(selected);ids_all=ids_all[np.argsort(labels[ids_all],kind='stable')];groups=np.split(ids_all,np.flatnonzero(np.diff(labels[ids_all]))+1)
    for ids in groups:
        label=labels[ids[0]];a=area[ids];p=position[triangles[ids]]
        result.append(dict(label=int(label),faces=len(ids),areaMm2=float(a.sum()),centroid=np.average(centres[ids],axis=0,weights=a).tolist(),bounds=[p.min((0,1)).tolist(),p.max((0,1)).tolist()]))
    return labels,sorted(result,key=lambda x:-x['areaMm2'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',required=True);p.add_argument('--compiled',required=True);p.add_argument('--dense-source',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
    if out.exists():raise ValueError('Use a new output folder')
    out.mkdir(parents=True);data,report=transfer(a.reference,a.compiled,a.dense_source);print('Transferred source operations',flush=True);g=np.load(a.reference);selected=((data['operations']&4)!=0)&((data['operations']&3)==0);labels,parts=components(g['position'],g['triangles'],selected);data.update(panelComponent=labels,supportedFace=selected);np.savez_compressed(out/'analysis.npz',**data);report['supportedComponents']=parts;(out/'transfer-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(sourceReplayMaximumMm=report['sourceReplayMaximumMm'],unmappedFaces=report['unmappedFaces'],components=parts[:15]),indent=2))
