"""Align AF material-chart boundaries to native vanilla seam curves.

All outputs are isolated. Geometry seams are identified by physical edge
adjacency and corner UV discontinuity, never by independent XYZ averages.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import build_hybrid_uv_map as h

OUT=Path('outputs/uv-boundary-alignment-v1')

def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def topology(p,uv,triangles=None):
    if triangles is None:
        v,inv=np.unique(p.reshape(-1,3).round(6),axis=0,return_inverse=True);t=inv.reshape(-1,3)
    else:v=p;t=triangles
    uv=np.asarray(uv);fcount=len(t);edges=defaultdict(list)
    valid=abs(cross2(uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]))>1e-13
    for f in np.flatnonzero(valid):
        for i,j in [(0,1),(1,2),(2,0)]:
            a,b=int(t[f,i]),int(t[f,j]);ii,jj=(i,j) if a<b else (j,i)
            edges[tuple(sorted((a,b)))].append((int(f),ii,jj))
    row=[];col=[];seam=[];open_edges=[]
    for edge,hits in edges.items():
        if len(hits)==2:
            a,b=hits
            if np.max(abs(uv[a[0],[a[1],a[2]]]-uv[b[0],[b[1],b[2]]]))<1e-7:row.extend([a[0],b[0]]);col.extend([b[0],a[0]])
            else:seam.append((edge,a,b))
        elif len(hits)==1:open_edges.append((edge,hits[0]))
        else:raise ValueError('Nonmanifold physical edge in material seam inventory')
    _,labels=connected_components(coo_matrix((np.ones(len(row)),(row,col)),shape=(fcount,fcount)),directed=False)
    actual=np.unique(labels[valid]);remap={int(c):i for i,c in enumerate(actual)};label=np.full(fcount,-1,int)
    for c,i in remap.items():label[labels==c]=i
    charts=[]
    for c in np.unique(label[label>=0]):
        ff=np.flatnonzero(label==c);u=uv[ff]
        charts.append(dict(id=int(c),faces=len(ff),uvMin=u.min((0,1)).tolist(),uvMax=u.max((0,1)).tolist(),uvArea=float(abs(cross2(u[:,1]-u[:,0],u[:,2]-u[:,0])).sum()/2)))
    seam_by=defaultdict(list)
    for edge,a,b in seam:seam_by[tuple(sorted((int(label[a[0]]),int(label[b[0]]))))].append((edge,a,b))
    return dict(v=v,t=t,uv=uv,label=label,valid=valid,charts=charts,seam=seam,open=open_edges,seamBy=seam_by)

def inventory():
    OUT.mkdir(parents=True,exist_ok=True);af=np.load(h.AF);donor=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz');report={}
    for slot in ['top','legs']:
        fs=np.flatnonzero(af['group']==slot)
        for name,m in [('AF',topology(af['sourcePosition'],af['uv'][fs],af['triangles'][fs])),('vanilla',topology(donor['stock_'+slot+'_p'],donor['stock_'+slot+'_uv']))]:
            report[slot+'_'+name]=dict(charts=m['charts'],seamPairs=[dict(charts=list(pair),edges=len(edges))for pair,edges in m['seamBy'].items()],seamEdges=len(m['seam']),openEdges=len(m['open']),invalidUvFaces=int((~m['valid']).sum()))
    (OUT/'inventory.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

def seam_paths(m):
    adjacency=defaultdict(list)
    for e,(edge,a,b) in enumerate(m['seam']):
        for vertex in edge:adjacency[vertex].append(e)
    breaks={vertex for vertex,ee in adjacency.items() if len(ee)!=2}
    remaining=set(range(len(m['seam'])));result=[]
    while remaining:
        candidates=[(vertex,e)for vertex in sorted(breaks)for e in adjacency[vertex] if e in remaining]
        start,e=candidates[0] if candidates else (m['seam'][min(remaining)][0][0],min(remaining))
        nodes=[start];edges=[];strips=[];current=start
        while True:
            remaining.remove(e);edge,a,b=m['seam'][e];other=edge[1] if current==edge[0] else edge[0]
            strip=np.array([m['uv'][a[0],[a[1],a[2]]],m['uv'][b[0],[b[1],b[2]]]]).transpose(1,0,2)
            if current!=edge[0]:strip=strip[::-1]
            if strips and np.linalg.norm(strips[-1][1]-strip[0,::-1])<np.linalg.norm(strips[-1][1]-strip[0]):strip=strip[:,::-1]
            strips.append(strip);edges.append(e);nodes.append(other)
            if other in breaks or other==start:break
            options=[x for x in adjacency[other] if x in remaining]
            if not options:break
            current=other;e=options[0]
        strip=np.concatenate([strips[0][:1],np.array([x[1] for x in strips])])
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(strip.reshape(-1,4),axis=0),axis=1))]
        result.append(dict(nodes=np.array(nodes),edges=np.array(edges),strip=strip,arc=arc,closed=nodes[0]==nodes[-1]))
    return result

def project_curve(q,curve,arc):
    q=q.reshape(-1,4);c=curve.reshape(-1,4);d=np.diff(c,axis=0);den=np.sum(d*d,axis=1)
    delta=q[:,None]-c[None,:-1]
    fraction=np.clip(np.sum(delta*d,axis=2)/np.maximum(den,1e-20),0,1)
    distance=np.linalg.norm(delta-fraction[...,None]*d,axis=2);edge=distance.argmin(1);r=np.arange(len(q));f=fraction[r,edge]
    return arc[edge]+f*(arc[edge+1]-arc[edge]),distance[r,edge],edge,f

def match_paths(a,n,tolerance=.01):
    """Find overlapping UV seam intervals, anchoring common endpoints exactly."""
    ap=seam_paths(a);npth=seam_paths(n);matches=[]
    for ai,source in enumerate(ap):
        if source['closed'] and np.linalg.norm(source['strip'][0]-source['strip'][-1])<1e-8:continue
        for ni,target in enumerate(npth):
            if target['closed'] and np.linalg.norm(target['strip'][0]-target['strip'][-1])<1e-8:continue
            variants=[]
            for swap in [False,True]:
                curve=target['strip'][:,::-1] if swap else target['strip']
                sn,distance,_,_=project_curve(source['strip'],curve,target['arc'])
                variants.append((float(np.minimum(distance,.1).mean()),swap,curve,sn,distance))
            _,swap,curve,sn,distance=min(variants,key=lambda x:x[0])
            if (distance<tolerance).sum()<2:continue
            sa,da,_,_=project_curve(curve[[0,-1]],source['strip'],source['arc'])
            anchors=[];paired_a=set();paired_n=set()
            # Close end-to-end UV signatures identify the same junction; do
            # not allow independent projections to slide it into the edge.
            endpoint=[]
            for i in [0,1]:
                for j in [0,1]:
                    d=float(np.linalg.norm(source['strip'][0 if i==0 else -1]-curve[0 if j==0 else -1]))
                    if d<tolerance:endpoint.append((d,i,j))
            for d,i,j in sorted(endpoint):
                if i in paired_a or j in paired_n:continue
                anchors.append((source['arc'][0 if i==0 else -1],target['arc'][0 if j==0 else -1],0));paired_a.add(i);paired_n.add(j)
            for i in [0,1]:
                k=0 if i==0 else -1
                if i not in paired_a and distance[k]<tolerance*2:anchors.append((source['arc'][k],sn[k],1))
                if i not in paired_n and da[i]<tolerance*2:anchors.append((sa[i],target['arc'][k],1))
            if len(anchors)<2:continue
            anchors.sort();left,right=anchors[0],anchors[-1]
            if right[0]-left[0]<1e-7 or abs(right[1]-left[1])<1e-7:continue
            inside=(source['arc']>=left[0]-1e-9)&(source['arc']<=right[0]+1e-9)&(distance<tolerance*1.5)
            ids=np.flatnonzero(inside)
            if len(ids)<2:continue
            parameter=left[1]+(source['arc'][ids]-left[0])/(right[0]-left[0])*(right[1]-left[1])
            j=np.searchsorted(target['arc'],parameter,side='right')-1;j=np.clip(j,0,len(target['edges'])-1)
            f=(parameter-target['arc'][j])/np.maximum(np.diff(target['arc'])[j],1e-20);f=np.clip(f,0,1)
            uv=curve[j]+f[:,None,None]*(curve[j+1]-curve[j])
            matches.append(dict(afPath=ai,nativePath=ni,source=source,target=target,sourceIds=ids,sourceVertices=source['nodes'][ids],nativeEdge=target['edges'][j],fraction=f,
                nativeFrom=target['nodes'][j],nativeTo=target['nodes'][j+1],correctedUv=uv,sourceUv=source['strip'][ids],distance=distance[ids],score=float(np.median(distance[ids])),swap=swap))
    return ap,npth,matches

def align_slot(a,n,extensions=None):
    ap,npth,matches=match_paths(a,n)
    for match in matches:match['model']=n;match['sourceKey']='stock';match['priority']=0
    models=[('stock',n)]
    for priority,(key,model) in enumerate(extensions or [],1):
        _,_,extra=match_paths(a,model)
        for match in extra:match['model']=model;match['sourceKey']=key;match['priority']=priority
        matches.extend(extra);models.append((key,model))
    # UV nodes remain distinct at material seams even though the geometry is
    # shared. Each branch gets its matching native UV, using one path parameter.
    keys=np.c_[a['t'].ravel(),a['uv'].reshape(-1,2).round(8)]
    unique,first,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True);tri=inv.reshape(-1,3);original=a['uv'].reshape(-1,2)[first]
    controls={};evidence=[];native_uv={}
    for key,model in models:
        table=defaultdict(list)
        for f in np.flatnonzero(model['valid']):
            for c in range(3):table[int(model['t'][f,c])].append(model['uv'][f,c])
        native_uv[key]=table
    chosen={}
    for match in sorted(matches,key=lambda x:(x['priority'],x['score'])):
        for k,vertex in enumerate(match['sourceVertices']):
            fraction=float(match['fraction'][k]);nf=int(match['nativeFrom'][k]);nt=int(match['nativeTo'][k])
            target=match['correctedUv'][k]
            if fraction<1e-8:target=np.unique(native_uv[match['sourceKey']][nf],axis=0)
            elif fraction>1-1e-8:target=np.unique(native_uv[match['sourceKey']][nt],axis=0)
            selected=int(vertex) not in chosen
            if selected:chosen[int(vertex)]=(target,nf,nt,fraction)
            evidence.append(dict(vertex=int(vertex),source=match['sourceKey'],selected=selected,nativeEdge=int(match['nativeEdge'][k]),fraction=fraction,nativeFrom=nf,nativeTo=nt,afPath=match['afPath'],nativePath=match['nativePath'],uvFit=float(match['distance'][k])))
    # One native boundary address drives EVERY occurrence at a shared vertex,
    # including the third side of a three-chart junction.
    for vertex,(targets,nf,nt,fraction) in chosen.items():
        nodes=np.flatnonzero(unique[:,0]==vertex)
        distance=np.linalg.norm(original[nodes,None]-targets[None,:],axis=2);closest=distance.argmin(1)
        for node,j,d in zip(nodes,closest,distance[np.arange(len(nodes)),closest]):
            if d<.02:controls[int(node)]=targets[j]
    # All other chart boundaries stay put. Harmonic displacement carries the
    # boundary correction into chart interiors without altering model UV data.
    edges=np.sort(tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);edges,count=np.unique(edges,axis=0,return_counts=True)
    boundary=np.unique(edges[count==1]);fixed=np.unique(np.r_[boundary,list(controls)].astype(int));free=np.setdiff1d(np.arange(len(unique)),fixed)
    delta=np.zeros_like(original)
    for node,target in controls.items():delta[node]=target-original[node]
    length=np.linalg.norm(original[edges[:,0]]-original[edges[:,1]],axis=1);weight=1/np.maximum(length,1e-6)
    rows=np.r_[edges[:,0],edges[:,1]];cols=np.r_[edges[:,1],edges[:,0]]
    graph=coo_matrix((np.tile(weight,2),(rows,cols)),shape=(len(unique),len(unique))).tocsr();L=diags(np.asarray(graph.sum(1)).ravel())-graph
    if len(free):delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,fixed]@delta[fixed])
    corrected_nodes=original+delta
    # Native AF exports contain near-identical UV aliases at some welded
    # vertices. Give each same-chart alias one correspondence coordinate;
    # float differences alone must not manufacture a seam target conflict.
    aliases=0
    vertices,counts=np.unique(unique[:,0],return_counts=True)
    for vertex in vertices[counts>1]:
        nodes=np.flatnonzero(unique[:,0]==vertex);remaining=set(nodes.tolist())
        while remaining:
            first=min(remaining);cluster=[x for x in remaining if np.linalg.norm(original[x]-original[first])<1e-5]
            master=next((x for x in cluster if x in controls),first)
            for node in cluster:corrected_nodes[node]=corrected_nodes[master]
            aliases+=max(0,len(cluster)-1);remaining-=set(cluster)
    corrected=corrected_nodes[tri]
    area=cross2(a['uv'][:,1]-a['uv'][:,0],a['uv'][:,2]-a['uv'][:,0]);newarea=cross2(corrected[:,1]-corrected[:,0],corrected[:,2]-corrected[:,0])
    summary=dict(afPaths=len(ap),nativePaths=len(npth),matchedIntervals=len(matches),controlledUvNodes=len(controls),controlledPhysicalVertices=len(set(e['vertex'] for e in evidence)),
        maximumUvShift=float(np.linalg.norm(corrected_nodes-original,axis=1).max()),canonicalizedSameChartAliases=aliases,reversedCorrespondenceUvTriangles=int((area*newarea < -1e-16).sum()),collapsedCorrespondenceUvTriangles=int(((abs(newarea)<1e-13)&(abs(area)>1e-13)).sum()),
        intervals=[dict(afPath=x['afPath'],nativePath=x['nativePath'],vertices=len(x['sourceVertices']),score=x['score'])for x in matches])
    return corrected,summary,evidence

def prepare_donors(data):
    """Align donor charts too, then register one physical displacement field.

    UV seam aliases share a physical donor vertex. Keeping one displacement
    there prevents independent chart-bias fits from reopening the seam.
    Inconsistent stock observations are left unpinned and continued from the
    physical neighbourhood; their XYZ targets are never averaged.
    """
    result={};report={}
    keys=['lunar_top','lunar_legs','sunset','socialite_top','socialite_legs','viera_top','viera_legs']
    for key in keys:
        slot='legs' if 'legs' in key else 'top';base='stock_'+slot
        source=topology(data[key+'_p'],data[key+'_uv']);stock=topology(data[base+'_p'],data[base+'_uv'])
        uv,alignment,_=align_slot(source,stock)
        q,found=h.locate(data[base+'_uv'],uv.reshape(-1,2),data[base+'_p'])
        t=source['t'];v=source['v'];flat_vertex=t.ravel();fixed=np.zeros(len(v),bool);delta=np.zeros_like(v);ambiguous=0
        for vertex in np.unique(flat_vertex[found]):
            ii=np.flatnonzero(found&(flat_vertex==vertex));targets=q[ii]
            spread=np.linalg.norm(targets[:,None]-targets[None,:],axis=2).max()
            if spread<1e-4:fixed[vertex]=True;delta[vertex]=targets[0]-v[vertex]
            else:ambiguous+=1
        edges=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
        length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1);w=1/np.maximum(length,1e-5)
        ii=np.r_[edges[:,0],edges[:,1]];jj=np.r_[edges[:,1],edges[:,0]]
        graph=coo_matrix((np.tile(w,2),(ii,jj)),shape=(len(v),len(v))).tocsr();L=diags(np.asarray(graph.sum(1)).ravel())-graph
        _,label=connected_components(graph,directed=False);supported=np.isin(label,np.unique(label[fixed]));free=np.flatnonzero(~fixed&supported);known=np.flatnonzero(fixed)
        if len(free):delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,known]@delta[known])
        result[key+'_uv']=uv;result[key+'_p']=(v+delta)[t]
        report[key]=dict(alignment=alignment,physicalVertices=len(v),stockPinnedVertices=int(fixed.sum()),inconsistentStockVerticesContinued=ambiguous,unsupportedVertices=int((~supported).sum()))
    np.savez_compressed(OUT/'registered-donors.npz',**result);(OUT/'donor-registration-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return result

def run():
    OUT.mkdir(parents=True,exist_ok=True);af=np.load(h.AF);donor=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz');corrected=af['uv'].copy();report={};evidence={}
    registered=prepare_donors(donor)
    for slot in ['top','legs']:
        fs=np.flatnonzero(af['group']==slot);a=topology(af['sourcePosition'],af['uv'][fs],af['triangles'][fs]);n=topology(donor['stock_'+slot+'_p'],donor['stock_'+slot+'_uv'])
        extensions=[(key,topology(donor[key+'_p'],registered[key+'_uv']))for key in ['lunar_top','lunar_legs','sunset','socialite_top','socialite_legs','viera_top','viera_legs'] if ('legs' if 'legs' in key else 'top')==slot]
        corrected[fs],report[slot],evidence[slot]=align_slot(a,n,extensions)
        print(slot,json.dumps(report[slot],indent=2),flush=True)
    np.savez_compressed(OUT/'aligned-uv.npz',originalUv=af['uv'],alignedUv=corrected,triangles=af['triangles'])
    (OUT/'alignment-report.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'boundary-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')

if __name__=='__main__':run()
