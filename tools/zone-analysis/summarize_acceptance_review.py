"""Supplement saved read-only renders with source orientation and contact probes."""
from review_acceptance_regions import *
from zone_solve import polar,triangle_frames
from compare_af_bases import closest_surface,point_triangle
from reconstruction_layers import witnesses

def main():
    all_rows=[]
    for folder in sorted(OUT.iterdir()):
        if not (folder/'diagnostics.json').exists():continue
        case=folder.name;r=json.loads((folder/'diagnostics.json').read_text());prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';run=INPUT/case/'medium'
        if 'transportedSourceOrientationProbe' in r:
            all_rows.append(r);continue
        mesh=np.load(prep/'source.npz');p,t=mesh['position'],mesh['triangles'];q=np.load(run/'zone-candidate/mesh.npz')['position'];initial=np.load(run/'initial-body-field/mesh.npz')['position'];graph=np.load(prep/'constraint-graph.npz');report=json.loads((prep/'zones.json').read_text());result=json.loads((run/'result.json').read_text());bind=np.load(run/'bindings.npz')
        ids=np.array(r['orientationWarningFaces'],int);audit=[]
        for z in np.unique(graph['faceZone'][ids]):
            fs=ids[graph['faceZone'][ids]==z];src=np.cross(p[t[fs,1]]-p[t[fs,0]],p[t[fs,2]]-p[t[fs,0]])
            zone=report['zones'][int(z)];model=zone.get('effectiveModel',zone['model']);relation=next((v for v in report.get('carrierRelations',[]) if v['child']==z),None)
            if relation:
                parent=np.flatnonzero(graph['faceZone']==relation['carrier']);_,hit,_=closest_surface(p[t[fs]].mean(1),p[t[parent]]);host=parent[hit];rotation=triangle_frames(q[t[host]])@triangle_frames(p[t[host]]).transpose(0,2,1);method='local carrier face frame'
            elif model=='supported-sheet':
                rotation=np.broadcast_to(result['solve']['assemblyFrame'],(len(fs),3,3));method='saved assembly support frame'
            else:
                rotation=polar(bind['bodyRotation'][t[fs]].mean(1));method='mean body rotation'
            guide=np.einsum('nij,nj->ni',rotation,src)
            for f,g in zip(fs,guide):
                a=np.cross(initial[t[f,1]]-initial[t[f,0]],initial[t[f,2]]-initial[t[f,0]]);b=np.cross(q[t[f,1]]-q[t[f,0]],q[t[f,2]]-q[t[f,0]])
                cosine=lambda n:float(np.dot(n,g)/max(np.linalg.norm(n)*np.linalg.norm(g),1e-20))
                audit.append(dict(denseFace=int(f),zone=int(z),guide=method,initialCosine=cosine(a),currentCosine=cosine(b)))
        r['transportedSourceOrientationProbe']=dict(note='Local orientation estimate, not a proof of topology. Positive cosine faces the estimated transported source direction.',faces=audit,initialOpposedCurrentAligned=sum(v['initialCosine']<0 and v['currentCosine']>0 for v in audit),currentOpposed=sum(v['currentCosine']<=0 for v in audit))
        skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in graph['faceZone']]);skin_rows=[v for v in r['layerWitnesses'] if v['kind']=='skin-clothing']
        if skin_rows:
            w=witnesses(p,t,skin,8.);ix=np.array([v['row'] for v in skin_rows]);sf,cf=w['skinFace'][ix],w['clothFace'][ix]
            child=np.einsum('ni,nij->nj',w['clothBary'][ix],q[t[cf]]);_,bc=point_triangle(child[:,None],q[t[sf]][:,None]);touch=paired_intersections(q[t[cf]],q[t[sf]])
            for v,b,s,c,hit in zip(skin_rows,bc[:,0],sf,cf,touch):v.update(skinFace=int(s),clothFace=int(c),projectionAtOrOutsideHostEdge=bool(b.min()<=1e-7),theseFiniteTrianglesContact=bool(hit))
        dump(folder/'diagnostics.json',r);all_rows.append(r)
        regions=r['regions'];sheet=Image.new('RGB',(1200,int(np.ceil(len(regions)/3))*290),'#18202a');draw=ImageDraw.Draw(sheet)
        for k,z in enumerate(regions):
            im=Image.open(folder/f'region-{z["id"]:02d}.png');tile=Image.new('RGB',(780,1020))
            for row in range(3):tile.paste(im.crop((780,row*340+35,1560,row*340+375)),(0,row*340))
            tile.thumbnail((390,260));x=k%3*400;y=k//3*290;sheet.paste(tile,(x,y+26));draw.text((x+3,y+3),f'Region {z["id"]:02d} | X{z["crossingFaces"]} O{z["orientationWarningFaces"]} U{z["uvConflictFaces"]}',font=FONT,fill='white')
        sheet.save(folder/'contact-sheet.png');print(case,'source-guide audit',r['transportedSourceOrientationProbe']['initialOpposedCurrentAligned'],'corrected initial /',r['transportedSourceOrientationProbe']['currentOpposed'],'opposed now;',sum(v.get('theseFiniteTrianglesContact',False) for v in skin_rows),'finite skin/cloth contacts of',len(skin_rows),'skin witnesses',flush=True)
    dump(OUT/'review.json',all_rows)

if __name__=='__main__':main()
