"""Isolated before/after review of source-driven drapes and clothing layers."""
import argparse,json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from zone_refit import refit,load_graph
from zone_solve import solve
from zone_support_symmetry import support_pairs
from garment_analysis import digest
from clean_reference import normals
from surface_diagnostics import raster
from mesh_crossings import crossing_pairs
from scipy.spatial import cKDTree


def compare(prepared,before,after,output):
    mesh=dict(np.load(prepared/'source.npz'));p,t=mesh['position'],mesh['triangles'];zones=json.loads((prepared/'zones.json').read_text());graph=load_graph(prepared);binding=np.load(after/'bindings.npz');initial=np.load(after/'initial-body-field/mesh.npz')['position'];graph['pairedSupports']=support_pairs(mesh,zones)
    support,_=solve(p,t,initial,binding['bodyRotation'],binding['uvBackedVertex'],zones,graph)
    old=np.load(before/'zone-candidate/mesh.npz')['position'];new=np.load(after/'zone-candidate/mesh.npz')['position'];positions=[p,old,support,new];labels=['Vanilla / neutral geometry','Previous AF trial','New supports','New supports + layers']
    skin=np.array([zones['zones'][z].get('effectiveModel',zones['zones'][z]['model'])=='skin' for z in graph['faceZone']]);colors=np.where(skin[:,None],[[97,168,188]],[[219,181,101]])
    sheet=Image.new('RGB',(1800,1480),'#18202a');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
    for row,view in enumerate(['front','back','side']):
        axes=[2,1] if view=='side' else [0,1];points=np.concatenate(positions);lo=points[:,axes].min(0);hi=points[:,axes].max(0);pad=np.maximum((hi-lo)*.04,3);bounds=(lo[0]-pad[0],hi[0]+pad[0],lo[1]-pad[1],hi[1]+pad[1])
        if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
        for col,v in enumerate(positions):
            tile,_,_=raster(v[t],view,bounds,(450,440),vertex_normals=normals(v,t)[t],face_colors=colors);sheet.paste(tile,(col*450,row*480+35));draw.text((col*450+8,row*480+8),view.title()+' / '+labels[col],font=font,fill='white')
    draw.text((12,1445),'Same cameras, light and scale. Fresh geometry normals; texture maps OFF. Existing fits unchanged.',font=font,fill='white');sheet.save(output/'comparison.png')
    delta=np.linalg.norm(new-old,axis=1);result=dict(maximumChangeMm=float(delta.max()),rmsChangeMm=float(np.sqrt(np.mean(delta**2))),p95ChangeMm=float(np.percentile(delta,95)),protectedMovementMm=float(np.linalg.norm(new[binding['uvBackedVertex']]-initial[binding['uvBackedVertex']],axis=1).max(initial=0)))
    if output.name=='credendum':
        a=np.flatnonzero(np.isin(graph['faceZone'],[0,6]));b=np.flatnonzero(np.isin(graph['faceZone'],[4,9]));result['rearCapeCrossings']={name:len(crossing_pairs(v[t[a]],v[t[b]])) for name,v in [('source',p),('previous',old),('supports',support),('layers',new)]}
    if output.name=='lunar-envoy':
        a=np.unique(t[np.isin(graph['faceZone'],[2,4])]);b=np.unique(t[np.isin(graph['faceZone'],[3,5])]);N=normals(p,t);plane=np.asarray(zones['symmetry']['planeNormal']);S=np.eye(3)-2*np.outer(plane,plane);origin=np.asarray(zones['symmetry']['planeOrigin']);ref=(p[a]-origin)@S+origin;distance,ix=cKDTree(p[b]).query(ref,k=12);nr=np.einsum('ij,nkj->nki',S,N[b[ix]]);valid=(np.einsum('nj,nkj->nk',N[a],nr)>.8)&(distance<4);cost=np.where(valid,distance,np.inf);k=cost.argmin(1);good=np.isfinite(cost[np.arange(len(a)),k]);left=a[good];right=b[ix[np.arange(len(a)),k]][good];result['legDriverAsymmetryMm']={}
        for name,v in [('previous',old),('supports',support),('layers',new)]:
            d=v-p;error=np.linalg.norm(d[left]-d[right]@S,axis=1);result['legDriverAsymmetryMm'][name]=dict(matchedVertices=len(error),median=float(np.median(error)),p95=float(np.percentile(error,95)),maximum=float(error.max()))
    (output/'comparison-metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(baseline,output,cases,adopt):
    baseline=Path(baseline);out=Path(output);out.mkdir(parents=True,exist_ok=True);resources=baseline.parent;records=[]
    current={f.name:digest(f) for f in (ROOT/'tools/zone-analysis').glob('zone_*.py')}
    for name in cases:
        prepared=baseline/name/'prepared-source';target=out/name;after=target/'medium';target.mkdir(exist_ok=True);source_digest=digest(prepared/'source.npz')
        if not (after/'result.json').exists():
            donor=Path(adopt)/name if adopt else None
            if donor and (donor/'result.json').exists() and json.loads((donor/'result.json').read_text())['solverCodeHashes']==current:shutil.copytree(donor,after)
            else:refit(prepared,resources/'runtime-body-medium-v1/atlas.npz',after)
        result=json.loads((after/'result.json').read_text());assert result['solverCodeHashes']==current,'Different solver revision; use a new output directory'
        print(json.dumps(dict(case=name,status=result['status'],layers=result.get('layers'),seconds=result['seconds'])),flush=True)
        metrics_path=target/'comparison-metrics.json'
        metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() and (target/'comparison.png').exists() else compare(prepared,baseline/name/'trial-1/medium',after,target)
        assert digest(prepared/'source.npz')==source_digest
        records.append(dict(case=name,result=result,comparison=metrics,sourceHash=source_digest));(out/'review.json').write_text(json.dumps(dict(existingFitsChanged=False,runtimePublished=False,cases=records),indent=2)+'\n')
    cards=''.join(f'<section><h2>{r["case"]}</h2><a href="{r["case"]}/medium/result.json">Acceptance checks</a> | <a href="{r["case"]}/comparison-metrics.json">Comparison metrics</a><img src="{r["case"]}/comparison.png"></section>' for r in records)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Drape and layer review</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#8bd7ff}</style><h1>Drape and layer comparisons</h1><p>Experimental geometry, not installed or published. Source meshes and previous fits unchanged.</p>'+cards,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);p.add_argument('--adopt');p.add_argument('--cases',nargs='+',default=['credendum','lunar-envoy']);a=p.parse_args();run(a.baseline,a.output,a.cases,a.adopt)
