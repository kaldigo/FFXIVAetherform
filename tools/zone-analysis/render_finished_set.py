"""Matched saved-file comparisons for the completed static acceptance stage."""
from review_acceptance_regions import *
import argparse,hashlib

def render(case,audit,out):
    before=dict(np.load(audit['previousMesh']));after=dict(np.load(audit['mesh']));a,q=before['position'],after['position'];t=before['triangles'];prep=BASE/'zone-constraint-refits-v5'/case/'prepared-source';report=json.loads((prep/'zones.json').read_text());fz=np.load(prep/'constraint-graph.npz')['faceZone'];skin=np.array([report['zones'][z].get('effectiveModel',report['zones'][z]['model'])=='skin' for z in fz]);colors=np.where(skin[:,None],[[96,169,189]],[[219,181,101]]);delta=np.linalg.norm(q-a,axis=1);maximum=float(delta.max(initial=0));v=np.clip(delta[t].mean(1)/max(maximum,1e-12),0,1);heat=np.c_[65+190*v,110-55*v,185-135*v]
    def sheet(name,crop=None,left=False):
        aa,qq=a,q
        if left:aa=a*np.array([-1.,1,-1]);qq=q*np.array([-1.,1,-1])
        ns=[normals(aa,t)[t],normals(qq,t)[t]];w,h=350,355;image=Image.new('RGB',(3*w,3*(h+32)+70),'#18202a');draw=ImageDraw.Draw(image)
        for row,view in enumerate(['front','back','side']):
            axes=[2,1] if view=='side' else [0,1];ids=np.arange(len(a)) if crop is None else crop;target=np.r_[aa[ids],qq[ids]];lo=target[:,axes].min(0);hi=target[:,axes].max(0);pad=9;bounds=(lo[0]-pad,hi[0]+pad,lo[1]-pad,hi[1]+pad)
            if view=='back':bounds=(-bounds[1],-bounds[0],bounds[2],bounds[3])
            for col,(p,c,n) in enumerate([(aa,colors,ns[0]),(qq,colors,ns[1]),(qq,heat,ns[1])]):
                tile,_,_=raster(p[t],view,bounds,(w,h),vertex_normals=n,face_colors=c);image.paste(tile,(col*w,row*(h+32)+30));draw.text((col*w+7,row*(h+32)+5),view+' / '+['Previous stage','Current','Movement'][col],font=FONT,fill='white')
        y=3*(h+32);draw.text((10,y+4),case+f' | max change {maximum:.3f} mm | original trusted anchors unchanged',font=FONT,fill='white');draw.text((10,y+31),'Matched cameras. Fresh geometry normals; normal maps OFF. Blue = zero, orange = case maximum.',font=SMALL,fill='white');image.save(out/name)
    sheet(case+'.png')
    if case=='hesychast':sheet('hesychast-left-detail.png',np.unique(t[np.isin(fz,[86,106])]),left=True)
    (out/(case+'-render.json')).write_text(json.dumps(dict(meshSha256=audit['meshSha256'],beforeMesh=audit['previousMesh'],maximumMovementMm=maximum),indent=2));print(case,'rendered',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit',required=True);parser.add_argument('--output',required=True);parser.add_argument('--cases',nargs='+',required=True);args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        audit=json.loads((Path(args.audit)/(case+'.json')).read_text());stamp=out/(case+'-render.json')
        if not stamp.exists() or json.loads(stamp.read_text())['meshSha256']!=audit['meshSha256']:render(case,audit,out)
    cases=sorted(out.glob('*-render.json'));page=['<!doctype html><meta charset="utf-8"><title>Completed static fit checks</title><style>body{background:#18202a;color:#eee;font:18px system-ui;margin:24px}img{max-width:100%;display:block}a{color:#79d5ec}</style><h1>Static acceptance: final comparison</h1><p>Saved previous stage versus current source-aware coupled clearance. Geometry normals only, texture normal maps OFF. Existing fits preserved; no plugin publication. Movement and the explicitly deferred 2B work are outside this stage.</p>']
    for stamp in cases:
        case=stamp.name.removesuffix('-render.json');page.append(f'<h2>{case}</h2><img loading="lazy" src="{case}.png">')
        if case=='hesychast':page.append('<h3>Side-detail orientation repair</h3><img loading="lazy" src="hesychast-left-detail.png">')
    page.append('<p><a href="../verified-final-audit/receipt.json">Independent saved-file audits</a></p>');(out/'index.html').write_text('\n'.join(page),encoding='utf-8')
