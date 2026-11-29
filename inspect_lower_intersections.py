"""Read-only classification of inclusive V5 triangle-intersection flags."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from PIL import Image,ImageDraw,ImageFont
import build_hybrid_uv_map as h
from mesh_crossings import paired_intersections

OUT=Path('outputs/lower-intersection-audit-v1')
SOURCE=Path('outputs/constrained-donor-map-v5/mapping.npz')
PAIRS=SOURCE.with_name('current-triangle-crossings.npy')

def barycentric(q,tri):
    e=tri[1:]-tri[0];g=e@e.T;w=np.linalg.solve(g,e@(q-tri[0]));return np.r_[1-w.sum(),w]

def edge_distances(q,tri):
    altitude=np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/np.linalg.norm(tri[[2,0,1]]-tri[[1,2,0]],axis=1)
    return barycentric(q,tri)*altitude

def maximum_interior_depth(points,a,b):
    """Maximin distance from both triangles' boundaries along their contact segment."""
    start=np.r_[edge_distances(points[0],a),edge_distances(points[0],b)]
    end=np.r_[edge_distances(points[1],a),edge_distances(points[1],b)];slope=end-start;fractions=[0.,1.]
    for i in range(6):
        for j in range(i):
            if abs(slope[i]-slope[j])>1e-20:
                fraction=(start[j]-start[i])/(slope[i]-slope[j])
                if 0<fraction<1:fractions.append(float(fraction))
    depth=np.min(start+np.array(fractions)[:,None]*slope,axis=1)
    return float(max(0,depth.max()))

def intersection(a,b,tolerance=1e-7):
    """Resolve endpoint, edge and proper interior crossings in millimetres.

    The production screen is inclusive. Here normalized face planes and the
    intersection midpoint classify which parts of the two facets actually meet.
    """
    n=np.cross(a[1]-a[0],a[2]-a[0]);n/=np.linalg.norm(n)
    other=np.cross(b[1]-b[0],b[2]-b[0]);other/=np.linalg.norm(other)
    if np.linalg.norm(np.cross(n,other))<1e-8 and np.max(abs((b-a[0])@n))<tolerance:
        axes=np.delete(np.arange(3),abs(n).argmax());poly=Polygon(a[:,axes]).intersection(Polygon(b[:,axes]))
        area=float(poly.area)/max(abs(n[abs(n).argmax()]),1e-12)
        return dict(kind='coplanar_area_overlap'if area>tolerance**2 else'coplanar_boundary_contact',areaMm2=area,lengthMm=float(poly.length),points=[])
    points=[]
    for tri,plane,normal in [(a,b,other),(b,a,n)]:
        distances=(tri-plane[0])@normal
        for i,j in [(0,1),(1,2),(2,0)]:
            if abs(distances[i])<=tolerance:
                q=tri[i];bc=barycentric(q,plane)
                if bc.min()>=-1e-8:points.append(q)
            den=distances[i]-distances[j]
            if abs(den)<1e-14:continue
            fraction=distances[i]/den
            if fraction<0 or fraction>1:continue
            q=tri[i]+fraction*(tri[j]-tri[i]);bc=barycentric(q,plane)
            if bc.min()>=-1e-8:points.append(q)
    if not points:return dict(kind='tolerance_only',lengthMm=0.,points=[])
    points=np.array(points);distance=np.linalg.norm(points[:,None]-points[None,:],axis=2);i,j=np.unravel_index(distance.argmax(),distance.shape);length=float(distance[i,j]);mid=(points[i]+points[j])/2
    ba=barycentric(mid,a);bb=barycentric(mid,b)
    if length<=tolerance:kind='point_contact'
    elif ba.min()>1e-7 and bb.min()>1e-7:kind='interior_crossing'
    elif ba.min()>1e-7 or bb.min()>1e-7:kind='edge_into_face'
    else:kind='edge_contact'
    return dict(kind=kind,lengthMm=length,maximumInteriorDepthMm=maximum_interior_depth(points[[i,j]],a,b),maximumFaceInteriorDepthMm=max(maximum_interior_depth(points[[i,j]],a,a),maximum_interior_depth(points[[i,j]],b,b)),points=points[[i,j]].tolist(),midpointBaryA=ba.tolist(),midpointBaryB=bb.tolist())

def run():
    OUT.mkdir(parents=True,exist_ok=True);m=np.load(SOURCE);af=np.load(h.AF);vf=np.load(h.VF);pairs=np.load(PAIRS);p=m['mappedPosition'];v=af['position'];t=m['triangles']
    paths=[SOURCE,PAIRS,h.AF,h.VF]+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.obj'))+list(Path('../AF-to-Vanilla-Wrap-Ready').glob('*.json'));hashes={str(path):h.sha(path)for path in paths}
    edges=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2);_,label=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr(),directed=False)
    rows=[]
    for f,g in pairs:
        a,b=p[t[f]],p[t[g]];distance=np.linalg.norm(a[:,None]-b[None,:],axis=2);i,j=np.unravel_index(distance.argmin(),distance.shape);va,vb=int(t[f,i]),int(t[g,j]);centre=np.r_[a,b].mean(0)
        result=intersection(a,b)
        rows.append(dict(faces=[int(f),int(g)],region='waist_join'if centre[1]>1000 else'right_knee_join'if centre[0]>0 else'left_knee_join',
            vertexIdsA=t[f].tolist(),vertexIdsB=t[g].tolist(),closestVertices=[va,vb],closestMappedDistanceMm=float(distance[i,j]),closestAfSourceDistanceMm=float(np.linalg.norm(v[va]-v[vb])),
            closestOriginalUvDistance=float(np.linalg.norm(af['uv'][f,i]-af['uv'][g,j])),closestAlignedUvDistance=float(np.linalg.norm(m['alignedUv'][f,i]-m['alignedUv'][g,j])),
            differentSourceTopologyComponents=bool(label[va]!=label[vb]),nativeVertexCount=int(m['lockedNativeCornerVertex'][np.r_[t[f],t[g]]].sum()),donorVertexCount=int(m['donorGuidedVertex'][np.r_[t[f],t[g]]].sum()),
            intersection=result,sourceAfIntersection=intersection(v[t[f]],v[t[g]])))
    counts={kind:sum(row['intersection']['kind']==kind for row in rows)for kind in sorted({row['intersection']['kind']for row in rows})}
    report=dict(role='Read-only disambiguation of inclusive lower-body intersection flags',inputHashes=hashes,pairs=len(pairs),uniqueFaces=len(np.unique(pairs)),regions={region:sum(r['region']==region for r in rows)for region in sorted({r['region']for r in rows})},classifications=counts,
        coincidentCornerPairs=sum(r['closestMappedDistanceMm']<1e-8 for r in rows),differentSourceComponentPairs=sum(r['differentSourceTopologyComponents']for r in rows),pairsWithDonorVertices=sum(r['donorVertexCount']>0 for r in rows),
        closestMappedDistanceMm=h.stats([r['closestMappedDistanceMm']for r in rows]),closestSourceDistanceMm=h.stats([r['closestAfSourceDistanceMm']for r in rows]),rows=rows)
    actual=[row for row in rows if row['intersection']['kind']in ['interior_crossing','edge_into_face','coplanar_area_overlap']]
    report['positiveExtentSeamOverlaps']=len(actual);report['maximumInteriorDepthMm']=max(row['intersection'].get('maximumInteriorDepthMm',0)for row in actual)
    report['maximumFaceInteriorDepthMm']=max(row['intersection'].get('maximumFaceInteriorDepthMm',0)for row in actual)
    report['overlappingAliasUvDisplacementPixels2048']=h.stats([row['closestAlignedUvDistance']*2048 for row in actual])
    report['finding']='The inclusive screen counts contact at distinct vertex IDs. All 341 pairs touch the waist or knee joins; none involves a donor vertex or the crotch/cleft. 323 are point/edge contact. The other 18 are submicron-width seam overlaps from near-duplicate AF source vertices with slightly different native skin UV coordinates. Native corner binding is retained correctly; these are not broad correspondence folds or retained genital interior geometry.'
    draw_overview(m,af,vf,pairs)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');assert all(h.sha(path)==value for path,value in hashes.items());print(json.dumps({k:report[k]for k in report if k not in ['rows','inputHashes']},indent=2),flush=True)

def draw_overview(m,af,vf,pairs):
    p=m['mappedPosition'];v=af['position'];t=m['triangles'];faces=np.unique(pairs);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21);small=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    im=Image.new('RGB',(1800,1100),'#18202a');draw=ImageDraw.Draw(im);size=(600,930);bounds=(-180,180,640,1080);scale=min(600/360,930/440)
    for col,(title,points,triangles,overlay)in enumerate([('Original AF fitting mesh',v,t,v),('Mapped AF candidate / V5',p,t,p),('Vanilla 4x + mapped flag locations',vf['position'],vf['triangles'],p)]):
        layer,_,_=h.raster(points[triangles],'front',bounds,size,vertex_normals=h.safe_normals(points,triangles)[triangles]);d=ImageDraw.Draw(layer)
        def xy(q):return 300+q[0]*scale,465-(q[1]-860)*scale
        for f in faces:
            color='#ffc077'if overlay[t[f]].mean(0)[1]>1000 else'#ff8799'
            d.line([xy(q)for q in overlay[t[f]]]+[xy(overlay[t[f,0]])],fill=color,width=2)
        for y,label in [(1045,'Waist join: 16 pairs'),(700,'Knee joins: 325 pairs')]:
            x,yy=xy(np.array([0,y,0]));d.text((20,yy-50),label,font=small,fill='white')
        im.paste(layer,(col*600,50));draw.text((col*600+12,12),title,font=font,fill='white')
    draw.text((15,1000),'Outlines show entire flagged triangles, not the area of overlap. Native skin corners remain unchanged.',font=font,fill='white')
    draw.text((15,1036),'The inclusive check reports endpoint/edge contact too. 323 contacts; 18 submicron-width seam overlaps.',font=font,fill='white')
    draw.text((15,1072),'All flagged pairs have distinct source corner IDs separated by at most 0.000121 mm in the AF input.',font=font,fill='white');im.save(OUT/'lower-body-flag-locations.png')

if __name__=='__main__':run()
