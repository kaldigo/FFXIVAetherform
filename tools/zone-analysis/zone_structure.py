"""Structural support contours inferred from geometry and source rig semantics."""
import numpy as np
from scipy.spatial import ConvexHull,QhullError,cKDTree
from zone_surfaces import components


def frame(body,up):
    points=body.reshape(-1,3);origin=points.mean(0);q=points-origin;q-=np.outer(q@up,up)
    values,vectors=np.linalg.eigh(q.T@q);horizontal=vectors[:,-1];horizontal-=up*(horizontal@up);horizontal/=np.linalg.norm(horizontal)
    if horizontal[np.argmax(np.abs(horizontal))]<0:horizontal=-horizontal
    samples=np.unique(points,axis=0);tree=cKDTree(samples)
    for _ in range(3):
        side=(samples-origin)@horizontal;reflected=samples-2*side[:,None]*horizontal;distance,hit=tree.query(reflected)
        keep=(side*((samples[hit]-origin)@horizontal)<0)&(np.abs(side)>.05*np.ptp(side))&(distance<.01*np.linalg.norm(np.ptp(samples,axis=0)))
        if keep.sum()<4:break
        delta=samples[keep]-samples[hit[keep]];_,v=np.linalg.eigh(delta.T@delta);normal=v[:,-1];normal-=up*(normal@up);normal/=np.linalg.norm(normal)
        if normal@horizontal<0:normal=-normal
        horizontal=normal;offset=np.median(((samples[keep]+samples[hit[keep]])/2)@horizontal);origin+=horizontal*(offset-origin@horizontal)
    return origin,horizontal,np.cross(up,horizontal)


def angular_coverage(points,origin,a,b):
    q=points-origin;angle=np.sort(np.mod(np.arctan2(q@b,q@a),2*np.pi))
    return float(2*np.pi-np.diff(np.r_[angle,angle[0]+2*np.pi]).max()) if len(angle)>2 else 0.


def section(triangles,height,up):
    h=triangles@up;points=[]
    for a,b in [(0,1),(1,2),(2,0)]:
        hit=(h[:,a]-height)*(h[:,b]-height)<0
        u=(height-h[hit,a])/(h[hit,b]-h[hit,a]);points.extend(triangles[hit,a]+u[:,None]*(triangles[hit,b]-triangles[hit,a]))
    return np.asarray(points).reshape(-1,3)


def shape(source,surface,faces,context):
    points=source.position[np.unique(source.triangles[faces])];area=float(surface['area'][faces].sum());q=points-points.mean(0)
    eigen=np.linalg.eigvalsh(q.T@q/max(len(q),1));coverage=1.
    if len(points)>=4 and eigen[-1]>1e-12:
        try:
            if eigen[0]>1e-8*eigen[-1]:coverage=area/max(ConvexHull(points).area,1e-12)
            else:
                _,_,basis=np.linalg.svd(q,full_matrices=False);coverage=area/max(2*ConvexHull(q@basis[:2].T).volume,1e-12)
        except QhullError:pass
    up=context['up'];height=float(np.ptp(points@up));width=max(float(np.ptp(points@context['a'])),float(np.ptp(points@context['b'])),1e-6)
    angular=angular_coverage(points,context['origin'],context['a'],context['b'])
    spine=np.array([n.startswith(('j_sebo','j_mune','j_kosi','j_kubi')) for n in source.bone_names]);rig=float(np.average(source.weights[faces][:,spine].sum(1),weights=np.maximum(surface['area'][faces],1e-12)))
    wrap=height<.25*width and angular>1.5*np.pi and rig>.6
    mean_normal=np.average(surface['normal'][faces],axis=0,weights=np.maximum(surface['area'][faces],1e-12))
    return dict(hullCoverage=float(coverage),verticalSpanMm=height,widthMm=width,angularCoverage=angular,encirclingWrap=bool(wrap),sparseAccessory=bool(coverage<.38 and height>.5*width and rig>.6),normalCoherence=float(np.linalg.norm(mean_normal)),curvatureRatio=float(eigen[0]/max(eigen[1],1e-12)),panelAspect=float(np.sqrt(max(eigen[2],0)/max(eigen[1],1e-12))),spanMm=float(2*np.linalg.norm(q,axis=1).max(initial=0)))


def discover(source,surface,body,distance,up):
    origin,a,b=frame(body,up);context=dict(origin=origin,a=a,b=b,up=up,height=source.position[source.triangles].mean(1)@up,envelopeFaces=np.zeros(len(source.triangles),bool),sparseFaces=np.zeros(len(source.triangles),bool),sparseClearanceMm=np.zeros(len(source.triangles)),formedPanelFaces=np.zeros(len(source.triangles),bool),level=None,features=[])
    body_span=float(np.ptp(body.reshape(-1,3)@up))
    from zone_rig import bone_families
    families=bone_families(source.bone_names)
    spine=np.array([n.startswith(('j_sebo','j_mune')) for n in source.bone_names]);arms=families['arm']|families['shoulder']
    context['limbFaces']=source.weights[:,arms].sum(1)>.4
    torso=~source.skin&(source.weights[:,spine].sum(1)>.4)
    for faces in surface['sheets']:
        if source.skin[faces].all():continue
        descriptor=shape(source,surface,faces,context)
        if descriptor['sparseAccessory']:
            context['sparseFaces'][faces]=True
            context['sparseClearanceMm'][faces]=np.average(distance[faces],weights=np.maximum(surface['area'][faces],1e-12))
        # This is evidence for retaining an authored panel curve, not a claim
        # about material stiffness. Evaluate the complete physical piece so
        # cutting a large drape into small regions cannot invent stiff panels.
        mean=np.average(source.weights[faces],axis=0,weights=np.maximum(surface['area'][faces],1e-12));variance=float(np.average(np.sum((source.weights[faces]-mean)**2,axis=1),weights=np.maximum(surface['area'][faces],1e-12)))
        if descriptor['spanMm']<.25*body_span and .015<descriptor['curvatureRatio']<.25 and descriptor['panelAspect']<2.2 and descriptor['normalCoherence']>.8 and variance<.12:
            context['formedPanelFaces'][faces]=True
    if torso.sum()<12:return context
    heights=context['height'][torso];lo,hi=np.min(heights),np.max(heights);span=hi-lo
    if span<1e-6:return context
    selected=~source.skin&(source.weights[:,arms].sum(1)<.3);tri=source.position[source.triangles[selected]];profile=[]
    for height in np.linspace(lo-.2*span,lo+.65*span,61):
        p=section(tri,float(height),up)
        if len(p)<4:continue
        x=np.c_[(p-origin)@a,(p-origin)@b]
        try:
            hull=ConvexHull(x);perimeter=float(hull.area)
        except QhullError:continue
        profile.append((float(height),perimeter))
    candidates=[]
    for i in range(3,len(profile)-3):
        y,width=profile[i];left=max(p[1] for p in profile[i-3:i]);right=max(p[1] for p in profile[i+1:i+4])
        if width<=profile[i-1][1] and width<=profile[i+1][1] and min(left,right)>1.01*width:candidates.append((width,y))
    level=min(candidates)[1] if candidates else None;evidence='minimum enclosed source cross-section'
    # A real transverse body wrap is stronger than an unsewn geometric minimum.
    rings=[]
    cloth=np.array([n.startswith(('j_sk_','n_suso','j_suso')) for n in source.bone_names]);pelvis=np.array([n.startswith('j_kosi') for n in source.bone_names])
    support_sheets=list(surface['sheets'])
    # A belt need not be a separate render piece. Recover transverse supports
    # from coherent source rig ownership before consulting the hanging panels.
    band=~source.skin&(source.weights[:,pelvis].sum(1)>.6)&(source.weights[:,cloth].sum(1)<.25)&~context['limbFaces']
    support_sheets.extend(components(len(source.triangles),surface['pairs'],band))
    for faces in support_sheets:
        if source.skin[faces].all():continue
        desc=shape(source,surface,faces,context);h=source.position[np.unique(source.triangles[faces])]@up
        if desc['encirclingWrap'] and (level is None or abs(np.median(h)-level)<.25*span):rings.append((float(surface['area'][faces].sum()),float(h.min()),faces))
    if rings:_,level,_=max(rings,key=lambda r:r[0]);evidence='lower boundary of source encircling support band'
    if level is None:return context
    context['level']=level;context['features'].append(dict(kind='body-envelope-support-contour',heightMm=level,evidence=evidence,profile=profile))
    for faces in surface['sheets']:
        p=source.position[source.triangles[faces]];h=p@up
        if h.min()>=level or h.max()<=level or source.skin[faces].all():continue
        cross=section(p,level+.05*span,up)
        upper=faces[(context['height'][faces]>level)&(source.weights[faces][:,spine].sum(1)>.4)]
        lower=faces[context['height'][faces]<level]
        if len(cross)<4 or not len(upper) or not len(lower):continue
        surrounds=angular_coverage(cross,origin,a,b)>1.5*np.pi
        # A cape or loose open panel is not a fitted body envelope.
        body_cross=section(body,level+.05*span,up)
        body_width=float(max(np.ptp(body_cross@a),np.ptp(body_cross@b))) if len(body_cross)>3 else 0.
        upper_gap=float(np.median(distance[upper]));lower_gap=float(np.median(distance[lower]))
        fitted=upper_gap<max(18.,.15*body_width)
        lower_cloth=float(np.average(source.weights[lower][:,cloth].sum(1),weights=np.maximum(surface['area'][lower],1e-12)))
        flares=lower_gap>max(18.,upper_gap+8.) or lower_cloth>.5
        if surrounds and fitted and flares:
            # A physical sheet can contain both the fitted shell and a cape.
            # Keep distant layers out of the fitted-envelope prior even when
            # they retain torso weights near their supports.
            context['envelopeFaces'][faces]=(source.weights[faces][:,arms].sum(1)<.4)&(distance[faces]<max(18.,.2*body_width))
    return context
