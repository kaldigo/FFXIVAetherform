"""Normal-guided free-boundary curves as position-patch reconstruction data.

Reviewed free silhouette curves override only their own PN boundary controls.
Native anchors stay exact. Coincident opposing sheets share position controls,
while their shading frames remain separate. Other boundary policies are retained.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from reference_surface import boundary_edges,unit


def forward_tangent(metric,guide,directions,weight):
    """Closest normal-guided tangent inside the incident forward half-spaces."""
    directions=unit(np.asarray(directions,float));rhs=weight*guide
    unconstrained=np.linalg.solve(metric,rhs);floor=1e-6*np.linalg.norm(guide)
    if np.min(directions@unconstrained)>=floor:return unconstrained
    inverse=np.linalg.solve(metric,directions.T);best=None
    # A curve knot has at most two incident spans. Enumerate their active
    # constraints exactly instead of rotating the tangent to an arbitrary axis.
    for mask in range(1,1<<len(directions)):
        active=np.flatnonzero([(mask>>i)&1 for i in range(len(directions))])
        gram=directions[active]@inverse[:,active]
        multiplier=np.linalg.lstsq(gram,np.full(len(active),floor)-directions[active]@unconstrained,rcond=None)[0]
        candidate=unconstrained+inverse[:,active]@multiplier
        if np.min(multiplier)<-1e-10 or np.min(directions@candidate)<floor-1e-10:continue
        cost=float((candidate-unconstrained)@metric@(candidate-unconstrained))
        if best is None or cost<best[0]:best=cost,candidate
    if best is None:raise ValueError('Source curve has no consistent forward tangent')
    return best[1]


def normal_guided_tangents(points,normal_samples,prior_weight=.01,closed=False,validate=True):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(normal_samples)!=len(points):raise ValueError('Boundary anchors and normal samples differ')
    if len(points)<3:raise ValueError('A free curve needs at least three source anchors')
    # Open topological chains can end at separate aliases of the same source
    # position. Their endpoint frames remain separate; no zero-length span is
    # introduced unless the caller also asks to close that chain.
    path=np.r_[points,points[:1]] if closed else points
    length=np.linalg.norm(np.diff(path,axis=0),axis=1)
    if (length<=1e-8).any():raise ValueError('Repeated source curve anchors')
    if prior_weight<=0:raise ValueError('Tangent prior weight must be positive')
    knots=np.r_[0,np.cumsum(length)]
    if closed:
        before=np.roll(length,1);after=length
        prior=(before[:,None]**2*(np.roll(points,-1,axis=0)-points)+after[:,None]**2*(points-np.roll(points,1,axis=0)))/(before*after*(before+after))[:,None]
    else:prior=np.gradient(points,knots,axis=0,edge_order=2)
    tangent=[];normal_error=[]
    for index,(guide,values) in enumerate(zip(prior,normal_samples)):
        n=unit(np.asarray(values,float))
        if not len(n):raise ValueError('Source normal evidence missing at curve anchor')
        # Normal signs do not matter for position tangency. This prevents the
        # front/back sheet normals cancelling when they have opposite signs.
        tensor=n.T@n/len(n);metric=tensor+prior_weight*np.eye(3)
        incident=[]
        if closed or index>0:incident.append(points[index]-points[index-1])
        if closed or index<len(points)-1:incident.append(points[(index+1)%len(points)]-points[index])
        d=forward_tangent(metric,guide,incident,prior_weight)
        if np.linalg.norm(d)<1e-8 or d@guide<=0:raise ValueError('Normal guide does not establish a forward curve tangent')
        d=unit(d)*np.linalg.norm(guide);tangent.append(d);normal_error.append(float(np.sqrt(np.mean((n@unit(d))**2))))
    tangent=np.array(tangent)
    if closed:tangent=np.r_[tangent,tangent[:1]]
    curve=CubicHermiteSpline(knots,path,tangent)
    if validate:
        for i,e in enumerate(np.diff(path,axis=0)):
            if np.min(curve(np.linspace(knots[i],knots[i+1],33),1)@e)<=0:raise ValueError('Normal-guided boundary turns back along a source span')
    return knots,tangent,normal_error


def apply_boundary_curves(source,vertices,triangles,controls,normal_field,definitions):
    if not definitions:return controls,dict(curves=[],changedNativeFaces=[])
    boundaries=np.asarray(boundary_edges(triangles),int);result={key:value.copy() for key,value in controls.items()};changed=set();reports=[];used=set()
    for definition in definitions:
        if definition.get('kind') not in ('free_silhouette','contact_silhouette'):raise ValueError('Unsupported boundary reconstruction policy')
        indices=np.asarray(definition['nativeVertices'],int)
        if indices.min()<0 or indices.max()>=len(vertices):raise ValueError('Boundary source anchor is outside source topology')
        points=vertices[indices];closed=bool(definition.get('closed',False));path=np.r_[points,points[:1]] if closed else points
        skip={tuple(map(int,row)) for row in definition.get('skipFaceEdges',[])}
        matches=[];samples=[[] for _ in indices]
        for segment,(a,b) in enumerate(zip(path[:-1],path[1:])):
            found=[]
            for va,vb,face,ia,ib in boundaries:
                pa,pb=vertices[va],vertices[vb]
                if np.linalg.norm(pa-a)<1e-6 and np.linalg.norm(pb-b)<1e-6:aa,bb=ia,ib
                elif np.linalg.norm(pa-b)<1e-6 and np.linalg.norm(pb-a)<1e-6:aa,bb=ib,ia
                else:continue
                key=(int(face),min(int(aa),int(bb)),max(int(aa),int(bb)))
                if key not in skip:
                    if key in used:raise ValueError('Reviewed boundary curves overlap')
                    used.add(key)
                found.append((int(face),int(aa),int(bb)))
                for node,corner in [(segment,aa),(segment+1,bb)]:
                    samples[node%len(indices)].append(normal_field.sample(np.array([face]),np.eye(3)[corner:corner+1])[0])
            if not found:raise ValueError('Reviewed curve span is not a native open boundary')
            matches.append(found)
        contact=definition.get('kind')=='contact_silhouette'
        knots,tangents,errors=normal_guided_tangents(points,samples,definition.get('tangentPriorWeight',.01),closed,validate=not contact)
        corners=np.zeros(len(points),bool)
        if contact:
            for i in range(len(points)):
                if not closed and i in (0,len(points)-1):continue
                before=points[i]-points[i-1];after=points[(i+1)%len(points)]-points[i]
                corners[i]=np.degrees(np.arccos(np.clip(before@after/max(np.linalg.norm(before)*np.linalg.norm(after),1e-12),-1,1)))>=definition.get('cornerDegrees',75.)
        for segment,rows in enumerate(matches):
            delta=knots[segment+1]-knots[segment];ca=path[segment]+delta*tangents[segment]/3;cb=path[segment+1]-delta*tangents[segment+1]/3
            if corners[segment]:ca=(2*path[segment]+path[segment+1])/3
            if corners[(segment+1)%len(points)]:cb=(path[segment]+2*path[segment+1])/3
            if contact:
                u=np.linspace(0,1,33)[:,None]
                derivative=3*((1-u)**2*(ca-path[segment])+2*u*(1-u)*(cb-ca)+u**2*(path[segment+1]-cb))
                if np.min(derivative@(path[segment+1]-path[segment]))<=0:raise ValueError('Contact boundary turns back along a source span')
            for face,a,b in rows:
                if (face,min(a,b),max(a,b)) in skip:continue
                e=tuple(2 if k==a else 1 if k==b else 0 for k in range(3));ee=tuple(2 if k==b else 1 if k==a else 0 for k in range(3));result[e][face]=ca;result[ee][face]=cb;changed.add(face)
        reports.append(dict(id=definition['id'],kind=definition['kind'],nativeVertices=indices.tolist(),anchorsMm=points.tolist(),knotsMm=knots.tolist(),tangents=tangents.tolist(),normalTangencyRms=errors,normalSamplesPerAnchor=[len(n) for n in samples],coincidentBoundaryCopiesPerSpan=[len(m) for m in matches],tangentPriorWeight=definition.get('tangentPriorWeight',.01),normalGuide='Actual source normal map in its stored frame; neighboring source anchors disambiguate direction along the tangent plane'))
    # Edge controls alter the adjacent patch interior before height integration.
    # Recompute the PN interior controls using the same formula as patches().
    ids=np.array(sorted(changed),int)
    if len(ids):
        edge=[value[ids] for exponent,value in result.items() if max(exponent)==2];average=np.mean(edge,axis=0);result[1,1,1][ids]=average+(average-source['sourcePosition'][ids].mean(1))/2
    return result,dict(curves=reports,changedNativeFaces=ids.tolist(),scope='Part of the reconstruction scaffold, before normal integration. All unselected boundary controls and native anchors remain unchanged.')


def apply_detected_boundary_curves(source,vertices,triangles,controls,normal_field,definitions):
    """Keep ambiguous normal-guided candidates fixed, with explicit diagnostics."""
    result=controls;reports=[];changed=set();deferred=[]
    for definition in definitions:
        try:
            updated,report=apply_boundary_curves(source,vertices,triangles,result,normal_field,[definition])
        except ValueError as error:
            deferred.append(dict(id=definition['id'],reason=str(error)))
            continue
        result=updated;reports.extend(report['curves']);changed.update(report['changedNativeFaces'])
    # Recompute centers once, since adjacent curves can affect the same face.
    if changed:
        ids=np.array(sorted(changed));average=np.mean([v[ids] for e,v in result.items() if max(e)==2],axis=0)
        result[1,1,1][ids]=average+(average-source['sourcePosition'][ids].mean(1))/2
    return result,dict(curves=reports,changedNativeFaces=sorted(changed),deferredCurves=deferred,scope='Automatically detected rims, normal-guided inside reconstruction; unresolved candidates remain fixed and are reported.')
