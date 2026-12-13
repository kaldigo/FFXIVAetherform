"""Carry overlapping supported assemblies on the displacement of a hanging sheet."""
import numpy as np
from compare_af_bases import closest_surface
from v4_shared_drape import fade
from v4_deformation import normals

def follow(rest, triangles, labels, zones, fitted, driver):
    handoff=driver.get('automatic_handoff',{})
    groups=driver.get('draped_groups',[])
    if not handoff or len(groups)!=1 or not handoff.get("assembly_zones"):
        return fitted,[]
    top=handoff['preserve_above_source_y_mm']
    bottom=handoff['full_drape_below_source_y_mm']
    if top<=bottom:return fitted,[]
    hosts=groups[0]['host_zones']
    host=triangles[np.isin(labels,hosts)]
    if not len(host):return fitted,[]
    occupied=set(handoff['assembly_zones'])
    def sheet(z):return z.get('effectiveModel',z['model'])=='supported-sheet'
    families={}
    for z in zones:
        parent=z.get('carrier',{}).get('zone')
        if parent is None or parent in occupied or not sheet(z) or not sheet(zones[parent]):continue
        if zones[parent].get('carrier') or z['id'] in occupied:continue
        families.setdefault(parent,[]).append(z['id'])
    output=fitted.copy()
    report=[]
    for root,children in families.items():
        family=[root,*children]
        mask=np.isin(labels,family)
        child=triangles[np.isin(labels,children)]
        if not len(child):continue
        points=rest[child]
        y=points[:,:,1]
        if y.min()>=bottom or y.max()>=top:continue
        # Require broad overlap and alignment on the free section, allowing
        # the opposite winding of lining faces. Ignore tiny edge contacts.
        centroids=points.mean(1)
        span=np.ptp(rest[host,1])
        limit=min(.08*span,.35*np.ptp(y))
        if limit<=0:continue
        dist,idx,_=closest_surface(centroids,rest[host])
        aligned=abs((normals(points)*normals(rest[host[idx]])).sum(1))
        weights=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)
        if not weights.sum():continue
        coverage=np.average((dist<limit)&(aligned>.65),weights=weights)
        if coverage<.75:continue
        ids=np.setdiff1d(np.unique(triangles[mask]),np.unique(triangles[~mask]))
        ids=ids[rest[ids,1]<top]
        if not len(ids):continue
        dist,idx,bc=closest_surface(rest[ids],rest[host])
        delta=((fitted-rest)[host[idx]]*bc[:,:,None]).sum(1)
        blend=fade((top-rest[ids,1])/(top-bottom))
        target=rest[ids]+delta
        output[ids]+=blend[:,None]*(target-fitted[ids])
        report.append(dict(zones=family,coverage=float(coverage),vertices=len(ids)))
    return output,report

def transport_overlaps(mesh, fitted, analysis, report):
    """Use the existing shared driver and its source-space waist transition."""
    driver = report.get("driver") or {}
    if not driver.get("automatic_handoff"):
        return fitted, []
    labels = np.full(len(mesh["sourcePosition"]), -1, dtype=int)
    for zone in analysis["zones"]:
        labels[zone["sourceFaces"]] = zone["id"]
    return follow(mesh["position"], mesh["triangles"], labels[mesh["sourceFace"]],
                  analysis["zones"], fitted, driver)
