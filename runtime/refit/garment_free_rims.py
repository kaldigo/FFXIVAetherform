"""Conservative free-rim evidence from native garment construction.

An open edge alone is insufficient: a waist or seam can also be open. Initially
accept only coincident opposing-sheet outlines with no third surface incident
at their anchors. Single-sheet boundaries remain explicit unresolved candidates.
"""
import numpy as np


def detect_free_rims(vertices, triangles, material, roles, incidence, chains,
                     corner_degrees=40., blocked_vertices=(), contact_margin_mm=8.,contact_only=False):
    key=lambda p:tuple(np.rint(p/1e-6).astype(np.int64))
    keys=[key(p) for p in vertices];canonical={};physical=[]
    for i,k in enumerate(keys):physical.append(canonical.setdefault(k,i))
    physical=np.asarray(physical);face_normal=np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]],vertices[triangles[:,2]]-vertices[triangles[:,0]])
    face_normal/=np.maximum(np.linalg.norm(face_normal,axis=1),1e-12)[:,None]
    groups={};incident={}
    for face,tri in enumerate(triangles):
        for v in tri:incident.setdefault(int(physical[v]),set()).add(face)
    for edge,hits in incidence.items():
        if len(hits)==1:
            e=tuple(sorted(map(int,physical[list(edge)])));groups.setdefault(e,[]).append((edge,hits[0]))
    blocked=set(map(int,physical[list(blocked_vertices)])) if len(blocked_vertices) else set()
    # A genuine sheet outline may still be a clothing/skin contact boundary.
    # Keep that source-clearance evidence stronger than free-rim smoothing.
    skin=np.array([roles[str(int(m))]['role']=='skin' for m in material])
    contact_edges=set()
    if skin.any() and groups:
        from compare_af_bases import closest_surface
        edges=np.array(list(groups));a=vertices[edges[:,0]];b=vertices[edges[:,1]]
        samples=(a[:,None]*(1-np.linspace(0,1,5)[None,:,None])+b[:,None]*np.linspace(0,1,5)[None,:,None]).reshape(-1,3)
        distance,_,_=closest_surface(samples,vertices[triangles[skin]])
        contact_edges={tuple(e) for e,d in zip(edges,distance.reshape(-1,5).min(1)) if d<=contact_margin_mm}
    accepted=[];deferred=[];endpoint_faces={}
    for edge,copies in groups.items():
        faces=[f for _,f in copies];reason=None
        if any(roles[str(int(material[f]))]['role'] not in ('cloth','rigid') for f in faces):reason='skin or unknown material'
        elif any(v in blocked for v in edge):reason='explicit attachment or support'
        elif edge in contact_edges and not contact_only:reason='source skin contact neighborhood'
        elif contact_only and edge not in contact_edges:reason='outside skin contact neighborhood'
        elif contact_only and len(copies)>2:reason='ambiguous multi-sheet contact junction'
        elif not contact_only and len(copies)!=2:reason='no unique opposing-sheet outline'
        elif not contact_only and material[faces[0]]!=material[faces[1]]:reason='material join'
        elif not contact_only and face_normal[faces[0]]@face_normal[faces[1]]>-.75:reason='boundary copies are not opposing sheets'
        if reason:deferred.append(dict(edge=list(edge),reason=reason));continue
        accepted.append(edge)
        for v in edge:endpoint_faces.setdefault(v,set()).update(faces)
    # A free outline cannot run into skin, another part, a join or a crease
    # between separately authored sheets. A paired sheet has antiparallel face
    # normals locally; unrelated incident faces supply ambiguous evidence.
    unsafe=set()
    for v,faces in endpoint_faces.items():
        if contact_only:continue  # Contact contours preserve source joins and crease domains.
        normals=face_normal[list(incident[v])]
        if any(roles[str(int(material[f]))]['role'] not in ('cloth','rigid') for f in incident[v]):unsafe.add(v)
        elif len(normals) and np.min(np.abs(normals@face_normal[min(faces)]))<.5:unsafe.add(v)
    accepted=[e for e in accepted if not any(v in unsafe for v in e)]
    curves=[]
    for nodes,closed in chains(accepted):
        if len(nodes)<3:continue
        if contact_only:
            curves.append(dict(id='detected-contact-rim-'+str(len(curves)),kind='contact_silhouette',nativeVertices=nodes,closed=closed,cornerDegrees=corner_degrees,tangentPriorWeight=.01,evidence='Source boundary near skin; single-sheet, crease and opposing-sheet copies share a position curve; source anchors and layer constraints retained'))
            continue
        p=vertices[nodes];cuts=[]
        for i in range(len(nodes)):
            if not closed and i in (0,len(nodes)-1):cuts.append(i);continue
            before=p[i]-p[i-1];after=p[(i+1)%len(p)]-p[i]
            turn=np.degrees(np.arccos(np.clip(before@after/max(np.linalg.norm(before)*np.linalg.norm(after),1e-12),-1,1)))
            if turn>=corner_degrees:cuts.append(i)
        if closed and len(cuts)<2 and contact_only:
            curves.append(dict(id='detected-contact-rim-'+str(len(curves)),kind='contact_silhouette',nativeVertices=nodes,closed=True,tangentPriorWeight=.01,evidence='Opposing-sheet outline near skin; periodic source-normal guided curve; layer clearance retained'))
            continue
        if closed and len(cuts)<2:
            deferred.append(dict(vertices=nodes,reason='smooth closed rim needs periodic policy'));continue
        spans=list(zip(cuts[:-1],cuts[1:]))
        if closed:spans.append((cuts[-1],cuts[0]+len(nodes)))
        for a,b in spans:
            ids=[nodes[i%len(nodes)] for i in range(a,b+1)]
            if len(ids)<3:continue
            curves.append(dict(id=('detected-contact-rim-' if contact_only else 'detected-free-rim-')+str(len(curves)),kind='contact_silhouette' if contact_only else 'free_silhouette',nativeVertices=ids,tangentPriorWeight=.01,evidence='Unique coincident opposing-sheet outline; corners retained; source normals guide reconstruction; layer clearance retained'))
    return curves,dict(policy='conservative-opposing-sheet-v2',contactMarginMm=contact_margin_mm,cornerDegrees=corner_degrees,curves=len(curves),eligiblePhysicalEdges=len(accepted),deferredBoundaries=deferred,ambiguousJoinVertices=sorted(unsafe),scope='Single-sheet hems and unknown attachments require additional construction evidence; open boundary alone is not proof of a free rim.')
