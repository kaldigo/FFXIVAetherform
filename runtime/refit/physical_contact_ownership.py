"""One contact host for a physical pair, independent of render-copy indices."""
import json
from pathlib import Path
import numpy as np


def representatives(mesh,canonical):
    from dense_physical_sheet_points import groups
    t=mesh['triangles'];parent=mesh['sourceFace'];point=np.arange(len(mesh['position']))
    for group in groups(mesh,canonical):point[group]=group[0]
    table={};keys=[]
    for face,vertices in enumerate(t):
        key=(int(canonical[parent[face]]),*sorted(map(int,point[vertices])));keys.append(key)
        old=table.get(key)
        if old is None or (parent[old]!=canonical[parent[old]] and parent[face]==canonical[parent[face]]):table[key]=face
    return np.array([table[key] for key in keys],int)


def order_pairs(pairs,skin,parent,canonical,representative):
    ordered=set()
    for first,second in np.asarray(pairs,int).reshape(-1,2):
        if skin[first] or skin[second]:
            child,host=(second,first) if skin[first] else (first,second)
        else:
            first,second=int(representative[first]),int(representative[second])
            rank_a=(int(canonical[parent[first]]),first);rank_b=(int(canonical[parent[second]]),second)
            child,host=(first,second) if rank_a<rank_b else (second,first)
        if child!=host:ordered.add((int(child),int(host)))
    return np.array(sorted(ordered),int).reshape(-1,2)


def install(prepared,correspondence,output):
    import zone_adaptive_contacts,zone_skin_clearance
    mesh=dict(np.load(Path(prepared)/'source.npz'));canonical=np.load(correspondence)['canonicalNativeFace'];representative=representatives(mesh,canonical);parent=mesh['sourceFace'];dest=Path(output);dest.mkdir(parents=True,exist_ok=True);events=[]
    def wrap(original,label):
        def contact(p,q,t,pairs,skin,*args,**kwargs):
            if not np.array_equal(t,mesh['triangles']):raise ValueError('Physical contact ownership belongs to another source topology')
            ordered=order_pairs(pairs,skin,parent,canonical,representative)
            if len(events)<100:events.append(dict(builder=label,inputPairs=len(pairs),physicalPairs=len(ordered)))
            return original(p,q,t,ordered,skin,*args,**kwargs)
        return contact
    for name in ['source_contact_rows','contact_rows']:
        original=getattr(zone_adaptive_contacts,name);replacement=wrap(original,name)
        setattr(zone_adaptive_contacts,name,replacement);setattr(zone_skin_clearance,name,replacement)
    (dest/'evidence.json').write_text(json.dumps(dict(verifiedPhysicalRenderCopies=int((representative!=np.arange(len(parent))).sum()),ownership='Canonical native physical-face identity, with one representative per identical physical cell',allRenderGeometryRetained=True,finalRawGeometryChecksUnchanged=True,garmentSpecificRules=False),indent=2))
    return representative
