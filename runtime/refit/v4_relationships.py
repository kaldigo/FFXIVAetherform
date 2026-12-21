"""Source sheet relationships shared by reconstruction, drape and movement."""
from dataclasses import dataclass
import numpy as np
from compare_af_bases import closest_surface
from v4_deformation import normals


def norm(x):
    return np.linalg.norm(x,axis=-1)


@dataclass
class Relationships:
    sheets: np.ndarray
    aliases: dict
    supports: dict
    carriers: dict
    rigid: list
    native_skin: frozenset = frozenset()
    candidates: object = None
    active: tuple = ()

    def drape_pairs(self, native, zones):
        from v4_shared_drape import find_pairs
        if self.candidates is None:
            self.candidates = find_pairs(native, zones)
        return self.candidates

    def accept(self, groups):
        # An unsupported flap rejected by the refined coverage check must
        # never be promoted back into a shared driver by a proximity test.
        self.active = tuple(groups)

    def movement_edges(self):
        # Drape picks the larger usable driver. Movement needs the outside
        # surface to drive the lining. These directions need not agree.
        # An outer drape driver can itself be attached to a distinct
        # waistband. Proximity alone must not override that support.
        canonical = {s: k for k, group in self.aliases.items() for s in group}
        paired = set()
        for pair in self.active:
            host = canonical.get(pair["host_sheet"])
            child = canonical.get(pair["follower_sheet"])
            if host is not None and child is not None and host != child:
                paired.add(frozenset((child, host)))
        return [(self.aliases[k], self.aliases[h], frozenset((k,h)) in paired)
                for k,h in self.supports.items()]

    def validate_source(self, source_sheets):
        # Native zero-area faces are omitted from zone recovery.
        valid = source_sheets >= 0
        if len(self.sheets) != len(source_sheets) or not np.array_equal(
                source_sheets[valid], self.sheets[valid]):
            raise ValueError("Sheet addresses do not match native face order")

    def report(self):
        return dict(attachments=self.carriers, rigid=self.rigid,
                    drapeCandidates=len(self.candidates or ()),
                    movement=[dict(child=c, host=h, shared=b)
                              for c,h,b in self.movement_edges()])


def analyze_relationships(a,g,shells=()):
    sheets=np.array([a['zones'][i]['sheet'] if i>=0 else -1 for i in g['zone']])
    skin={int(mid) for mid in np.unique(g['sourceMesh'])
       if all(a['zones'][j]['model']=='skin' for j in np.unique(g['zone'][g['sourceMesh']==mid]) if j>=0)}
    cloth=np.flatnonzero(~np.isin(g['sourceMesh'],list(skin)))
    F=g['position'][g['triangles']]
    N=normals(F)
    # Collapse coincident render copies before ranking supports.
    groups={}
    for k in np.unique(sheets[cloth]):
        if k < 0:continue
        ids=np.flatnonzero(sheets==k)
        signature=tuple(sorted(tuple(sorted(map(tuple,h.round(3)))) for h in F[ids]))
        groups.setdefault(signature,[]).append(int(k))
    parts={}
    for group in groups.values():
        k=min(group)
        ids=np.flatnonzero(sheets==k)
        zones=[v for v in a['zones'] if v['sheet']==k]
        role=max(zones,key=lambda v:v['areaMm2'])
        pts=np.array([h for v in zones for h in v.get('support',{}).get('points',[])])
        parts[k]=dict(group=group,role=role.get('effectiveModel',role['model']),area=g['area'][ids].sum(),pts=pts,ids=ids)
    links={}
    # Only the nearest eligible host contributes to a sheet's weights. Exclude
    # distant bounds before projecting roots and stop at the first valid host.
    hosts=list(parts)
    low=np.array([F[parts[k]['ids']].min((0,1)) for k in hosts])
    high=np.array([F[parts[k]['ids']].max((0,1)) for k in hosts])
    samples=np.array([[i,j,7-i-j] for i in range(1,6) for j in range(1,7-i)])/7
    for k,part in parts.items():
        if part['role']!='supported-sheet' or not len(part['pts']):continue
        ids,pts=part['ids'],part['pts']
        gap=np.maximum(np.maximum(low-pts.max(0),pts.min(0)-high),0.)
        candidates=[]
        for host_index in np.flatnonzero(norm(gap)<=24.+1.e-8):
            j=hosts[host_index]
            host=parts[j]
            if j==k:continue
            if host['role']=='supported-sheet':
                if host['area']<=part['area']:continue
            elif host['role'] not in ('body-relative','articulated-shell'):continue
            dist=float(closest_surface(pts,F[host['ids']])[0].min())
            if dist<=24:candidates.append((dist,j))
        if not candidates:continue
        probes=(samples@F[ids]).reshape(-1,3)
        directions=N[ids].repeat(len(samples),0)
        mass=np.repeat(g['area'][ids],len(samples))
        for _,j in sorted(candidates,key=lambda entry:entry[0]):
            dest=parts[j]['ids']
            d,f,_=closest_surface(probes,F[dest])
            align=np.abs((directions*N[dest[f]]).sum(1))
            if np.any((d<=12)&(align>.5)&(mass>0)):
                links[k]=j
                break
    carriers={int(z["id"]):int(z["carrier"]["zone"]) for z in a["zones"]
           if z.get("carrier",{}).get("zone") is not None}
    return Relationships(sheets,{k:v['group'] for k,v in parts.items()},links,carriers,list(shells),frozenset(skin))
