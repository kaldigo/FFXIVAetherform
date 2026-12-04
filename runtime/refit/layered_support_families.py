"""Share an assembly prior across interacting ambiguous hanging layers.

Source geometry supplies the layer relationships. Measured independent
supports and unrelated hanging pieces retain their existing root motion.
No new fastening or garment-specific label is inferred.
"""
import json
from pathlib import Path
import numpy as np

def families(report,face_zone,cloth):
    zones=report['zones'];ids=[z['id'] for z in zones if z.get('effectiveModel',z['model'])=='supported-sheet' and not z.get('carrier')];parent={z:z for z in ids}
    def root(z):
        while parent[z]!=z:parent[z]=parent[parent[z]];z=parent[z]
        return z
    def join(a,b):
        if a in parent and b in parent:parent[root(a)]=root(b)
    by_sheet={}
    for z in ids:
        sheet=zones[z]['sheet']
        if sheet in by_sheet:join(z,by_sheet[sheet])
        else:by_sheet[sheet]=z
        for other in zones[z].get('support',{}).get('neighbourZones',[]):join(z,int(other))
    for a,b in np.unique(np.sort(np.c_[face_zone[cloth['childFace']],face_zone[cloth['hostFace']]],axis=1),axis=0):join(int(a),int(b))
    components={}
    for z in ids:components.setdefault(root(z),[]).append(z)
    selected=[];records=[]
    for component in components.values():
        sheets={zones[z]['sheet'] for z in component};uncertain=[z for z in component if zones[z].get('models',{}).get('supportOrientationUnderdetermined',False)]
        if len(sheets)<2 or not uncertain:continue
        selected.extend(component);records.append(dict(zones=sorted(component),sourceSheets=sorted(sheets),underdeterminedZones=uncertain,relationship='Source layered geometry and existing support adjacency',mechanicalFasteningInferred=False))
    return sorted(selected),records

def overlay(engine,destination):
    source=(Path(engine)/'tools/zone-analysis/zone_solve.py').read_text();marker='            frame=shared_frames.get(zid)';assert source.count(marker)==1
    source=source.replace(marker,marker+"\n            if frame is None and zid in graph.get('assemblySupportZones',[]) and len(roots):\n                centre=p[roots].mean(0)\n                frame=(assembly,assembly@centre+translation)")
    marker="pairedSupportDrivers=graph.get('pairedSupports',[]),assemblyFrame=assembly.tolist()";assert source.count(marker)==1
    source=source.replace(marker,"pairedSupportDrivers=graph.get('pairedSupports',[]),sourceLayerSupportFamilies=graph.get('assemblySupportFamilies',[]),assemblyFrame=assembly.tolist()")
    (Path(destination)/'zone_solve.py').write_text(source)

def install(output):
    import zone_refit,zone_cloth_contacts
    dest=Path(output);dest.mkdir(exist_ok=True,parents=True);original_refit=zone_refit.refit;original_solve=zone_refit.solve;original_contacts=zone_cloth_contacts.cloth_contacts;cached=None;face_zone=None;zones=None;selected=[];records=[]
    def refit(prepared,*args,**kwargs):
        nonlocal cached,face_zone,zones,selected,records
        prepared=Path(prepared);mesh=dict(np.load(prepared/'source.npz'));zones=json.loads((prepared/'zones.json').read_text());face_zone=np.load(prepared/'constraint-graph.npz')['faceZone'];cached=original_contacts(mesh,face_zone,zones)
        selected,records=families(zones,face_zone,cached)
        (dest/'families.json').write_text(json.dumps(dict(assemblySupportZones=selected,families=records,sourceWitnesses=len(cached['childFace']),garmentSelectors=False,geometryOnly=True),indent=2))
        try:return original_refit(prepared,*args,**kwargs)
        finally:cached=None;face_zone=None;zones=None;selected=[];records=[]
    def solve(p,t,initial,rotation,fixed,report,graph):
        graph['assemblySupportZones']=selected;graph['assemblySupportFamilies']=records
        return original_solve(p,t,initial,rotation,fixed,report,graph)
    def contacts(mesh,fz,report,radius=80.,neighbors=128,paired_sheets=()):
        # Excluding a paired sheet can expose another of the nearest four
        # independent hosts. Filtering an already capped cache would omit it.
        if cached is None or paired_sheets or radius!=80. or neighbors!=128 or not np.array_equal(fz,face_zone):return original_contacts(mesh,fz,report,radius,neighbors,paired_sheets)
        return {k:v.copy() for k,v in cached.items()}
    zone_refit.refit=refit;zone_refit.solve=solve;zone_refit.cloth_contacts=contacts
