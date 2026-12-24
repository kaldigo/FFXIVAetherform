"""Read-only V4 silhouette checks. Run on a worker output/case directory."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter1d

# Source heights in mm. Zero degrees faces the back, positive points toward +X.
HEIGHT = np.arange(100., 1651., 5.)
ANGLE = np.arange(-180., 180., 3.)


def profiles(source, target, sheets):
    """Intersect source triangles with vertical rays and carry the same
    barycentric addresses onto the fit. Keep the outer cloth at each sample.
    No stitching across a missing triangle, even on open skirts.
    """
    size = (len(HEIGHT),len(ANGLE))
    grid = np.full(size+(4,),np.nan)
    layer = np.full(size,-1,int)
    for j, angle in enumerate(np.deg2rad(ANGLE)):
        cs,sn = np.cos(angle),np.sin(angle)
        side = source[:,:,0]*cs+source[:,:,2]*sn
        radial = source[:,:,0]*sn-source[:,:,2]*cs
        f = np.flatnonzero((side.min(1)<=0)&(side.max(1)>=0)&(radial.max(1)>25))
        if not len(f):continue
        lo = np.searchsorted(HEIGHT,source[f,:,1].min(1))
        hi = np.searchsorted(HEIGHT,source[f,:,1].max(1),side='right')
        count = hi-lo
        i = np.arange(count.sum())+np.repeat(lo-count.cumsum()+count,count)
        f = np.repeat(f,count)
        if not len(i):continue
        u = side[f]
        v = source[f,:,1]-HEIGHT[i,None]
        weights = np.cross(u,v)
        denom = weights.sum(1)
        weights /= np.where(abs(denom)>1.e-8,denom,np.nan)[:,None]
        r = (weights*radial[f]).sum(1)
        ok = (weights.min(1)>=-1.e-7)&(r>25.)
        keep = np.flatnonzero(ok)
        order = keep[np.argsort(-r[keep],kind='stable')]
        first = order[np.unique(i[order],return_index=True)[1]]
        row = i[first]
        fit = np.einsum('ij,ijk->ik',weights[first],target[f[first]])
        grid[row,j] = np.c_[r[first],fit[:,0]*sn-fit[:,2]*cs,fit[:,1],fit[:,0]*cs+fit[:,2]*sn]
        layer[row,j] = sheets[f[first]]
    return grid,layer


def measure(grid,layer,hosts,hanging):
    src,fit,y,side = np.moveaxis(grid,-1,0)
    # Remove rigid translation and gradual resizing with local linear
    # interpolation between equally distant samples on the same sheet.
    delta = fit-src
    findings = {}
    def record(kind,score,change,span):
        if not np.any(score>.001):return
        i,j = np.unravel_index(np.argmax(score),score.shape)
        if score[i,j]<=findings.get(kind,{}).get('mm',0):return
        findings[kind] = dict(mm=round(float(score[i,j]),2),sourceY=int(HEIGHT[i]),
                              angle=int(ANGLE[j]),sheet=int(layer[i,j]),span=span,
                              excess=round(float(change[i,j]),2),fittedY=round(float(y[i,j]),1),
                              sourceRadius=round(float(src[i,j]),2),fitRadius=round(float(fit[i,j]),2),
                              hostConfirmed=bool(layer[i,j] in hosts))
    # Require multiple adjacent rays and heights. Restrict the metrics to
    # continuous panels. A split or trim border is not a bump.
    for step in (4,8,16,24):
        ok = (layer>=0)&(abs(side)<45.)&(src>50)&(fit>50)
        for sign in (-1,1):
            adj = (layer==np.roll(layer,sign,axis=0)) & (abs(src-np.roll(src,sign,axis=0))<12.)
            adj &= abs(np.roll(y,sign,axis=0)-y)<15.
            adj &= abs(side-np.roll(side,sign,axis=0))<12.
            ok &= minimum_filter1d(adj.astype(np.uint8),step*2+1,axis=0,mode='constant')>0
        ok &= np.abs(src-np.roll(src,1,axis=1))<35.
        ok &= layer==np.roll(layer,1,axis=1)
        def smooth(a):
            return gaussian_filter(np.where(ok,a,0.),(.85,1.3),mode=('constant','wrap'))
        coverage = smooth(np.ones_like(src))
        def region(a):
            return np.where(coverage>.84,smooth(a)/np.maximum(coverage,.01),0.)
        def arch(a):
            return a-.5*(np.roll(a,step,0)+np.roll(a,-step,0))
        change = arch(delta)
        # Subtract the original prominence. Flattening an authored pleat
        # must not be mistaken for introducing one.
        prominence = np.minimum(np.abs(change),np.abs(arch(fit))-np.abs(arch(src)))
        record('ripple' if step<10 else 'bulge', region(prominence),change,step*10)
        if step <= 8:
            # A short crest between two troughs (or the reverse). Compare
            # prominence on both sides so a smooth trend cannot score.
            def reversal(a):
                return np.maximum(0.,np.minimum(a-np.roll(a,step,0),a-np.roll(a,-step,0)))
            crest = reversal(fit)-reversal(src)
            dent = reversal(-fit)-reversal(-src)
            def alternating(a,b):
                neighbours = np.maximum(np.roll(np.where(ok,b,0.),step,0),
                                        np.roll(np.where(ok,b,0.),-step,0))
                return np.minimum(a,neighbours)
            wave = np.maximum(alternating(crest,dent),alternating(dent,crest))
            record('wave',region(np.minimum(wave,np.abs(change))),change,step*10)
        if not hanging:continue
        in_drape = (HEIGHT[:,None]>550)&(HEIGHT[:,None]<1100)&(abs(ANGLE[None,:])<=95)
        if hosts:in_drape &= np.isin(layer,list(hosts))
        if step>=10:
            record('seatBulge',np.where(in_drape,region(change),0.),change,step*10)
        if step<8:continue
        # A turn below the seat needs only the interval below this point.
        # Do not require another interval of cloth above a waistband.
        continuous = (layer>=0)&(abs(side)<45.)&(src>50)&(fit>50)
        continuous &= (layer==np.roll(layer,1,0))&(abs(src-np.roll(src,1,0))<12.)
        continuous &= abs(y-np.roll(y,1,axis=0))<15.
        continuous &= abs(side-np.roll(side,1,axis=0))<12.
        ok = minimum_filter1d(continuous.astype(np.uint8),step,axis=0,origin=(step-1)//2,mode='constant')>0
        ok &= layer==np.roll(layer,1,axis=1)
        ok &= abs(src-np.roll(src,1,axis=1))<35.
        coverage = smooth(np.ones_like(src))
        turn = fit-np.roll(fit,step,0)
        extra = turn-(src-np.roll(src,step,0))
        # Rear and hip only. No positive score for a flared or vertical hem.
        seat = (HEIGHT[:,None]>650)&(HEIGHT[:,None]<1020)&(abs(ANGLE[None,:])<=78)
        drop = y-np.roll(y,step,0)
        eligible = seat & (drop>step*2.5)&(drop<step*8.)
        if hosts:eligible &= np.isin(layer,list(hosts))
        # A large authored tuck elsewhere must not displace a smaller
        # sign reversal. Require a flared source and consistent neighbours.
        flare = extra-turn
        reverse = eligible & ok & (flare>=2.) & (turn>0.)
        coherent = reverse & (np.roll(reverse,1,1) | np.roll(reverse,-1,1))
        # Keep endpoint changes even on a vanilla fold. Separately ask
        # whether the whole window used to flare continuously. Otherwise
        # a larger authored bend can hide another genuinely new turn.
        outward = (src <= np.roll(src,1,axis=0))
        steady = minimum_filter1d(outward.astype(np.uint8),step,axis=0,
                                  origin=(step-1)//2,mode='constant')>0
        record('continuousReversal',np.where(coherent & steady,np.minimum(turn,region(turn)),0.),extra,step*5)
        record('reversal',np.where(coherent,np.minimum(turn,region(turn)),0.),extra,step*5)
        record('pullback',np.where(eligible & (turn>0.) & (extra>0.),region(np.minimum(turn,extra)),0.),extra,step*5)
    for kind, row in findings.items():
        j = int((row['angle']+180)//3)
        i = int((row['sourceY']-HEIGHT[0])//5)
        step = row['span']//(5 if kind in ('pullback','reversal','continuousReversal') else 10)
        if kind in ('pullback','reversal','continuousReversal'):
            row['actualReturn'] = round(float(fit[i,j]-fit[i-step,j]),2)
            row['vanillaReturn'] = round(float(src[i,j]-src[i-step,j]),2)
        trace = []
        for k in range(max(0,i-34),min(len(HEIGHT),i+35)):
            if layer[k,j] != layer[i,j]:
                trace.append(None)
            else:
                trace.append([int(HEIGHT[k]),round(float(src[k,j]),2),round(float(fit[k,j]),2)])
        row['profile'] = trace
    return findings


def read_case(path,override=None):
    p = Path(path)
    features = json.loads((p/'features.json').read_bytes())
    outcome = json.loads((p/'v4-candidate.json').read_bytes())['fit']
    drape = outcome.get('drape') or {}
    hanging = set(drape.get('hangingZones',[]))
    hosts = set(drape.get("hangingSheets", []))
    for pair in features.get('sourceDrapePairs',[]):
        if hanging.intersection(pair.get('host_zones',[])):
            hosts.update([pair['host_sheet'],pair['follower_sheet']])
    with np.load(p/'candidate.npz') as a, np.load(p/'v4-working/reconstruction/normal-map-reference.npz') as h:
        srcid = a['sourceFace']
        use = np.array([features['materialRoles'][str(k)]['role']=='cloth' for k in h['sourceMaterial']])[srcid]
        sheets = np.asarray(features['sourceSheets'])[srcid[use]]
        for pair in features.get('sourceDrapePairs',[]):
            if pair['host_sheet'] in hosts:
                sheets[sheets==pair['follower_sheet']]=pair['host_sheet']
        src = a['sourceBarycentric'][use] @ h['sourcePosition'][srcid[use]]
        current = a['position'] if override is None else override
        target = current[a['triangles'][use]]
    return src,target,sheets,hosts,hanging


def audit(path,override=None):
    src,target,sheets,hosts,hanging=read_case(path,override)
    if not len(src):return dict(status='no cloth')
    grid,layer=profiles(src,target,sheets)
    result=measure(grid,layer,hosts,hanging)
    if review(result) and (Path(path).parent.parent/'native-bodies.json').is_file():
        try:
            enrich(Path(path),result,grid,layer)
        except (ValueError, KeyError, IndexError, OSError) as error:
            result['contextError'] = str(error)
    return dict(status='measured' if result or (layer>=0).sum()>500 else 'insufficient coverage',hanging=bool(hanging),
                rays=int((layer>=0).sum()),**result)



# Initial triage thresholds in mm. These are review triggers, never solver
# rejection criteria. Recalibrate against human-labelled garment examples.
LIMITS = {'wave':3.,'seatBulge':12.,'pullback':4.,'reversal':2.,'continuousReversal':2.,'ripple':20.,'bulge':24.}
LABELS = {'wave':'Alternating ripples','seatBulge':'Seat or hip bulge','pullback':'Inward return','reversal':'Net flare turned inward','continuousReversal':'Continuous flare turned inward',
          'ripple':'Local distortion','bulge':'Broad distortion'}


def review(row):
    return [k for k,limit in LIMITS.items() if row.get(k,{}).get('mm',0.)>=limit]


def geom(m):
    return 1000 * np.array([v['position'] for v in m['vertices']])[np.array(m['indices']).reshape(-1, 3)]

def query(t):
    from scipy.spatial import cKDTree
    center = t.mean(1)
    radius = np.linalg.norm(t - center[:, None], axis=2).max(1)
    tree = cKDTree(center)

    def gap(points):
        upper = tree.query(points)[0]
        idx = tree.query_ball_point(points, upper + radius.max() + 0.001)
        q = np.repeat(np.arange(len(points)), list(map(len, idx)))
        i = np.concatenate(idx).astype(int)
        good = np.linalg.norm(points[q] - center[i], axis=1) <= upper[q] + radius[i] + 0.001
        q = q[good]
        tri = t[i[good]]
        edge = np.roll(tri, -1, axis=1) - tri
        u = points[q, None] - tri
        dot = lambda a, b: (a * b).sum(-1)
        norm = np.cross(edge[:, 0], edge[:, 1])
        nn = dot(norm, norm)
        inside = (nn > 1e-12) & (dot(np.cross(edge, u), norm[:, None]) >= 0).all(1)
        proj = dot(u[:, 0], norm) ** 2 / np.maximum(nn, 1e-12)
        line = u - edge * np.clip(dot(edge, u) / np.maximum(dot(edge, edge), 1e-12), 0, 1)[:, :, None]
        best = np.full(len(points), np.inf)
        np.minimum.at(best, q, np.where(inside, proj, dot(line, line).min(1)))
        return np.sqrt(best)
    return gap

def enrich(path, r, g, l):
    tags = review(r)
    if not tags:
        return
    a = json.loads((path.parent.parent / 'native-bodies.json').read_bytes())
    rows = []
    van = query(np.array([v['position'] for v in a['ringReference']]))
    fit = query(np.concatenate([geom(a[k]) for k in ['_top', '_dwn']]))
    for k in tags:
        col = int((r[k]['angle'] + 180) // 3)
        z = r[k]
        y = z['sourceY']
        span = z['span']
        theta = np.deg2rad(z['angle'])
        lo = y - span if k in ('pullback','reversal','continuousReversal') else y - span / 2
        hi = y if k in ('pullback','reversal','continuousReversal') else y + span / 2
        mask = (HEIGHT >= lo) & (HEIGHT <= hi) & (l[:, col] == z['sheet'])
        h = HEIGHT[mask]
        (src, dst, fy, side) = g[mask, col].T
        if len(h) < 2 or not np.any(h == y):
            continue

        def xyz(rad, height, sid):
            return np.c_[rad * np.sin(theta) + sid * np.cos(theta), height, -rad * np.cos(theta) + sid * np.sin(theta)]
        old = van(xyz(src, h, 0))
        new = fit(xyz(dst, fy, side))
        delta = new - old
        peak = lambda x: round(float(np.max(abs(x))), 2)
        rows.append(dict(model=r.get('model', ''), name=r.get('item', ''), metric=k, angle=z['angle'], sourceY=y, score=z['mm'], old_max=peak(old), new_max=peak(new), gap_change=peak(delta), gap_range_change=round(float(np.ptp(delta)), 2), minRise=round(float(np.min(np.diff(fy))), 3) if len(h) > 1 else 0.0, samples=len(h), coverage=len(h) == span // 5 + 1, trace=np.column_stack((h, old, new)).round(3).tolist()))
    for x in rows:
        r[x['metric']]['envelope'] = x

def curve(A):
    (a, b) = np.asarray(A).T

    def chord(x):
        return x - np.linspace(x[0], x[-1], len(x))
    (u, v) = (chord(a), chord(b))
    (m, n) = (np.max(abs(u)), np.max(abs(v)))
    dot = np.dot(u, v) / max(1e-08, np.linalg.norm(u) * np.linalg.norm(v))
    (i, j) = (np.argmax(abs(u)), np.argmax(abs(v)))
    return (round(m, 1), round(n, 1), round(dot, 2), abs(int(i) - int(j)) * 5, round(np.max(abs(v - u)), 1))

def curves(r, k):
    z = r[k]
    g = z['envelope']['trace']
    h = {p[0]: p[1:] for p in z['profile'] if p}
    return (curve([h[p[0]] for p in g]), curve([p[1:] for p in g]))

def retained(r, k):
    z = r[k]
    if not z['envelope']['coverage']:
        return False
    if k in ('pullback','reversal','continuousReversal') and z['vanillaReturn'] <= 0 < z['actualReturn']:
        return False
    for (old, new, similarity, offset, change) in curves(r, k):
        if max(old, new) <= 2 and change <= 1.5:
            continue
        if old < 1 or similarity < 0.9 or offset > max(5, z['span'] * 0.25) or (not 0.5 * old <= new <= 1.4 * old):
            return False
    return True

def body_context(row, key):
    """Classify a measured warning, keeping unmeasured and inverted profiles visible."""
    z = row[key]
    if key in ('reversal','continuousReversal'):
        return 'new inward turn' if z.get('hostConfirmed') else 'check panel assignment'
    e = z.get("envelope", {})
    if not e.get("coverage") or e.get("minRise", 1.) <= 0.:
        return "inspect"
    if key in ('pullback','reversal','continuousReversal') and z["vanillaReturn"] <= 0. < z["actualReturn"]:
        return "new inward turn"
    if key == "seatBulge":
        trace = np.asarray(e["trace"])
        mid = len(trace) // 2
        change = trace[:, 2] - trace[:, 1]
        loss = change[mid - 2:mid + 3].mean() - change[:4].mean()
        if loss >= 10.:
            return "lower panel losing clearance"
    if retained(row, key):
        return "existing bend"
    if key in ("bulge", "ripple"):
        cloth, gaps = curves(row, key)
        # Compare the two local trends. A smooth change of gap has a small
        # residual even when the new body has substantially different curvature.
        if (max(e["old_max"], e["new_max"]) <= 20. and e["gap_change"] <= 12.
                and gaps[-1] <= .40 * cloth[-1] and e.get("minRise", 0.) > 0.):
            return "body following"
    if key != "wave" and e["gap_change"] <= 5.:
        return "small clearance change"
    return "inspect"


def priorities(row):
    lower = {"body following", "small clearance change", "existing bend"}
    return [k for k in review(row) if body_context(row, k) not in lower]


def chart(metric):
    pts = metric['profile']
    values = [v for p in pts if p for v in p[1:]]
    lo,hi = min(values),max(values)
    scale = min(1.,250./max(1.,hi-lo))
    chunks = []
    for col,color in ((1,'#e8b16f'),(2,'#5ee2d6')):
        path = ''
        move = True
        for p in pts:
            if not p:
                move = True
                continue
            path += ('M' if move else 'L')+f'{18+(p[col]-lo)*scale:.2f},{185+(metric["sourceY"]-p[0])*scale:.2f} '
            move = False
        chunks.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
    return ('<svg width="285" height="370" viewBox="0 0 285 370">'
            '<path d="M5 185H280" stroke="#8194a5" stroke-dasharray="4 3"/>'
            +''.join(chunks)+'</svg>')


def report(rows,out):
    import csv,html
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    rows = sorted(rows,key=lambda r:(bool(priorities(r)),max((r.get(k,{}).get('mm',0.)/v for k,v in LIMITS.items()),default=0)),reverse=True)
    with (out/'shape.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['name','model','coverage','review','metric','score_mm','source_y_mm','angle_deg','sheet','confirmed_host','span_mm','vanilla_return_mm','fit_return_mm','context','priority'])
        for row in rows:
            for k in [q for q in LIMITS if q in row] or ['']:
                a=row.get(k,{})
                w.writerow([row['item'],row['model'],row['status'],k in review(row),k]+[a.get(v) for v in
                   ('mm','sourceY','angle','sheet','hostConfirmed','span','vanillaReturn','actualReturn')]+[body_context(row,k) if k in review(row) else '', k in priorities(row)])
    (out/'shape.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
    page = """<!doctype html><meta charset=utf-8><title>V4 shape review</title>
<style>body{background:#111c29;color:#e6ecf5;font:16px/1.5 system-ui;max-width:1160px;margin:3% auto;padding:2%}p{max-width:900px}a,h2{color:#5ee2d6}summary{cursor:pointer;padding:12px;border-top:1px solid #415262}section{display:flex;flex-wrap:wrap}article{padding:12px;background:#1e2d41;margin:6px;width:300px}small{color:#b6c6d7}strong{color:#ffbe73}</style>
<h1>V4 shape review</h1>
<p>Profiles follow the same points on the cloth. <strong>Vanilla</strong> and <b style="color:#5ee2d6">refit</b> are plotted against source height. Outward is right. The dashed line marks the reported height. Angles start at the back and increase toward positive X. Gaps in a curve indicate a different sheet or missing data.</p>
<p>These are review prompts. Fitted anatomy, intentional trim and openings can trigger them. A missing score is not a pass. The audit uses static candidate geometry before export and excludes shoes and gloves. Confirm the silhouette in game.</p>
<p><a href="shape.csv">Measurements</a> · <a href="shape.json">All profiles</a></p>"""
    page+=f'<h2>{sum(bool(review(r)) for r in rows)} raw warnings by garment · {sum(bool(priorities(r)) for r in rows)} priority garments across {len(rows)} samples</h2>'
    page+='<p>Priority rows come first. Existing bends and small changes in clearance are kept for comparison. Body following requires both surfaces within 20 mm and at most 40% of the cloth bend change remaining in the gap profile. A new inward turn always stays under review.</p>'
    page+='<p>Provisional thresholds · '+' · '.join(LABELS[k]+' '+str(v)+' mm' for k,v in LIMITS.items())+'</p>'
    for r in rows:
        tags = review(r)
        title = ' · '.join(LABELS[k]+' ('+body_context(r,k)+')' for k in tags) or r['status']
        page+=f'<details><summary>{html.escape(r["item"])} &nbsp; <small>{html.escape(r["model"])}</small> &nbsp; <strong>{html.escape(title)}</strong></summary><section>'
        for k in LIMITS:
            if k not in r:continue
            a=r[k]
            page+=f'<article>{LABELS[k]} · {a["mm"]} mm<br><small>Height {a["sourceY"]} mm · {a["angle"]}° · sheet {a["sheet"]}</small><br>'
            if k in ('pullback','reversal','continuousReversal'):
                page+=f'<small>Inward over {a["span"]} mm · {a["vanillaReturn"]} → {a["actualReturn"]} mm</small>'
            page+=chart(a)+'</article>'
        page+='</section>'
        if r.get('savedTurns'):
            page+='<p>Saved model, inward change over 40 mm at the rear</p>'
            for w in r['savedTurns']:
                page+=f'<p>{w["angle"]}° · vanilla {w["vanilla"]} mm · saved {w["saved"]} mm</p>'
        page+='</details>'
    (out/'shape.html').write_text(page,encoding='utf8')


# Recheck reported failures even when they were already on a prior review
# list. These are test fixtures, never exceptions in the resolver.
DRAPE_CONTROLS = {
    "c0201e0165_dwn--v1": "Antiquated Orison Skirt",
    "c0201e0832_dwn--v1": "Theogonic Longkilt of Healing",
    "c0201e6043_top--v1": "Ao Dai",
    "c0201e0694_top--v1": "Etoile Longcoat",
    "c0201e6264_top--v1": "Alternative Ruffled Dress",
}


def exported_cloth(snapshot):
    """Read actual LOD0 positions from a hash-checked writer snapshot in mm."""
    import hashlib
    header = json.loads(snapshot.read_bytes())
    raw = Path(header['sourcePath']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != header['sha256'].lower():
        raise ValueError('Saved model changed since readback')
    parts = []
    for m in header['levels'][0]['meshes']:
        if not m['indexCount'] or 'b0001' in m['material']:
            continue
        f = next(a for a in m['fields'] if a['usage'] == 0 and a['usageIndex'] == 0)
        dtype = np.dtype({2:'<f4',14:'<f2'}[f['type']])
        vertices = np.ndarray((m['vertexCount'],3),dtype,raw,f['offset'],(f['stride'],dtype.itemsize))
        ids = np.frombuffer(raw,'<u2',m['indexCount'],m['indexOffset']).reshape(-1,3)
        parts.append(vertices[ids].astype(float)*1000.)
    return np.concatenate(parts)


def saved_turns(source, saved, height, span, angles):
    """Fixed world-space witness. This complements source-address measurements."""
    distances = []
    ix = np.searchsorted(HEIGHT,[height-span,height])
    columns = np.searchsorted(ANGLE,angles)
    for cloth in (source,saved):
        # Only sample the specified vertical band.
        keep = (cloth[:,:,1].max(1)>=height-span)&(cloth[:,:,1].min(1)<=height)
        cells = cloth[keep]
        g,_ = profiles(cells,cells,np.zeros(len(cells),int))
        radius = g[ix[0]:ix[1]+1,columns,0]
        if not np.isfinite(radius).all() or np.any(abs(np.diff(radius,axis=0))>12.):
            raise ValueError('Missing or discontinuous export witness')
        distances.append(radius[-1]-radius[0])
    return [dict(angle=a,vanilla=round(float(v),3),saved=round(float(s),3))
            for a,v,s in zip(angles,*distances)]


def export_check(path):
    source = exported_cloth(path.parent.parent/'incoming/snapshot.json')
    snapshots = list(path.parents[3].glob('*.mdl.meta/snapshot.json'))
    if len(snapshots)!=1:
        raise ValueError('Expected one saved garment snapshot')
    return saved_turns(source,exported_cloth(snapshots[0]),910,40,[-33,33])


def release_review(rows, controls=DRAPE_CONTROLS):
    """Keep coverage failures and absolute silhouette issues separate from deltas."""
    measured = {r['model'] for r in rows if r.get('status') == 'measured' and r.get('hanging')}
    missing = {k: v for k, v in controls.items() if k not in measured}
    unresolved = {}
    for row in rows:
        if row.get('status') != 'measured' or 'contextError' in row or 'error' in row:
            unresolved[row['model']] = ['incomplete measurement']
        elif 'reversal' in review(row):
            unresolved[row['model']] = [body_context(row, 'reversal')]
        if row.get('incompleteAudit'):
            unresolved.setdefault(row['model'], []).append('incomplete benchmark audit')
        if row['model'] == 'c0201e0165_dwn--v1':
            witness = row.get('savedTurns', [])
            if len(witness)!=2 or any(w['vanilla']>=0. or w['saved']>2. for w in witness):
                unresolved.setdefault(row['model'], []).append('verify exported rear profile')
    return dict(missing=missing, unresolved=unresolved)


def audit_batch(root,out,additional=()):
    """Scan a benchmark directory after the timed fit. Reuse completed rows."""
    previous=Path(out)/'shape.json'
    import hashlib
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache={r['model']:r for r in json.loads(previous.read_bytes())} if previous.exists() else {}
    rows=[]
    jobs = []
    for directory in (root, *additional):
        folder = Path(directory)/'jobs'
        if not folder.is_dir():
            raise FileNotFoundError(f'Expected a jobs directory at {folder}')
        jobs.extend(folder.glob('*/result.json'))
    for f in sorted(jobs):
        item=json.loads(f.read_bytes())
        if item['model'][11:14] not in ('top','dwn'):
            continue
        row=dict(item=item['name'],model=item['model'])
        if item['state']!='saved':
            rows.append(dict(row,status='not measured',error=item['state']))
            continue
        try:
            path=next(f.parent.glob('runtime-refit-jobs/*/output/case'))
            body_file=path.parent.parent/'native-bodies.json'
            version_key = version + str(body_file.stat().st_mtime_ns if body_file.exists() else 0)
            inputs = ('candidate.npz','features.json','v4-candidate.json',
                      'v4-working/reconstruction/normal-map-reference.npz')
            stamp = version_key+'-'+str(path.resolve())+'-'+'-'.join(
                str((path/name).stat().st_mtime_ns) for name in inputs)
            prior=cache.get(item['model'],{})
            if prior.get('stamp')==stamp and 'error' not in prior:
                row=dict(prior)
                row.pop('incompleteAudit',None)
            else:
                row.update(stamp=stamp,**audit(path))
            if item['model'] == 'c0201e0165_dwn--v1':
                row['savedTurns'] = export_check(path)
        except Exception as exc:
            row.update(status='not measured',error=str(exc))
        if item.get('motion') != 'complete' or item.get('seam_error') or item.get('shape_error'):
            row['incompleteAudit'] = True
        rows.append(row)
    out=Path(out)
    report(rows,out)
    (out/'drape-review.json').write_text(json.dumps(release_review(rows), indent=2), encoding='utf8')
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='Run directory containing jobs/')
    parser.add_argument('out',type=Path,help='Destination for the shape review')
    parser.add_argument('--release',action='store_true',help='Require the drape controls and no outstanding reversals')
    parser.add_argument('--also',action='append',default=[],type=Path,
                        help='Another batch from the same candidate, for example the permanent controls')
    args=parser.parse_args()
    results=audit_batch(args.root,args.out,args.also)
    print(len(results),'samples,',sum(bool(review(r)) for r in results),'for review,',
          sum('error' in r for r in results),'audit errors')
    if args.release and any(release_review(results).values()):
        raise SystemExit('Drape review required. See drape-review.json')
