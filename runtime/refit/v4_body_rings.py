"""V4 clearance rings for the runtime's shared vanilla and selected AF body atlas."""
import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from compare_af_bases import point_triangle


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class TorsoSections:
    """Central, star-shaped part of a horizontal section, viewed from an interior axis."""

    def __init__(self, position, triangles, angles, center):
        self.faces = position[triangles]
        self.low = self.faces[:, :, 1].min(axis=1)
        self.high = self.faces[:, :, 1].max(axis=1)
        self.directions = np.column_stack((np.cos(angles), np.sin(angles)))
        self.center = np.asarray(center)

    def sample(self, height):
        ids = np.flatnonzero((self.low <= height) & (height < self.high))
        faces = self.faces[ids]
        heights = faces[:, :, 1] - height
        face_ids, edge_start = np.where((heights > 0) != (np.roll(heights, -1, axis=1) > 0))
        edge_end = (edge_start + 1) % 3
        start_y = heights[face_ids, edge_start]
        fraction = -start_y / (heights[face_ids, edge_end] - start_y)
        weights = np.zeros((len(face_ids), 3))
        index = np.arange(len(face_ids))
        weights[index, edge_start] = 1 - fraction
        weights[index, edge_end] = fraction
        weights = weights.reshape(-1, 2, 3)
        points = weights @ faces
        start = points[:, 0, :][:, [0, 2]] - self.center
        segment = points[:, 1, :][:, [0, 2]] - self.center - start

        ray = self.directions[:, None, :]
        denominator = cross2(ray, segment)
        with np.errstate(divide="ignore", invalid="ignore"):
            radius = cross2(start, segment) / denominator
            along = cross2(start, ray) / denominator
        hit = (np.abs(denominator) > 1e-10) & (radius > 1e-6)
        hit &= (along >= -1e-9) & (along <= 1 + 1e-9)
        intersections = np.where(hit, radius, np.inf)
        if not intersections.shape[1]:
            raise ValueError(f"No body section at Y={height:g}")
        first = intersections.argmin(axis=1)
        rows = np.arange(len(first))
        radii = intersections[rows, first]
        if not np.isfinite(radii).all():
            raise ValueError(f"Open torso section or invalid interior axis at Y={height:g}")
        # Adjacent triangles can report the same hit. Count geometrically distinct ones.
        sorted_hits = np.sort(intersections, axis=1)
        with np.errstate(invalid="ignore"):
            crossing_count = 1 + (np.isfinite(sorted_hits[:, 1:]) &
                                  (np.diff(sorted_hits, axis=1) > 1e-5)).sum(axis=1)
        # Keep parity as evidence. Distant branches, tangent rays and render seams
        # can affect the total count without invalidating the first torso hit.
        u = np.clip(along[rows, first], 0, 1)[:, None]
        bary = (1 - u) * weights[first, 0] + u * weights[first, 1]
        return radii, ids[first], bary, crossing_count


def cosine_fade(t):
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def branch_specs():
    # Section intervals are in the shared vanilla body atlas coordinate system.
    torso = np.r_[np.arange(905.25, 1160.25, 10), np.arange(1160.25, 1280.26, 5)]
    yield "torso", [0, 1, 2], np.ones(3), torso, lambda p: np.ones(len(p), bool), (0, 0)
    yield "shoulders-neck", [0, 1, 2], np.ones(3), np.arange(1310.25, 1430.26, 10), (
        lambda p: np.abs(p[:, 0]) < 170), None
    for side, sign in (("left", -1), ("right", 1)):
        yield f"{side}-arm", [1, 0, 2], np.array([1, sign, 1]), np.arange(175.25, 466, 10), (
            lambda p: p[:, 0] > 980), None
        yield f"{side}-leg", [0, 1, 2], np.array([sign, 1, 1]), np.arange(155.25, 836, 10), (
            lambda p: p[:, 0] > 0), None


def section_center(triangles, height):
    start = triangles.reshape(-1, 3)
    end = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    cross = (start[:, 1] > height) != (end[:, 1] > height)
    start, end = start[cross], end[cross]
    if not len(start):
        raise ValueError("no slice edges")
    t = (height - start[:, 1]) / (end[:, 1] - start[:, 1])
    xz = (start + t[:, None] * (end - start))[:, [0, 2]]
    return (xz.min(axis=0) + xz.max(axis=0)) / 2


def build_body_guides(source, target, faces):
    angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
    rings, pairs, face_ids, barycentrics, branches = [], [], [], [], []
    ledger = {}
    for branch, order, sign, heights, select, fixed_center in branch_specs():
        local = source[:, order] * sign
        indices = np.flatnonzero(select(local)[faces].all(axis=1))
        section = TorsoSections(local, faces[indices], angles, (0, 0))
        kept, skipped = [], {}
        for height in heights:
            try:
                cut = (section.low <= height) & (height < section.high)
                section.center = (section_center(section.faces[cut], height) if fixed_center is None
                                  else np.asarray(fixed_center))
                _, ids, bary, _ = section.sample(height)
                ids = indices[ids]
            except ValueError as error:
                skipped[str(height)] = str(error)
                continue
            kept.append(float(height))
            rings.append(np.einsum("ij,ijk->ik", bary, source[faces[ids]]))
            pairs.append(np.einsum("ij,ijk->ik", bary, target[faces[ids]]))
            face_ids.append(ids)
            barycentrics.append(bary)
            branches.append(branch)
        if len(kept) < 4:
            raise ValueError(f"Insufficient closed guides for {branch}: {kept}")
        ledger[branch] = {"rings": len(kept), "first_mm": kept[0], "last_mm": kept[-1],
                          "skipped": skipped}
    return dict(source=np.array(rings), target=np.array(pairs), source_face=np.array(face_ids),
                source_barycentric=np.array(barycentrics), branch=np.array(branches)), ledger


def add_shoulder_rings(guides, source, target, faces, degrees):
    """Stagger closed shoulder sections perpendicular to an outward-downward axis."""
    pitch = np.deg2rad(degrees)
    angles = np.linspace(0, 2*np.pi, guides["source"].shape[1], endpoint=False)
    additions = {key: [] for key in guides}
    ledger = {}
    for side, sign in (("left", -1), ("right", 1)):
        name = f"{side}-angled-shoulder"
        # The mirrored frame origins are in the shared vanilla body atlas.
        origin = np.array([sign*145, 1325, -20])
        frame = np.array([[sign*np.sin(pitch), np.cos(pitch), 0],
                          [sign*np.cos(pitch), -np.sin(pitch), 0], [0, 0, 1]])
        sections = TorsoSections((source-origin) @ frame.T, faces, angles, (0, 0))
        accepted, rejected = [], {}
        for station in np.arange(-25, 46, 5) + .25:
            try:
                radius, ids, bary, _ = sections.sample(station)
                if radius.max() > 75 or np.abs(radius-np.roll(radius, 1)).max() > 15:
                    raise ValueError("section extends beyond the shoulder into another body branch")
            except ValueError as error:
                rejected[str(station)] = str(error)
                continue
            accepted.append(float(station))
            additions["source"].append(np.einsum("ij,ijk->ik", bary, source[faces[ids]]))
            additions["target"].append(np.einsum("ij,ijk->ik", bary, target[faces[ids]]))
            additions["source_face"].append(ids)
            additions["source_barycentric"].append(bary)
            additions["branch"].append(name)
        if not accepted:
            raise ValueError(f"No closed angled rings on {side} shoulder at {degrees:g} degrees")
        ledger[name] = {"rings": len(accepted), "pitch_below_horizontal_degrees": degrees,
                        "axis_origin_mm": origin.tolist(), "accepted_axis_offsets_mm": accepted,
                        "skipped": rejected}
    merged = {key: np.concatenate((value, np.asarray(additions[key])))
              for key, value in guides.items()}
    return merged, ledger


def smooth_closed_rings(target, window):
    """Locally average the target XYZ curves, wrapping across the ring seam."""
    if not 5 <= window <= target.shape[1] or window % 2 == 0:
        raise ValueError("Ring smoothing needs an odd window of at least 5 samples within one ring")
    # A local quadratic retains broad curvature better than a box average,
    # which pulls the entire ring inward.
    return savgol_filter(target, window, polyorder=2, axis=1, mode="wrap")


def project_ring_samples(samples, start_face, target, faces):
    """Project each sample by walking its local patch of the target surface."""
    triangles = target[faces]
    # Match coincident render vertices so the walk can cross texture seams.
    _, aliases = np.unique(target.round(4), axis=0, return_inverse=True)
    incidence = sparse.csr_matrix((np.ones(faces.size, dtype=bool),
        (np.repeat(np.arange(len(faces)), 3), aliases[faces].ravel())))
    neighbors = (incidence @ incidence.T).tocsr()
    points = samples.reshape(-1, 3)
    hit = start_face.ravel().copy()
    distance, bary = point_triangle(points, triangles[hit])
    active = np.arange(len(hit))
    while len(active):
        first = neighbors.indptr[hit[active]]
        count = neighbors.indptr[hit[active]+1] - first
        left = np.r_[0, np.cumsum(count[:-1])]
        rows = np.repeat(active, count)
        index = np.repeat(first-left, count) + np.arange(len(rows))
        candidates = neighbors.indices[index]
        trial, weights = point_triangle(points[rows], triangles[candidates])
        best = np.minimum.reduceat(trial, left)
        improve = best < distance[active] - 1e-8
        active = active[improve]
        # If several incident triangles share an edge, either hit replays
        # the same surface point. Pick the first for a deterministic walk.
        chosen = np.flatnonzero(trial == np.repeat(best, count))
        first_best = chosen[np.r_[True, np.diff(rows[chosen]) != 0]][improve]
        hit[active] = candidates[first_best]
        distance[active] = trial[first_best]
        bary[active] = weights[first_best]
    return np.einsum("ij,ijk->ik", bary, triangles[hit]).reshape(samples.shape)


def predict(positions, guides, handoff_mm=0., handoff_axes="lateral"):
    """Blend neighboring body branches into one spatial displacement field."""
    samples = guides["source"].reshape(-1, 3)
    delta = (guides["target"] - guides["source"]).reshape(-1, 3)
    tree = cKDTree(samples)
    ring_branches = guides.get("branch")
    if handoff_mm > 0:
        upper = ("torso", "shoulders-neck", "left-angled-shoulder", "right-angled-shoulder",
                 "left-arm", "right-arm")
        torso_top = float(guides["source"][ring_branches == "torso", :, 1].max())
        neck_start = float(guides["source"][ring_branches == "shoulders-neck", :, 1].min())
        split = np.repeat(ring_branches, guides["source"].shape[1])
        branches = []
        for name in upper:
            use = split == name
            if name == "torso":
                # The inclined chest sections are additional torso samples,
                # rather than another branch to hand off to.
                use |= np.isin(split,["upper-breast","lower-breast"])
            if use.any():
                branches.append((cKDTree(samples[use]),delta[use]))
    output = np.empty_like(positions)
    nearest = np.empty(len(positions))
    for start in range(0, len(positions), 4096):
        stop = min(start + 4096, len(positions))
        p = positions[start:stop]
        distance, indices = tree.query(p, k=128, workers=4)
        # A zero-weight last neighbor keeps interpolation continuous as neighbors exchange.
        bandwidth = np.maximum(42., distance[:, -1])
        radius = distance / bandwidth[:, None]
        weights = (1 - radius)**4 * (1 + 4*radius)
        weights /= weights.sum(axis=1, keepdims=True)
        motion = np.einsum("nk,nki->ni", weights, delta[indices])
        if handoff_mm > 0:
            # Restrict the change to the upper body junction, where the torso's
            # last ring and the neck's first ring leave an interval to bridge.
            taper = ((1-cosine_fade((p[:,1]-torso_top+24)/42)) *
                     cosine_fade((p[:,1]-neck_start-4)/45) *
                     cosine_fade((np.abs(p[:,0])-165)/90))
            use = taper > 0
            if use.any():
                smooth = np.zeros((use.sum(),3))
                mass = np.zeros(use.sum())
                for branch_tree, offsets in branches:
                    d,j = branch_tree.query(p[use],k=64,workers=4)
                    # Use an independent local estimate for each branch and a
                    # wider envelope for its contribution to the transition.
                    local = np.exp(-.5*((d**2-d[:,:1]**2)/18.**2))
                    estimate = np.einsum("ij,ijk->ik",local,offsets[j])/local.sum(1)[:,None]
                    # Averaging support over a fixed sample count reduces the
                    # nearest-sample jump without favoring dense chest rings.
                    weight = np.exp(-.5*(np.mean(d[:,:16]**2,axis=1)/handoff_mm**2))
                    smooth += weight[:,None]*estimate
                    mass += weight
                smooth /= mass[:,None]
                dims = 1 if handoff_axes == "lateral" else 3
                motion[use,:dims] += taper[use,None]*(smooth[:,:dims]-motion[use,:dims])
        output[start:stop] = p + motion
        nearest[start:stop] = distance[:, 0]
    return output, nearest


def transition(value, start, end):
    u = np.clip((value-start)/(end-start),0,1)
    return u*u*(3-2*u)


def normal_frame(normal):
    axis = normal/np.linalg.norm(normal)
    depth = np.array([0.,0.,1.])
    depth -= (depth@axis)*axis
    depth /= np.linalg.norm(depth)
    return np.array([np.cross(axis,depth),axis,depth])


def sample_ring(center, normal, source, target, faces, angles, max_radius, max_step):
    frame = normal_frame(normal)
    section = TorsoSections((source-center)@frame.T,faces,angles,(0,0))
    radius, ids, bary, _ = section.sample(0.)
    if radius.max() > max_radius or np.abs(radius-np.roll(radius,1)).max() > max_step:
        raise ValueError("ring reaches another branch or crosses the open end")
    src = np.einsum("ij,ijk->ik",bary,source[faces[ids]])
    dest = np.einsum("ij,ijk->ik",bary,target[faces[ids]])
    return src,dest,ids,bary,frame[1]


def arm_centers(guides, side, sign):
    centers = guides["source"][guides["branch"]==side+"-arm"].mean(1)
    x = sign*centers[:,0]
    # Fit a continuous limb centreline from the original body sections.
    y = np.polynomial.Polynomial.fit(x,centers[:,1],3)
    z = np.polynomial.Polynomial.fit(x,centers[:,2],3)
    proximal = guides["source"][guides["branch"]==side+"-angled-shoulder"].mean(1)
    shoulder_y = np.polynomial.Polynomial.fit(sign*proximal[:,0],proximal[:,1],2)
    shoulder_z = np.polynomial.Polynomial.fit(sign*proximal[:,0],proximal[:,2],1)
    for s in np.r_[np.arange(125.25,183,5),np.arange(185.25,464,7.5)]:
        blend = transition(s,134,185)
        center = np.array([sign*s,(1-blend)*shoulder_y(s)+blend*y(s),
                           (1-blend)*shoulder_z(s)+blend*z(s)])
        axis = np.array([sign,(1-blend)*-np.tan(np.deg2rad(10))+blend*y.deriv()(s),
                         blend*z.deriv()(s)])
        name = side+("-angled-shoulder" if s<183 else "-arm")
        yield name,float(s),center,axis,85.,18.


def crotch_crease(guides, source, faces):
    """Lowest centre-plane section between the leg ends and the pelvic ring stack."""
    segment = source[faces]
    start = segment.reshape(-1,3)
    end = np.roll(segment,-1,axis=1).reshape(-1,3)
    cross = (start[:,0]>0) != (end[:,0]>0)
    start,end = start[cross],end[cross]
    point = start - (start[:,0]/(end[:,0]-start[:,0]))[:,None]*(end-start)
    upper_leg = guides["source"][guides["branch"]=="right-leg",:,1].max()
    lower_torso = guides["source"][guides["branch"]=="torso",:,1].min()
    window = point[(point[:,1]>upper_leg-10)&(point[:,1]<lower_torso+25)]
    if not len(window):
        raise ValueError("No centre-plane evidence for the crotch crease")
    return window[np.argmin(window[:,1])]


def hip_centers(guides, side, sign, crease):
    leg = guides["source"][guides["branch"]==side+"-leg"].mean(1)
    x,y,z = leg[-1]
    heights = np.arange(y+5,916,5)
    for height in heights:
        mix = transition(height,y,911.)
        center = np.array([x+sign*8*mix,height,z-11*mix])
        # The centre-plane intercept rises to just below the actual crease,
        # so the last closed ring reaches its near side without joining the legs.
        medial_height = np.interp(height,[y,heights[-1]],[y,crease[1]-.9])
        angle = np.arctan2(height-medial_height, abs(center[0]))
        normal = np.array([-sign*np.sin(angle),np.cos(angle),0.])
        yield side+"-hip-transition",float(height),center,normal,128.,24.


def orient_rings(guides, ledger, source, target, faces, mode):
    angles = np.linspace(0,2*np.pi,guides["source"].shape[1],endpoint=False)
    replace_arms = mode in ("arms","both")
    add_hips = mode in ("hips","both")
    crease = crotch_crease(guides,source,faces) if add_hips else None
    keep = np.array([not(replace_arms and (name.endswith("-arm") or name.endswith("-angled-shoulder")))
                     for name in guides["branch"]])
    result = {key:list(value[keep]) for key,value in guides.items()}
    normals = [np.full(3,np.nan) for _ in result["branch"]]
    records = {}
    previous = {}
    for side,sign in (("left",-1.),("right",1.)):
        stations = list(arm_centers(guides,side,sign)) if replace_arms else []
        if add_hips:
            stations.extend(hip_centers(guides,side,sign,crease))
        for name,s,center,axis,radius,step in stations:
            entry = records.setdefault(name,{"accepted_axis_stations_mm":[],"skipped":{},"axes":[]})
            try:
                p,q,f,b,n = sample_ring(center,axis,source,target,faces,angles,radius,step)
                if name.endswith("hip-transition") and np.min(sign*p[:,0]) < 0.25:
                    raise ValueError("crosses the centre plane instead of closing on one thigh")
                if name in previous:
                    prior, old_axis = previous[name]
                    spacing = min(float(((p-prior.mean(0))@old_axis).min()),
                                  float((-((prior-p.mean(0))@n)).min()))
                    if spacing <= 0.:
                        raise ValueError("crosses the previous ring plane")
                    entry["minimum_plane_separation_mm"] = min(
                        spacing,entry.get("minimum_plane_separation_mm",float("inf")))
            except ValueError as error:
                entry["skipped"][f"{s:g}"] = str(error)
                continue
            for key,value in zip(("source","target","source_face","source_barycentric","branch"),
                                 (p,q,f,b,name)):
                result[key].append(value)
            normals.append(n)
            previous[name] = (p,n)
            entry["accepted_axis_stations_mm"].append(s)
            entry["axes"].append(n.tolist())
            if name.endswith("hip-transition"):
                entry["crotch_crease_source_mm"] = crease.tolist()
                entry.setdefault("inner_rim_source_mm",[]).append(p[np.argmin(sign*p[:,0])].tolist())
    for name,entry in records.items():
        count = len(entry["axes"])
        if not count:
            raise ValueError(f"No admissible oriented rings for {name}")
        entry["rings"] = count
    result = {key:np.asarray(value) for key,value in result.items()}
    result["oriented_axis"] = np.asarray(normals)
    return result,{**ledger,**records}


def add_upper_breast_rings(guides, ledger, source, target, faces, degrees):
    """Trace tilted torso sections, with the sign choosing upper or lower coverage."""
    tilt = np.deg2rad(degrees)
    lower = degrees < 0
    name = "lower-breast" if lower else "upper-breast"
    normal = np.array([0.,np.cos(tilt),-np.sin(tilt)])
    angles = np.linspace(0,2*np.pi,guides["source"].shape[1],endpoint=False)
    additions = {key:[] for key in guides}
    accepted, rejected, spans = [], {}, []
    schedule = np.arange(1215.25,1274,5) if lower else np.arange(1225.25,1296,5)
    for height in schedule:
        center = np.array([0.,height,0.])
        try:
            p,q,f,b,n = sample_ring(center,normal,source,target,faces,angles,160.,24.)
            if np.max(np.abs(p[:,0])) > 145.:
                raise ValueError("the section enters an arm branch")
            if lower and not 1168 <= p[p[:,2].argmax(),1] <= 1227:
                raise ValueError("front edge is outside the lower breast slope")
        except ValueError as error:
            rejected[f"{height:g}"] = str(error)
            continue
        accepted.append(float(height))
        side = np.abs(p[:,0])>np.quantile(np.abs(p[:,0]),.9)
        spans.append({"rear_mm":float(p[p[:,2].argmin(),1]),"front_mm":float(p[p[:,2].argmax(),1]),
                      "side_max_mm":float(p[side,1].max())})
        for key,value in (("source",p),("target",q),("source_face",f),
                          ("source_barycentric",b),("branch",name)):
            additions[key].append(value)
        if "oriented_axis" in additions:
            additions["oriented_axis"].append(n)
    if not accepted:
        raise ValueError(f"No closed {name} rings at {degrees:g} degrees")
    merged = {key:np.concatenate((value,np.asarray(additions[key]))) for key,value in guides.items()}
    record = dict(rings=len(accepted),pitch_from_horizontal_degrees=degrees,
                  center_height_mm=accepted,heights=spans,skipped=rejected)
    return merged,{**ledger,name:record}


def build_rings(atlas):
    """Build the clearance field for this request's selected body."""
    source = atlas["mappedPosition"]
    target = atlas["targetPosition"]
    faces = atlas["bodyTriangles"]
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Source and target ring surfaces must correspond")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Ring surfaces must have finite positions")
    guides, ledger = build_body_guides(source, target, faces)
    guides, shoulders = add_shoulder_rings(guides, source, target, faces, 10)
    ledger.update(shoulders)
    guides, ledger = orient_rings(guides, ledger, source, target, faces, "both")
    for pitch in (32, -18):
        guides, ledger = add_upper_breast_rings(guides, ledger, source, target, faces, pitch)
    samples = smooth_closed_rings(guides["target"], 7)
    guides["target"] = project_ring_samples(samples, guides["source_face"], target, faces)
    return guides
