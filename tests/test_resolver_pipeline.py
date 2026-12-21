"""Geometry regressions from the runtime failure corpus, using synthetic meshes."""
import unittest
from unittest.mock import patch

import numpy as np

from garment_topology import physical_corner_normals
from reconstruction_layers import retain_source_contacts
from uv_clearance import CoverageSurface


class PipelineTests(unittest.TestCase):
    def test_lining_buffer_leaves_pins_and_body_clearance_intact(self):
        from v4_movement_export import lining_buffer
        tri = np.array([[0,1,2],[3,5,4]])
        p = np.array([[0.,0.,0.],[10.,0.,0.],[0.,10.,0.]])
        ids = np.arange(3,6)
        keep = np.arange(6)==3
        def trial(offset,body):
            x = np.vstack([p,p+[0.,0.,offset]])
            return lining_buffer(x,tri,ids,tri[:1],np.full(3,abs(offset)),
                                 np.zeros(3,int),np.eye(3),keep,p+[0.,0.,body],tri[:1])
        with patch('v4_movement_export.selfpairs',return_value=set()):
            y = trial(-.02,-3.)
            np.testing.assert_allclose(y[ids,2],[-.02,-.85,-.85])
            self.assertIsNone(trial(-.02,-1.))
            self.assertIsNone(trial(.02,-3.))
            self.assertIsNone(trial(-1.,-3.))
        with patch('v4_movement_export.selfpairs',side_effect=[set()]+[{(0,1)}]*5):
            self.assertIsNone(trial(-.02,-3.))

    def test_close_layer_uses_host_displacement_without_moving_skin(self):
        from garment_pipeline import follow_close_layers
        base = np.array([[0.,0.,0.],[10.,0.,0.],[0.,10.,0.]])
        flat = np.vstack([base,base+[0,0,1],base+[0,0,-4]])
        x = flat.copy()
        x[:3,2] += 2
        mesh = dict(triangles=np.arange(9).reshape(3,3), position=x,
                    sourceFace=np.arange(3), boundarySpacingVertex=[])
        skin = np.array([False,False,True])
        hits = np.tile([[0,1]],(3,1))
        with patch('gap_trial.detect',side_effect=[hits,[]]):
            result = follow_close_layers(mesh,flat,skin,np.arange(3),{})
        np.testing.assert_allclose(result[3:6,2],3.)
        np.testing.assert_array_equal(result[6:],flat[6:])
        with patch('gap_trial.detect',return_value=hits):
            self.assertIs(follow_close_layers(mesh,flat,skin,np.arange(3),{}),x)
        mesh['boundarySpacingVertex'] = [[3,6]]
        self.assertIs(follow_close_layers(mesh,flat,skin,np.arange(3),{}),x)

    def test_hanging_guide_preserves_distant_and_low_clearance_points(self):
        from types import SimpleNamespace
        from v4_ring_fit import hanging_guide
        x = np.array([[10.,0.,0.],[10.,200.,0.],[10.,100.,0.],
                      [11.,100.,0.],[200.,100.,0.]])
        guide = x+[10.,0.,0.]
        tri = np.array([[0,1,2]])
        pair = SimpleNamespace(driver_triangles=tri,active_faces=np.array([0]))
        mesh = dict(triangles=tri,flatPosition=x)
        analysis = dict(zones=[dict(support=dict(points=x))])
        with patch('v4_shared_drape.hanging_zones',return_value=([0],[])), \
             patch('v4_shared_drape.infer_transition',return_value=(200.,40.,[])), \
             patch('v4_ring_fit.contact_surface'), \
             patch('v4_ring_fit.signed_samples',return_value=np.array([12.,2.])):
            y = hanging_guide(x,guide,pair,mesh,np.array([0]),analysis,{},[dict(host_zones=[0])],dict(vanilla=None))
        np.testing.assert_array_equal(y[[0,1,3,4]],guide[[0,1,3,4]])
        self.assertLess(y[2,0],guide[2,0])

    def test_opposite_fans_keep_opposite_shading(self):
        p = np.eye(3)
        t = np.array([[0, 1, 2], [2, 1, 0]])
        normals = physical_corner_normals(p, t, [])
        np.testing.assert_allclose(normals[0], -normals[1])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1)

    def test_native_gap_retracts_only_conflicting_generated_curvature(self):
        p = np.array([[0.,0,0], [5,0,0], [0,5,0]])
        flat = np.vstack([p, p+[0,0,1], p+[15,0,0]])
        t = np.arange(9).reshape(3,3)
        candidate = flat.copy()
        candidate[3,2] -= .4
        candidate[6,2] += .25
        bary = np.array([[1.,0,0]])
        w = dict(skinFace=np.array([0]),clothFace=np.array([1]),
                 skinBary=bary,clothBary=bary,normal=np.array([[0.,0,1]]),
                 sourceGapMm=np.array([1.]))
        result, count = retain_source_contacts(flat,t,candidate,None,w,.0001)
        self.assertEqual(count,1)  # Only the displaced corner actually moved.
        np.testing.assert_array_equal(result[:6],flat[:6])
        np.testing.assert_array_equal(result[6:],candidate[6:])
        w['sourceGapMm'][0] = 2.
        with self.assertRaises(ValueError):
            retain_source_contacts(flat,t,candidate,None,w,.0001)

    def test_spacing_preserves_the_authored_offset(self):
        flat = np.vstack([np.eye(3), np.eye(3)+[0,0,1]])
        t = np.arange(6).reshape(2,3)
        candidate = flat.copy()
        candidate[0,2] += .3
        spacing = dict(vertices=np.array([[0,1,3,4]]),
                       weights=np.array([[1.,0,-1,0]]),offset=np.array([[0.,0,-1]]))
        result, _ = retain_source_contacts(flat,t,candidate,spacing,None,.0001)
        np.testing.assert_array_equal(result,flat)

    def test_reordered_stock_probes_only_query_changed_points(self):
        tri = np.array([[[0.,0,0],[5,0,0],[0,5,0]]])
        body = CoverageSurface(tri,tri[:,:,:2],[],[])
        p = np.tile([1.,1.,-1.],(1024,1))
        p[:,2] -= np.arange(len(p))*.0001
        body.classify(p)
        changed = p[::-1].copy()
        changed[5,2] = 1.
        with patch.object(body,'_sample',wraps=body._sample) as sample:
            actual = body.classify(changed,True)
            self.assertEqual(len(sample.call_args[0][0]),1)
        other = CoverageSurface(tri,tri[:,:,:2],[],[])
        expected = other.classify(changed,True)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(body.review,other.review)

    def test_radius_buckets_preserve_order_reversed_sheets_and_shared_edges(self):
        from mesh_crossings import crossing_pairs, paired_intersections
        tri = np.array([[[0.,0,0],[1,0,0],[0,1,0]],
                        [[.2,.2,-1],[.2,.2,1],[.3,.4,1]],
                        [[.2,.2,0],[.3,.2,0],[.2,.3,0]],
                        [[-100.,-100,0],[100,-100,0],[0,100,0]]])
        a,b=np.indices((len(tri),len(tri))).reshape(2,-1)
        hit=paired_intersections(tri[a],tri[b])
        np.testing.assert_array_equal(crossing_pairs(tri,tri),np.c_[a[hit],b[hit]])
        faces=np.arange(12).reshape(-1,3)
        faces[1,0]=faces[0,0]
        mask=hit&(a<b)&~np.any(faces[a,:,None]==faces[b,None,:],axis=(1,2))
        np.testing.assert_array_equal(crossing_pairs(tri,tri,faces),np.c_[a[mask],b[mask]])

    def test_shared_vertices_hide_a_remote_extension(self):
        from v4_ring_fit import supported_bindings
        flat = np.array([[0.,0,0],[150.,0,0],[0,150.,0],[50.,50.,150.]])
        mesh = dict(flatPosition=flat, triangles=np.array([[0,1,2],[0,1,3]]))
        labels = np.array([1,2])
        groups = [dict(host_zones=[1], follower_zones=[2])]
        self.assertEqual(supported_bindings(mesh, labels, groups), [])
        # The nearest corner is far away but the host face is close.
        flat[3,2] = 2.
        self.assertEqual(supported_bindings(mesh, labels, groups), groups)

    def test_coincident_backface_does_not_drive_remote_flap(self):
        from v4_ring_fit import supported_bindings
        flat = np.array([[0.,0,0],[10,0,0],[0,10,0],
                         [1,1,2],[2,1,2],[1,2,2],[3,3,70]])
        mesh = dict(flatPosition=flat, triangles=np.array([[0,1,2],[3,4,5],[4,5,6]]))
        groups = [dict(host_zones=[1], follower_zones=[2])]
        labels = np.array([1,2,2])
        self.assertEqual(supported_bindings(mesh, labels, groups), groups)
        flat[3:6,2] = 0.
        self.assertEqual(supported_bindings(mesh, labels, groups), [])

    def test_coincident_majority_cannot_hide_small_distant_flap(self):
        from v4_ring_fit import supported_bindings
        host = np.array([[0.,0,0],[100.,0,0],[0,100.,0]])
        free = np.array([[float(i+1),1.,0.] for i in range(24)])
        free[-5:,2] = 2.
        free[-1,2] = 160.
        vertices = np.vstack([host,free])
        faces = np.array([[0,1,2]] + [[0,i,i+1] for i in range(3,26)])
        mesh = dict(flatPosition=vertices, triangles=faces)
        groups = [dict(host_zones=[1], follower_zones=[2])]
        labels = np.r_[1,np.full(len(faces)-1,2)]
        self.assertEqual(supported_bindings(mesh, labels, groups), [])
        vertices[-1,2] = 3.
        self.assertEqual(supported_bindings(mesh, labels, groups), groups)

    def test_routed_attachment_leaves_unrouted_child_bound(self):
        from v4_attachments import ordinary_bindings
        points = np.array([[0.,0,0],[5.,0,0],[0,5.,0]])
        pos = np.vstack([points,points + [0.,0,1],points + [0.,0,2]])
        topo = dict(position=pos,flat=pos,triangles=np.arange(9).reshape(-1,3),
                    sourceFace=np.arange(3))
        zones = np.arange(3)
        analysis = dict(zones=[dict(id=0),dict(id=1,carrier=dict(zone=0)),
                               dict(id=2,carrier=dict(zone=0))])
        _, attached = ordinary_bindings(topo,zones,analysis,[],[0],routed=[0,1])
        self.assertEqual(attached, {2:0})
        _, attached = ordinary_bindings(topo,zones,analysis,[],[0])
        self.assertEqual(attached, {1:0,2:0})

    def test_handoff_fold_requires_new_intersection(self):
        from v4_shared_drape import crossing_folds
        from gap_trial import registry
        rest = np.array([[0.,0,0],[4,0,0],[0,4,0],
                         [1,-1,-1],[1,-1,1],[2,-1,0]])
        t = np.arange(6).reshape(2,3)
        folded = rest.copy()
        folded[2,1] *= -1
        with patch.dict(registry, {}, clear=True):
            self.assertTrue(crossing_folds(rest, rest, folded, t, t))
            self.assertFalse(crossing_folds(rest, folded, folded, t, t))
            self.assertFalse(crossing_folds(rest, rest, folded, t, t, np.array([0,1])))
            self.assertTrue(crossing_folds(rest, rest, folded, t, t, np.array([0,0])))
            folded[3:,0] += 5
            self.assertFalse(crossing_folds(rest, rest, folded, t, t))

    def test_reverse_copies_respect_skin_pins_material_and_gap(self):
        from runtime_v4 import align_twins
        flat = np.array([[0.,0,0],[4,0,0],[0,4,0]] * 2)
        t = np.array([[0,1,2],[5,4,3]])
        rest = flat.copy()
        rest[3:,2] += .2
        features = dict(sourceSheets=[0,1], materialRoles={'0':dict(role='cloth')})
        high = dict(triangles=t, sourceFace=np.arange(2), sourcePosition=flat[t],
                    sourceMesh=np.zeros(2,int), sourceMaterial=np.zeros(2,int),
                    position=rest.copy(), flatPosition=flat.copy())
        self.assertEqual(align_twins(high, features, [0]), 0)
        features['materialRoles']['0']['role'] = 'skin'
        self.assertEqual(align_twins(high, features), 0)
        features['materialRoles']['0']['role'] = 'cloth'
        high['sourceMesh'][1] = 1
        self.assertEqual(align_twins(high, features), 0)
        high['sourceMesh'][1] = 0
        high['flatPosition'][3:,2] += .0005
        self.assertEqual(align_twins(high, features), 0)
        np.testing.assert_array_equal(high['position'], rest)
        high['flatPosition'] = flat.copy()
        self.assertEqual(align_twins(high, features), 3)
        np.testing.assert_allclose(high['position'][:,2], .1)
        self.assertEqual(align_twins(high, features), 0)

    def test_panel_projection_preserves_signed_clearance(self):
        from garment_pipeline import needs_panel_projection
        gap = np.array([[.5,0.,0.]])
        self.assertFalse(needs_panel_projection(gap * .5, gap, True))
        self.assertTrue(needs_panel_projection(gap * .5, gap, False))
        self.assertTrue(needs_panel_projection(-gap * .4, gap, True))
        self.assertFalse(needs_panel_projection(-gap * .002, gap, True))
        self.assertTrue(needs_panel_projection(gap * 4, gap, True))
        self.assertFalse(needs_panel_projection(gap[:0], gap[:0], True))

    def test_independent_wrap_carries_waist_shift_below_separate_ties(self):
        from v4_shared_drape import carry_independent
        rest = np.array([[x,y,0.] for y in [100,80,60,0,110,90] for x in [0,1,2]])
        triangles = np.arange(len(rest)).reshape(-1,3)
        labels = np.array([0,0,0,0,1,2])
        zones = dict(zones=[
            dict(id=0, sheet=0, model='supported-sheet', support=dict(points=rest[:3])),
            dict(id=1, sheet=1, model='supported-sheet'),
            dict(id=2, sheet=2, model='body-relative')])
        mesh = dict(position=rest, flatPosition=rest, triangles=triangles)
        fitted = rest + [0,0,15]
        fitted[9:12,2] = 2
        proposed = rest.copy()
        locked = np.zeros(len(rest), bool)
        locked[11] = True
        with patch('v4_shared_drape.infer_transition', return_value=(100.,60.,[])):
            carry_independent(mesh, labels, zones, {0,1}, {1}, fitted, proposed, None, locked)
        np.testing.assert_allclose(proposed[:11,2], 15.)
        np.testing.assert_array_equal(proposed[11:], rest[11:])

    def test_reverse_export_noise_preserves_attributes_and_real_gaps(self):
        from garment_topology import share_reverse_corners
        t = np.arange(6).reshape(2, 3)
        p = np.array([[0.,0.,0.], [2.,0.,0.], [0.,2.,0.]])
        def join(gap, mesh=0):
            other = p[::-1].copy()
            other[:, 2] += gap
            src = dict(sharedReverseFaces=True, sourceMesh=[0, mesh],
                       sourceMaterial=[1, 1], sourcePosition=np.stack((p, other)))
            return share_reverse_corners(src, t, t)
        joined = join([0., .0006, 0.])
        np.testing.assert_array_equal(joined[0], joined[1, ::-1])
        np.testing.assert_array_equal(join(.0006), t)
        np.testing.assert_array_equal(join([0., .004, 0.]), t)
        np.testing.assert_array_equal(join(0., mesh=1), t)

    def test_patch_cannot_exchange_visible_pairs_for_lower_totals(self):
        from residual_patch import improves
        report = dict(exterior_cloth=2, exterior_skin=0, orientation_flags=0,
                      open_seams=0, deepest_body_probe_mm=0.)
        before = dict(crossings=np.array([[0,1], [2,3], [4,5]]),
                      exterior=[0,1], body_centres=0, orientation=np.zeros(6, bool))
        after = dict(report, exterior_cloth=1)
        self.assertFalse(improves(report, before, after, dict(before, exterior=[2])))
        self.assertTrue(improves(report, before, after, dict(before, exterior=[1])))

    def test_residual_common_face_clears_both_sides_of_a_split(self):
        from types import SimpleNamespace
        from residual_patch import propose
        from v4_ring_contact import strict_crossing
        # The free face straddles a diagonal of the locked panel. One of
        # its two contacts is too short to be reported as exterior.
        t = np.array([[0,1,2],[1,3,2],[4,5,6]])
        x = np.array([[0.,0.,0.],[20.,0.,0.],[0.,20.,0.],[20.,20.,0.],
                      [2.,3.,-.2],[17.2,3.,.2],[2.,18.2,-.2]])
        from v4_local_contact import packed
        x = packed(x)
        rest = x.copy()
        rest[4:,2] += 4.
        mesh = dict(triangles=t, position=rest, flatPosition=rest, sourcePosition=rest[t],
                    sourceMaterial=[0]*3, sourceFace=np.arange(3))
        zones = dict(zones=[dict(id=0,sourceFaces=[0,1]),dict(id=1,sourceFaces=[2])])
        features = dict(materialRoles={'0':dict(role='cloth')})
        addrs = dict(crossings=np.array([[0,2],[1,2]]), exterior=[0],
                     orientation=np.zeros(3,bool), weld=t)
        def hits(p):
            return strict_crossing(p[t[:2]],p[t[[2,2]]])
        self.assertTrue(hits(x).all())
        # Exercise the fallback when the corner solve makes no progress.
        with patch('scipy.optimize.minimize', side_effect=lambda f,u,**kw: SimpleNamespace(x=u)):
            y = propose(mesh,zones,features,x,addrs,[0])
        self.assertFalse(hits(y).any())
        np.testing.assert_array_equal(y[:4],x[:4])
        np.testing.assert_allclose(np.diff(y[4:],axis=0),np.diff(x[4:],axis=0),atol=3e-6)

    def test_mirrored_overlap_preserves_remote_points_and_locks(self):
        from residual_patch import split_opposed_panels
        left = np.array([[-1.,0.,0.], [40.,5.,0.], [40.,-5.,0.]])
        right = np.array([[1.,0.,-1.], [-40.,5.,1.], [-40.,-5.,1.]])
        right[0, 2] = -.01
        x = np.vstack([left, right])
        t = np.arange(6).reshape(2, 3)
        def proposed(locked):
            return split_opposed_panels(x, x, t, np.array([0,1]), np.array([[0,1]]),
                                        np.arange(6), np.arange(6), locked)
        y = proposed([])
        self.assertGreater(y[0,0], 0.)
        self.assertLess(y[3,0], 0.)
        np.testing.assert_array_equal(y[[1,2,4,5]], x[[1,2,4,5]])
        np.testing.assert_array_equal(proposed([0]), x)

    def test_proximity_cannot_bind_an_independent_panel(self):
        from garment_topology import share_reverse_corners
        t = np.arange(6).reshape(2, 3)
        p = np.array([[0.,0.,0.], [200.,0.,0.], [0.,200.,0.]])
        other = p[::-1].copy()
        other[1, 2] += .0006
        src = dict(sharedReverseFaces=True, sourceMesh=[0, 0], sourceMaterial=[1, 1],
                   reverseSheets=np.array([0, 1]), sourcePosition=np.stack((p, other)))
        np.testing.assert_array_equal(share_reverse_corners(src, t, t), t)
        src["sourcePosition"] *= .1
        joined = share_reverse_corners(src, t, t)
        np.testing.assert_array_equal(joined[0], joined[1, ::-1])
        src["strictReverse"] = True
        np.testing.assert_array_equal(share_reverse_corners(src, t, t), t)
        src["sourcePosition"][1] = src["sourcePosition"][0, ::-1]
        exact = share_reverse_corners(src, t, np.array([[0, 1, 2], [2, 1, 0]]))
        np.testing.assert_array_equal(exact[0], exact[1, ::-1])

    def test_shared_contact_divergence(self):
        from v4_shared_drape import diverging
        def row(flags, crossings):
            return dict(orientation_flags=flags, layer_crossings=crossings)
        self.assertTrue(diverging([row(4606, 4633)], 99381))
        self.assertTrue(diverging([row(178, 2338), row(1457, 8819)], 94968))
        self.assertFalse(diverging([row(4, 903), row(70, 860)], 94968))
        self.assertFalse(diverging([row(700, 3500), row(600, 2000)], 50000))

    def test_primary_lining_keeps_independent_driver_knots(self):
        from garment_topology import joins_independent_panels
        p = np.array([[0., 0., 0.], [100., 0., 0.], [0., 100., 0.]])
        positions = np.stack([p] * 4 + [p[::-1]] * 4)
        sheets = np.repeat([3, 7], 4)
        def separate(matches, exact, groups):
            ids = np.arange(matches)
            return joins_independent_panels(sheets, positions, ids, ids + 4,
                                            ids < exact, np.array([3, 7, groups]))
        self.assertTrue(separate(4, 3, 2))
        self.assertFalse(separate(4, 3, 1))
        self.assertFalse(separate(4, 4, 2))
        self.assertTrue(separate(3, 2, 1))
        self.assertFalse(separate(3, 3, 1))
        self.assertFalse(separate(2, 1, 1))

    def test_pair_analysis_reused_when_no_panels_match(self):
        from v4_ring_fit import fit_with_drape
        with patch("v4_ring_fit.find_pairs", side_effect=AssertionError("duplicate pairing")), \
             patch("v4_ring_fit.contact_surface", return_value=None), \
             patch("v4_ring_fit.fit_base", side_effect=RuntimeError("ordinary solve")):
            with self.assertRaisesRegex(RuntimeError, "ordinary solve"):
                fit_with_drape({}, {"sourceDrapePairs": []}, {}, None, {}, None)

    def test_first_bounded_attempt_plateau_after_scalar_fold(self):
        from reconstruction_shape_bounds import BoundedProgress, BoundedRepairStalled
        monitor = BoundedProgress(1.e-4, 1500)
        for step, gap in [(1100, .02361), (1150, .022), (1200, .0210543),
                          (1250, .021063), (1300, .0210837)]:
            monitor(step, gap, .0139)
        with self.assertRaises(BoundedRepairStalled) as caught:
            monitor(1350, .0210968, .0139)
        self.assertEqual(caught.exception.diagnostics['iteration'], 1350)
        progressing = BoundedProgress(1.e-4, 1500)
        for step in range(50, 2001, 50):
            progressing(step, .1 * .9**(step / 50), .0139)

    def test_tree_matches_full_ordered_pairs_on_odd_mesh(self):
        from mesh_crossings import crossing_pairs
        rng = np.random.default_rng(201)
        for count in (1, 2, 23, 128, 317):
            tri = rng.normal(size=(count, 3, 3))
            tri[::4, :, 2] = 0
            tri[::9] = tri[0]
            tri[-1] *= 10
            faces = rng.integers(0, count+4, size=(count, 3))
            expected = crossing_pairs(tri, tri.copy(), faces)
            np.testing.assert_array_equal(crossing_pairs(tri, tri, faces), expected)

    def test_large_projection_keeps_seed_ties_and_probe_order(self):
        from compare_af_bases import closest_surface
        rng = np.random.default_rng(128)
        triangles = rng.normal(size=(600, 1, 3))*30 + rng.normal(size=(600, 3, 3))
        triangles[:10] *= 12
        triangles[10:20] = triangles[:10, ::-1]
        points = np.vstack((rng.normal(size=(4200, 3))*75, triangles[:, 0]))
        points = np.vstack((points, points[:100]))
        # Smaller batches use the original single centroid tree.
        groups = [closest_surface(p, triangles) for p in np.array_split(points, 4)]
        for actual, expected in zip(closest_surface(points, triangles), zip(*groups)):
            np.testing.assert_array_equal(actual, np.concatenate(expected))

    def test_contact_axes_reuse_only_within_a_single_reference(self):
        from v4_ring_contact import layer_contacts, separating_axis
        x = np.array([[0.,0,0],[2.,0,0],[0.,2,0]])
        p = np.vstack([x, x+[0,0,1], x+[0,0,2]])
        faces = np.arange(9).reshape(-1,3)
        pairs = np.array([[0,1],[1,2]])
        expected = layer_contacts(pairs, faces, p, p)
        cache = {}
        with patch('v4_ring_contact.separating_axis', wraps=separating_axis) as calls:
            layer_contacts(pairs[1:], faces, p, p, axes=cache)
            result = layer_contacts(pairs, faces, p, p, axes=cache)
            self.assertEqual(calls.call_count, 2)
        np.testing.assert_array_equal(result[0].toarray(), expected[0].toarray())
        for a, b in zip(result[1:], expected[1:]):
            np.testing.assert_array_equal(a, b)


    def test_moving_crossings_match_strict_pair_scan(self):
        from mesh_crossings import self_crossings
        from v4_ring_contact import strict_crossing
        rng = np.random.default_rng(2026)
        triangles = rng.normal(size=(71, 3, 3))
        triangles[2] = triangles[1, ::-1]
        ids = np.arange(triangles.size // 3).reshape(-1, 3)
        ids[4, 0] = ids[2, 1]
        i, j = np.triu_indices(len(ids), 1)
        keep = ~np.any(ids[i, :, None] == ids[j, None, :], axis=(1, 2))
        keep &= strict_crossing(triangles[i], triangles[j])
        for fraction in (0., .1, .6, 1.):
            active = rng.random(len(ids)) < fraction
            use = keep & (active[i] | active[j])
            result = self_crossings(triangles, ids, 1e-8, moving=active, test=strict_crossing)
            np.testing.assert_array_equal(result, np.column_stack((i[use], j[use])))
