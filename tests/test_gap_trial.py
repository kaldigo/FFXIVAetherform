"""Regression checks for the optional V4 source gap pass, using a small synthetic join."""
import unittest
from unittest.mock import patch

import numpy as np
import gap_trial as gap

EMPTY = np.empty((0, 2), dtype=int)
PAIR = np.array([[0, 1]])


class GapTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.array([[0.,0,0], [2,0,0], [0,2,0],
                              [0,0,1], [2,0,1], [0,2,1],
                              [0,0,2], [2,0,2], [0,2,2]])
        self.tri = np.arange(9).reshape(-1, 3)
        self.start = self.flat + [0,0,.2]
        self.g = dict(position=self.start.copy(), triangles=self.tri,
                      sourcePosition=self.flat[self.tri], sourceFace=np.arange(3),
                      boundarySpacingVertex=np.array([[0,3,3,3], [3,6,6,6]]),
                      boundarySpacingWeight=np.array([[1.,-1,0,0], [1.,-1,0,0]]),
                      boundarySpacingOffset=np.array([[0.,0,-1], [0.,0,-1]]))
        self.report = {}
        self.addCleanup(gap.registry.clear)

    def attempt(self, steps):
        with patch.object(gap, 'detect', side_effect=steps):
            result = gap.preserve(self.g, self.flat, np.array([False, False, True]),
                                  np.arange(3), self.report)
        np.testing.assert_array_equal(self.g['position'], self.start)
        return result

    def test_skin_lock_propagates_transitively(self):
        result = self.attempt([EMPTY, PAIR, EMPTY])
        np.testing.assert_array_equal(result[[0,3,6,7,8]], self.start[[0,3,6,7,8]])
        np.testing.assert_array_equal(result[[1,2,4,5]], self.flat[[1,2,4,5]])
        self.assertEqual(self.report['reason'], 'repaired')

    def test_stall_discards_partial_changes_and_stale_registry(self):
        gap.registry[None] = {(9,10)}
        result = self.attempt([EMPTY,PAIR,PAIR])
        self.assertEqual(self.report['reason'], 'stalled')
        np.testing.assert_array_equal(result,self.start)
        # Stale exemptions are discarded. The current native map still
        # prevents neutral crossings from masquerading as vanilla.
        self.assertEqual(gap.registry[None], set())
        self.assertFalse(gap.exempt(self.tri, PAIR, np.ones(1, bool))[0])

    def test_stalled_blend_requires_a_safe_assembly_gain(self):
        # A smaller total alone can hide a new crossing on another layer.
        initial = np.array([[0,1],[0,2],[1,2]])
        remaining = initial[:2]
        for final, accepted in ((remaining, False), (initial[2:], False), (PAIR, True)):
            with self.subTest(final=final):
                report = {}
                def proposal(x, *args):
                    report['assemblySupport'] = [0, 1]
                    return x.copy()
                with patch.object(gap, 'detect', side_effect=[
                        EMPTY, initial, remaining, final]), \
                     patch.object(gap, 'assemble', side_effect=proposal):
                    result = gap.preserve(self.g, self.flat, np.zeros(3, bool),
                                          np.arange(3), report)
                self.assertEqual(report['reason'], 'partial' if accepted else 'stalled')
                self.assertEqual('assemblySupport' in report, accepted)
                np.testing.assert_array_equal(result, self.flat if accepted else self.start)

    def test_drape_corner_coincidence_does_not_hide_a_piercing(self):
        import v4_quality as quality
        from scipy.sparse import csr_matrix
        # Two distinct panels come to share just one corner. The opposite
        # edge of the second panel passes through the first panel.
        fitted = np.array([[0.,0,0],[6,0,0],[0,6,0],[0,0,0],[2,1,2],[2,1,-2]])
        rest = fitted.copy()
        rest[5,2] = 1.
        before = rest.copy()
        before[3,2] = .04
        tri = np.arange(6).reshape(2,3)
        fit = dict(position=fitted, triangles=tri, sourceFace=np.arange(2))
        source = dict(position=rest, flatPosition=rest, auditWeldPosition=before,
                      sourcePosition=before[tri], sourceMaterial=[0,0])
        features = dict(materialRoles={'0': dict(role='cloth')})
        body = unittest.mock.Mock()
        body.gap.return_value = np.ones(2)
        with patch.object(quality, 'contact_surface'), \
             patch.object(quality, 'signed_samples', side_effect=lambda x,b: np.ones(len(x))), \
             patch.object(quality, 'samples_for', return_value=csr_matrix((0,6))):
            report = quality.audit(fit, source, features, dict(zones=[]), dict(vanilla=body))
            self.assertEqual(report['exterior_cloth'], 1)
            fit['position'] = rest
            self.assertEqual(quality.audit(fit, source, features, dict(zones=[]),
                                           dict(vanilla=body))['all_crossings'], 0)

    def test_flexible_assembly_keeps_attached_motion_and_gap(self):
        # Two square layers above skin. Opposite corners have different
        # prescribed displacements and the free corners start inverted.
        square = np.array([[0.,0,0], [4.,0,0], [4.,4,0], [0.,4,0]])
        flat = np.vstack([square + [0,0,z] for z in (2., 3., 0.)])
        faces = np.array([[0,1,2], [0,2,3]])
        tri = np.vstack([faces,(faces+1)%4+4,faces+8])
        skin = np.arange(6)>=4
        start = flat.copy()
        start[[2,6,10],2] += .5
        start[[5,7],2] -= 1.5
        component = np.arange(12)
        component[[0,4,2,6]] = [8,8,10,10]
        _,component = np.unique(component, return_inverse=True)
        locked = np.unique(component[8:])
        pairs = gap.detect(start[tri],tri)
        report = {}
        result = gap.assemble(start,flat,tri,skin,np.repeat(np.arange(3),2),
                              component,locked,pairs,report)
        fixed = np.isin(component,locked)
        np.testing.assert_array_equal(result[fixed],start[fixed])
        np.testing.assert_allclose(result[4:8]-result[:4],flat[4:8]-flat[:4],atol=.05)
        self.assertFalse(len(gap.detect(result[tri],tri)))
        self.assertTrue(report['assemblies'][0]['accepted'])

    def test_offset_conflict_discards_only_proposal(self):
        self.g['boundarySpacingVertex'] = np.array([[1,4,4,4]])
        self.g['boundarySpacingWeight'] = np.array([[1.,-1,0,0]])
        self.g['boundarySpacingOffset'] = np.array([[0.,0,-1]])
        self.flat[1,2] += .003
        np.testing.assert_array_equal(self.attempt([EMPTY,PAIR]), self.start)
        self.assertEqual(self.report['reason'], 'spacing')

    def test_reversal_rolls_back(self):
        self.flat[[1,2]] = self.flat[[2,1]]
        np.testing.assert_array_equal(self.attempt([EMPTY,PAIR,EMPTY,PAIR]), self.start)
        self.assertEqual(self.report['reason'], 'orientation')

    def test_reversal_is_local_when_an_independent_patch_is_safe(self):
        self.flat[[1,2]] = self.flat[[2,1]]
        self.flat[3:6,0] += 40.
        self.start[3:6,0] += 40.
        self.g['boundarySpacingOffset'][:,0] = [-40.,40.]
        self.g['sourcePosition'] = self.flat[self.tri]
        self.g['position'] = self.start.copy()
        result = self.attempt([EMPTY,PAIR,EMPTY,EMPTY])
        np.testing.assert_array_equal(result[:3], self.start[:3])
        self.assertGreater(np.linalg.norm(result[4:6]-self.start[4:6]), 0.)
        self.assertEqual(self.report['localRecovery'], 'orientation')

    def test_subdivision_only_contact_has_no_parent_exemption(self):
        # Plane intersection ends at a vertex and an edge of the coarse
        # faces. A new edge through the middle exposes a strict crossing.
        self.g['sourcePosition'][1] = [[.5,.3,0], [.5,1.5,-1], [.5,1.5,1]]
        bc = np.repeat(np.eye(3)[None], 3, axis=0)
        bc[0, 2] = [.5, 0, .5]
        self.g['sourceBarycentric'] = bc
        self.flat = (bc @ self.g['sourcePosition']).reshape(-1, 3)
        for key in ('boundarySpacingVertex', 'boundarySpacingWeight', 'boundarySpacingOffset'):
            self.g[key] = self.g[key][:0]
        def check():
            return gap.preserve(self.g, self.flat, np.array([False, False, True]),
                                np.arange(3), self.report)
        self.assertFalse(len(gap.detect(self.g['sourcePosition'][:2])))
        self.assertEqual(len(gap.detect(self.flat[self.tri[:2]])), 1)
        self.g['position'] = self.flat.copy()
        check()
        self.assertEqual(self.report['reason'], 'clear')
        self.assertFalse(gap.registry[None])
        # Even moving a single corner disqualifies the pair.
        self.g['position'][2, 1] += .01
        np.testing.assert_allclose(check(), self.flat)
        self.assertEqual(self.report['reason'], 'repaired')
        self.assertFalse(gap.registry[None])

    def test_native_contact_is_retained(self):
        np.testing.assert_array_equal(self.attempt([PAIR,PAIR]), self.start)
        self.assertEqual(self.report['reason'], 'clear')
        self.assertEqual(gap.registry[None], {(0,1)})

    def test_invalid_numeric_input_is_not_accepted_as_repair(self):
        self.flat[6,2] = np.nan
        with self.assertRaises(ValueError):
            self.attempt([EMPTY,PAIR])


if __name__=='__main__':
    unittest.main()
