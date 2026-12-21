"""Fallback and support-selection regression tests."""
import unittest
from unittest.mock import patch
import numpy as np
import gap_trial as gap
from skirt_hybrid import coincident_driver


class NativeRecoveryTests(unittest.TestCase):
    def test_majority_requires_vertex_and_distance(self):
        data = dict(distance=np.array([0., 0., 1.]),
                    bary=np.array([[1.,0.,0.],[.5,.5,0.],[0.,1.,0.]]))
        self.assertFalse(coincident_driver(data))
        data['bary'][1] = [0.,0.,1.]
        self.assertTrue(coincident_driver(data))
        data['distance'][0] = .05
        self.assertFalse(coincident_driver(data))

    def test_mixed_bindings_preserve_lining(self):
        self.assertFalse(coincident_driver(dict(distance=np.zeros(2),
            bary=np.array([[1.,0.,0.],[.3,.3,.4]]))))

    def test_native_requires_clean_audit(self):
        self.addCleanup(gap.registry.clear)
        tri = np.arange(6).reshape(2,3)
        flat = np.vstack([np.eye(3),np.eye(3)+5.])
        start = flat + 1.
        start[[0,1]] = start[[1,0]]
        mesh = dict(position=start, triangles=tri, sourcePosition=flat[tri],
                    sourceBarycentric=np.stack([np.eye(3)]*2), sourceFace=np.arange(2),
                    boundarySpacingVertex=np.empty((0,2),int),
                    boundarySpacingWeight=np.empty((0,2)), boundarySpacingOffset=np.empty((0,3)))
        empty = np.empty((0,2),int)
        pair = np.array([[0,1]])
        for conflict in (False,True):
            report = {}
            with patch.object(gap,'detect',side_effect=[empty,pair,empty,pair,pair if conflict else empty]):
                out = gap.preserve(mesh,flat,np.zeros(2,bool),np.arange(2),report,native_recovery=True)
            np.testing.assert_array_equal(out,start if conflict else flat)
            self.assertEqual('nativeRecovery' in report,not conflict)
