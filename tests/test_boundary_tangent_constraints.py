import unittest
import numpy as np
from reconstruction_boundary_curves import normal_guided_tangents,forward_tangent

class BoundaryTangentConstraints(unittest.TestCase):
    def test_forward_constraint_minimises_same_normal_objective(self):
        metric=np.array([[1.,.9,0],[.9,1.,0],[0,0,1.]])
        guide=np.array([.1,1.,0.]);directions=np.array([[1.,0,0],[0,1.,0]])
        self.assertLess(np.linalg.solve(metric,guide)[0],0)
        result=forward_tangent(metric,guide,directions,1.)
        self.assertTrue((directions@result>0).all())
        self.assertAlmostEqual(result[0],1e-6*np.linalg.norm(guide),places=12)
        self.assertAlmostEqual((metric@result-guide)[1],0.,places=12)

    def test_valid_tangent_is_unchanged(self):
        metric=np.diag([2.,3.,4.]);guide=np.array([1.,1.,0.])
        np.testing.assert_array_equal(forward_tangent(metric,guide,[[1,0,0],[0,1,0]],.01),np.linalg.solve(metric,.01*guide))

    def test_open_chain_can_end_on_separate_position_alias(self):
        points=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0]])
        knots,tangent,error=normal_guided_tangents(points,[[[0,0,1]]]*5,closed=False)
        self.assertTrue((np.diff(knots)>0).all())
        self.assertEqual(tangent.shape,(5,3))
        self.assertFalse(np.array_equal(tangent[0],tangent[-1]))
