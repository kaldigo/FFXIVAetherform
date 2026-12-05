import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse import eye,csr_matrix
from reconstruction_layer_vector import quadratic


class SourceQuadraticFeasibilityTests(unittest.TestCase):
    def test_budget_exhaustion_does_not_reject_a_feasible_system(self):
        Q=eye(2,format='csc');C=eye(2,format='csr');b=np.array([1.,2.]);state={}
        x,it,primal,dual=quadratic(Q,C,b,1e-8,1,state)
        self.assertLess(np.maximum(b-C@x,0).max(),1e-8)
        self.assertTrue(state['feasibilityProjection']['applied'])
        np.testing.assert_array_equal(b,[1.,2.])

    def test_infeasible_rows_still_fail(self):
        with self.assertRaisesRegex(ValueError,'did not converge'):
            quadratic(eye(1,format='csc'),csr_matrix([[1.],[-1.]]),np.array([1.,0.]),1e-8,1,{})

    def test_converged_path_does_not_run_feasibility_projection(self):
        with patch('quadratic_feasibility.feasible_polish',side_effect=AssertionError('Unexpected projection')):
            x,it,primal,dual=quadratic(eye(1,format='csc'),eye(1,format='csr'),np.array([-1.]),1e-8,1,{})
        np.testing.assert_array_equal(x,[0.])

    def test_roundoff_below_existing_source_tolerance_does_not_cause_false_infeasibility(self):
        Q=eye(1,format='csc');C=csr_matrix([[1.],[-1.]]);b=np.array([1.,-1.+2e-8]);state={}
        x,_,_,_=quadratic(Q,C,b,1e-4,1,state)
        self.assertLess(np.maximum(b-C@x,0).max(),1e-7)
        self.assertLess(state['feasibilityProjection']['feasibilityTolerance'],1e-4)
        np.testing.assert_array_equal(b,[1.,-1.+2e-8])
