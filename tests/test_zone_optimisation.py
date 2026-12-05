import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.sparse import csc_matrix,eye
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
import zone_layers
from zone_layers import build_layer_context,layer_rows
from zone_layer_quadratic import working_quadratic

class OptimisationEquivalence(unittest.TestCase):
    def test_cached_source_witnesses_keep_dynamic_footprints_and_rows(self):
        p=np.array([[0.,0,0],[20,0,0],[0,20,0],[4,4,.5],[8,4,.5],[4,8,.5]]);t=np.array([[0,1,2],[3,4,5]]);skin=np.array([True,False]);labels=np.arange(2);report=dict(zones=[dict(model='skin'),dict(model='body-relative')],carrierRelations=[dict(child=1,carrier=0)])
        with patch('zone_layers.witnesses',wraps=zone_layers.witnesses) as measured:
            context=build_layer_context(p,t,labels,report,skin);first=layer_rows(p,t,p,labels,report,skin,finite_hosts=True,context=context)
            outside=p.copy();outside[3:,0]+=100;self.assertIsNone(layer_rows(p,t,outside,labels,report,skin,finite_hosts=True,context=context))
            again=layer_rows(p,t,p,labels,report,skin,finite_hosts=True,context=context);self.assertEqual(measured.call_count,1)
        fresh=layer_rows(p,t,p,labels,report,skin,finite_hosts=True)
        for candidate in [again,fresh]:
            np.testing.assert_array_equal(candidate[0].toarray(),first[0].toarray());np.testing.assert_array_equal(candidate[1],first[1]);self.assertEqual(candidate[2],first[2])
        with self.assertRaisesRegex(ValueError,'different source'):layer_rows(p.copy(),t,p,labels,report,skin,context=context)

    def test_working_set_adds_a_previously_satisfied_constraint(self):
        # x >= 1 initially violates; y - x >= -.2 initially does not. Solving
        # the first alone violates the second, which must be rediscovered.
        C=csc_matrix([[1.,0],[-1,1]]);b=np.array([1.,-.2]);state={}
        x,_,_,_=working_quadratic(eye(2,format='csc'),C,b,1e-6,3000,state)
        self.assertGreater(state['workingSetRounds'],1);self.assertTrue(np.all(C@x>=b-2e-6));np.testing.assert_allclose(x,[1,.8],atol=2e-5)

    def test_working_set_retains_all_row_checks_and_no_constraint_is_needed_at_zero(self):
        C=eye(3,format='csc');state={};x,iterations,_,_=working_quadratic(C,C,-np.ones(3),1e-6,100,state)
        np.testing.assert_array_equal(x,np.zeros(3));self.assertEqual(iterations,0);self.assertEqual(state['fullConstraints'],3)

if __name__=='__main__':unittest.main()
