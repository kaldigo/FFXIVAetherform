"""Layer clearance repair preserves attachments and face orientation together."""
import unittest
import numpy as np
from reconstruction_layer_vector import constrain
from reconstruction_layers import gaps
from test_reconstruction_layers import fixture


class VectorLayerTests(unittest.TestCase):
    def test_orientation_constraints_repair_high_clothing_fidelity_without_folding_skin(self):
        p,t,q,skin,fixed,d,w=fixture()
        result,_,r=constrain(p,t,q,skin,fixed,w,cloth_fidelity=1000,maximum_iterations=1000)
        np.testing.assert_array_equal(result[fixed],q[fixed])
        self.assertGreaterEqual(gaps(result,t,w).min(),1.-2e-4)
        self.assertGreater(r['orientationConstrainedFaces'],0)
        self.assertGreater(r['minimumProjectedAreaRatio'],.05)
        self.assertTrue(any(x['acceptedFraction']<1 for x in r['lineSearchHistory']))
        self.assertTrue(all(x['minimumAreaRatio']>.05 for x in r['lineSearchHistory']))
        deficit=[x['maximumClearanceDeficitMm'] for x in r['lineSearchHistory']]
        self.assertTrue(all(b<=a+1e-8 for a,b in zip(deficit,deficit[1:])))

    def test_local_vector_basis_has_no_fixed_degrees_of_freedom(self):
        p,t,q,skin,fixed,d,w=fixture()
        result,_,r=constrain(p,t,q,skin,fixed,w,directions=d,repair_vertices=np.arange(len(p)),cloth_fidelity=1000,maximum_iterations=1000)
        np.testing.assert_array_equal(result[fixed],q[fixed]);self.assertGreater(r['minimumProjectedAreaRatio'],.05)
        self.assertLess(r['maximumClearanceDeficitMm'],2e-4)

    def test_incompatible_fixed_attachments_are_rejected(self):
        p,t,q,skin,fixed,d,w=fixture()
        with self.assertRaisesRegex(ValueError,'fixed controls'):constrain(p,t,q,skin,np.ones(len(p),bool),w)


if __name__=='__main__':unittest.main()
