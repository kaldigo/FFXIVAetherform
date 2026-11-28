import unittest
import numpy as np
from prepare_af_rear_cleft import bridge
from taper_af_rear_junction import taper_weight
from smooth_af_rear_turn import turn_guide


class RearBridgeTests(unittest.TestCase):
    def test_longitudinal_turn_joins_endpoint_heights_and_slopes(self):
        s=np.linspace(-50,50,1001);h=60+.6*s-.008*s*s
        curve,slopes=turn_guide(s,h)
        np.testing.assert_allclose(curve([-40,35]),np.interp([-40,35],s,h),atol=1e-10)
        np.testing.assert_allclose(curve([-40,35],1),slopes,atol=1e-10)
        self.assertLess(curve(0,2),0)

    def test_lower_taper_protects_centre_and_main_cleft(self):
        np.testing.assert_array_equal(taper_weight(np.linspace(-9,9,30),-25),0)
        np.testing.assert_array_equal(taper_weight(30,np.linspace(5,80,30)),0)
        np.testing.assert_array_equal(taper_weight(30,np.linspace(-90,-48,30)),0)
        self.assertGreater(taper_weight(25,-25),.3)
        x=np.linspace(-48,5,500);w=taper_weight(30,x)
        self.assertTrue(np.all(w>=0));self.assertLessEqual(w.max(),.55)

    def test_bridge_retains_side_positions_and_slopes(self):
        f=lambda x:bridge(x,80,82,-.35,.4)
        self.assertAlmostEqual(f(-35),80);self.assertAlmostEqual(f(35),82)
        e=1e-3
        self.assertAlmostEqual((f(-35+e)-f(-35-e))/(2*e),-.35,places=6)
        self.assertAlmostEqual((f(35+e)-f(35-e))/(2*e),.4,places=6)
        self.assertAlmostEqual(f(0),75)

    def test_shallow_bridge_is_curved_without_central_peak(self):
        x=np.linspace(-35,35,701);h=bridge(x,80,80,-.4,.4)
        self.assertAlmostEqual(h[350],74)
        self.assertTrue(np.all(np.diff(h[:351])<0));self.assertTrue(np.all(np.diff(h[350:])>0))


if __name__=='__main__':unittest.main()
