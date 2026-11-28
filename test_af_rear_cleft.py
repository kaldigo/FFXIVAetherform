import unittest
import numpy as np
from prepare_af_rear_cleft import bridge


class RearBridgeTests(unittest.TestCase):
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
