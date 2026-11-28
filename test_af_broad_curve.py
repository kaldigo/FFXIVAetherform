"""Broad shape survives while local ridges do not dictate the curve."""
import unittest
import numpy as np
from smooth_af_genital_curve import broad_curve


class BroadCurveTests(unittest.TestCase):
    def test_recovers_a_broad_cubic_with_consistent_curvature(self):
        s=np.linspace(-40,70,301);height=12+.1*s-.01*s*s+.000005*s**3
        curve,report=broad_curve(s,height)
        np.testing.assert_allclose(curve(s),height,atol=1e-10)
        self.assertLess(report['secondDerivativeRangePerMm'][1],0)

    def test_local_oscillations_do_not_survive_as_shelves(self):
        s=np.linspace(-40,70,601);height=12+.1*s-.01*s*s+.000005*s**3
        detailed=height+.8*np.sin(2*np.pi*s/5)
        curve,report=broad_curve(s,detailed)
        self.assertLess(np.sqrt(np.mean((curve(s)-height)**2)),.05)
        self.assertLess(report['secondDerivativeRangePerMm'][1],0)


if __name__=='__main__':unittest.main()
