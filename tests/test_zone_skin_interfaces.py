"""Shared skin cuts must keep the same samples through independent refits."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from normal_tessellation import refine

class SharedSkinSampling(unittest.TestCase):
    def sample(self,height,limit,common=3.):
        p=np.array([[0.,0,0],[10,0,0],[0,height,0]]);t=np.array([[0,1,2]])
        v,f,parent,bary=refine(p,t,limit,source_interfaces=np.array([[p[0],p[1]]]),interface_max_edge=common)
        np.testing.assert_allclose(v[f],np.einsum('fci,fij->fcj',bary,p[t[parent]]),atol=1e-12)
        return np.sort(v[abs(v[:,1])<1e-10,0])

    def test_boundary_samples_do_not_depend_on_outfit_density_calibration(self):
        top=self.sample(6.,20.);bottom=self.sample(-6.,1.)
        np.testing.assert_array_equal(top,bottom)
        np.testing.assert_allclose(top,[0,2.5,5,7.5,10])

    def test_higher_shared_density_adds_the_same_samples_on_both_sides(self):
        a=self.sample(6.,20.,1.5);b=self.sample(-6.,1.,1.5)
        np.testing.assert_array_equal(a,b);self.assertEqual(len(a),9)

if __name__=='__main__':unittest.main()
