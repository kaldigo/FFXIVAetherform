import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'runtime/refit'),str(root/'tools/zone-analysis')]
from reconstruction_layers import compatible_rim_controls


class RimCompatibility(unittest.TestCase):
    def fixture(self):
        p=np.array([[-1.,0.,1.],[1.,0.,1.],[0.,1.,-.1],[-2.,-1.,0.],[2.,-1.,0.],[0.,3.,0.]])
        t=np.array([[3,4,5],[0,2,1]]);s=dict(position=p,triangles=t,sourceNativeVertex=np.array([0,1,3,4,5]))
        a=dict(reconstructionExplicitProtectedVertices=[],curves=[dict(kind='open_boundary',roles=['cloth'],vertices=[0,2,1])])
        w=dict(skinFace=np.array([0]),clothFace=np.array([1]),skinBary=np.array([[.25,.25,.5]]),clothBary=np.array([[0.,1.,0.]]),normal=np.array([[0.,0.,1.]]),sourceGapMm=np.array([.1]))
        return s,a,w

    def test_only_inferred_rim_samples_yield_to_an_infeasible_pin(self):
        s,a,w=self.fixture();fixed=np.ones(6,bool);q,r=compatible_rim_controls(s,a,fixed,w)
        self.assertEqual(r['releasedVertices'],[2]);np.testing.assert_array_equal(q,[True,True,False,True,True,True])
        np.testing.assert_array_equal(fixed,np.ones(6,bool))

    def test_explicit_controls_material_seams_and_legacy_analysis_stay_fixed(self):
        for mode in ['explicit','seam','legacy']:
            s,a,w=self.fixture();fixed=np.ones(6,bool)
            if mode=='explicit':a['reconstructionExplicitProtectedVertices']=[2]
            elif mode=='seam':a['curves'].append(dict(kind='material_boundary',roles=['cloth','skin'],vertices=[2]))
            else:a.pop('reconstructionExplicitProtectedVertices')
            q,r=compatible_rim_controls(s,a,fixed,w);np.testing.assert_array_equal(q,fixed);self.assertFalse(r['releasedVertices'])


if __name__=='__main__':unittest.main()
