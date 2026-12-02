import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime/refit'));from garment_broad_field import local_quadratic,preserve_affine_moments,interpolate_native_gaps
class BroadShapingChecks(unittest.TestCase):
 def setUp(self):
  x,y=np.meshgrid(np.arange(-30,31,5.),np.arange(-30,31,5.));self.p=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)];self.ids=np.arange(len(self.p));self.normal=np.tile([0.,0,1],(len(self.p),1));self.mass=np.ones(len(self.p));self.component=np.zeros(len(self.p),int)
 def test_observed_broad_quadratic_is_retained(self):
  x,y=self.p[:,:2].T;field=np.c_[.01*x*x+.02*x*y,.3*y+.005*y*y,np.full(len(x),4.)];known=np.ones(len(self.p),bool);v,_=local_quadratic(self.p,field,known,self.component,self.normal,self.mass,self.ids);np.testing.assert_allclose(v,field,atol=1e-10)
 def test_no_displacement_stays_zero(self):
  v,_=local_quadratic(self.p,np.zeros_like(self.p),np.ones(len(self.p),bool),self.component,self.normal,self.mass,self.ids);np.testing.assert_array_equal(v,np.zeros_like(v))
 def test_distinct_skin_components_do_not_share_shaping(self):
  p=np.vstack([self.p,self.p+[0,0,1]]);field=np.vstack([np.ones_like(self.p),np.full_like(self.p,5.)]);comp=np.repeat([0,1],len(self.p));v,_=local_quadratic(p,field,np.ones(len(p),bool),comp,np.tile([0.,0,1],(len(p),1)),np.ones(len(p)),np.arange(len(p)));np.testing.assert_allclose(v,field,atol=1e-10)
 def test_unobserved_gap_stays_within_native_field_range(self):
  x,y=self.p[:,:2].T;field=np.c_[x*.1,y*.2,x*.05+y*.03];known=np.linalg.norm(self.p,axis=1)>10.;grid=np.arange(len(self.p)).reshape(13,13);a=grid[:-1,:-1].ravel();b=grid[:-1,1:].ravel();c=grid[1:,:-1].ravel();d=grid[1:,1:].ravel();t=np.vstack([np.c_[a,b,c],np.c_[b,d,c]]);filled=interpolate_native_gaps(self.p,t,field,known,self.ids)
  self.assertTrue(np.isfinite(filled).all());self.assertTrue((filled.min(0)>=field[known].min(0)-1e-10).all());self.assertTrue((filled.max(0)<=field[known].max(0)+1e-10).all());np.testing.assert_allclose(filled,field,atol=1e-10)
 def test_missing_reference_is_rejected(self):
  with self.assertRaises(ValueError):local_quadratic(self.p,np.zeros_like(self.p),np.zeros(len(self.p),bool),self.component,self.normal,self.mass,self.ids)
if __name__=='__main__':unittest.main()
