"""Cloth contact follows deformed garment skin while retaining source offset."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from garment_skin_guides import guides,coherent_guides
from garment_boundary_spacing import project

class SkinGuides(unittest.TestCase):
    def test_offset_follows_actual_skin_and_preserves_fixed_skin(self):
        plane=np.array([[0.,0,0],[10,0,0],[0,10,0]]);p=np.r_[plane,plane+[0,0,.5]];t=np.arange(6).reshape(2,3);q=p.copy();q[:3,2]+=2;fixed=np.array([True]*3+[False]*3)
        guide=guides(p,t,q,np.array([True,False]),np.array([False,True]),fixed)
        np.testing.assert_allclose(guide[1],p[3:]+[0,0,2],atol=1e-10)
        empty=dict(vertices=np.empty((0,4),int),weights=np.empty((0,4)),offset=np.empty((0,3)))
        result,report=project(p,t,q,empty,fixed,point_guides=guide)
        np.testing.assert_array_equal(result[:3],q[:3]);np.testing.assert_allclose(result[3:],guide[1],atol=.01)

    def test_hanging_sheets_are_not_skin_following_guides(self):
        plane=np.array([[0.,0,0],[10,0,0],[0,10,0]]);p=np.r_[plane,plane+[0,0,.5]];t=np.arange(6).reshape(2,3)
        ids,_=guides(p,t,p,np.array([True,False]),np.array([False,False]),np.zeros(6,bool));self.assertEqual(len(ids),0)

    def test_coherent_guides_cover_only_free_body_relative_cloth(self):
        plane=np.array([[0.,0,0],[10,0,0],[0,10,0]])
        p=np.r_[plane,plane+[0,0,.5],plane+[0,0,30]];t=np.arange(9).reshape(3,3)
        q=p.copy();q[:3,2]+=2;fixed=np.array([True]*3+[False]*6)
        ids,target=coherent_guides(p,t,q,np.array([True,False,False]),np.array([False,True,False]),fixed)
        np.testing.assert_array_equal(ids,[3,4,5])
        np.testing.assert_allclose(target,p[3:6]+[0,0,2],atol=.01)

if __name__=='__main__':unittest.main()
