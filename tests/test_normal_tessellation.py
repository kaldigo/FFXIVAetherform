import unittest
import numpy as np
from normal_tessellation import refine


class TessellationTests(unittest.TestCase):
    def check_geometry(self,original,triangles,result):
        v,t,parent,bary=result
        np.testing.assert_allclose(v[t],np.einsum('fci,fij->fcj',bary,original[triangles[parent]]),atol=1e-12)
        np.testing.assert_allclose(bary.sum(2),1.)
        self.assertGreaterEqual(float(bary.min()),0.)
        cross=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        self.assertTrue((cross[:,2]>0).all())
        expected=np.cross(original[triangles[:,1]]-original[triangles[:,0]],original[triangles[:,2]]-original[triangles[:,0]])[:,2].sum()
        self.assertAlmostEqual(float(cross[:,2].sum()),float(expected))

    def test_different_local_densities_keep_shared_edges_conforming(self):
        v=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0]]);t=np.array([[0,1,2],[1,3,2]])
        result=refine(v,t,np.array([3.,8.]));self.check_geometry(v,t,result)
        p,tri,parent,bary=result
        self.assertTrue((np.linalg.norm(p[tri]-p[tri[:,[1,2,0]]],axis=2)<=np.array([3.,8.])[parent,None]+1e-12).all())
        edges,count=np.unique(np.sort(tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
        boundary=p[edges[count==1]]
        on_original=((boundary[:,:,0]==0).all(1)|(boundary[:,:,0]==10).all(1)|(boundary[:,:,1]==0).all(1)|(boundary[:,:,1]==10).all(1))
        self.assertTrue(on_original.all())

    def test_shared_cut_is_refined_with_more_than_64_segments(self):
        v=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]])
        interfaces=np.array([[[100.+i,0,0],[101.+i,0,0]] for i in range(69)]+[[[0.,0,0],[10,0,0]]])
        result=refine(v,t,float('inf'),interfaces,2.);self.check_geometry(v,t,result)
        p,tri,_,_=result;edges=np.sort(tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        boundary=p[edges]
        on_cut=(boundary[:,:,1]==0).all(1)
        self.assertTrue((np.linalg.norm(boundary[on_cut,1]-boundary[on_cut,0],axis=1)<=2.).all())
