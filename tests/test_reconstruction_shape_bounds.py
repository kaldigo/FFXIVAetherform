import unittest
import numpy as np
from reconstruction_shape_bounds import constrain,native_frames,unsupported_motion


class ShapeBoundedReconstructionTests(unittest.TestCase):
    def example(self):
        p=np.array([[0.,0,0],[2,0,0],[0,2,0],[0,0,1],[2,0,1],[0,2,1]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=-.2
        w=dict(skinFace=np.zeros(3,int),clothFace=np.ones(3,int),skinBary=np.eye(3),clothBary=np.eye(3),normal=np.tile([0.,0,1],(3,1)),sourceGapMm=np.ones(3))
        return p,t,q,w

    def test_repairs_clearance_inside_source_envelope_and_keeps_measured_controls(self):
        p,t,q,w=self.example();fixed=np.array([True]*3+[False]*3)
        result,report=constrain(p,t,q,np.array([True,False]),fixed,w)
        np.testing.assert_allclose(result,p,atol=2e-4);np.testing.assert_array_equal(result[fixed],q[fixed])
        self.assertLess(report['maximumClearanceDeficitMm'],2e-4)

    def test_bounds_rotate_with_geometry_and_do_not_depend_on_world_axes(self):
        p,t,q,w=self.example();fixed=np.array([True]*3+[False]*3);a=.7;b=.4
        rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        ry=np.array([[np.cos(b),0,np.sin(b)],[0,1.,0],[-np.sin(b),0,np.cos(b)]]);rotation=rz@ry;shift=np.array([14.,-8,23])
        result,_=constrain(p,t,q,np.array([True,False]),fixed,w)
        rotated,_=constrain(p@rotation.T+shift,t,q@rotation.T+shift,np.array([True,False]),fixed,{**w,'normal':w['normal']@rotation.T})
        np.testing.assert_allclose(rotated,result@rotation.T+shift,atol=2e-5)

    def test_infeasible_measured_controls_are_rejected(self):
        p,t,q,w=self.example()
        with self.assertRaisesRegex(ValueError,'Measured source controls'):
            constrain(p,t,q,np.array([True,False]),np.ones(6,bool),w)

    def test_valid_curved_scaffold_is_not_blended_toward_opposing_flat_normals(self):
        p=np.array([[0.,0,0],[2,0,0],[0,2,0]]);a=np.deg2rad(110.)
        rotation=np.array([[1.,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]);q=p@rotation.T;t=np.array([[0,1,2]])
        w=dict(skinFace=np.array([],int),clothFace=np.array([],int),skinBary=np.empty((0,3)),clothBary=np.empty((0,3)),normal=np.empty((0,3)),sourceGapMm=np.array([]))
        result,_=constrain(p,t,q,np.array([True]),np.zeros(3,bool),w)
        np.testing.assert_array_equal(result,q)

    def test_motion_check_uses_original_facet_scale_and_frames_handle_unused_vertices(self):
        p,t,q,w=self.example();r=q.copy();r[3,0]+=20
        ref=dict(triangles=t,sourcePosition=p[t],sourceFace=np.array([0,1]))
        np.testing.assert_array_equal(unsupported_motion(ref,p,q,r),[3])
        frames=native_frames(np.vstack((p,[100.,0,0])),t);np.testing.assert_array_equal(frames[-1],np.eye(3))
