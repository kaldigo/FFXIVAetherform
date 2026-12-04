import unittest
import gc,weakref
from unittest.mock import patch
import numpy as np
import zone_final_acceptance as final
import zone_layers
from zone_orientation import audit
from zone_orientation_repair import repair
from zone_solve import DegenerateCarrierError


class CarrierOrientationFieldTests(unittest.TestCase):
    def test_clearance_backtracks_a_collapsed_host_trial_and_retains_exact_controls(self):
        from scipy.sparse import csr_matrix
        p,t,m,r,g,n=self.fixture();field=final.carrier_reference_field(m,r,g,n)
        fixed=np.ones(len(p),bool);fixed[1]=False
        C=csr_matrix(([-1.],([0],[3])),shape=(1,3*len(p)))
        # A full XYZ correction collapses the host at scale 1; scale 1/2
        # satisfies the contact row while retaining a well-defined frame.
        with patch.object(zone_layers,'layer_rows',return_value=None),patch.object(zone_layers,'quadratic',return_value=(np.array([-2.,0,0]),1,0.,0.)):
            result,report=zone_layers.enforce_layers(p,t,p,p,np.tile(np.eye(3),(len(p),1,1)),fixed,r,g,separation=(C,np.array([-1.])),repair_vertices=np.array([1]),clearance_controls=fixed,source_reference_normals=field)
        self.assertTrue(report['accepted']);self.assertEqual(report['stepScales'],[.5])
        np.testing.assert_array_equal(result[fixed],p[fixed]);self.assertAlmostEqual(result[1,0],1.)
        self.assertTrue(np.isfinite(field(result)).all())
        collapsed=p.copy();collapsed[1]=collapsed[0]
        with self.assertRaises(DegenerateCarrierError):
            zone_layers.enforce_layers(p,t,collapsed,collapsed,np.tile(np.eye(3),(len(p),1,1)),fixed,r,g,clearance_controls=fixed,source_reference_normals=field)

    def test_invalid_trial_carrier_backs_off_without_accepting_an_undefined_frame(self):
        p,t,m,r,g,n=self.fixture();field=final.carrier_reference_field(m,r,g,n)
        q=p.copy();q[[4,5]]=q[[5,4]]
        class TrialField:
            rejected=False
            def __call__(self,v):
                if not self.rejected and not np.array_equal(v,q):
                    self.rejected=True;raise DegenerateCarrierError('Degenerate carrier triangle')
                return field(v)
            def gradient(self,v,faces):return field.gradient(v,faces)
            def affected_faces(self,vertices):return field.affected_faces(vertices)
        guarded=TrialField();fixed=np.array([True]*3+[False]*3)
        result,report=repair(p,t,q,guarded,fixed)
        self.assertTrue(guarded.rejected);self.assertEqual(report['remainingInvalidFaces'],0)
        np.testing.assert_array_equal(result[fixed],q[fixed]);self.assertTrue(np.isfinite(field(result)).all())

    def test_stage_arrays_are_released_without_waiting_for_cyclic_collection(self):
        p,t,m,r,g,n=self.fixture();enabled=gc.isenabled();gc.disable()
        try:
            field=final.carrier_reference_field(m,r,g,n);held=weakref.ref(field);del field
            self.assertIsNone(held())
        finally:
            if enabled:gc.enable()

    def fixture(self):
        p=np.array([[0.,0,0],[2,0,0],[0,2,0],[0,0,1],[1,0,1],[0,1,1]])
        t=np.array([[0,1,2],[3,4,5]]);m=dict(position=p,triangles=t)
        r=dict(zones=[dict(id=0,model='body-relative'),dict(id=1,model='body-relative',carrier=dict(zone=0,kind='applied-carrier'))]);g=dict(faceZone=np.array([0,1]));n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        return p,t,m,r,g,n

    def test_carrier_normal_follows_current_host_and_source_lookup_is_reused(self):
        p,t,m,r,g,n=self.fixture()
        with patch.object(final,'closest_surface',wraps=final.closest_surface) as lookup:
            field=final.carrier_reference_field(m,r,g,n);self.assertEqual(lookup.call_count,1)
            q=p*np.array([1,-1,-1]);current=field(q);field(p);self.assertEqual(lookup.call_count,1)
        np.testing.assert_allclose(current[1],[0,0,-1]);np.testing.assert_array_equal(n[1],[0,0,1])

    def test_audit_uses_final_host_frame_and_still_rejects_an_independent_child_flip(self):
        p,t,m,r,g,n=self.fixture();field=final.carrier_reference_field(m,r,g,n);q=p*np.array([1,-1,-1])
        evidence=audit(m,p,q,{},r,g,field);self.assertEqual(evidence['unverifiedChanges'],1) # host has no rotating body frame in this fixture
        self.assertTrue(evidence['faces'][1]['verifiedSourceOrientation'])
        q=p.copy();q[[4,5]]=q[[5,4]];evidence=audit(m,p,q,{},r,g,field);self.assertEqual(evidence['unverifiedChanges'],1)

    def test_recorded_support_frame_and_articulated_continuation_keep_their_authority(self):
        p,t,m,r,g,n=self.fixture();field=final.carrier_reference_field(m,r,g,n,[dict(zone=1,sourceFrame=np.eye(3).tolist())]);self.assertIs(field,n)
        r['zones'][1]['carrier']['kind']='articulated-continuation';self.assertIs(final.carrier_reference_field(m,r,g,n),n)

    def test_orientation_gradient_includes_the_moving_host(self):
        p,t,m,r,g,n=self.fixture();field=final.carrier_reference_field(m,r,g,n)
        q=p@np.array([[1.1,.1,.2],[.05,.9,.1],[.1,.2,1.]]).T;q[4]+=[.05,-.02,.03]
        vertices,values=field.gradient(q,np.array([1]));analytic=np.zeros_like(q);np.add.at(analytic,vertices.ravel(),values.reshape(-1,3))
        def score(v):return np.cross(v[4]-v[3],v[5]-v[3])@field(v)[1]
        numeric=np.zeros_like(q)
        for i in range(len(q)):
            for j in range(3):
                left=q.copy();right=q.copy();left[i,j]-=1e-5;right[i,j]+=1e-5;numeric[i,j]=(score(right)-score(left))/2e-5
        np.testing.assert_allclose(analytic,numeric,rtol=1e-7,atol=1e-8)
        self.assertGreater(np.linalg.norm(analytic[:3]),.01)

    def test_initial_repair_uses_the_current_carrier_frame_and_retains_exact_host_points(self):
        p,t,m,r,g,n=self.fixture();n[0]*=-1;field=final.carrier_reference_field(m,r,g,n)
        q=p.copy();q[:3]*=[1,-1,-1];fixed=np.array([True]*3+[False]*3)
        result,report=repair(p,t,q,field,fixed)
        np.testing.assert_array_equal(result[fixed],q[fixed])
        self.assertEqual(report['remainingInvalidFaces'],0)
        self.assertGreater(np.cross(result[4]-result[3],result[5]-result[3])@field(result)[1],0)
        np.testing.assert_array_equal(field.affected_faces(np.array([0])),[1])
