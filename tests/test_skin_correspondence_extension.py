import unittest
import numpy as np
from reference_surface import patches,evaluate
from skin_correspondence_extension import extend
from body_uv_provenance import trusted_points,confidence_for


class SkinCorrespondenceExtensionTests(unittest.TestCase):
    def fixture(self):
        p=np.array([[10.,0,0],[12,0,0],[10,2,0],[12,2,0]]);t=np.array([[0,1,2],[1,3,2]])
        body=np.array([[10.,0,1],[14,0,1],[10,4,1],[20,0,1],[24,0,1],[20,4,1]]);bt=np.array([[0,1,2],[3,4,5]])
        c,_=patches(body[bt],np.tile([0.,0,1],(2,3,1)),bt);b=dict(bodyFace=np.array([0,0,0,1]),bodyBary=np.array([[1.,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]),canonicalBodyCutVertex=np.zeros(4,bool))
        mesh=dict(position=p,flatPosition=p.copy(),triangles=t);a=dict(bodyTriangles=bt,mappedPosition=body,nativeTargetPosition=body,targetPosition=body,bodyRegion=np.array(['legs','legs']))
        vertex=t.ravel();f=b['bodyFace'][vertex].copy();bc=b['bodyBary'][vertex].copy()
        return mesh,dict(skinFace=[0,1]),a,b,vertex,f,bc,c,vertex!=3

    def test_missing_correspondence_follows_trusted_neighbours_and_stays_on_the_body(self):
        m,analysis,a,b,v,f,bc,c,known=self.fixture();nf,nb,changed,report=extend(m,analysis,a,b,v,f,bc,c,known)
        np.testing.assert_array_equal(nf[known],f[known]);np.testing.assert_array_equal(nb[known],bc[known]);np.testing.assert_array_equal(changed,~known)
        np.testing.assert_allclose(evaluate(c,nf,nb)[changed],[[12,2,1]],atol=1e-12)
        self.assertEqual(report['vertices'],1)

    def test_donor_pins_remain_fixed_even_without_primary_body_uv_coverage(self):
        m,analysis,a,b,v,f,bc,c,known=self.fixture();a['bodyUvConfidence']=np.array([0,0,0,1,1,1])
        full=trusted_points(a,f,bc);nf,nb,changed,report=extend(m,analysis,a,b,v,f,bc,c,known|full)
        np.testing.assert_array_equal(nf,f);np.testing.assert_array_equal(nb,bc);self.assertFalse(changed.any())

    def test_body_cut_and_existing_centre_pins_are_not_estimated_again(self):
        for centre in [False,True]:
            m,analysis,a,b,v,f,bc,c,known=self.fixture()
            if centre:m['flatPosition'][3,0]=0.
            else:b['canonicalBodyCutVertex'][3]=True
            nf,nb,changed,report=extend(m,analysis,a,b,v,f,bc,c,known)
            np.testing.assert_array_equal(nf,f);np.testing.assert_array_equal(nb,bc);self.assertFalse(changed.any())

    def test_unanchored_components_retain_their_existing_registration(self):
        m,analysis,a,b,v,f,bc,c,known=self.fixture();nf,nb,changed,report=extend(m,analysis,a,b,v,f,bc,c,np.zeros(len(v),bool))
        np.testing.assert_array_equal(nf,f);np.testing.assert_array_equal(nb,bc);self.assertEqual(report['unanchoredVertices'],4)

    def test_mixed_confidence_is_not_mistaken_for_a_measured_uv_point(self):
        a=dict(mappedPosition=np.zeros((5,3)),bodyTriangles=np.array([[0,1,2],[2,3,4]]),bodyUvConfidence=np.array([0,1,0,3,2]))
        np.testing.assert_array_equal(trusted_points(a,np.array([0,1,1,-1]),np.array([[.3,.3,.4],[.9,0,.1],[1.,0,0],[1.,0,0]])),[True,False,True,False])
        self.assertIsNone(confidence_for(dict(mappedPosition=np.zeros((5,3)),bodyTriangles=a['bodyTriangles'])))
        a['bodyUvConfidence']=np.array([0])
        with self.assertRaises(ValueError):confidence_for(a)
        a['bodyUvConfidence']=np.zeros(5,bool)
        with self.assertRaises(ValueError):confidence_for(a)
