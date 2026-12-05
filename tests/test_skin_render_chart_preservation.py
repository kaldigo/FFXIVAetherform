import unittest
from unittest.mock import patch
import numpy as np
from garment_skin_mapping import apply


class RenderChartPreservationTests(unittest.TestCase):
    def fixture(self, covered=True):
        p=np.array([[10.,0,0],[12,0,0],[10,2,0]])
        body=np.r_[p,p+[0,.01,0]];bt=np.array([[0,1,2],[3,4,5]])
        chart=np.array([[[0.,0],[.2,0],[0,.2]],[[.6,.6],[.8,.6],[.6,.8]]])
        uv=np.array([[[.05,.05],[.08,.02],[.02,.08]],[[.65,.65],[.62,.68],[.68,.62]]])
        t=np.array([[0,1,2],[0,2,3]]);positions=np.tile([10.5,.5,0],(4,1));bary=np.tile([.5,.25,.25],(4,1))
        atlas=dict(bodyTriangles=bt,mappedPosition=body,targetPosition=body,
                   targetNormal=np.tile([0.,0,1],(2,3,1)),targetUv=chart)
        binding=dict(uv=uv.copy(),sourceUvBackedCorner=np.array([[True]*3,[False]*3]),
                     skinMappedCorner=np.array([True,True,True,covered,True,True]),
                     sourceAnchor=positions.copy(),targetAnchor=positions.copy(),effectiveTargetAnchor=positions.copy(),
                     offsetSourcePosition=positions.copy(),bodyRotation=np.tile(np.eye(3),(4,1,1)),
                     bodyFace=np.zeros(4,int),bodyBary=bary.copy(),uvBackedVertex=np.ones(4,bool))
        return dict(position=positions,triangles=t),dict(skinFace=[0,1]),atlas,binding,uv

    def run_fixture(self, covered=True):
        mesh,analysis,atlas,binding,uv=self.fixture(covered)
        with patch('garment_skin_mapping.policy',return_value=dict(mode='off')),patch('body_uv_provenance.trusted_points',return_value=None):
            result,report=apply(mesh,analysis,atlas,binding,{})
        return result,report,uv

    def test_recovered_render_corner_survives_physical_alias_reconciliation(self):
        result,report,uv=self.run_fixture()
        self.assertGreater(report['estimatedAliasCornersReconciled'],0)
        np.testing.assert_array_equal(result['uv'],uv)
        self.assertEqual(result['skinRenderFace'][1,0],1)
        np.testing.assert_array_equal(result['bodyFace'][:3],np.zeros(3,int))
        np.testing.assert_allclose(result['effectiveTargetAnchor'][0],[10.5,.5,0],atol=1e-12)
        self.assertGreater(report['physicalAliasTextureOverridesPrevented'],0)

    def test_uncovered_estimate_still_follows_its_authoritative_alias(self):
        result,report,uv=self.run_fixture(False)
        np.testing.assert_array_equal(result['uv'][1,0],uv[0,0])
        self.assertEqual(result['skinRenderFace'][1,0],0)
        np.testing.assert_array_equal(result['bodyFace'][:3],np.zeros(3,int))


if __name__=='__main__':unittest.main()
