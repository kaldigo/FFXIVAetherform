"""Seam/domain safety, exact retained attributes and AF movement-target provenance."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from garment_simplification import prepare_vertices,simplify,movement_targets,surface_distances,lineage_features
from compare_af_bases import point_triangle

def fixture():
    n=20;x,y=np.meshgrid(np.linspace(0,40,n+1),np.linspace(0,40,n+1));p=np.c_[x.ravel(),y.ravel(),(.002*x*x).ravel()];t=[]
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i;t.extend([[a,a+1,a+n+1],[a+1,a+n+2,a+n+1]])
    t=np.array(t);uv=p[t][:,:,:2]/40;uv[p[t].mean(1)[:,0]>20,0:3,0]+=1
    weights=np.stack((1-p[t][:,:,0]/40,p[t][:,:,0]/40),axis=2)
    m=dict(position=p,triangles=t,uv=uv,weights=weights,boneNames=np.array(['a','b']),group=np.array(['cloth']*len(t)))
    h=dict(position=p,triangles=t,uv=uv,sourceFace=np.arange(len(t)),sourceBarycentric=np.tile(np.eye(3),(len(t),1,1)),sourceMaterial=np.zeros(len(t),int),sourceMesh=np.zeros(len(t),int),sourceNativeVertex=np.array([0,n,n*(n+1),(n+1)**2-1]))
    af=dict(position=np.array([[0.,0,0],[4,0,0],[0,4,0]]),triangles=np.array([[0,1,2]]),group=np.array(['top']),weights=np.array([[[1.,0],[0,1],[.5,.5]]]),boneNames=np.array(['af_a','af_b']))
    return h,m,af

class SimplificationTests(unittest.TestCase):
    @unittest.skipUnless(Path('tools/density-reduction/node_modules/meshoptimizer/package.json').exists(),'Run npm install in tools/density-reduction')
    def test_already_coarser_mesh_retains_exact_geometry_and_payload(self):
        h,m,af=fixture();af['position']=af['position']*.1
        with tempfile.TemporaryDirectory() as folder:r,report=simplify(h,m,af,['top'],Path(folder)/'backend')
        self.assertGreater(report['targetTriangles'],len(m['triangles']))
        self.assertEqual(len(r['triangles']),len(m['triangles']))
        np.testing.assert_array_equal(r['position'],m['position'][r['sourceHighVertex']])
        np.testing.assert_array_equal(r['uv'],m['uv'])
        np.testing.assert_array_equal(r['weights'],m['weights'])

    def test_exhausted_refinement_cannot_publish_failed_quality(self):
        from garment_simplification import require_reduction_quality
        audit=dict(highToReducedMm=dict(maximum=1.01),reducedToHighMm=dict(maximum=.8))
        with self.assertRaisesRegex(ValueError,'Reduction quality did not converge'):require_reduction_quality(audit,dict(novelOrientationFlagFaces=[]))
        audit['highToReducedMm']['maximum']=.99
        with self.assertRaisesRegex(ValueError,'Reduction quality did not converge'):require_reduction_quality(audit,dict(novelOrientationFlagFaces=[2]))
        require_reduction_quality(audit,dict(novelOrientationFlagFaces=[]))

    def test_cancelling_fan_is_detected_but_separate_two_sided_sheets_are_valid(self):
        from garment_simplification import invalid_normal_vertices
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        np.testing.assert_array_equal(invalid_normal_vertices(p,np.array([[0,1,2],[0,2,1]])),[0,1,2])
        p=np.r_[p,p]
        self.assertEqual(len(invalid_normal_vertices(p,np.array([[0,1,2],[3,5,4]]))),0)

    def test_corner_uv_seams_are_distinct_attribute_vertices(self):
        h,m,af=fixture();data,report=prepare_vertices(h,m)
        self.assertGreater(len(data['position']),len(m['position']))
        self.assertGreater(report['lockedGeometryVertices'],0)

    def test_exact_surface_search_includes_large_far_centroid_triangles(self):
        rng=np.random.default_rng(19);tri=rng.normal(size=(60,3,3));tri[0]*=100;points=rng.normal(size=(31,3))
        expected=point_triangle(points[:,None],tri[None])[0].min(1)
        np.testing.assert_allclose(surface_distances(points,tri),expected,atol=1e-12)

    def test_original_uv_line_protection_includes_added_subdivision_points(self):
        from normal_tessellation import refine
        from garment_topology import weld_garment,native_vertex_ids
        source=dict(sourcePosition=np.array([[[0.,0,0],[12,0,0],[0,12,0]],[[12.,0,0],[12,12,0],[0,12,0]]]),sourceNormal=np.tile([0.,0,1],(2,3,1)),sourceMaterial=np.zeros(2,int))
        v,t=weld_garment(source);p,rt,parent,bc=refine(v,t,2.)
        high=dict(source,position=p,triangles=rt,sourceFace=parent,sourceBarycentric=bc);high['sourceNativeVertex']=native_vertex_ids(t,high,len(v))
        a=dict(nativeVertices=high['sourceNativeVertex'].tolist(),featureVertices=[],uvSeamNativeEdges=[[1,2]],sharpNativeEdges=[],rigidNativeFaces=[],materialRoles={'0':dict(role='cloth')})
        locked,report=lineage_features(high,a);on=abs(p[:,0]+p[:,1]-12)<1e-10
        self.assertGreater(on.sum(),2);self.assertTrue(locked[on].all());self.assertEqual(report['nativeUvAndProfileEdges'],1)

    def test_different_weight_domains_are_not_silently_merged(self):
        h,m,af=fixture();m['weights'][0,1]=[.5,.5]
        with self.assertRaisesRegex(ValueError,'movement-weight domains'):prepare_vertices(h,m)

    @unittest.skipUnless(Path('tools/density-reduction/node_modules/meshoptimizer/package.json').exists(),'Run npm install in tools/density-reduction')
    def test_reduction_preserves_locks_and_retained_full_attributes(self):
        h,m,af=fixture();before=m['position'].copy()
        with tempfile.TemporaryDirectory() as folder:r,report=simplify(h,m,af,['top'],Path(folder)/'backend')
        self.assertLess(len(r['triangles']),len(m['triangles'])*.6)
        self.assertTrue(report['lockedVerticesRetained'])
        for key in ['retainedPositionMaximumErrorMm','retainedUvMaximumError','retainedWeightMaximumError']:self.assertEqual(report[key],0.)
        np.testing.assert_array_equal(m['position'],before);np.testing.assert_allclose(r['weights'].sum(2),1)
        b=dict(bodyFace=np.zeros(len(m['position']),int),bodyBary=np.tile([.2,.3,.5],(len(m['position']),1)))
        target=movement_targets(r,b,af,af['triangles']);np.testing.assert_allclose(target['afTargetWeights'],np.tile([.45,.55],(len(r['position']),1)))
        np.testing.assert_array_equal(target['sourceHighVertex'],r['sourceHighVertex'])

if __name__=='__main__':unittest.main()
