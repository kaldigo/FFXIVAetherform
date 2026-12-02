"""A geometric seam must agree without merging unrelated UV addresses."""
import sys,unittest,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_binding import reconcile_seams,bind,lookup,boundary_lookup
from reference_surface import patches,evaluate

class SeamBinding(unittest.TestCase):
    def test_waist_texture_region_comes_from_incident_face_not_shared_vertex_tie(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[0,-10,0]])
        t=np.array([[0,1,2],[0,3,1]])
        uv=np.array([[[.1,.1],[.2,.1],[.1,.2]],[[.6,.6],[.6,.7],[.7,.6]]])
        mesh=dict(position=p,triangles=t,uv=uv,sourceUv=uv,sourcePosition=p[t],sourceFace=np.arange(2),sourceBarycentric=np.tile(np.eye(3),(2,1,1)))
        atlas=dict(sourcePosition=p,sourceTriangles=t,mappedPosition=p,bodyTriangles=t,targetPosition=p,targetNormal=np.tile([0.,0,1],(2,3,1)),sourceRegion=np.array(['top','legs']),bodyRegion=np.array(['top','legs']),sourceUvValid=np.ones(2,bool),sourceUv=uv,alignedUv=uv,targetUv=uv,sourceInterfaceEdges=p[[[0,1]]])
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,_=bind(mesh,dict(skinFace=[0,1],inputHashes={str(path):'lineage'}),atlas)
        np.testing.assert_allclose(result['uv'],uv,atol=1e-10)
        np.testing.assert_allclose(result['effectiveTargetAnchor'],p,atol=1e-10)

    def test_boundary_texture_aliases_stay_per_corner_at_shared_physical_cut(self):
        p=np.array([[0.,0,0],[0,10,0],[-10,0,0],[10,0,0]])
        t=np.array([[0,1,3],[0,2,1]])
        uv=np.array([[[.6,.2],[.6,.4],[.8,.2]],[[.4,.2],[.2,.2],[.4,.4]]])
        source=uv.copy();source[1,[0,2],0]+=.0001
        mesh=dict(position=p,triangles=t,uv=source,sourceUv=source,sourcePosition=p[t],sourceFace=np.arange(2),sourceBarycentric=np.tile(np.eye(3),(2,1,1)))
        atlas=dict(sourcePosition=p,sourceTriangles=t,mappedPosition=p,bodyTriangles=t,targetPosition=p,targetNormal=np.tile([0.,0,1],(2,3,1)),sourceRegion=np.array(['top','top']),bodyRegion=np.array(['top','top']),sourceUvValid=np.ones(2,bool),sourceUv=source,alignedUv=uv,targetUv=uv,sourceInterfaceEdges=p[[[0,1]]])
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,report=bind(mesh,dict(skinFace=[0,1],inputHashes={str(path):'lineage'}),atlas)
        np.testing.assert_allclose(result['uv'],uv,atol=1e-10)
        np.testing.assert_allclose(result['effectiveTargetAnchor'],p,atol=1e-10)
        self.assertEqual(len(report['recoveredUvBoundaryCorners']),2)

    def test_boundary_recovery_does_not_bridge_large_gaps_or_override_ambiguity(self):
        uv=np.array([[[.1,.1],[.2,.1],[.1,.2]]]);surface=np.pad(uv,((0,0),(0,0),(0,1)))
        query=np.array([[.0999,.15],[.09,.15],[.0999,.15]])
        f,b,a=lookup(uv,query,surface)
        face,_,recovered=boundary_lookup(uv,query,surface,f,b,[2])
        np.testing.assert_array_equal(face,[0,-1,-1]);self.assertEqual(recovered,[0])

    def test_boundary_recovery_rejects_overlapping_target_boundaries(self):
        uv=np.tile(np.array([[[.1,.1],[.2,.1],[.1,.2]]]),(2,1,1));surface=np.pad(uv,((0,0),(0,0),(0,1)));surface[1,:,2]=10
        query=np.array([[.0999,.15]]);f,b,a=lookup(uv,query,surface)
        face,_,recovered=boundary_lookup(uv,query,surface,f,b,a)
        self.assertEqual(face[0],-1);self.assertEqual(recovered,[])

    def test_native_target_at_a_skin_join_does_not_inherit_clean_envelope_offset(self):
        raw=np.array([[0.,0,0],[10,0,0],[0,30,0]]);t=np.array([[0,1,2]]);uv=np.array([[[.1,.2],[.4,.2],[.1,.5]]])
        mesh=dict(position=raw+[0,0,2],triangles=t,uv=uv,sourceUv=uv,sourcePosition=raw[t],sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None])
        normal=np.tile([0.,0,1],(1,3,1))
        atlas=dict(sourcePosition=raw-[0,0,1],sourceTriangles=t,mappedPosition=raw,bodyTriangles=t,targetPosition=raw+[0,0,5],targetNormal=normal,sourceRegion=np.array(['top']),bodyRegion=np.array(['top']),sourceUvValid=np.array([False]),sourceUv=uv,alignedUv=uv,targetUv=uv,sourceInterfaceEdges=np.array([[raw[0],raw[1]]]),sourceRestTriangles=raw[t],sourceRestNormals=normal,nativeTargetPosition=raw+[0,0,8],nativeTargetNormal=normal)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,_=bind(mesh,dict(skinFace=[0],inputHashes={str(path):'lineage'}),atlas,'identity')
        final=result['effectiveTargetAnchor']+np.einsum('nij,nj->ni',result['bodyRotation'],result['offsetSourcePosition']-result['sourceAnchor'])
        np.testing.assert_allclose(final[:2],atlas['nativeTargetPosition'][:2],atol=1e-10)
        # Away from the join the authored offset and original transfer remain.
        np.testing.assert_allclose(final[2],raw[2]+[0,0,8],atol=1e-10)

    def test_rotating_a_shared_native_cut_offset_keeps_the_body_centreline(self):
        raw=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]]);uv=np.array([[[.1,.2],[.4,.2],[.1,.5]]])
        angle=.5;rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        mesh=dict(position=raw+[0,0,2],triangles=t,uv=uv,sourceUv=uv,sourcePosition=raw[t],sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None])
        atlas=dict(sourcePosition=raw-[0,0,1],sourceTriangles=t,mappedPosition=raw,bodyTriangles=t,targetPosition=raw@rotation.T,targetNormal=np.tile(rotation@[0.,0,1],(1,3,1)),sourceRegion=np.array(['top']),bodyRegion=np.array(['top']),sourceUvValid=np.array([False]),sourceUv=uv,alignedUv=uv,targetUv=uv,sourceInterfaceEdges=np.array([[raw[0],raw[1]]]))
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,_=bind(mesh,dict(skinFace=[0],inputHashes={str(path):'lineage'}),atlas,'identity')
        final=result['effectiveTargetAnchor']+np.einsum('nij,nj->ni',result['bodyRotation'],result['offsetSourcePosition']-result['sourceAnchor'])
        self.assertAlmostEqual(final[0,0],0.,places=10)
        np.testing.assert_allclose(final,result['targetAnchor'],atol=1e-10)

    def test_bilateral_chart_flanks_use_physical_centre_seam_without_merging_render_uvs(self):
        from garment_skin_mapping import reconcile
        p=np.array([[-1.,0,0],[-1,1,0],[-2,0,0],[1,0,0],[2,0,0],[1,1,0],[0,0,0],[0,1,0],[0,0,1]])
        t=np.array([[0,1,2],[3,4,5],[6,7,8]])
        n=np.tile([0.,0,1],(3,3,1));controls,_=patches(p[t],n,t)
        f=np.array([0,1]);b=np.array([[.5,.5,0],[.5,0,.5]]);render=f.copy()
        source,target,records=reconcile(np.array([0,0]),f,b,dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),controls,controls,np.array([[0.,.5,0]]))
        np.testing.assert_allclose(source,[[0,.5,0],[0,.5,0]],atol=1e-10)
        np.testing.assert_array_equal(f,[2,2]);np.testing.assert_array_equal(render,[0,1])
        self.assertEqual(records[0]['method'],'source-proven bilateral centre seam')

    def test_shaping_registry_requires_exact_source_hash(self):
        from garment_skin_mapping import policy
        self.assertEqual(policy({})['mode'],'off')
        self.assertEqual(policy(dict(sourceModelHash=np.array('custom-coatee')))['mode'],'off')
        self.assertEqual(policy(dict(sourceModelHash=np.array('6e68b70361433ca31df4c64d551532c9ec520bc9bddbbd156c840221a27f69b4')))['mode'],'broad')

    def test_body_without_shared_cuts_has_no_interface_blend(self):
        from zone_binding import skin_interface_blend
        np.testing.assert_array_equal(skin_interface_blend(dict(sourceInterfaceEdges=np.empty((0,2,3))),np.zeros((2,3))),[0,0])

    def test_native_shared_body_cut_keeps_native_shape_without_garment_reconstruction_offset(self):
        raw=np.array([[0.,0,0],[10,0,0],[0,30,0]]);p=raw+[0,0,2];t=np.array([[0,1,2]])
        uv=np.array([[[.1,.2],[.4,.2],[.1,.5]]]);mesh=dict(position=p,triangles=t,uv=uv,sourceUv=uv,sourcePosition=raw[t],sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None])
        atlas=dict(sourcePosition=raw,sourceTriangles=t,mappedPosition=raw,bodyTriangles=t,targetPosition=raw+[0,0,5],targetNormal=np.tile([0.,0,1],(1,3,1)),sourceRegion=np.array(['top']),bodyRegion=np.array(['top']),sourceUvValid=np.array([False]),sourceUv=uv,alignedUv=uv,targetUv=uv,sourceInterfaceEdges=np.array([[raw[0],raw[1]]]))
        atlas['sourcePosition']=raw-[0,0,1]  # cleaned reference is inside native skin
        atlas['sourceRestTriangles']=raw[t]
        atlas['sourceRestNormals']=np.tile([0.,0,1],(1,3,1))
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,meta=bind(mesh,dict(skinFace=[0],inputHashes={str(path):'lineage'}),atlas,'identity')
        np.testing.assert_array_equal(result['canonicalBodyCutVertex'],[True,True,False])
        np.testing.assert_allclose(result['offsetSourcePosition'][:2],raw[:2],atol=1e-10)
        np.testing.assert_allclose((result['offsetSourcePosition']-result['sourceAnchor'])[:2],[[0,0,0],[0,0,0]],atol=1e-10)
        np.testing.assert_allclose(result['offsetSourcePosition'][2],raw[2],atol=1e-10)
        self.assertEqual(meta['skinOffsetPolicy'],'off')
        self.assertEqual(meta['estimatedSkinUvCorners'],0)
        self.assertEqual(meta['canonicalBodyCutVertices'],2)
        np.testing.assert_allclose(result['skinInterfaceBlend'][:2],1.)

    def test_uncovered_skin_uses_estimated_AF_uv_instead_of_vanilla_uv(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]])
        source_uv=np.array([[[1.6,.1],[1.8,.1],[1.6,.3]]]);target_uv=np.array([[[.1,.2],[.4,.2],[.1,.5]]])
        mesh=dict(position=p,triangles=t,uv=source_uv.copy(),sourceUv=source_uv,sourcePosition=p[t],sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None])
        atlas=dict(sourcePosition=p,sourceTriangles=t,mappedPosition=p,bodyTriangles=t,targetPosition=p,targetNormal=np.tile([0.,0,1],(1,3,1)),sourceRegion=np.array(['top']),bodyRegion=np.array(['top']),sourceUvValid=np.array([False]),sourceUv=source_uv,alignedUv=target_uv,targetUv=target_uv)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            result,meta=bind(mesh,dict(skinFace=[0],inputHashes={str(path):'lineage'}),atlas,'identity')
        np.testing.assert_allclose(result['uv'],target_uv,atol=1e-10)
        np.testing.assert_allclose(result['effectiveTargetAnchor'],p,atol=1e-10)
        self.assertEqual(meta['estimatedSkinUvCorners'],3)

    def test_skin_anchor_cannot_depend_on_garment_field_smoothing(self):
        from unittest.mock import patch
        p=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]])
        uv=np.array([[[.1,.2],[.4,.2],[.1,.5]]]);mesh=dict(position=p,triangles=t,uv=uv,sourceUv=uv,sourcePosition=p[t],sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None])
        bp=np.vstack([p,[10,10,0]]);bt=np.array([[0,1,2],[1,3,2]]);bu=np.concatenate([uv,np.array([[[.4,.2],[.4,.5],[.1,.5]]])])
        atlas=dict(sourcePosition=bp,sourceTriangles=bt,mappedPosition=bp,bodyTriangles=bt,targetPosition=bp+np.array([0,0,5]),targetNormal=np.tile([0.,0,1],(2,3,1)),sourceRegion=np.array(['top','legs']),bodyRegion=np.array(['top','legs']),sourceUvValid=np.array([False,False]),sourceUv=bu,alignedUv=bu,targetUv=bu)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            with patch('zone_binding.spsolve',return_value=np.full_like(p,123.)):
                result,_=bind(mesh,dict(skinFace=[0],inputHashes={str(path):'lineage'}),atlas,'identity')
        np.testing.assert_allclose(result['effectiveTargetAnchor'][[1,2]],result['targetAnchor'][[1,2]],atol=1e-10)

    def fixture(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0]]);t=np.array([[0,1,2],[1,3,2]]);atlas=dict(bodyTriangles=t,mappedPosition=p)
        controls,_=patches(p[t],np.tile([0.,0,1],(2,3,1)),t)
        return atlas,controls

    def test_source_aliases_share_target_edge_and_keep_per_face_uv_addresses(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.1,.45,.45],[.45,.1,.45]]);target=evaluate(controls,face,bc);source=np.array([[5.,5,0],[5,5,0]])
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),source,target,face,bc,atlas,controls)
        self.assertEqual(len(rows),1);np.testing.assert_allclose(target,[[5,5,0],[5,5,0]]);np.testing.assert_allclose(bc,[[0,.5,.5],[.5,0,.5]]);np.testing.assert_array_equal(face,[0,1])

    def test_distinct_source_points_are_not_reconciled(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.1,.45,.45],[.45,.1,.45]]);target=evaluate(controls,face,bc);old=target.copy()
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),np.array([[5.,5,0],[6,5,0]]),target,face,bc,atlas,controls)
        self.assertEqual(rows,[]);np.testing.assert_array_equal(target,old)

    def test_remote_common_vertex_is_not_used_as_a_seam(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.9,.05,.05],[.05,.9,.05]]);target=evaluate(controls,face,bc);old=target.copy()
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),np.array([[5.,5,0],[5,5,0]]),target,face,bc,atlas,controls)
        self.assertEqual(rows,[]);np.testing.assert_array_equal(target,old)

if __name__=='__main__':unittest.main()
