"""Regression fixtures from the failed native resize investigation."""
import sys,unittest,tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime/refit'),str(ROOT/'tools/zone-analysis')]
from garment_surface_domains import native_skin_parts
from zone_orientation_repair import repair
from zone_layer_crossings import finite_contact_rows
from garment_boundary_spacing import rotated_offsets


class FailedRefits(unittest.TestCase):
    def test_skin_outside_an_open_body_cut_retains_its_native_draw_domain(self):
        body=np.array([[0.,0,0],[10,0,0],[0,10,0]]);tri=np.array([[0,1,2]])
        raw=np.array([[[1.,1,0],[2,1,0],[1,2,0]],[[40.,0,0],[45,0,0],[40,5,0]]])
        mesh=dict(sourcePosition=raw,sourceFace=np.arange(2),sourceBarycentric=np.tile(np.eye(3),(2,1,1)),sourceMesh=np.array([4,7]))
        native,evidence=native_skin_parts(mesh,[0,1],dict(sourcePosition=body,sourceTriangles=tri))
        np.testing.assert_array_equal(native,[1]);self.assertEqual(evidence[0]['sourcePart'],7)

    def test_local_untangling_keeps_exact_attachments(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0]]);t=np.array([[0,1,2],[1,3,2]])
        q=p.copy();q[3]=[-2,-2,0];fixed=np.array([True,True,True,False])
        reference=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        after,audit=repair(p,t,q,reference,fixed)
        np.testing.assert_array_equal(after[fixed],q[fixed]);self.assertEqual(audit['remainingInvalidFaces'],0)

    def test_finite_contact_does_not_pin_a_remote_corner_to_a_skin_plane(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[1,1,1],[8,1,1],[20,20,1]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=-1
        C,b=finite_contact_rows(p,q,t,np.array([[1,0]]),np.array([True,False]))
        free=np.array([11,14]);residual=b-C@q.ravel()
        solution=linprog(np.zeros(2),A_ub=-C[:,free],b_ub=-residual,bounds=[(None,None)]*2,method='highs')
        self.assertTrue(solution.success)
        after=q.ravel().copy();after[free]+=solution.x
        self.assertGreaterEqual(float((C@after-b).min()),-1e-8)
        self.assertEqual(after.reshape(-1,3)[5,2],-1.)

    def test_contact_cycles_use_a_consistent_rotation(self):
        p=np.array([[0.,0,0],[1,0,0],[2,0,0]])
        v=np.array([[0,1,1,1],[1,2,2,2],[0,2,2,2]])
        w=np.array([[1.,-1,0,0]]*3);r=np.tile(np.eye(3),(3,1,1));r[1]=[[0,-1,0],[1,0,0],[0,0,1]]
        target=rotated_offsets(p,dict(vertices=v,weights=w),r)
        np.testing.assert_allclose(target[0]+target[1],target[2],atol=1e-12)

    def test_supported_detail_uses_its_solve_frame_and_does_not_hide_a_host_fold(self):
        from zone_final_acceptance import source_orientation
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[1,1,2],[3,1,2],[1,3,2]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[[1,2]]=q[[2,1]]
        mesh=dict(position=p,triangles=t,sourceFace=np.arange(2));binding=dict(bodyRotation=np.tile(np.eye(3),(6,1,1)))
        report=dict(zones=[dict(id=0,model='body-relative'),dict(id=1,model='carrier-relative',effectiveModel='supported-sheet',carrier=dict(zone=0))])
        graph=dict(faceZone=np.array([0,1]));records=[dict(zone=1,sourceFrame=np.eye(3))]
        audit=source_orientation(mesh,q,binding,report,graph,np.eye(3),records)
        self.assertEqual(audit['opposedFaces'],[0])
        self.assertEqual(audit['referenceMethods'][1]['method'],'recorded source support-solve frame')

    def test_remote_corner_chart_cannot_overrule_the_shared_source_vertex(self):
        from zone_binding import bind
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0]]);t=np.array([[0,1,2],[0,2,3]])
        atlas_p=np.r_[p,[[100.,0,0],[110,0,0],[100,10,0]]];atlas_t=np.r_[t,[[4,5,6]]]
        uv=np.array([[[.1,.1],[.2,.1],[.1,.2]],[[.1,.1],[.1,.2],[.2,.2]],[[.6,.6],[.7,.6],[.6,.7]]])
        native_uv=uv[:2].copy();native_uv[1,0]=uv[2,0]
        mesh=dict(position=p,triangles=t,uv=native_uv,sourceUv=native_uv,sourcePosition=p[t],sourceFace=np.arange(2),sourceBarycentric=np.tile(np.eye(3),(2,1,1)))
        atlas=dict(sourcePosition=atlas_p,sourceTriangles=atlas_t,mappedPosition=atlas_p,bodyTriangles=atlas_t,targetPosition=atlas_p+[0,0,5],targetNormal=np.tile([0.,0,1],(3,3,1)),sourceRegion=np.array(['top']*3),bodyRegion=np.array(['top']*3),sourceUvValid=np.ones(3,bool),sourceUv=uv,alignedUv=uv,targetUv=uv)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            binding,report=bind(mesh,dict(skinFace=[0,1],inputHashes={str(path):'lineage'}),atlas)
        np.testing.assert_allclose(binding['effectiveTargetAnchor'],p+[0,0,5],atol=1e-9)
        np.testing.assert_allclose(binding['uv'],uv[:2],atol=1e-9)
        self.assertEqual(report['rejectedRemoteSourceUvCorners'],1)

    def test_feasibility_polish_retains_every_inequality_without_hiding_infeasibility(self):
        from scipy.sparse import eye,csr_matrix
        from zone_layer_quadratic import feasible_polish
        Q=eye(2,format='csr');C=csr_matrix([[1.,0],[0,1],[1,-1]]);b=np.array([1.,1,0])
        after,audit=feasible_polish(Q,C,b,np.array([.9998,.9999]))
        self.assertTrue(audit['applied']);self.assertLessEqual(float(np.maximum(b-C@after,0).max()),1e-9)
        impossible=csr_matrix([[1.,0],[-1,0]])
        before=np.zeros(2);after,audit=feasible_polish(Q,impossible,np.ones(2),before)
        self.assertFalse(audit['applied']);np.testing.assert_array_equal(after,before)

    def test_bad_native_chart_does_not_create_false_exact_anchors_inside_refined_face(self):
        from zone_binding import bind
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0],[5,5,0]])
        native_t=np.array([[0,1,2],[1,3,2]]);t=np.array([[0,1,2],[1,3,4],[4,3,2]])
        source_uv=np.array([[[.1,.1],[.2,.1],[.1,.2]],[[.6,.6],[.2,.2],[.1,.2]]])
        bc=np.array([np.eye(3),[[1,0,0],[0,1,0],[.5,0,.5]],[[.5,0,.5],[0,1,0],[0,0,1]]])
        parents=np.array([0,1,1]);uv=np.einsum('fci,fij->fcj',bc,source_uv[parents])
        mesh=dict(position=p,triangles=t,uv=uv,sourceUv=source_uv,sourcePosition=p[native_t],sourceFace=parents,sourceBarycentric=bc)
        ap=np.r_[p[:4],[[100,0,0],[110,0,0],[100,10,0],[50,0,0],[60,0,0],[50,10,0]]]
        at=np.r_[native_t,[[4,5,6],[7,8,9]]]
        au=np.array([[[.1,.1],[.2,.1],[.1,.2]],[[.2,.1],[.2,.2],[.1,.2]],[[.6,.6],[.7,.6],[.6,.7]],[[.3,.35],[.4,.35],[.3,.55]]])
        atlas=dict(sourcePosition=ap,sourceTriangles=at,mappedPosition=ap,bodyTriangles=at,targetPosition=ap+[0,0,5],targetNormal=np.tile([0.,0,1],(4,3,1)),sourceRegion=np.array(['top']*4),bodyRegion=np.array(['top']*4),sourceUvValid=np.ones(4,bool),sourceUv=au,alignedUv=au,targetUv=au)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'mesh.npz';np.savez(path,**mesh)
            binding,report=bind(mesh,dict(skinFace=[0,1,2],inputHashes={str(path):'lineage'}),atlas)
        np.testing.assert_allclose(binding['effectiveTargetAnchor'],p+[0,0,5],atol=1e-9)
        self.assertFalse(binding['sourceUvBackedCorner'][1,2])
        self.assertTrue(binding['sourceUvBackedCorner'][1,1])
        np.testing.assert_allclose(binding['uv'][1,2],[.15,.15],atol=1e-9)

    def test_new_coplanar_overlap_requires_positive_clearance_without_moving_skin(self):
        from zone_adaptive_contacts import contact_rows
        from zone_contact_geometry import proper_mask
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,0]-=1.75
        fixed=np.array([True]*3+[False]*3)
        C,b=contact_rows(p,q,t,np.array([[1,0]]),np.array([True,False]),fixed)
        residual=b-C@q.ravel();self.assertGreater(residual.max(),.005)
        free=np.arange(9,18);solution=linprog(np.zeros(9),A_ub=-C[:,free],b_ub=-residual,bounds=[(None,None)]*9,method='highs')
        self.assertTrue(solution.success)
        after=q.ravel().copy();after[free]+=solution.x;after=after.reshape(-1,3)
        np.testing.assert_array_equal(after[:3],q[:3]);self.assertFalse(proper_mask(after,t,np.array([[0,1]]))[0])

    def test_contact_planes_preserve_source_touching_corner(self):
        from zone_adaptive_contacts import contact_rows
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,0,0],[2,0,0],[1,1,0]])
        t=np.array([[0,1,2],[3,4,5]])
        C,b=contact_rows(p,p,t,np.array([[1,0]]),np.array([True,False]),np.zeros(6,bool))
        self.assertLessEqual(float((b-C@p.ravel()).max()),1e-10)
        self.assertTrue(np.any(b==0.))
        self.assertTrue(np.any(b>0.))

    def test_native_shell_neighbours_can_share_one_connected_sheet(self):
        from zone_native_shells import counterpart_contact
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        b=np.array([[1.,0,0],[1,1,0],[0,1,0]])
        position=np.array([a,b,a[::-1],b[::-1]])
        evidence=dict(partner=np.array([2,3,0,1]),sourcePosition=position,
            sourceNormal=np.array([[0.,0,1],[0,0,1],[0,0,-1],[0,0,-1]]),
            sourceSheet=np.zeros(4,int),toleranceMm=.01)
        self.assertTrue(counterpart_contact(evidence,0,3))
        self.assertFalse(counterpart_contact(evidence,0,1))
        evidence['partner'][3]=-1
        self.assertFalse(counterpart_contact(evidence,0,3))



if __name__=='__main__':unittest.main()
