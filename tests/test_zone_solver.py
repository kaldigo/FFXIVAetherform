"""Geometry counterexamples for the experimental zone constraint solver."""
import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from zone_solve import carry,guided_patch,triangle_frames,solve,join_carried
from zone_constraints import compile_constraints
from zone_surfaces import Source
from zone_transitions import build_transitions
from zone_layers import enforce_layers
from zone_layers import layer_rows,hard_controls
from zone_cloth_contacts import cloth_contacts
from zone_shell_coherence import detect as detect_shells,conform as conform_shells
from zone_layer_crossings import separation_rows
from mesh_crossings import crossing_pairs
from zone_support_symmetry import support_pairs
from zone_layer_quadratic import quadratic
from zone_skin_clearance import repair as repair_skin_clearance
from scipy.sparse import eye


class ZoneSolver(unittest.TestCase):
    def test_stationary_infeasible_linear_step_returns_unresolved_without_repeating_it(self):
        from unittest.mock import patch
        from scipy.sparse import csr_matrix
        import zone_layers
        p=np.array([[0.,0,0],[10,0,0],[0,10,0]]);t=np.array([[0,1,2]])
        C=csr_matrix(([1.],([0],[2])),shape=(1,9));report=dict(zones=[dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0]))
        def infeasible(Q,C,b,tolerance,maximum_iterations,state,row_keys):
            state.update(feasibilityProjection=dict(status=2,applied=False),converged=False,retainedViolation=1.)
            return np.zeros(Q.shape[0]),300,1.,0.
        with patch.object(zone_layers,'layer_rows',return_value=None),patch.object(zone_layers,'quadratic',side_effect=infeasible) as qp:
            result,audit=enforce_layers(p,t,p,p,np.tile(np.eye(3),(3,1,1)),np.zeros(3,bool),report,graph,separation=(C,np.array([1.])))
        self.assertEqual(qp.call_count,1);self.assertFalse(audit['accepted']);self.assertTrue(audit['stationaryInfeasibleSubproblem'])
        self.assertEqual(audit['maximumDeficitMm'],1.);np.testing.assert_array_equal(result,p)

    def test_carrier_transports_offset_under_common_rigid_motion(self):
        tri=np.array([[[0.,0,0],[40,0,0],[0,40,0]]]);p=np.array([[5.,8,3],[10,7,-2]])
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);shift=np.array([4.,7,9])
        q,_,_=carry(p,tri,tri@R.T+shift)
        np.testing.assert_allclose(q,p@R.T+shift,atol=1e-10)

    def test_two_point_support_uses_rotation_prior(self):
        p=np.array([[0.,0,0],[30,0,0],[0,50,7],[30,50,7]]);t=np.array([[0,1,2],[1,3,2]])
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);expected=p@R.T+[9,2,3]
        q=guided_patch(p,t,expected,np.array([True,True,False,False]),np.tile(R,(4,1,1)))
        np.testing.assert_allclose(q,expected,atol=1e-8)

    def test_missing_support_declines_instead_of_inventing_attachment(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        with self.assertRaisesRegex(ValueError,'no driver'):guided_patch(p,np.array([[0,1,2]]),p,np.zeros(3,bool),np.tile(np.eye(3),(3,1,1)))

    def test_degenerate_carrier_declines(self):
        with self.assertRaisesRegex(ValueError,'Degenerate'):triangle_frames(np.zeros((1,3,3)))

    def test_carrier_boundary_correction_keeps_hard_controls(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0],[30,40,0]])
        fixed=np.array([True,True,False,False]);seed=p.copy();seed[:2,2]=2
        q=join_carried(p,np.array([[0,1,2],[1,3,2]]),p,seed,fixed)
        np.testing.assert_array_equal(q[fixed],seed[fixed]);self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.any(q[~fixed,2]>0))

    def test_support_curve_includes_refined_edge_corners_without_reindexing(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0]])
        s=Source(p,np.array([[0,1,2]]),np.ones((1,1)),np.zeros(1,int),np.zeros(1,int),np.zeros(1,bool),np.array(['cloth']),['body'])
        zones=dict(sourceHash='',zones=[dict(id=0,sourceFaces=[0],areaMm2=600,support=dict(vertices=[0,1],edges=[[0,1]]))])
        mesh=dict(position=np.r_[p,[[15,0,0]]],triangles=np.array([[0,3,2],[3,1,2]]),sourceFace=np.array([0,0]),sourceBarycentric=np.array([[[1,0,0],[.5,.5,0],[0,0,1]],[[.5,.5,0],[0,1,0],[0,0,1]]]))
        out,graph,_=compile_constraints(s,zones,mesh)
        np.testing.assert_array_equal(out['triangles'],mesh['triangles']);self.assertEqual(set(graph['roots'][0]),{0,1,3})
        mesh['sourceBarycentric'][0,0,0]=.8
        with self.assertRaisesRegex(ValueError,'barycentric'):compile_constraints(s,zones,mesh)

    def test_carried_supported_sheet_gets_a_transition_band(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0],[30,40,0]]);t=np.array([[0,1,2],[1,3,2]])
        s=Source(p,t,np.ones((2,1)),np.zeros(2,int),np.arange(2)*3,np.zeros(2,bool),np.array(['cloth']*2),['body'])
        bands,weights=build_transitions(s,dict(pairs=np.array([[0,1]]),edges=np.array([[1,2]])),np.array([0,1]),[dict(model='body-relative'),dict(model='carrier-relative',effectiveModel='supported-sheet')])
        self.assertEqual(len(bands),1);self.assertTrue(np.isfinite(weights).all())

    def test_positive_hard_join_can_keep_fitted_gap_but_penetration_declines(self):
        p=np.array([[0.,0,0],[20,0,0],[0,20,0],[2,2,1],[12,2,1],[2,12,1]])
        t=np.array([[0,1,2],[3,4,5]]);graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([],int)})
        report=dict(zones=[dict(model='skin'),dict(model='body-relative')]);fixed=np.ones(6,bool);R=np.tile(np.eye(3),(6,1,1))
        q=p.copy();q[3:,2]=.5
        result,_=enforce_layers(p,t,q,q,R,fixed,report,graph)
        np.testing.assert_array_equal(q,result)
        q[3:,2]=-1
        candidate,audit=enforce_layers(p,t,q,q,R,fixed,report,graph)
        self.assertFalse(audit['accepted']);self.assertGreater(audit['protectedConflicts'],0)
        np.testing.assert_array_equal(candidate,q)

    def test_narrow_support_does_not_roll_a_long_free_panel(self):
        p=np.array([[-10.,0,0],[10,0,0],[-10,1,.01],[10,1,.01],[-10,800,0],[10,800,0]])
        t=np.array([[0,1,2],[1,3,2],[2,3,4],[3,5,4]]);known=np.array([True]*4+[False]*2);seed=p.copy();seed[2:4,2]+=.5
        q=guided_patch(p,t,seed,known,np.tile(np.eye(3),(6,1,1)))
        np.testing.assert_array_equal(q[known],seed[known])
        self.assertLess(float(np.linalg.norm(q[4:]-p[4:],axis=1).max()),2.)

    def test_hanging_panels_do_not_inherit_different_local_body_normal_tilts(self):
        p=np.array([[-200.,800,0],[200,800,0],[-200,900,0],[200,900,0],[40,800,20],[100,800,20],[40,0,20],[100,0,20],[-100,800,20],[-40,800,20],[-100,0,20],[-40,0,20]])
        t=np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6],[8,9,10],[9,11,10]])
        initial=p.copy();initial[:4,0]*=1.1;initial[4:8,0]+=7;initial[8:,0]-=7
        rotations=np.tile(np.eye(3),(12,1,1))
        for ids,angle in [(slice(4,8),.2),(slice(8,12),-.08)]:
            c,s=np.cos(angle),np.sin(angle);rotations[ids]=[[c,-s,0],[s,c,0],[0,0,1]]
        report=dict(zones=[dict(model='body-relative',models={}),dict(model='supported-sheet',models={}),dict(model='supported-sheet',models={})])
        graph=dict(faceZone=np.array([0,0,1,1,2,2]),order=[0,1,2],roots={0:np.array([],int),1:np.array([4,5]),2:np.array([8,9])})
        result,_=solve(p,t,initial,rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_allclose(result,initial,atol=1e-8)
        asymmetric=initial.copy();asymmetric[4:8,0]=p[4:8,0]+8;asymmetric[8:,0]=p[8:,0]-4
        graph['pairedSupports']=[dict(zones=[1,2])];report['symmetry']=dict(planeNormal=[1.,0,0])
        paired,_=solve(p,t,asymmetric,rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_array_equal(paired[[4,5,8,9]],asymmetric[[4,5,8,9]])
        # Two 800 mm cells intentionally make a coarse extension test. The
        # free-end driver should agree within 0.01 mm, not inherit the 4 mm bias.
        np.testing.assert_allclose(paired[[6,7],0]-p[[6,7],0],6.,atol=.01)
        np.testing.assert_allclose(paired[[10,11],0]-p[[10,11],0],-6.,atol=.01)
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);shift=np.array([7.,2,5])
        posed,_=solve(p,t,asymmetric@R.T+shift,R@rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_allclose(posed,paired@R.T+shift,atol=1e-7)
        mesh=dict(sourcePosition=p[t],sourceWeights=np.ones((6,3,1)),sourceMesh=np.repeat(np.arange(3),2),sourceMaterial=np.zeros(6,int),boneNames=np.array(['body']))
        report['symmetry']['planeOrigin']=[0.,0,0]
        for i,z in enumerate(report['zones']):z.update(id=i,sheet=i,sourceFaces=[2*i,2*i+1])
        self.assertEqual(support_pairs(mesh,report)[0]['zones'],[1,2])
        mesh['sourcePosition'][4:,:,0]-=100
        self.assertEqual(support_pairs(mesh,report),[])

    def test_layer_order_does_not_require_a_carrier_and_handles_reversed_normals(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[40,40,0],[0,0,20],[40,0,20],[0,40,20],[40,40,20]])
        t=np.array([[0,1,2],[1,3,2],[4,6,5],[5,6,7]])
        report=dict(zones=[dict(model='supported-sheet',sheet=0),dict(model='supported-sheet',sheet=1)])
        labels=np.array([0,0,1,1]);mesh=dict(position=p,triangles=t)
        contacts=cloth_contacts(mesh,labels,report)
        self.assertGreater(len(contacts['childFace']),0)
        q=p.copy();q[4:,2]=-2
        C,bound,kinds=layer_rows(p,t,q,labels,report,np.zeros(4,bool),cloth=contacts)
        self.assertTrue(np.all(bound==.01));self.assertLess(float((C@q.ravel()).min()),-1.)
        fixed=np.array([True]*4+[False]*4);graph=dict(faceZone=labels,roots={0:np.array([],int),1:np.array([],int)})
        result,audit=enforce_layers(p,t,q,q,np.tile(np.eye(3),(8,1,1)),fixed,report,graph,cloth=contacts)
        self.assertTrue(audit['accepted']);np.testing.assert_array_equal(result[:4],q[:4])
        self.assertGreaterEqual(float(result[4:,2].min()),-1e-3)
        outside=q.copy();outside[4:,0]+=100
        self.assertIsNone(layer_rows(p,t,outside,labels,report,np.zeros(4,bool),cloth=contacts))

    def test_opposite_shell_sides_keep_source_offsets_and_protected_controls(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[40,40,0],[0,0,.3],[40,0,.3],[0,40,.3],[40,40,.3]])
        t=np.array([[0,1,2],[1,3,2],[4,6,5],[5,6,7]]);labels=np.array([0,0,1,1])
        report=dict(zones=[dict(model='supported-sheet',sheet=0,areaMm2=1600),dict(model='supported-sheet',sheet=1,areaMm2=1600)])
        pairs,evidence=detect_shells(dict(position=p,triangles=t),labels,report)
        self.assertEqual(len(pairs),4);self.assertEqual(evidence[0]['coverage'],[1.,1.])
        q=p.copy();q[4:,2]+=10;fixed=np.array([True]*4+[False]*4);before=q.copy()
        result,audit=conform_shells(p,q,np.tile(np.eye(3),(8,1,1)),pairs,fixed)
        np.testing.assert_allclose(result,p,atol=1e-12);np.testing.assert_array_equal(q,before)
        self.assertFalse(audit['geometryWelded'])
        contacts=cloth_contacts(dict(position=p,triangles=t),labels,report,paired_sheets=[e['sheets'] for e in evidence]);self.assertEqual(len(contacts['childFace']),0)
        report['zones'][1]['areaMm2']=16000
        unrelated,_=detect_shells(dict(position=p,triangles=t),labels,report);self.assertEqual(len(unrelated),0)

    def test_triangle_separation_resolves_crossing_between_native_samples(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,20],[30,2,20],[2,30,20]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=[-2,2,2]
        self.assertEqual(len(crossing_pairs(q[t],q[t],self_faces=t)),1)
        data,audit=separation_rows(p,q,t,np.array([[0,1]]));self.assertEqual(audit['sourceOrderedPairs'],1)
        graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([],int)})
        report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);fixed=np.array([True]*3+[False]*3)
        result,layer=enforce_layers(p,t,q,q,np.tile(np.eye(3),(6,1,1)),fixed,report,graph,separation=data)
        self.assertTrue(layer['accepted']);np.testing.assert_array_equal(result[:3],q[:3]);self.assertEqual(len(crossing_pairs(result[t],result[t],self_faces=t)),0)

    def test_bounded_layer_solve_retains_finite_progress_for_the_final_audit(self):
        state={};x,_,_,_=quadratic(eye(2),eye(2),np.array([1.,2.]),1e-12,1,state)
        self.assertFalse(state['converged']);self.assertTrue(np.isfinite(x).all());self.assertTrue((x>0).all())
        violation=float(np.maximum(np.array([1.,2.])-x,0).max())
        self.assertAlmostEqual(state['retainedViolation'],violation)
        self.assertTrue(state['feasibilityProjection']['applied'])
        self.assertLessEqual(violation,1e-9)

    def test_bounded_infeasible_layer_solve_still_reports_its_violation(self):
        from scipy.sparse import csr_matrix
        state={};C=csr_matrix([[1.],[-1.]])
        x,_,_,_=quadratic(eye(1),C,np.array([1.,0.]),1e-12,1,state)
        self.assertFalse(state['converged']);self.assertFalse(state['feasibilityProjection']['applied'])
        self.assertGreater(state['retainedViolation'],0.)
        self.assertAlmostEqual(state['retainedViolation'],float(np.maximum(np.array([1.,0.])-C@x,0).max()))

    def test_support_hypothesis_is_not_a_hard_fastening_but_body_join_is(self):
        t=np.array([[0,1,2],[2,3,4]]);report=dict(zones=[dict(model='supported-sheet'),dict(model='body-relative')])
        mask=hard_controls(t,np.array([0,1]),report,np.zeros(5,bool))
        np.testing.assert_array_equal(mask,[False,False,True,True,True])

    def test_actual_skin_clearance_can_release_clothing_without_moving_skin_or_roots(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,2],[30,2,2],[2,30,2]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=[-1,2,2]
        binding=dict(bodyRotation=np.tile(np.eye(3),(6,1,1)),uvBackedVertex=np.array([True]*3+[False,True,False]))
        report=dict(zones=[dict(model='skin'),dict(model='body-relative')])
        graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([4],int)})
        result,audit=repair_skin_clearance(p,t,q,q,binding,report,graph,np.arange(2),None,np.empty((0,2),int))
        self.assertEqual(audit['initialNovelSkinClothPairs'],1)
        self.assertEqual(audit['remainingNovelSkinClothPairs'],0)
        np.testing.assert_array_equal(result[:3],q[:3]);np.testing.assert_array_equal(result[4],q[4])

    def test_support_estimate_does_not_lock_an_actual_skin_penetration(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,2],[30,2,2],[2,30,2]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=[-1,2,2]
        binding=dict(bodyRotation=np.tile(np.eye(3),(6,1,1)),uvBackedVertex=np.array([True]*3+[False]*3))
        report=dict(zones=[dict(model='skin'),dict(model='body-relative')]);graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([3],int)})
        result,audit=repair_skin_clearance(p,t,q,q,binding,report,graph,np.arange(2),None,np.empty((0,2),int))
        self.assertEqual(audit['remainingNovelSkinClothPairs'],0);self.assertGreater(result[3,2],0)
        np.testing.assert_array_equal(result[:3],q[:3])

    def test_clothing_clearance_repairs_existing_layer_crossing_without_skin_trigger(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,2],[30,2,2],[2,30,2]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=[-1,2,2]
        binding=dict(bodyRotation=np.tile(np.eye(3),(6,1,1)),uvBackedVertex=np.array([True]*3+[False]*3))
        report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([],int)})
        result,audit=repair_skin_clearance(p,t,q,q,binding,report,graph,np.arange(2),None,np.empty((0,2),int),True,np.eye(3))
        self.assertEqual(audit['initialClothingPairs'],1);self.assertEqual(audit['remainingClothingPairs'],0)
        np.testing.assert_array_equal(result[:3],q[:3])

    def test_shell_pair_survives_lining_connected_to_larger_source_sheet(self):
        grid=np.array([[float(x),float(y),0.] for y in range(8) for x in range(8)])
        front=np.array([face for y in range(7) for x in range(7) for face in [[y*8+x,y*8+x+1,(y+1)*8+x],[y*8+x+1,(y+1)*8+x+1,(y+1)*8+x]]])
        p=np.r_[grid,grid,[[20.,0,0],[21,0,0],[20,1,0]]]
        t=np.r_[front,front[:,::-1]+64,[[128,129,130]]];labels=np.r_[np.zeros(len(front),int),np.ones(len(front),int),[2]]
        mesh=dict(position=p,flatPosition=p,triangles=t,sourceFace=np.arange(len(t)),weights=np.ones((len(t),3,1)),sourceMaterial=np.zeros(len(t),int))
        report=dict(zones=[dict(model='supported-sheet',sheet=0,areaMm2=49),dict(model='supported-sheet',sheet=1,areaMm2=49),dict(model='body-relative',sheet=1,areaMm2=500)])
        pairs,evidence=detect_shells(mesh,labels,report,partial_zone_patches=True)
        self.assertTrue(any(v.get('partialSheetPatch') for v in evidence));self.assertGreaterEqual(len(pairs),49)

    def test_verified_shell_sides_keep_relative_offsets_during_clearance(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,2],[30,2,2],[2,30,2],[2,2,2.1],[30,2,2.1],[2,30,2.1]])
        t=np.array([[0,1,2],[3,4,5],[6,8,7]]);q=p.copy();q[3:6,2]=[-1,2,2];q[6:9,2]=q[3:6,2]+.1
        binding=dict(bodyRotation=np.tile(np.eye(3),(9,1,1)),uvBackedVertex=np.array([True]*3+[False]*6))
        report=dict(zones=[dict(model='skin'),dict(model='body-relative'),dict(model='body-relative')]);graph=dict(faceZone=np.arange(3),roots={i:np.array([],int) for i in range(3)})
        result,audit=repair_skin_clearance(p,t,q,q,binding,report,graph,np.arange(3),None,np.array([[3,6],[4,7],[5,8]]),True,np.eye(3))
        self.assertEqual(audit['remainingNovelSkinClothPairs'],0)
        np.testing.assert_allclose(result[6:9]-result[3:6],q[6:9]-q[3:6],atol=1e-10)

    def test_host_plane_outside_finite_carrier_does_not_pull_clothing(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[1,1,1],[2,1,1],[1,2,1]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:]+=np.array([20.,0,-2])
        report=dict(carrierRelations=[dict(child=1,carrier=0)]);labels=np.array([0,1]);skin=np.zeros(2,bool)
        legacy=layer_rows(p,t,q,labels,report,skin)
        self.assertIsNotNone(legacy);self.assertTrue(np.any(legacy[0]@q.ravel()<0))
        self.assertIsNone(layer_rows(p,t,q,labels,report,skin,finite_hosts=True))

    def test_coplanar_source_layers_have_a_separating_plane_in_their_surface(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[12,0,0],[22,0,0],[12,10,0]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,0]-=5
        data,audit=separation_rows(p,q,t,np.array([[0,1]]),numerical_floor=True)
        self.assertEqual(audit['sourceOrderedPairs'],1);self.assertTrue(np.all(data[0]@p.ravel()>=data[1]-1e-10))
        fixed=np.array([True]*3+[False]*3);report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0,1]))
        result,_=enforce_layers(p,t,q,q,np.tile(np.eye(3),(6,1,1)),fixed,report,graph,separation=data,repair_vertices=np.array([3,4,5]))
        self.assertEqual(len(crossing_pairs(result[t],result[t],self_faces=t)),0);np.testing.assert_array_equal(result[:3],q[:3])

    def test_numerical_clearance_does_not_shrink_below_solver_tolerance_at_a_native_join(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10.0000003,0,0],[20,0,0],[10.0000003,10,0]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,0]-=.005
        self.assertIsNone(separation_rows(p,q,t,np.array([[0,1]]))[0])
        data,audit=separation_rows(p,q,t,np.array([[0,1]]),numerical_floor=True)
        self.assertEqual(audit['sourceOrderedPairs'],1);self.assertAlmostEqual(float(data[1].min()),.01)
        report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0,1]));fixed=np.array([True]*3+[False]*3)
        result,_=enforce_layers(p,t,q,q,np.tile(np.eye(3),(6,1,1)),fixed,report,graph,separation=data,repair_vertices=np.arange(3,6))
        self.assertEqual(len(crossing_pairs(result[t],result[t],self_faces=t)),0)

    def test_elastic_shell_offset_can_turn_when_shared_translation_is_infeasible(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[0,0,.02],[10,0,.02],[0,10,.02]])
        t=np.array([[0,1,2],[3,5,4]]);q=p.copy();q[3,2]=-.01;sp=np.array([[0,3],[1,4],[2,5]])
        data,_=separation_rows(p,q,t,np.array([[0,1]]),numerical_floor=True);report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0,1]));fixed=np.zeros(6,bool);R=np.tile(np.eye(3),(6,1,1))
        _,rigid=enforce_layers(p,t,q,q,R,fixed,report,graph,separation=data,shell_pairs=sp,repair_vertices=np.arange(6),coupled_shells=True)
        result,elastic=enforce_layers(p,t,q,q,R,fixed,report,graph,separation=data,shell_pairs=sp,repair_vertices=np.arange(6),coupled_shells=False)
        self.assertFalse(rigid['accepted']);self.assertTrue(elastic['accepted']);self.assertEqual(len(crossing_pairs(result[t],result[t],self_faces=t)),0)

    def test_clearance_override_cannot_release_skin(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);t=np.array([[0,1,2]])
        report=dict(zones=[dict(model='skin')]);graph=dict(faceZone=np.array([0]))
        with self.assertRaisesRegex(ValueError,'skin geometry'):
            enforce_layers(p,t,p,p,np.tile(np.eye(3),(3,1,1)),np.zeros(3,bool),report,graph,clearance_controls=np.zeros(3,bool))


if __name__=='__main__':unittest.main()
