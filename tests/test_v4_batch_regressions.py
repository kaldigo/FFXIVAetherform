import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from garment_topology import physical_directions
from runtime_v4 import preserve_packed_faces, packing_safe
from skirt_motion import shared_changes
from v4_adaptive_source import shape_pressure
from v4_ring_contact import limit_folds
from v4_source_contours import constraints


class BatchRegressionTests(unittest.TestCase):
    def test_packed_seam_across_palettes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root/'output/native'
            out.mkdir(parents=True)
            np.savez(out/'skirt_groups.npz',meshes=[0,1],faces=[8,2],
                     groups=[[0,1,2],[2,3,4]])
            (out/'native-report.json').write_text(json.dumps(dict(faceOrder=[
                dict(mesh=1,face=2), dict(mesh=0,face=8)])))
            (root/'source').write_bytes(np.array([0,1,2,7,8,9],'<u2').tobytes())
            fields = [dict(usage=u,usageIndex=0,type=17) for u in (1,2)]
            meshes = [dict(id=i,palette=p,fields=fields,indexCount=3,
                           indexOffset=i*6,material='cloth')
                      for i,p in enumerate([['a','b'],['b','a']])]
            fit = dict(sourcePath=str(root/'source'),levels=[dict(meshes=meshes)])
            edits = [[0,2,240,15]+[0]*6+[0,1]+[0]*6]
            rows = sorted(shared_changes(root,fit,edits))
            self.assertEqual(rows[0],edits[0])
            self.assertEqual(rows[1][:4],[1,7,240,15])
            self.assertEqual(rows[1][10:12],[1,0])
            meshes[1]['palette'] = ['b']
            self.assertEqual(shared_changes(root,fit,edits),[])

    def test_shape_table_counts_each_key_and_interpolated_occurrence(self):
        masks = np.zeros((2,8),int)
        masks[0,1] = 2
        masks[1,7] = 1
        bary = np.array([np.eye(3),np.eye(3)])
        bary[0,1] = [.5,.5,0]
        count, ids = shape_pressure(dict(shapeMasks=masks),np.array([0,1]),bary)
        self.assertEqual(count,7)
        np.testing.assert_array_equal(ids,[0,1])

    def test_missing_contour_parent_does_not_connect_rails(self):
        x = np.eye(3)
        gear = dict(position=x,triangles=np.array([[0,1,2]]),
                    sourceFace=np.array([0]),sourcePosition=np.array([x,x]),
                    sourceBarycentric=x[None])
        self.assertIsNone(constraints(gear,[('trim',1,np.array([0,1,0]),x)],x)[0])

    def test_cancelling_normals_use_live_face(self):
        t = np.array([[0,1,2],[0,2,1]])
        x = np.eye(3)
        n = np.array([np.ones((3,3)),-np.ones((3,3))])
        result,_ = physical_directions(dict(triangles=t),x,n)
        np.testing.assert_allclose(np.linalg.norm(result,axis=1),1.)

    def test_backtrack_and_packed_collapse_preserve_other_edits(self):
        x = np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        t = np.array([[0,1,2]])
        y = x.copy()
        y[2,1] = -1
        y[3,2] = 2
        result = limit_folds(x,y,t,np.array([[0.,0,1]]),t)
        self.assertGreater(result[2,1],0)
        y[2] = y[1]
        result = preserve_packed_faces(x,y,dict(position=x,triangles=t),np.arange(4))
        np.testing.assert_array_equal(result[:3],x[:3])
        self.assertEqual(result[3,2],2)


    def test_micron_edge_survives_float32_with_exact_seam_copies(self):
        from v4_local_contact import packed
        from v4_deformation import face_cross
        x = np.array([[500.,800.,0.],[500.000001,800.,0.],
                      [500.,801.,0.],[500.000001,800.,0.]])
        t = np.array([[0,1,2]])
        self.assertEqual(np.linalg.norm(face_cross(packed(x),t)),0.)
        y = packing_safe(x,dict(position=x,triangles=t),np.array([0,0,1,0]),[])
        self.assertGreater(np.linalg.norm(face_cross(packed(y),t)),1.e-10)
        np.testing.assert_array_equal(y[1],y[3])
        self.assertLess(np.max(np.abs(y-x)),.001)

    def test_native_slivers_keep_their_boundary(self):
        from v4_adaptive_source import protect_slivers
        x = np.array([[0.,0,0],[0.,.000003,0],[26.,0,0],[0.,26.,0]])
        locks = protect_slivers(x,np.array([[0,1,2],[0,2,3]]),np.array([[2,3]]))
        self.assertEqual(set(map(tuple,locks)),{(0,1),(0,2),(1,2),(2,3)})

    def test_footwear_skips_body_replacement_handoff(self):
        from hip_join import wrap
        from unittest.mock import patch
        x = np.eye(3)
        with patch("hip_join.constrain",side_effect=AssertionError):
            fit = wrap(lambda *args:(x,x,{}),"_sho")
            result,_,report = fit({}, {}, {}, None, {}, None, {})
            self.assertIs(result,x)
            self.assertEqual(report["adjustedVertices"],0)

    def test_local_patch_respects_pinned_seams(self):
        from runtime_v4 import seam_patch
        current = np.zeros((5,3))
        target = current.copy()
        target[0,0] = target[2,0] = 2
        target[4,1] = 1
        y = seam_patch(current,target,np.array([0,0,1,1,2]),np.array([[0,1],[2,3]]),[1])
        np.testing.assert_array_equal(y[:2],current[:2])
        np.testing.assert_array_equal(y[2],y[3])
        np.testing.assert_array_equal(y[4],target[4])

    def test_nearby_layers_keep_aliases_waist_and_skin(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from runtime_v4 import coherent_patch
        base=np.array([[0.,0.,0.],[8.,0.,0.],[0.,8.,0.]])
        y=np.vstack((base,base+[0,0,1],base+[0,0,-3],base[:1],base+[300,0,0]))
        t=np.arange(9).reshape(-1,3)
        x=y.copy()
        x[[0,9],2]=2.
        x[1,2]=1.5
        x[3,2]=-1.
        x[6:9,2]+=2.
        sample=dict(crossings=np.array([[0,1]]),exterior=np.array([0]),
                    orientation=np.zeros(3,bool),skin_faces=np.array([False,False,True]))
        _,alias=np.unique(np.r_[np.arange(9),0,9,10,11],return_inverse=True)
        owner=np.r_[np.arange(9),10,11,12]
        atlas={'waist':SimpleNamespace(ids=np.array([1])),'vanilla':None,
               'contactBody':np.array([base])}
        with patch('v4_ring_contact.samples_for',return_value=np.empty((0,len(y)))):
            z=coherent_patch(dict(position=y,flatPosition=y),dict(position=x,triangles=t),
                (owner,alias,None),sample,atlas,np.zeros(3,bool))
        self.assertLess(z[0,2],z[3,2])
        np.testing.assert_array_equal(z[0],z[9])
        np.testing.assert_array_equal(z[1],x[1])
        np.testing.assert_array_equal(z[6:9],x[6:9])
        np.testing.assert_array_equal(z[10:],x[10:])

    def test_driver_fold_limit_keeps_anchors(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from v4_shared_drape import contact_pass
        from v4_deformation import face_cross
        t=np.arange(90).reshape(-1,3)
        y=np.tile(np.eye(3),(30,1))
        pair=SimpleNamespace(active_faces=np.ones(len(t),bool),triangles=t,
            active_vertices=np.arange(len(y)),driver_triangles=t,emit=lambda x:x)
        x=y.copy()
        x[t[:,2]]=2*y[t[:,0]]-y[t[:,2]]
        observation=dict(body_overlap=0,layer_crossings=0,orientation_flags=0)
        with patch('v4_shared_drape.corrections',return_value=(observation,None)):
            z,_=contact_pass(pair,x,y,y,t,np.empty((0,90)),y[t],1,None)
        self.assertTrue(((face_cross(z,t)*face_cross(y,t)).sum(1)>0).all())
        np.testing.assert_array_equal(z[t[:,:2]],y[t[:,:2]])

    def test_cross_material_reverse_copies_keep_corner_normals(self):
        from garment_topology import share_reverse_corners, physical_reverse_faces, physical_corner_normals
        v=np.array([[0.,0,0],[10.,0,0],[0.,10,0]])
        p=np.stack([v,v[::-1]])
        src=dict(sourcePosition=p,sourceMesh=np.array([1,2]),sourceMaterial=np.array([1,2]),
                 sharedReverseFaces=True,clothReverseEligible=np.array([True,True]),
                 sourceFace=np.array([0,1]))
        t=np.arange(6).reshape(2,3)
        aliases=np.array([[0,1,2],[2,1,0]])
        joined=share_reverse_corners(src,t,aliases)
        np.testing.assert_array_equal(joined,aliases)
        reverse=physical_reverse_faces(dict(src,triangles=joined))
        n=physical_corner_normals(v,joined,reverse)
        np.testing.assert_allclose(n[0],-n[1])
        src['clothReverseEligible'][1]=False
        np.testing.assert_array_equal(share_reverse_corners(src,t,aliases),t)
        src['clothReverseEligible'][1]=True
        p[1,:,2]+=.0005
        np.testing.assert_array_equal(share_reverse_corners(src,t,aliases),t)

    def test_restore_native_fraction_preserves_fixed_source_and_clearance(self):
        from reconstruction_layers import restore_fraction
        flat=np.array([[0.,0,0],[10.,0,0],[0.,10,0],
                       [0.,0,1],[10.,0,1],[0.,10,1]])
        t=np.arange(6).reshape(2,3)
        before=flat.copy()
        before[3,2]=.5
        before[4,2]=1.2
        w=dict(clothFace=np.array([1]),skinFace=np.array([0]),
               clothBary=np.array([[1.,0,0]]),skinBary=np.array([[1.,0,0]]),
               normal=np.array([[0.,0,1.]]),sourceGapMm=np.array([1.]))
        fixed=np.arange(6)<3
        y=restore_fraction(flat,t,before,w,None,fixed,1.e-4)
        self.assertGreaterEqual(y[3,2],.9999)
        np.testing.assert_array_equal(y[fixed],flat[fixed])
        self.assertEqual(y[4,2],1.2)
        self.assertIsNone(restore_fraction(flat,t,before,w,None,np.ones(6,bool),1.e-4))

    def test_share_only_real_multiway_cloth_edges(self):
        from garment_topology import share_junctions
        p=np.array([[[0.,0,0],[1.,0,0],[0.,1,0]],
                    [[1.,0,0],[0.,0,0],[0.,0,1]],
                    [[0.,0,0],[1.,0,0],[0.,-1,0]],
                    [[0.,0,0],[1.,0,0],[0.,-1,1]],
                    [[0.,0,0],[1.,0,0],[0.,-1,2]]])
        t=np.array([[0,1,2],[1,0,3],[0,1,4],[5,6,7],[5,6,8]])
        src=dict(sourcePosition=p,sharedReverseFaces=True,clothReverseEligible=np.ones(5,bool))
        result=share_junctions(src,t)
        np.testing.assert_array_equal(result[:,2],t[:,2])
        np.testing.assert_array_equal(result[:,:2],[[0,1],[1,0],[0,1],[0,1],[0,1]])
        src['clothReverseEligible'][2]=False
        np.testing.assert_array_equal(share_junctions(src,t),t)
        src['clothReverseEligible'][2]=True
        p[3:,:,2]+=.0001
        np.testing.assert_array_equal(share_junctions(src,t),t)

    def test_reverse_precision_only_with_shared_sheet_and_aliases(self):
        from unittest.mock import patch
        from garment_topology import share_reverse_corners
        v=np.eye(3)
        p=np.stack([v,v[::-1]])
        p[1,0,0]+=.000149
        t=np.arange(6).reshape(2,3)
        aliases=np.array([[0,1,2],[2,1,0]])
        src=dict(sourcePosition=p,sourceMesh=np.zeros(2,int),sourceMaterial=np.zeros(2,int),
                 sharedReverseFaces=True,clothReverseEligible=np.ones(2,bool),
                 reverseSheets=np.zeros(2,int))
        with patch('garment_topology.joins_independent_panels',return_value=True):
            np.testing.assert_array_equal(share_reverse_corners(src,t,aliases),aliases)
            np.testing.assert_array_equal(share_reverse_corners(src,t,t),t)
            for change in (dict(strictReverse=True),dict(reverseSheets=np.arange(2)),
                           dict(clothReverseEligible=np.array([True,False])),
                           dict(sourceMaterial=np.arange(2))):
                np.testing.assert_array_equal(share_reverse_corners(dict(src,**change),t,aliases),t)
            # A third face at the imprecise corner lacks a reverse mate.
            partial=dict(src,sourcePosition=np.concatenate([p,[[v[2],2*v[0],2*v[1]]]]),
                         sourceMesh=np.zeros(3,int),sourceMaterial=np.zeros(3,int),
                         clothReverseEligible=np.ones(3,bool),reverseSheets=np.zeros(3,int))
            faces=np.arange(9).reshape(3,3)
            address=np.vstack([aliases,[2,3,4]])
            np.testing.assert_array_equal(share_reverse_corners(partial,faces,address),faces)

    def test_restore_folded_upper_sheet_only_after_severe_drape(self):
        from runtime_v4 import preserve_upper_fit
        rest=np.array([[0.,1200,0],[90.,1200,0],[0.,1300,0],[0.,0,0]])
        source=dict(position=rest,triangles=np.array([[0,1,2]]))
        draped=rest.copy()
        draped[1,0]+=100.
        report={'drape':{'zones':[0]}}
        self.assertIs(preserve_upper_fit(source,rest,draped,report),draped)
        draped[1,0]=-90.
        draped[3,2]=10.
        out=preserve_upper_fit(source,rest,draped,report)
        np.testing.assert_allclose(out[:3],rest[:3])
        np.testing.assert_equal(out[3],draped[3])
        self.assertTrue(report['restoredUpper'])

    def test_submicron_offsets_preserve_centre_and_locks(self):
        from residual_patch import restore_slivers
        from v4_local_contact import packed
        rest=np.array([[0.,1,0],[0.,1.00001,0],[1.,0,0]])
        source=dict(position=rest,triangles=np.array([[0,1,2]]))
        current=packed(np.array([[0.,1.,0],[0.,.99,0],[1.,0,0]]))
        mask=np.array([True])
        fixed=np.array([True,False,False])
        same=restore_slivers(source,current,mask,fixed)
        np.testing.assert_array_equal(current,same)
        trial=restore_slivers(source,current,mask,np.zeros(3,bool))
        self.assertGreater(trial[1,1],trial[0,1])
        np.testing.assert_allclose(trial[:2].mean(0),current[:2].mean(0),atol=.00001)
        np.testing.assert_array_equal(current[2],trial[2])
