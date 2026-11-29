"""Outfit-independent feature, binding and deformation tests."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import spsolve
from garment_analysis import analyze,chains
from garment_binding import lookup
from garment_geometry import curve_fit,curvature_system,body_rotations
from reference_surface import weld
from garment_pipeline import validate_analysis_mesh
from garment_analysis import digest


def fixture():
    v=np.array([[x,y,0.] for y in range(5) for x in range(5)],float);t=[];m=[]
    for y in range(4):
        for x in range(4):
            a=y*5+x;t.extend([[a,a+1,a+6],[a,a+6,a+5]]);m.extend([17 if x in (1,2) and y in (1,2) else 3]*2)
    t=np.array(t);v,t=weld(v[t]);source=dict(sourcePosition=v[t],sourceMaterial=np.array(m),sourceNormal=np.broadcast_to([0,0,1.],(len(t),3,3)))
    control=dict(position=v,triangles=t,sourceFace=np.arange(len(t)),sourceBarycentric=np.broadcast_to(np.eye(3),(len(t),3,3)))
    return source,control


class FeatureTests(unittest.TestCase):
    def test_detects_closed_contact_and_open_mesh_boundary_with_arbitrary_ids(self):
        s,c=fixture();a=analyze(s,c,role_overrides={'17':'skin','3':'cloth'})
        contacts=[x for x in a['curves'] if x['kind']=='material_boundary'];self.assertEqual(len(contacts),1);self.assertTrue(contacts[0]['closed']);self.assertEqual(len(contacts[0]['vertices']),8)
        self.assertEqual(len([x for x in a['curves'] if x['kind']=='open_boundary']),1);self.assertEqual(a['warnings'],[])

    def test_feature_geometry_is_independent_of_world_position_and_orientation(self):
        s,c=fixture();roles={'17':'skin','3':'cloth'};a=analyze(s,c,role_overrides=roles)
        R=np.array([[0,0,1],[1,0,0],[0,1,0.]]);shift=np.array([500.,-1200.,89.]);s2=dict(s);s2['sourcePosition']=s['sourcePosition']@R.T+shift;c2=dict(c);c2['position']=c['position']@R.T+shift
        b=analyze(s2,c2,role_overrides=roles)
        self.assertEqual(a['summary'],b['summary']);self.assertAlmostEqual(a['profileRadiusMm'],b['profileRadiusMm'])
        self.assertEqual(set(a['featureVertices']),set(b['featureVertices']));self.assertEqual(set(a['reconstructionProtectedVertices']),set(b['reconstructionProtectedVertices']))

    def test_unknown_roles_are_reported_and_do_not_become_skin(self):
        s,c=fixture();a=analyze(s,c);self.assertEqual(a['skinFace'],[]);self.assertEqual(len(a['warnings']),2)

    def test_branch_chains_cover_each_edge_once(self):
        edges=[(0,1),(1,2),(1,3),(3,4),(4,1),(5,6),(6,7),(7,5)];result=chains(edges);seen=[]
        for ids,closed in result:
            seen.extend(tuple(sorted(x)) for x in zip(ids[:-1],ids[1:]))
            if closed:seen.append(tuple(sorted((ids[-1],ids[0]))))
        self.assertEqual(sorted(seen),sorted(tuple(sorted(x)) for x in edges))

    def test_uv_lookup_rejects_overlapping_distinct_targets(self):
        uv=np.array([[[0.,0],[1,0],[0,1]]]*2);surface=np.dstack([uv,np.zeros((2,3))]);surface[1,:,2]=1.
        f,_,amb=lookup(uv,np.array([[.2,.2]]),surface);self.assertEqual(f[0],-1);self.assertEqual(amb,[0])
        surface[1]=surface[0];f,_,amb=lookup(uv,np.array([[.2,.2]]),surface);self.assertGreaterEqual(f[0],0);self.assertEqual(amb,[])

    def test_open_and_closed_curve_identity_fit(self):
        p=np.array([[0.,0,0],[1,1,0],[2,0,0],[1,-1,0]]);R=np.broadcast_to(np.eye(3),(4,3,3));fixed=np.array([True,False,True,False])
        for closed in [False,True]:
            ids,q,reports=curve_fit(p,p,R,[dict(id='arbitrary',vertices=list(range(4)),closed=closed)],fixed)
            np.testing.assert_allclose(q,p,atol=1e-10);np.testing.assert_array_equal(q[fixed],p[fixed])

    def test_rigid_body_field_and_postprocess_identity(self):
        s,c=fixture();p=c['position'];t=c['triangles'];R=np.array([[0,-1.,0],[1,0,0],[0,0,1.]]);q=p@R.T+[5.,8.,-3.]
        rotations=body_rotations(p,q,t);np.testing.assert_allclose(rotations,np.broadcast_to(R,rotations.shape),atol=1e-9)
        *_,Q,rhs=curvature_system(p,t,q,rotations);correction=spsolve(Q.tocsc(),rhs);self.assertLess(abs(correction).max(),1e-8)

    def test_analysis_rejects_a_different_mesh_lineage(self):
        _,control=fixture()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'control.npz';np.savez_compressed(path,**control);a=dict(inputHashes={str(path):digest(path)})
            validate_analysis_mesh(control,a);wrong=dict(control);wrong['sourceFace']=control['sourceFace'][::-1]
            with self.assertRaisesRegex(ValueError,'lineage'):validate_analysis_mesh(wrong,a)

if __name__=='__main__':unittest.main()
