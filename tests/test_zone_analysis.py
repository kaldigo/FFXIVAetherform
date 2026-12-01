"""Structural counterexamples; no game fixtures or old operation labels."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from zone_surfaces import Source,recover
from garment_zones import analyze
from zone_attachments import detect_features


def fixture(p,t,mesh=None,skin=None,weights=None):
    p=np.asarray(p,float);t=np.asarray(t,int);n=len(t)
    return Source(p,t,np.tile([1.,0],(n,1)) if weights is None else np.asarray(weights,float),np.zeros(n,int) if mesh is None else np.asarray(mesh),3*np.arange(n),np.zeros(n,bool) if skin is None else np.asarray(skin),np.array(['cloth']*n),['body','j_sk_f_a_l'])


def continuous_garment(nx=7,ny=19):
    p=[];t=[]
    for y in np.linspace(0,200,ny):
        for x in np.linspace(-50,50,nx):p.append([x,y,2+max(0,100-y)*.45])
    for y in range(ny-1):
        for x in range(nx-1):
            a=y*nx+x;b=a+1;c=a+nx;d=c+1;t.extend([[a,b,c],[b,d,c]])
    p=np.asarray(p);t=np.asarray(t);mass=np.clip((110-p[t].mean(1)[:,1])/30,0,1)
    return fixture(p,t,weights=np.c_[1-mass,mass])


def body_plane():return np.array([[[-500,-500,0],[500,-500,0],[-500,500,0]],[[500,-500,0],[500,500,0],[-500,500,0]]],float)


class SurfaceRecovery(unittest.TestCase):
    def test_uv_split_recovers_one_sheet(self):
        s=fixture([[0,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[3,4,5]])
        r=recover(s);self.assertEqual(len(r['sheets']),1);self.assertEqual(len(r['seams']),1)

    def test_coincident_duplicate_front_faces_are_not_welded(self):
        s=fixture([[0,0,0],[1,0,0],[0,1,0]]*2,[[0,1,2],[3,4,5]])
        self.assertEqual(len(recover(s)['sheets']),2)

    def test_double_sided_uv_splits_keep_two_continuous_sheets(self):
        base=np.array([[0,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,0],[0,1,0]])
        s=fixture(np.r_[base,base],[[0,1,2],[3,4,5],[6,8,7],[9,11,10]])
        r=recover(s);self.assertEqual(len(r['sheets']),2);self.assertEqual(sorted(map(len,r['sheets'])),[2,2])

    def test_proximity_does_not_create_hard_attachment_or_weld(self):
        p=np.array([[0,0,0],[10,0,0],[0,10,0]],float);s=fixture(np.r_[p,p+[0,0,1]],[[0,1,2],[3,4,5]],mesh=[0,1])
        r=recover(s);self.assertEqual(len(r['sheets']),2)
        features,audit=detect_features(s,r,np.array([0,1]))
        self.assertTrue(features);self.assertFalse(any(f['useAsHardAttachment'] for f in features));self.assertEqual(audit['hardAttachmentsInferredFromProximity'],0)

    def test_shared_skin_cloth_edge_is_retained_independently(self):
        s=fixture([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],[[0,1,2],[1,3,2]],skin=[False,True])
        r=recover(s);self.assertEqual(len(r['attachments']),1);self.assertEqual(r['attachments'][0]['kind'],'native-shared-boundary')


class ZoneInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=continuous_garment();cls.original=cls.source.position.copy();cls.result,cls.arrays=analyze(cls.source,body_plane(),max_zones=4)

    def test_continuous_surface_has_fitted_and_hanging_zones(self):
        modes={z['model'] for z in self.result['zones']};self.assertEqual(modes,{'body-relative','supported-sheet'})
        self.assertLessEqual(len(self.result['zones']),4)

    def test_source_unchanged_and_faces_covered(self):
        np.testing.assert_array_equal(self.original,self.source.position);self.assertTrue((self.arrays['zone']>=0).all())
        faces=[f for z in self.result['zones'] for f in z['sourceFaces']];self.assertEqual(sorted(faces),list(range(len(self.source.triangles))))

    def test_support_probes_retain_roots_and_translation(self):
        for z in self.result['zones']:
            for probe in z['probes'].values():self.assertLess(probe['rootErrorMm'],1e-6)
            self.assertLess(z['probes']['translation']['maximumEdgeStretch'],1e-8)

    def test_no_legacy_classification_required(self):
        self.assertFalse(self.result['invariants']['legacyBehaviourLabelsUsed']);self.assertFalse(self.result['invariants']['requiresManualLabels'])
        self.assertTrue(self.result['hypotheses'][0]['alternatives'])

    def test_transition_is_one_coherent_band_not_proximity_patches(self):
        field=self.arrays['transitionSupportWeight'];self.assertTrue(np.isfinite(field).all());self.assertTrue(((field>=0)&(field<=1)).all())
        self.assertTrue(self.result['transitions'])
        for transition in self.result['transitions']:
            self.assertTrue(transition['supportDegreesShared']);self.assertFalse(transition['overlapFaces'])

    def test_denser_surface_keeps_broad_behaviour(self):
        s=continuous_garment(13,37);result,arrays=analyze(s,body_plane(),max_zones=4)
        centres=s.position[s.triangles].mean(1);models=np.array([result['zones'][i]['model'] for i in arrays['zone']])
        self.assertGreater(np.mean(models[centres[:,1]<60]=='supported-sheet'),.95)
        self.assertGreater(np.mean(models[centres[:,1]>140]=='body-relative'),.95)

    def test_articulated_panel_is_not_body_following_just_because_it_is_close(self):
        s=continuous_garment();s.position[:,2]=2.
        result,arrays=analyze(s,body_plane(),max_zones=4);centres=s.position[s.triangles].mean(1)
        models=np.array([result['zones'][i]['model'] for i in arrays['zone']])
        self.assertGreater(np.mean(models[centres[:,1]<60]=='supported-sheet'),.95)
        self.assertGreater(np.mean(models[centres[:,1]>140]=='body-relative'),.95)

    def test_rigged_tube_has_articulated_shell_hypothesis(self):
        points=[];triangles=[];ns=12
        for x in np.linspace(-120,120,9):
            for a in np.linspace(0,2*np.pi,ns,endpoint=False):points.append([x,25*np.cos(a),30+25*np.sin(a)])
        for i in range(8):
            for j in range(ns):
                a=i*ns+j;b=i*ns+(j+1)%ns;c=a+ns;d=b+ns;triangles.extend([[a,b,c],[b,d,c]])
        s=fixture(points,triangles);s.bone_names=['j_ude_a_l','j_sk_f_a_l']
        result,_=analyze(s,body_plane(),max_zones=4)
        self.assertIn('articulated-shell',{z['model'] for z in result['zones']})

    def test_translation_and_rotation_do_not_change_behaviour(self):
        s=copy.deepcopy(self.source);angle=.39;rotation=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        s.position=s.position@rotation.T+[131,-47,88];body=body_plane()@rotation.T+[131,-47,88]
        result,arrays=analyze(s,body,up=rotation@np.array([0,1,0]),max_zones=4)
        old=np.array([self.result['zones'][i]['model'] for i in self.arrays['zone']]);new=np.array([result['zones'][i]['model'] for i in arrays['zone']]);np.testing.assert_array_equal(old,new)


if __name__=='__main__':unittest.main()
