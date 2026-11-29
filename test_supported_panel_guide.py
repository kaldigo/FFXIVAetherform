"""Source-driven panels must inherit supports without local body attraction."""
import unittest,json
from pathlib import Path
import numpy as np
from supported_panel_guide import guide,proper_fit
from garment_analysis import digest


def panel():
    p=np.array([[x,y,.001*x*x+.0002*y*y] for y in np.linspace(0,100,8) for x in np.linspace(-40,40,7)]);t=[]
    for j in range(7):
        for i in range(6):
            a=j*7+i;t.extend([[a,a+1,a+8],[a,a+8,a+7]])
    return p,np.array(t),p[:,1]>75


class PanelMathTests(unittest.TestCase):
    def test_rigid_support_motion_reproduces_source_form(self):
        p,t,fixed=panel();angle=.24;R=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]]);expected=p@R.T+[4.,-7.,3.];current=expected.copy();current[~fixed,2]+=10*np.sin(p[~fixed,1]/20)
        result,_=guide(p,t,current,np.ones(len(t),bool),fixed);np.testing.assert_allclose(result,expected,atol=1e-8);np.testing.assert_array_equal(result[fixed],current[fixed])

    def test_panel_interior_does_not_supply_body_data(self):
        p,t,fixed=panel();a=p+[1.,2.,3.];b=a.copy();b[~fixed]+=np.array([20.,-15.,60.])
        first,_=guide(p,t,a,np.ones(len(t),bool),fixed,orientation_rotation=np.eye(3));second,_=guide(p,t,b,np.ones(len(t),bool),fixed,orientation_rotation=np.eye(3));np.testing.assert_array_equal(first,second)

    def test_collinear_supports_require_orientation_evidence(self):
        p=np.array([[0.,0,0],[10,0,0],[20,0,0]])
        with self.assertRaisesRegex(ValueError,'second direction'):proper_fit(p,p,np.ones(3))

    def test_component_without_support_is_rejected(self):
        p,t,fixed=panel()
        with self.assertRaisesRegex(ValueError,'no fixed support'):guide(p,t,p,np.ones(len(t),bool),np.zeros(len(p),bool))


@unittest.skipUnless(Path('outputs/ao-dai-supported-skirt-bind-pose-v1/mesh.npz').exists(),'Local Ao Dai trial unavailable')
class AoDaiTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=Path('outputs/ten-piece-generic-v2/c0201e6043_top/run');cls.out=Path('outputs/ao-dai-supported-skirt-bind-pose-v1');cls.old=np.load(cls.base/'postprocess/mesh.npz');cls.new=np.load(cls.out/'mesh.npz');cls.d=np.load(cls.out/'guide.npz')

    def test_waist_skin_and_unchanged_regions_are_exact(self):
        d=self.d;old=self.old['position'];new=self.new['position'];np.testing.assert_array_equal(new[d['fixedVertex']],old[d['fixedVertex']]);np.testing.assert_array_equal(new[d['bodyDrivenVertex']],old[d['bodyDrivenVertex']]);a=np.load(self.base/'refit/attachments.npz');np.testing.assert_array_equal(new[a['uvBackedVertex']],old[a['uvBackedVertex']])

    def test_payload_and_native_lineage_are_unchanged(self):
        for key in self.old.files:
            if key!='position':np.testing.assert_array_equal(self.old[key],self.new[key])

    def test_transfer_replays_source_and_covers_all_faces(self):
        r=json.loads(Path('outputs/ao-dai-support-analysis-v2/transfer-report.json').read_text());self.assertLess(r['sourceReplayMaximumMm'],1e-6);self.assertEqual(r['unmappedFaces'],0)

    def test_source_metric_and_orientation_are_improved(self):
        r=json.loads((self.out/'report.json').read_text());old=json.loads(Path('outputs/ao-dai-supported-skirt-v1/report.json').read_text());self.assertLess(r['edgeRelativeLengthError']['p95'],.05*old['edgeRelativeLengthError']['current']['p95']);audit=json.loads((self.out/'shape-audit.json').read_text());self.assertEqual(audit['sourceRelativeRearOrientationDisagreements']['supportDriven'],0);self.assertEqual(r['collapsedTriangles'],0)

    def test_existing_trial_and_source_files_have_not_changed(self):
        for p,sha in json.loads(Path('outputs/ao-dai-supported-skirt-v1/report.json').read_text())['inputHashes'].items():self.assertEqual(digest(p),sha,p)
        m=json.loads(Path('ten-piece-shape-review.json').read_text())
        for a in m['artifacts'].values():self.assertEqual(digest(a['path']),a['sha256'],a['path'])
        for case in m['cases']:
            for a in case['artifacts'].values():self.assertEqual(digest(a['path']),a['sha256'],a['path'])

if __name__=='__main__':unittest.main()
