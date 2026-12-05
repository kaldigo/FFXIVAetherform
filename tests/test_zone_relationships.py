"""Counterexamples for supports, carrier ownership and verified symmetry."""
from pathlib import Path
import sys
import unittest
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from zone_surfaces import Source,recover
from garment_zones import analyze,model_scores,boundary_for
from zone_structure import frame,shape,discover
from zone_symmetry import detect,choose,balanced_disagreement
from zone_carriers import resolve


def source(p,t,weights=None,names=None):
    p=np.asarray(p,float);t=np.asarray(t,int);n=len(t)
    return Source(p,t,np.tile([1.,0],(n,1)) if weights is None else np.asarray(weights,float),np.zeros(n,int),np.arange(n)*3,np.zeros(n,bool),np.array(['cloth']*n),names or ['body','j_sk_f_a_l'])


def plane():return np.array([[[-200,-200,0],[200,-200,0],[-200,200,0]],[[200,-200,0],[200,200,0],[-200,200,0]]],float)


def zone(i,faces,model,area):return dict(id=i,sheet=i,sourceFaces=faces,model=model,areaMm2=area,models={},probes={},uncertain=False)


class Relationships(unittest.TestCase):
    def test_sparse_accessory_keeps_whole_piece_role_on_near_contact_regions(self):
        s=source([[-10,0,2],[10,0,2],[-10,40,2],[10,40,2]],[[0,1,2],[1,3,2]])
        surface=recover(s);f=np.arange(2);up=np.array([0.,1,0]);ctx=dict(origin=np.zeros(3),a=np.array([1,0,0]),b=np.array([0,0,1]),up=up,sparseFaces=np.ones(2,bool),sparseClearanceMm=np.full(2,9.),level=None)
        support=boundary_for(s,surface,f,np.zeros(2),up)
        scores=model_scores(s,surface,f,support,np.full(2,2.),np.zeros(2),ctx)
        self.assertEqual(scores['selected'],'supported-sheet')
        ctx['sparseClearanceMm'][:]=2.
        scores=model_scores(s,surface,f,support,np.full(2,2.),np.zeros(2),ctx)
        self.assertEqual(scores['selected'],'body-relative')

    def test_narrow_limb_trim_uses_attached_root_despite_free_end_clearance(self):
        p=[[-40,0,0],[40,0,0],[-40,200,0],[40,200,0],[-3,0,20],[3,0,20],[-3,140,0],[3,140,0]]
        s=source(p,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]],names=['j_sune_l','unused']);surface=recover(s)
        zones=[zone(0,[0,1],'articulated-shell',16000),zone(1,[2,3],'supported-sheet',850)]
        zones[1]['support']=dict(vertices=[6,7]);zones[1]['models']['structuralShape']=shape(s,surface,np.array([2,3]),dict(origin=np.zeros(3),a=np.array([1,0,0]),b=np.array([0,0,1]),up=np.array([0,1,0])))
        before=s.position.copy();records,_=resolve(s,surface,zones,np.array([0,0,1,1]))
        self.assertEqual(zones[1].get('effectiveModel'),'articulated-shell');self.assertEqual(records[0]['kind'],'articulated-trim');np.testing.assert_array_equal(before,s.position)

    def test_formed_tab_is_supported_by_drape_instead_of_independent_shell(self):
        p=[[-50,0,0],[50,0,0],[-50,200,0],[50,200,0],[-10,20,30],[10,20,30],[-10,100,2],[10,100,2]]
        s=source(p,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]],weights=np.tile([0.,1.],(4,1)))
        zones=[zone(0,[0,1],'supported-sheet',20000),zone(1,[2,3],'articulated-shell',1700)];zones[1]['support']=dict(vertices=[6,7]);zones[1]['models']['shapeRetention']='authored broad panel curvature'
        records,_=resolve(s,recover(s),zones,np.array([0,0,1,1]))
        self.assertEqual(zones[1].get('effectiveModel'),'supported-sheet');self.assertEqual(records[0]['kind'],'supported-detail');self.assertEqual(zones[1]['models']['shapeRetention'],'authored broad panel curvature')

    def test_sparse_supported_accessory_does_not_become_applied_body_trim(self):
        p=[[-50,0,0],[50,0,0],[-50,100,0],[50,100,0],[-5,30,2],[5,30,2],[-5,40,2],[5,40,2]]
        s=source(p,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]])
        zones=[zone(0,[0,1],'body-relative',10000),zone(1,[2,3],'supported-sheet',100)];zones[1]['models']['structuralShape']=dict(sparseAccessory=True)
        records,_=resolve(s,recover(s),zones,np.array([0,0,1,1]))
        self.assertEqual(zones[1]['model'],'supported-sheet');self.assertFalse(records)
        zones[1]['models']['structuralShape']={};zones[1]['models']['sparseSourceConstruction']=True
        records,_=resolve(s,recover(s),zones,np.array([0,0,1,1]))
        self.assertEqual(zones[1]['model'],'supported-sheet');self.assertFalse(records)

    def test_large_fitted_region_does_not_hide_small_shell_symmetry_error(self):
        a=np.array([0,0,2]);b=np.array([0,0,0]);weight=np.array([100.,100.,1.])
        self.assertGreater(balanced_disagreement(a,b,weight),.4)
        self.assertEqual(balanced_disagreement(a,a,weight),0.)

    def test_coplanar_symmetry_prefers_corresponding_triangle_not_overlapping_layer(self):
        right_large=np.array([[30,0,0],[50,0,0],[30,20,0.]])
        right_small=np.array([[31,2,0],[43,2,0],[31,12,0.]])
        def reflected(t):return (t*np.array([-1,1,1]))[[0,2,1]]
        points=np.concatenate([reflected(right_large),reflected(right_small),right_small,right_large])
        s=source(points,np.arange(12).reshape(4,3));o,a,b=frame(plane(),np.array([0.,1.,0.]))
        pairs,_=detect(s,recover(s),dict(origin=o,a=a,b=b));matches={tuple(sorted((f,g))) for f,g,_ in pairs}
        self.assertEqual(matches,{(0,3),(1,2)})

    def test_ordered_support_to_hem_rig_transition_is_not_mixed_behaviour(self):
        p=[];t=[]
        for y in np.linspace(0,100,6):p.extend([[-20,y,40],[20,y,40]])
        for row in range(5):a=2*row;t.extend([[a,a+1,a+2],[a+1,a+3,a+2]])
        p=np.array(p);t=np.array(t);cloth=1-p[t].mean(1)[:,1]/100
        s=source(p,t,weights=np.c_[1-cloth,cloth]);surface=recover(s);faces=np.arange(len(t));support=boundary_for(s,surface,faces,np.zeros(len(t)),np.array([0,1,0.]))
        ordered=model_scores(s,surface,faces,support,np.full(len(t),40.),cloth)
        reversed_rig=model_scores(s,surface,faces,support,np.full(len(t),40.),cloth[::-1])
        self.assertLess(ordered['evidence']['hangingRigResidualMixture'],1e-10)
        self.assertGreater(reversed_rig['evidence']['hangingRigResidualMixture'],.1)
        self.assertLess(ordered['supportedSheet'],reversed_rig['supportedSheet'])

    def test_formed_supported_panel_retains_curve_without_armor_bone(self):
        def panel(curve,scale=1.):
            p=[];t=[];n=7
            for y in np.linspace(0,160,n):
                for x in np.linspace(-65,65,n):p.append([x*scale,y*scale,(40+curve*x*x)*scale])
            for row in range(n-1):
                for col in range(n-1):a=row*n+col;b=a+1;c=a+n;t.extend([[a,b,c],[b,c+1,c]])
            return source(p,t,weights=np.tile([0.,1.],(len(t),1)))
        curved=panel(.01);r,_=analyze(curved,plane()*3,max_zones=4)
        self.assertTrue(any(z['models'].get('formedSupportedPanel') and z['model']=='articulated-shell' for z in r['zones']))
        self.assertTrue(all(not z['models']['rigidityIdentifiable'] for z in r['zones']))
        flat=panel(0);r,_=analyze(flat,plane()*3,max_zones=4)
        self.assertEqual({z['model'] for z in r['zones']},{'supported-sheet'})
        large=panel(.01,4.);r,_=analyze(large,plane()*3,max_zones=4)
        self.assertFalse(any(z['models'].get('formedSupportedPanel') for z in r['zones']))

    def test_attachment_fold_separates_cape_despite_shared_torso_weights(self):
        p=[];t=[];n=5
        for y,z in [(100,2),(150,2),(200,2),(180,82),(90,105),(0,125)]:
            p.extend([[x,y,z] for x in np.linspace(-60,60,n)])
        for row in range(5):
            for col in range(n-1):a=row*n+col;b=a+1;c=a+n;t.extend([[a,b,c],[b,c+1,c]])
        s=source(p,t);r,d=analyze(s,plane(),max_zones=4)
        models=np.array([r['zones'][i].get('effectiveModel',r['zones'][i]['model']) for i in d['zone']])
        self.assertTrue(np.all(models[:16]=='body-relative'));self.assertTrue(np.all(models[16:]=='supported-sheet'))
        self.assertTrue(any('fold' in c['method'] for h in r['hypotheses'] for c in h['alternatives']))

    def test_embedded_support_band_separates_thick_bodice_from_drape(self):
        n=16;p=[];bp=[];t=[]
        for y in np.linspace(0,200,21):
            radius=80+.3*max(0,y-100);gear=radius+20+.5*max(0,90-y)
            for a in np.linspace(0,2*np.pi,n,endpoint=False):
                p.append([gear*np.cos(a),y,gear*np.sin(a)]);bp.append([radius*np.cos(a),y,radius*np.sin(a)])
        for i in range(20):
            for j in range(n):a=i*n+j;b=i*n+(j+1)%n;t.extend([[a,b,a+n],[b,b+n,a+n]])
        p=np.array(p);t=np.array(t);height=p[t].mean(1)[:,1]
        weights=np.zeros((len(t),3));weights[height>110,0]=1;weights[(height<=110)&(height>=90),1]=1;weights[height<90,2]=1
        s=source(p,t,weights=weights,names=['j_sebo_b','j_kosi','j_sk_f_a_l']);r,d=analyze(s,np.array(bp)[t],max_zones=4)
        self.assertTrue(any(f['evidence']=='lower boundary of source encircling support band' for f in r['structuralFeatures']))
        models=np.array([r['zones'][i].get('effectiveModel',r['zones'][i]['model']) for i in d['zone']])
        self.assertGreater(np.mean(models[height>130]=='body-relative'),.95);self.assertGreater(np.mean(models[height<70]=='supported-sheet'),.95)

    def test_body_contact_overrides_sparse_accessory_penalty(self):
        s=source([[-10,0,2],[10,0,2],[-10,40,2],[10,40,2]],[[0,1,2],[1,3,2]])
        surface=recover(s);f=np.arange(2);ctx=dict(origin=np.zeros(3),a=np.array([1,0,0]),b=np.array([0,0,1]),up=np.array([0,1,0]),sparseFaces=np.ones(2,bool),level=None)
        support=boundary_for(s,surface,f,np.zeros(2),ctx['up'])
        scores=model_scores(s,surface,f,support,np.full(2,2.),np.zeros(2),ctx)
        self.assertEqual(scores['selected'],'body-relative')
        far=model_scores(s,surface,f,support,np.full(2,30.),np.zeros(2),ctx)
        self.assertEqual(far['selected'],'supported-sheet')
        resting_on_clothing=model_scores(s,surface,f,support,np.full(2,8.),np.zeros(2),ctx)
        self.assertEqual(resting_on_clothing['selected'],'supported-sheet')
        partial=model_scores(s,surface,f,support,np.array([2.,20.]),np.zeros(2),ctx)
        self.assertEqual(partial['selected'],'supported-sheet')

    def test_explicit_armor_joint_supports_short_plate_shell(self):
        s=source([[-10,0,30],[10,0,30],[-10,20,30],[10,20,30]],[[0,1,2],[1,3,2]],weights=[[.5,.5],[.5,.5]],names=['n_hkata_l','n_kataarmor_l'])
        surface=recover(s);f=np.arange(2);support=boundary_for(s,surface,f,np.zeros(2),np.array([0,1,0]))
        scores=model_scores(s,surface,f,support,np.full(2,30.),np.zeros(2))
        self.assertEqual(scores['selected'],'articulated-shell');self.assertEqual(scores['evidence']['armorJointMass'],.5)
        # The same geometry without shell-driver evidence remains unresolved cloth.
        s.bone_names=['j_sebo_b','j_sebo_c']
        scores=model_scores(s,surface,f,support,np.full(2,30.),np.zeros(2))
        self.assertEqual(scores['selected'],'supported-sheet');self.assertFalse(scores['rigidityIdentifiable'])

    def test_cuff_carrier_is_independent_of_angular_zone_partition(self):
        n=16;p=[];t=[]
        for y in [0,100,100,120]:
            p.extend([[10*np.cos(a),y,10*np.sin(a)] for a in np.linspace(0,2*np.pi,n,endpoint=False)])
        for start in [0,2*n]:
            for j in range(n):
                a=start+j;b=start+(j+1)%n;t.extend([[a,b,a+n],[b,b+n,a+n]])
        s=source(p,t,names=['j_ude_a_l','unused']);surface=recover(s)
        zones=[zone(0,list(range(32)),'articulated-shell',surface['area'][:32].sum())]
        for i in range(4):
            faces=list(range(32+i*8,40+i*8));z=zone(i+1,faces,'supported-sheet',surface['area'][faces].sum());z['sheet']=1;zones.append(z)
        labels=np.r_[np.zeros(32,int),np.repeat(np.arange(1,5),8)]
        records,_=resolve(s,surface,zones,labels)
        self.assertTrue(all(z.get('effectiveModel')=='articulated-shell' for z in zones[1:]))
        self.assertTrue(all(z['carrier']['zone']==0 for z in zones[1:]))
        self.assertTrue(any(r.get('continuationScope')=='rig-consistent-physical-sheet' for r in records))

    def test_continuous_fitted_envelope_reaches_its_geometric_support_contour(self):
        n=16;p=[];bp=[];t=[]
        for y in np.linspace(0,200,21):
            body_radius=30+.3*max(0,y-100);radius=body_radius+.7*max(0,100-y)
            for angle in np.linspace(0,2*np.pi,n,endpoint=False):
                p.append([radius*np.cos(angle),y,radius*np.sin(angle)]);bp.append([body_radius*np.cos(angle),y,body_radius*np.sin(angle)])
        for i in range(20):
            for j in range(n):a=i*n+j;b=i*n+(j+1)%n;t.extend([[a,b,a+n],[b,b+n,a+n]])
        p=np.array(p);t=np.array(t);h=p[t].mean(1)[:,1];mass=np.clip((110-h)/20,0,1)
        s=source(p,t,weights=np.c_[1-mass,mass],names=['j_sebo_b','j_sk_f_a_l']);result,arrays=analyze(s,np.array(bp)[t],max_zones=4)
        self.assertTrue(result['structuralFeatures']);self.assertAlmostEqual(result['structuralFeatures'][0]['heightMm'],100,delta=10)
        models=np.array([result['zones'][i].get('effectiveModel',result['zones'][i]['model']) for i in arrays['zone']])
        self.assertGreater(np.mean(models[h>120]=='body-relative'),.95);self.assertGreater(np.mean(models[h<80]=='supported-sheet'),.95)

    def test_two_vertex_edge_can_support_a_small_hanging_part(self):
        s=source([[-5,0,30],[5,0,30],[-5,40,30],[5,40,30]],[[0,1,2],[1,3,2]],weights=[[0,1],[0,1]])
        r,_=analyze(s,plane());self.assertEqual({z['model'] for z in r['zones']},{'supported-sheet'})
        self.assertEqual(len(r['zones'][0]['support']['vertices']),2)
        self.assertLess(r['zones'][0]['probes']['translation']['maximumEdgeStretch'],1e-8)

    def test_applied_part_inherits_its_sheet_not_the_nearby_body(self):
        p=[[-50,0,10],[50,0,10],[-50,100,10],[50,100,10],[-5,30,13],[5,30,13],[-5,40,13],[5,40,13]]
        s=source(p,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]]);surface=recover(s);labels=np.array([0,0,1,1]);zones=[zone(0,[0,1],'supported-sheet',10000),zone(1,[2,3],'body-relative',100)]
        before=s.position.copy();records,audit=resolve(s,surface,zones,labels)
        self.assertEqual(zones[1]['model'],'carrier-relative');self.assertEqual(zones[1]['effectiveModel'],'supported-sheet');self.assertEqual(zones[1]['carrier']['zone'],0)
        self.assertFalse(records[0]['provesMechanicalFastening']);np.testing.assert_array_equal(before,s.position)

    def test_a_pendant_touching_only_at_the_top_does_not_become_applied_trim(self):
        p=[[-50,80,0],[50,80,0],[-50,120,0],[50,120,0],[-3,0,3],[3,0,3],[-3,110,3],[3,110,3]]
        s=source(p,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]]);zones=[zone(0,[0,1],'body-relative',4000),zone(1,[2,3],'supported-sheet',660)]
        resolve(s,recover(s),zones,np.array([0,0,1,1]));self.assertEqual(zones[1]['model'],'supported-sheet')

    def test_verified_twins_share_model_evidence_but_one_sided_part_is_unmatched(self):
        p=[[-30,0,0],[-20,0,0],[-30,10,0],[30,0,0],[30,10,0],[20,0,0],[70,30,0],[80,30,0],[70,40,0]]
        s=source(p,[[0,1,2],[3,4,5],[6,7,8]],weights=[[1,0],[0,1],[0,1]],names=['j_ude_a_l','j_ude_a_r']);surface=recover(s);origin,a,b=frame(plane(),np.array([0,1,0.]))
        pairs,audit=detect(s,surface,dict(origin=origin,a=a,b=b));self.assertTrue(any({f,g}=={0,1} for f,g,_ in pairs));self.assertFalse(any(2 in (f,g) for f,g,_ in pairs))
        work=[]
        for sheet,face in enumerate([0,1]):
            modes=['body-relative','articulated-shell'];costs=[.10,.12] if sheet==0 else [.12,.10];candidates=[]
            for mode,cost in zip(modes,costs):candidates.append([cost,[(np.array([face]),{},dict(selected=mode))],{},{}])
            work.append(dict(sheet=sheet,faces=np.array([face]),candidates=candidates))
        selected,report=choose(s,surface,work,pairs);modes=[work[i]['candidates'][selected[i]][1][0][2]['selected'] for i in range(2)]
        self.assertEqual(modes[0],modes[1]);self.assertEqual(report['disagreementAreaFractionAfter'],0.)

    def test_different_rig_ownership_is_not_forced_symmetric(self):
        s=source([[-30,0,0],[-20,0,0],[-30,10,0],[30,0,0],[30,10,0],[20,0,0]],[[0,1,2],[3,4,5]],weights=[[1,0],[1,0]],names=['j_ude_a_l','j_ude_a_r']);o,a,b=frame(plane(),np.array([0,1,0.]))
        pairs,_=detect(s,recover(s),dict(origin=o,a=a,b=b));self.assertFalse(pairs)

    def test_closed_body_wrap_is_not_called_hanging_merely_for_having_an_offset(self):
        n=16;p=[];t=[]
        for y in [20,30]:
            p.extend([[50*np.cos(a),y,50*np.sin(a)] for a in np.linspace(0,2*np.pi,n,endpoint=False)])
        for j in range(n):a=j;b=(j+1)%n;t.extend([[a,b,a+n],[b,b+n,a+n]])
        s=source(p,t,names=['j_kosi','j_sk_f_a_l']);surface=recover(s);ctx=dict(origin=np.zeros(3),a=np.array([1,0,0]),b=np.array([0,0,1]),up=np.array([0,1,0]),sparseFaces=np.zeros(len(t),bool),level=None)
        f=np.arange(len(t));support=boundary_for(s,surface,f,np.zeros(len(t)),ctx['up']);scores=model_scores(s,surface,f,support,np.full(len(t),30.),np.zeros(len(t)),ctx)
        self.assertTrue(scores['structuralShape']['encirclingWrap']);self.assertEqual(scores['selected'],'body-relative')


if __name__=='__main__':unittest.main()
