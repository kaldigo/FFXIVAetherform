import unittest
from types import SimpleNamespace
import numpy as np
from zone_rig import bone_families
from garment_zones import model_scores

class RigFamilies(unittest.TestCase):
    def test_fingers_belong_to_the_hand_chain_without_matching_the_pelvis(self):
        names=['j_oya_a_l','j_hito_a_r','j_naka_b_l','j_kusu_a_l','j_ko_b_r','j_kosi','j_sebo_a','j_sk_a_l']
        family=bone_families(names)
        np.testing.assert_array_equal(family['arm'],[True]*5+[False]*3)
        self.assertTrue(family['cloth'][-1])
        self.assertFalse(family['limb'][-1])

    def scores(self,names,weights):
        source=SimpleNamespace(position=np.array([[0.,0,0],[40,0,0],[0,10,0],[40,10,0]]),triangles=np.array([[0,1,2],[1,2,3]]),weights=np.asarray(weights,float),bone_names=names)
        surface=dict(area=np.array([200.,200.]),normal=np.array([[0.,0,1],[0,0,-1]]))
        support=dict(vertices=[0,1,2],heightFraction=1.,evidence='zone-continuation')
        return model_scores(source,surface,np.array([0,1]),support,np.array([35.,35.]),np.zeros(2))

    def test_distributed_arm_rig_drives_a_loose_limb_surface(self):
        score=self.scores(['j_ude_a_l','j_te_l'],[[1,0],[0,1]])
        self.assertEqual(score['selected'],'articulated-shell')
        self.assertGreater(score['evidence']['distributedArmRigEvidence'],0.)

    def test_a_single_joint_does_not_turn_a_supported_detail_into_a_limb_shell(self):
        self.assertEqual(self.scores(['j_te_l'],[[1],[1]])['selected'],'supported-sheet')

    def test_leg_weights_alone_do_not_override_hanging_sheet_evidence(self):
        self.assertEqual(self.scores(['j_asi_a_l','j_sune_l'],[[1,0],[0,1]])['selected'],'supported-sheet')
