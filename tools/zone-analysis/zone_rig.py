"""Shared native rig families used by classification and carrier analysis."""
import numpy as np


def bone_families(names):
    names=[str(n).lower() for n in names]
    arm_prefix=('j_ude','j_te','j_oya_','j_hito_','j_naka_','j_kusu_','j_ko_','n_hhiji','n_hiji','n_hkata','n_hte')
    arm=np.array([n.startswith(arm_prefix) for n in names],bool)
    leg=np.array([n.startswith(('j_asi','j_sune','n_hiza')) for n in names],bool)
    shoulder=np.array([n.startswith('j_sako') for n in names],bool)
    armor=np.array(['armor' in n for n in names],bool)
    cloth=np.array([n.startswith(('j_sk_','n_suso','j_suso')) for n in names],bool)
    return dict(arm=arm,leg=leg,shoulder=shoulder,armor=armor,cloth=cloth,limb=arm|leg|armor)
