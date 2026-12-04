import unittest
import numpy as np
from mesh_corner_groups import corner_groups


class CornerGroupsTests(unittest.TestCase):
    def test_preserves_vertex_and_incident_corner_order_with_mask(self):
        vertex=np.array([8,2,8,3,2,8,3,1])
        mask=np.array([True,True,False,False,True,True,True,False])
        for selected in (None,mask):
            expected=[(v,np.flatnonzero((vertex==v)&(True if selected is None else selected)).tolist()) for v in np.unique(vertex if selected is None else vertex[selected])]
            actual=[(v,hits.tolist()) for v,hits in corner_groups(vertex,selected)]
            self.assertEqual(actual,expected)

    def test_empty_selection_has_no_groups(self):
        self.assertEqual(list(corner_groups(np.array([],int))),[])
        self.assertEqual(list(corner_groups(np.arange(4),np.zeros(4,bool))),[])
