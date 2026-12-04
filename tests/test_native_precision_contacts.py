"""Native precision is local evidence, never a larger clipping tolerance."""
import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime/refit'),str(ROOT/'tools/zone-analysis')]
from native_precision_contact_neighborhood import proof

class NativePrecisionContacts(unittest.TestCase):
    def setUp(self):
        data=json.loads((ROOT/'tests/fixtures/native-precision-contact.json').read_text())
        self.source=np.asarray(data['source']);self.target=np.asarray(data['target'])

    def test_duplicate_corner_contact_is_confined_to_native_precision(self):
        s=self.source.copy();q=self.target.copy();result=proof(*q,*s)
        self.assertIsNotNone(result)
        self.assertLess(result['boundMm'],.001)
        self.assertLessEqual(result['intersectionRadiusMm'],result['boundMm'])
        self.assertLessEqual(result['packedIntersectionRadiusMm'],result['boundMm'])
        np.testing.assert_array_equal(s,self.source);np.testing.assert_array_equal(q,self.target)

    def test_contact_without_a_source_duplicate_corner_is_not_exempt(self):
        s=self.source.copy();s[1]+=[.01,0,0]
        self.assertIsNone(proof(*self.target,*s))

    def test_nonlocal_intersection_is_not_exempt(self):
        q=self.target.copy();q[1,0]+=[0,.1,0]
        self.assertIsNone(proof(*q,*self.source))

if __name__=='__main__':unittest.main()
