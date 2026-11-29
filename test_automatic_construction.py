"""Construction intent applies to all classified panels without outfit selectors."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from garment_deformation import classify_with_policy
from garment_automatic_construction import build_policy


class AutomaticConstructionTests(unittest.TestCase):
    def test_explicit_hanging_intent_overrides_interior_body_proximity_but_not_skin(self):
        body,supported=classify_with_policy(np.array([1,2,4,32,1]),np.array([7,7,7,7,8]),dict(hangingSourceRegions=[7]))
        np.testing.assert_array_equal(body,[0,0,0,1,1]);np.testing.assert_array_equal(supported,[1,1,1,0,0])

    def test_all_hanging_regions_are_routed_without_direction_or_size_filters(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source.npz';control=root/'control.npz';parts=root/'parts.json';p=np.array([[0.,0,0],[1,0,0],[0,1,0],[4,0,0],[5,0,0],[4,1,0]]);t=np.array([[0,1,2],[3,4,5]])
            np.savez_compressed(source,sourcePosition=p[t],sourceMesh=np.zeros(2,int),sourceModelHash=np.array('fixture'));np.savez_compressed(control,position=p,triangles=t,sourceFace=np.arange(2),sourceBarycentric=np.tile(np.eye(3),(2,1,1)));parts.write_text(json.dumps(dict(parts=[dict(id=7,role='hanging panel'),dict(id=99,role='hanging panel')])))
            with patch('garment_automatic_construction.transfer',return_value=(dict(operations=np.array([1,4]),sourceRegion=np.array([7,99])),dict(unmappedFaces=0))):
                path,report=build_policy(source,control,dict(compiled='unused',denseSource='unused',parts=str(parts)),root/'out')
            policy=json.loads(path.read_text());self.assertEqual(policy['hangingSourceRegions'],[7,99]);self.assertEqual(policy['supportDomains'][0]['sourceRegions'],[7,99]);self.assertEqual(policy['supportDomains'][0]['minimumRelativeArea'],0.)
            self.assertNotIn('centroidHalfspace',policy['supportDomains'][0])


if __name__=='__main__':unittest.main()
