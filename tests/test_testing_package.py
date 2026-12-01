import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from package_testing import candidate_manifest

class TestingPackage(unittest.TestCase):
    def test_only_testing_links_and_version_change(self):
        stable=[dict(InternalName='Aetherform',AssemblyVersion='0.4.0.41')];before=copy.deepcopy(stable)
        result=candidate_manifest(dict(InternalName='Aetherform'),stable,'testing-v0.4.0.42')
        self.assertEqual(stable,before)
        self.assertEqual(result['AssemblyVersion'],'0.4.0.42')
        for key in ['DownloadLinkInstall','DownloadLinkUpdate','DownloadLinkTesting']:
            self.assertEqual(result[key],'https://github.com/kaldigo/FFXIVAetherform/releases/download/testing-v0.4.0.42/Aetherform.zip')
    def test_reject_wrong_identity_or_downgrade(self):
        stable=[dict(InternalName='Aetherform',AssemblyVersion='0.4.0.41')]
        for identity,tag in [('Other','testing-v0.4.0.42'),('Aetherform','testing-v0.4.0.41'),('Aetherform','v0.4.0.42'),('Aetherform','testing-v0.4.0.99999')]:
            with self.subTest(identity=identity,tag=tag),self.assertRaises(ValueError):candidate_manifest(dict(InternalName=identity),stable,tag)

if __name__=='__main__':unittest.main()
