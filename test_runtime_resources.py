import gzip,hashlib,json,struct,unittest
from pathlib import Path
import numpy as np


class RuntimeResourceTests(unittest.TestCase):
    def test_morph_keeps_vanilla_template_and_size_bindings_share_its_addresses(self):
        root=Path(__file__).resolve().parent/'resources/runtime-correspondence'
        manifest=json.loads((root/'manifest.json').read_text())
        for name,expected in manifest['outputs'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),expected)
        data=gzip.decompress((root/'NativeMorph.map.gz').read_bytes());magic,nv,nf,upper,lower=struct.unpack_from('<4s4i',data)
        self.assertEqual(magic,b'AFW2');self.assertEqual((nv,nf),(14420,28746))
        end=20+nv*24+nf*12
        self.assertEqual(hashlib.sha256(data[20:end]).hexdigest(),manifest['vanillaTemplateGeometrySha256'])
        self.assertTrue(manifest['vanillaTemplateTopologyAndRestPreserved'])
        for path in (root/'WrapSizes').glob('*.gz'):
            size=gzip.decompress(path.read_bytes())
            self.assertEqual(struct.unpack_from('<4s3i',size),(b'AFS1',nv,upper,lower))
            self.assertEqual(size[16:],data[end:])
        hosts=np.frombuffer(data,'<i4',nv,end);bary=np.frombuffer(data,'<f4',nv*3,end+nv*4).reshape(-1,3)
        self.assertGreaterEqual(hosts.min(),0);self.assertLess(hosts.max(),upper+lower)
        np.testing.assert_allclose(bary.sum(1),1,atol=1e-7)

if __name__=='__main__':unittest.main()
