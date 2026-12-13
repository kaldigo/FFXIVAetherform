import hashlib
import json
from pathlib import Path
import unittest
import zipfile


class MovementBank(unittest.TestCase):
    def test_all_supported_routes_ship(self):
        root = Path(__file__).resolve().parents[1] / 'runtime' / 'movement'
        with zipfile.ZipFile(root / 'movement.zip') as archive:
            catalog = json.loads(archive.read('manifest.json'))
            regions = catalog['regional']
            self.assertEqual(set(catalog['routes']), {'XS', 'S', 'M', 'L'})
            tables = list(regions['templates'].values())
            for size in catalog['routes'].values():
                self.assertCountEqual(size, regions['choices']['breasts'])
                for routes in size.values():
                    self.assertEqual(len(routes), 8)
                    tables.append(routes)
            for routes in tables:
                for game, path in routes.items():
                    self.assertIn('/skeleton/base/', game)
                    self.assertEqual(hashlib.sha256(archive.read(path)).hexdigest(), Path(path).stem)
            self.assertIn('hair.npz', archive.namelist())
            self.assertIn('stomach.npz', archive.namelist())
