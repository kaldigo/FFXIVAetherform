"""V5 release checks. No installed game data or live character is required."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'runtime' / 'v5'


class WorkerTests(unittest.TestCase):
    def test_compile_for_runtime(self):
        for path in HERE.glob('*.py'):
            with self.subTest(name=path.name):
                tree = ast.parse(path.read_bytes(), filename=str(path), feature_version=(3, 10))
                compile(tree, str(path), 'exec')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(engine=tmp.name, originals={}, geometry=tmp.name, runtime=tmp.name,
                        skeleton=str(self.root/'skeleton.json'), layout='female',
                        sourceModel=201, matrices={}, checkpoints=str(self.root/'checkpoints'))
        request = self.root/'request.json'
        request.write_text(json.dumps(self.cfg))
        self.enter_patch(patch.object(sys, 'path', [str(HERE), *sys.path]))
        self.enter_patch(patch.object(sys, 'argv', ['worker.py', str(request)]))
        # Isolate the worker's single-request modules from the V4 tests.
        self.enter_patch(patch.dict(sys.modules))
        for mod in ('stage_cache', 'body_inputs', 'batch', 'terminal_input', 'profile_geometry',
                    'fixed_connections', 'slot_curve'):
            sys.modules.pop(mod, None)
        import stage_cache
        self.cache = stage_cache

    def enter_patch(self, ctx):
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_stage_keys(self):
        c = self.cache
        source = self.root/'model'
        source.write_bytes(b'source')
        snap = self.root/'snapshot.json'
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        snap.write_text(json.dumps(dict(sha256=sha, sourcePath=str(source))))
        item = dict(id='item', slot='_sho', path=str(snap), hash=sha, mask=1023, nativeEvidence={}, eq=0)
        analysis = c.analysis_key(item)
        fit = c.fitting_key(analysis, item)
        self.assertNotEqual(c.analysis_key(dict(item, mask=0)), analysis)
        self.assertNotEqual(c.fitting_key(analysis, dict(item, eq=4<<32)), fit)
        c.body_inputs.selected()['matrices'] = {'joint': [1.0]}
        self.assertEqual(c.analysis_key(item), analysis)
        self.assertNotEqual(c.fitting_key(analysis, item), fit)
        self.assertNotEqual(c.movement_key(fit, 'a'), c.movement_key(fit, 'b'))
        (self.root/'fitting.npz').write_bytes(b'new shape')
        self.assertEqual(c.analysis_key(item), analysis)
        self.assertNotEqual(c.fitting_key(analysis, item), fit)

    def test_checkpoint_integrity(self):
        c = self.cache
        path = self.root/'entry.zip'
        data = {'meta': b'example', 'mesh': b'check'}
        c.publish(path, 'valid', data)
        self.assertEqual(c.unpack(path, 'valid', data), data)
        with self.assertRaises(ValueError):
            c.unpack(path, 'wrong', data)
        with self.assertRaises(ValueError):
            c.unpack(path, 'valid', ['mesh'])

    def test_limb_cuts_and_packed_weights(self):
        from terminal_input import level, coverage
        from profile_geometry import pack
        for slot, shift in (('_glv', 24), ('_sho', 32)):
            for flags, expected in ((0, 0), (2, 0), (4, 1), (6, 2)):
                self.assertEqual(level(slot, flags << shift), expected)
            with self.assertRaises(ValueError):
                coverage({'slot': slot})
        rows = np.array([[1.0]*10, [0.0]*9+[1.0]])
        weights = pack(rows)
        self.assertTrue(np.all(weights.sum(axis=1) == 255))
        self.assertEqual(np.count_nonzero(weights[0]), 8)
        self.assertEqual(weights[1, -1], 255)
        with self.assertRaises(ValueError):
            pack(np.zeros_like(rows))
