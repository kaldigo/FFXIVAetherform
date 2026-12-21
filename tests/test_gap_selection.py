"""Automatic neutral reconstruction selection must commit a single coherent candidate."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gap_trial
from shared_reconstruction import prefer_shared, select_reconstruction


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.panel = []
        self.first = 'stalled'
        self.calls = []
        self.saved = gap_trial.registry.copy()
        self.addCleanup(gap_trial.registry.update, self.saved)
        self.addCleanup(gap_trial.registry.clear)

    def solve(self, folder, panel, shared):
        self.calls.append(shared)
        panel.append(shared)
        gap_trial.registry[None] = {shared}
        folder.mkdir()
        result = dict(reason='repaired' if shared else self.first, pairs=[10,0])
        (folder/'source-gap.json').write_text(json.dumps(result))
        (folder/'test').write_text(str(shared))

    def check(self, expected, trial):
        with patch('shared_reconstruction.neutral_score',
                   side_effect=[dict(crossings=10,folds=0),trial]):
            panel = select_reconstruction(self.root,self.solve,self.panel,None,[])
        self.assertEqual(panel,[expected])
        self.assertEqual(gap_trial.registry[None],{expected})
        self.assertEqual((self.root/'reconstruction/test').read_text(),str(expected))
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_skip_success_and_partial(self):
        self.first = 'partial'
        self.check(False,None)
        self.assertEqual(self.calls,[False])

    def test_improved_candidate_commits(self):
        self.check(True,dict(crossings=2,folds=0))

    def test_reject_extra_fold(self):
        self.check(False,dict(crossings=0,folds=1))

    def test_failed_candidate_restores_registration(self):
        self.check(False,ValueError('infeasible'))

    def test_failed_orientation_requires_less_initial_stress(self):
        self.first = 'orientation'
        self.check(False,dict(crossings=2,folds=0))

    def test_reject_tie(self):
        self.assertFalse(prefer_shared(dict(reason='stalled',crossings=5,folds=1),
                                       dict(crossings=5,folds=0)))
