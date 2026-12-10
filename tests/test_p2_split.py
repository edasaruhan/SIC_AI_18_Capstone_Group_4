"""Split / CV tests (protocol v1.0 T01-T03, QC-21) on synthetic cohort manifests only."""
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_config as cfg
import p2_split as sp
import p2_synth as sy
from p2_errors import DisabledStageError, SplitError


class SplitPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = sy.manifest()
        cls.s2 = np.arange(9000001, 9000061, dtype=float)
        cls.plan = sp.build_split_plan(cls.m, cls.s2)

    def test_sizes_and_disjointness(self):
        p = self.plan
        self.assertEqual((p['n_cohort'], p['n_dev'], p['n_test']), (497, 397, 100))
        self.assertFalse(set(p['dev_keys']) & set(p['test_keys']))
        self.assertFalse(set(self.s2) & (set(p['dev_keys']) | set(p['test_keys'])))
        self.assertEqual(p['dev_positions'], sorted(p['dev_positions']))     # ascending source order
        self.assertTrue(all(p['qc21'].values()))

    def test_protocol_parameters_reproduced_independently(self):
        s = self.m['stratum'].to_numpy()
        dev, test = train_test_split(np.arange(497), test_size=0.2, shuffle=True, stratify=s, random_state=20261204)
        self.assertEqual(self.plan['dev_positions'], sorted(dev.tolist()))
        self.assertEqual(self.plan['test_positions'], sorted(test.tolist()))
        dev = np.sort(dev)
        outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=20261205)
                     .split(np.zeros(len(dev)), s[dev]))
        for j, (tr, va) in enumerate(outer):
            o = self.plan['outer'][j]
            self.assertEqual((o['train'], o['val']), (tr.tolist(), va.tolist()))
            inner = list(StratifiedKFold(3, shuffle=True, random_state=20261300 + j)
                         .split(np.zeros(len(tr)), s[dev][tr]))
            for k, (a, b) in enumerate(inner):
                self.assertEqual(o['inner'][k]['train'], tr[a].tolist())
                self.assertEqual(o['inner'][k]['val'], tr[b].tolist())
        self.assertEqual(self.plan['protocol']['seed_inner'], list(range(20261300, 20261310)))

    def test_cv_properties(self):
        p = self.plan
        y_dev = self.m['y'].to_numpy()[p['dev_positions']]
        for r in range(2):
            vals = [v for o in p['outer'] if o['repeat'] == r for v in o['val']]
            self.assertEqual(sorted(vals), list(range(397)))                 # each dev participant once
        for o in p['outer']:
            self.assertFalse(set(o['train']) & set(o['val']))
            self.assertGreater(y_dev[o['train']].sum(), 0)
            iv = []
            for inn in o['inner']:
                self.assertTrue(set(inn['train']) | set(inn['val']) <= set(o['train']))
                self.assertGreater(y_dev[inn['train']].sum(), 0)
                iv += inn['val']
            self.assertEqual(sorted(iv), sorted(o['train']))

    def test_deterministic_rebuild_and_hash(self):
        self.assertTrue(sp.deterministic_rebuild_check(self.m, self.plan, self.s2))
        self.assertEqual(len(self.plan['index_sha256']), 64)
        other = sp.build_split_plan(sy.manifest(seed=12), self.s2)
        self.assertNotEqual(other['index_sha256'], self.plan['index_sha256'])

    def test_qc21_detects_corrupted_plans(self):
        import copy
        y = self.m['y'].to_numpy()
        p = copy.deepcopy(self.plan)
        p['outer'][0]['inner'][0]['val'].append(p['outer'][0]['val'][0])     # inner index leaves outer train
        self.assertFalse(sp.qc21_checks(p, y)['inner_indices_within_outer_train'])
        p = copy.deepcopy(self.plan)
        p['test_keys'].append(p['dev_keys'][0])
        self.assertFalse(sp.qc21_checks(p, y)['dev_test_disjoint'])
        p = copy.deepcopy(self.plan)
        p['outer'][1]['val'] = p['outer'][1]['val'][1:]
        self.assertFalse(sp.qc21_checks(p, y)['each_repeat_evaluates_every_dev_participant_once'])
        self.assertFalse(sp.qc21_checks(self.plan, y, [self.plan['test_keys'][0]])['s2_disjoint_from_dev_and_test'])

    def test_shared_cv_for_all_blocks_and_families(self):
        cv = sp.SharedCV(self.plan)
        jobs = cv.job_plan()
        self.assertEqual(len(jobs), 10 * (1 + 4 * 2))
        by_j = {}
        for b, f, j, fp in jobs:
            by_j.setdefault(j, set()).add(fp)
        self.assertTrue(all(len(v) == 1 for v in by_j.values()))           # identical indices everywhere
        tr, va = cv.outer(0)
        with self.assertRaises(ValueError):
            tr[0] = -1                                                      # read-only
        self.assertEqual(len(cv.inner(3)), 3)


class SplitFailureTests(unittest.TestCase):
    def test_stratum_too_small_stops(self):
        m = sy.manifest(n=60, seed=3)
        m.loc[:, 'y'] = 1
        m.loc[m.index[0], 'y'] = 0                                          # one member in stratum 0
        m['stratum'] = np.minimum(m['y'], 3)
        with self.assertRaises(SplitError):
            sp.build_split_plan(m, expected_dev=48, expected_test=12)

    def test_dev_stratum_below_outer_folds_stops(self):
        m = sy.manifest(n=60, seed=3)
        m.loc[:, 'y'] = 1
        m.loc[m.index[:4], 'y'] = 0
        m['stratum'] = np.minimum(m['y'], 3)
        with self.assertRaises(SplitError) as cm:
            sp.build_split_plan(m, expected_dev=48, expected_test=12)
        self.assertIn('no alternative seed', str(cm.exception))

    def test_target_sum_zero_stops(self):
        m = sy.manifest(n=60, seed=3)
        m.loc[:, 'y'] = 0
        m['stratum'] = 0
        with self.assertRaises(SplitError):
            sp.build_split_plan(m, expected_dev=48, expected_test=12)

    def test_unexpected_sizes_stop(self):
        with self.assertRaises(SplitError):
            sp.build_split_plan(sy.manifest(n=496))

    def test_sample2_overlap_stops(self):
        m = sy.manifest()
        with self.assertRaises(SplitError):
            sp.build_split_plan(m, [m['key'].iloc[5]])

    def test_invalid_manifest_stops(self):
        m = sy.manifest()
        bad = m.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(SplitError):
            sp.build_split_plan(bad)
        bad = m.copy()
        bad.loc[0, 'stratum'] = 9
        with self.assertRaises(SplitError):
            sp.build_split_plan(bad)
        bad = m.copy()
        bad.loc[1, 'key'] = bad.loc[0, 'key']
        with self.assertRaises(SplitError):
            sp.build_split_plan(bad)

    def test_final_three_fold_disabled(self):
        self.assertIn('FINAL_INNER_SPLIT', cfg.DISABLED_MODES)
        with self.assertRaises(DisabledStageError):
            sp.final_three_fold(np.zeros(10))


if __name__ == '__main__':
    unittest.main()
