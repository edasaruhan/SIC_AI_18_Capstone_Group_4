"""G2 model runner tests (experiment protocol v1.0, sections 3-7). Fully synthetic; no real data, no private
project files. Real-chain tests use a temporary synthetic ingest -> split -> dev chain and a temporary ledger."""
import datetime as dt
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.base import clone as sk_clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_allowlist as al  # noqa: E402
import p2_cli as cli  # noqa: E402
import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_isolation as iso  # noqa: E402
import p2_model as pm  # noqa: E402
import p2_model_eval as ev  # noqa: E402
import p2_model_xai as xai  # noqa: E402
import p2_qc  # noqa: E402
import p2_synth as sy  # noqa: E402
import semantic_transforms as st  # noqa: E402
from preflight import sha256  # noqa: E402

BASE_LOCK = 'bc9873bca81b6bb4e08e291617abaab68412746eaaf40714370848f8b7eaf0da'
EDA_LOCK = '1bb0b91d1506fdd1b22e86caa21e631082ddaeb5dca8353095eb3cf651073329'
FAST_HGB = {'max_iter': 3}          # test speed only; the protocol value is asserted in TestFixedDesign
SYN = {}


def synthetic():
    if not SYN:
        SYN['X'], SYN['y'], SYN['cv'] = pm.synthetic_dev()
    return SYN['X'], SYN['y'], SYN['cv']


class FakeCV:
    """Delegating CV view whose inner split j=0 can be broken for negative tests."""

    def __init__(self, cv, break_inner=False):
        self.cv, self.break_inner, self.index_sha256 = cv, break_inner, cv.index_sha256

    def __len__(self):
        return len(self.cv)

    def outer(self, j):
        return self.cv.outer(j)

    def inner(self, j):
        inn = self.cv.inner(j)
        if self.break_inner and j == 0:
            a, b = inn[0]
            return ((a, b[:-1]),) + tuple(inn[1:])
        return inn


# ---------------------------------------------------------------- fixed design
class TestFixedDesign(unittest.TestCase):
    def test_grid_and_fixed_parameters_match_protocol(self):
        self.assertEqual([a for _, a in pm.POISSON_GRID], [10.0, 1.0, 0.1, 0.01])
        self.assertEqual(pm.POISSON_FIXED, {'solver': 'lbfgs', 'max_iter': 2000, 'tol': 1e-6})
        self.assertEqual(pm.HGB_FIXED, {'loss': 'poisson', 'learning_rate': 0.05, 'max_iter': 100,
                                        'early_stopping': False, 'random_state': 20261500,
                                        'categorical_features': None})
        self.assertEqual([(c, tuple(p.values())) for c, p in pm.HGB_GRID],
                         [('H1', (7, 3, 20, 1.0)), ('H3', (15, 4, 30, 5.0)), ('H2', (15, 4, 20, 1.0))])
        self.assertEqual((pm.BUDGET_ASSIGNMENT4, pm.BUDGET_TOTAL, pm.TIE_TOL), (930, 956, 1e-12))
        self.assertEqual((pm.SEED_HGB, pm.SEED_BOOTSTRAP_DEV, pm.SEED_PERM_BASE, pm.N_BOOTSTRAP, pm.N_PERMUTATIONS),
                         (20261500, 20261600, 20261700, 2000, 10))

    def test_job_plan_is_930_in_protocol_order(self):
        jobs = pm.job_plan(10)
        self.assertEqual(len(jobs), 930)
        kinds = [j[0] for j in jobs]
        self.assertEqual((kinds.count('DUMMY'), kinds.count('INNER'), kinds.count('OUTER')), (10, 840, 80))
        self.assertEqual(jobs[0], ('DUMMY', 0, 'ALL', 'Dummy', 'D0', None))
        self.assertEqual(jobs[1][:5], ('INNER', 0, 'E1', 'Poisson', 'P_ALPHA_10'))
        self.assertEqual(jobs[13][:4], ('OUTER', 0, 'E1', 'Poisson'))
        self.assertEqual(jobs[14][:5], ('INNER', 0, 'E1', 'HGB', 'H1'))

    def test_selection_tie_tolerance_and_preference(self):
        order = pm.candidate_order('Poisson')
        self.assertEqual(pm.select_candidate(dict(zip(order, [3, 2, 1, 4])), order), 'P_ALPHA_0.1')
        self.assertEqual(pm.select_candidate(dict(zip(order, [1 + 5e-13, 1, 2, 3])), order), 'P_ALPHA_10')
        self.assertEqual(pm.select_candidate(dict(zip(order, [1 + 3e-12, 1, 2, 3])), order), 'P_ALPHA_1')
        hgb = pm.candidate_order('HGB')
        self.assertEqual(hgb, ['H1', 'H3', 'H2'])
        self.assertEqual(pm.select_candidate({'H1': 2.0, 'H3': 1.0, 'H2': 1.0}, hgb), 'H3')
        with self.assertRaises(pm.ModelError):
            pm.select_candidate(dict(zip(order, [1, np.nan, 2, 3])), order)
        with self.assertRaises(pm.ModelError):
            pm.select_candidate({'P_ALPHA_10': 1.0}, order)

    def test_individual_deviance(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 8, 300)
        mu = rng.uniform(0.05, 6, 300)
        self.assertAlmostEqual(pm.individual_deviance(y, mu).mean(), mean_poisson_deviance(y, mu), places=12)
        np.testing.assert_array_equal(pm.individual_deviance([0, 0], [0.5, 2.0]), [1.0, 4.0])
        for bad in ([1.0, 0.0], [1.0, -1.0], [np.nan, 1.0], [np.inf, 1.0]):
            with self.subTest(bad=bad), self.assertRaises(pm.ModelError):
                pm.individual_deviance([1, 1], bad)


# ---------------------------------------------------------------- pipelines and G1-B01
class TestPipelines(unittest.TestCase):
    def test_poisson_structure(self):
        cols = pm.block_columns('E4')
        p = pm.build_pipeline('Poisson', 'P_ALPHA_0.1', cols)
        tr = {n: (t, c) for n, t, c in p.named_steps['pre'].transformers}
        imp, sc = tr['num'][0].named_steps['impute'], tr['num'][0].named_steps['scale']
        self.assertEqual((imp.strategy, imp.keep_empty_features), ('median', True))
        self.assertEqual(type(sc).__name__, 'StandardScaler')
        self.assertEqual(tr['pass'][0], 'passthrough')
        ohe = tr['nom'][0]
        self.assertEqual((ohe.handle_unknown, ohe.drop, ohe.sparse_output), ('ignore', None, False))
        kinds = pm.column_kinds()
        self.assertTrue(all(kinds[c] in ('binary', 'indicator') for c in tr['pass'][1]))
        self.assertEqual(sorted(sum((c for _, c in tr.values()), [])), sorted(cols))
        self.assertEqual(p.named_steps['model'].get_params()['alpha'], 0.1)

    def test_hgb_structure_keeps_block_order(self):
        cols = pm.block_columns('E2')
        p = pm.build_pipeline('HGB', 'H3', cols)
        tr = {n: (t, c) for n, t, c in p.named_steps['pre'].transformers}
        kinds = pm.column_kinds()
        self.assertIsInstance(tr['num'][0], pm.EmptyTrainingColumnToZero)
        self.assertEqual(tr['num'][1], [c for c in cols if kinds[c] != 'nominal'])
        m = p.named_steps['model'].get_params()
        self.assertIsNone(m['categorical_features'])
        self.assertEqual((m['max_leaf_nodes'], m['max_depth'], m['min_samples_leaf'], m['l2_regularization']),
                         (15, 4, 30, 5.0))

    def test_encoded_width_within_upper_bounds(self):
        X, y, cv = synthetic()
        tr = cv.outer(0)[0]
        bounds = al.encoder_upper_bounds()
        for b in pm.BLOCKS:
            for f, c in (('Poisson', 'P_ALPHA_1'), ('HGB', 'H1')):
                with mock.patch.dict(pm.HGB_FIXED, FAST_HGB):
                    p = pm.build_pipeline(f, c, pm.block_columns(b)).fit(X.iloc[tr][pm.block_columns(b)], y[tr])
                w = p.named_steps['pre'].transform(X.iloc[:5][pm.block_columns(b)]).shape[1]
                with self.subTest(block=b, family=f):
                    self.assertLessEqual(w, bounds[b])

    def test_empty_training_column_transformer(self):
        A = np.array([[1.0, np.nan, np.nan, 2.0], [np.nan, np.nan, np.nan, 3.0], [4.0, np.nan, np.nan, np.nan]])
        E = np.array([[5.0, 7.0, 8.0, np.nan], [np.nan, 1.0, 2.0, 1.0]])
        t = pm.EmptyTrainingColumnToZero()
        with self.assertRaises(NotFittedError):
            t.transform(A)
        f = sk_clone(t).fit(A)
        np.testing.assert_array_equal(f.empty_mask_, [False, True, True, False])
        At, Et = f.transform(A), f.transform(E)
        self.assertEqual((At.shape, Et.shape), (A.shape, E.shape))
        np.testing.assert_array_equal(Et[:, 1:3], 0.0)                 # eval values ignored: mask from training only
        np.testing.assert_array_equal(At[:, 1:3], 0.0)
        self.assertTrue(np.isnan(Et[1, 0]) and np.isnan(Et[0, 3]) and np.isnan(At[2, 3]))  # partial NaN kept
        np.testing.assert_array_equal(Et[0, 0], 5.0)
        g = sk_clone(t).fit(E)                                          # independent clone, other mask
        np.testing.assert_array_equal(g.empty_mask_, [False, False, False, False])
        self.assertFalse(hasattr(t, 'empty_mask_'))
        np.testing.assert_array_equal(f.empty_mask_, [False, True, True, False])
        with self.assertRaises(pm.ModelError):
            f.transform(E[:, :3])

    def test_g1_b01_original_evidence_kept_and_plain_hgb_still_fails(self):
        rec = json.loads((ROOT / pm.G1_RECORD).read_text(encoding='utf-8'))
        self.assertTrue(rec['findings']['G1-B01']['raises_on_all_nan_training_column'])
        X = np.column_stack([np.arange(50.0), np.full(50, np.nan)])
        with self.assertRaises(ValueError):
            HistGradientBoostingRegressor(**pm.HGB_FIXED, **dict(pm.HGB_GRID)['H1']).fit(X, np.arange(50) % 3)

    def test_adaptation_bit_identical_to_columns_left_out_for_every_hgb_candidate(self):
        rng = np.random.default_rng(3)
        n, m = 240, 60
        base = np.column_stack([rng.normal(size=n), rng.integers(0, 7, n).astype(float)])
        base[rng.random(n) < 0.15, 0] = np.nan                         # partially missing, native NaN
        y = np.minimum(rng.poisson(np.exp(0.2 + 0.3 * np.nan_to_num(base[:, 0]))), 7)
        Xtr = np.column_stack([base[:, :1], np.full(n, np.nan), base[:, 1:], np.full(n, np.nan)])
        ev_base = np.column_stack([rng.normal(size=m), rng.integers(0, 7, m).astype(float)])
        Xev = np.column_stack([ev_base[:, :1], rng.normal(size=m), ev_base[:, 1:], rng.normal(size=m)])
        from sklearn.pipeline import Pipeline
        for cand, params in pm.HGB_GRID:
            with self.subTest(candidate=cand):
                ref = HistGradientBoostingRegressor(**pm.HGB_FIXED, **params).fit(base, y).predict(ev_base)
                pipe = Pipeline([('z', pm.EmptyTrainingColumnToZero()),
                                 ('m', HistGradientBoostingRegressor(**pm.HGB_FIXED, **params))])
                got = sk_clone(pipe).fit(Xtr, y).predict(Xev)
                self.assertEqual(got.tobytes(), ref.tobytes())

    def test_poisson_unknown_category_constant_and_empty_columns(self):
        X, y, cv = synthetic()
        cols = pm.block_columns('E1')
        Xt = X[cols].copy()
        tr, va = cv.outer(0)
        Xt.loc[Xt.index[tr], 'SD_7'] = np.nan                           # empty in training
        Xt['SD_3_NR'] = 0.0                                             # constant column
        Xv = Xt.iloc[va].copy()
        Xv.iloc[0, Xv.columns.get_loc('SD_1_cat')] = 'NEVER_SEEN'
        p = pm.build_pipeline('Poisson', 'P_ALPHA_1', cols).fit(Xt.iloc[tr], y[tr])
        mu = pm.validate_predictions(p.predict(Xv))
        self.assertEqual(len(mu), len(va))
        enc = p.named_steps['pre']
        ohe = enc.named_transformers_['nom']
        k = list(enc.named_transformers_['nom'].feature_names_in_).index('SD_1_cat')
        width = len(ohe.categories_[k])
        start = enc.output_indices_['nom'].start + sum(len(c) for c in ohe.categories_[:k])
        np.testing.assert_array_equal(enc.transform(Xv.iloc[:1])[0, start:start + width], 0.0)
        self.assertEqual(pm.unknown_category_counts(p, Xv), {'SD_1_cat': 1})          # counted, not kept
        self.assertEqual(pm.unknown_category_counts(p, Xt.iloc[tr]), {})
        self.assertEqual(pm.unknown_category_counts(object(), Xv), {})


# ---------------------------------------------------------------- pre-fit checks
class TestPrefitChecks(unittest.TestCase):
    def setUp(self):
        self.X, self.y, self.cv = synthetic()
        self._t = tempfile.TemporaryDirectory()
        self.ledger = pm.BudgetLedger(Path(self._t.name) / 'l')
        self.cols = pm.block_columns('E4')

    def tearDown(self):
        self._t.cleanup()

    def check(self, X=None, y=None, cv=None, cols=None, sha=None, ledger=None, n=cfg.EXPECTED_DEV):
        cv = cv or self.cv
        return pm.prefit_checks(self.X if X is None else X, self.y if y is None else y, cv, cols or self.cols,
                                sha or cv.index_sha256, ledger or self.ledger, expected_n=n)

    def test_baseline_passes_with_numeric_nan(self):
        self.assertTrue(np.isnan(self.X.select_dtypes('number').to_numpy()).any())
        r = self.check()
        self.assertEqual(r['planned_attempts'], 930)
        self.assertEqual(r['empty_training_columns']['E4']['training_parts_with_empty_column'], 40)

    def test_value_problems_refused(self):
        kinds = pm.column_kinds()
        num = next(c for c in self.cols if kinds[c] == 'ordinal')
        ind = next(c for c in self.cols if kinds[c] == 'indicator')
        nom = next(c for c in self.cols if kinds[c] == 'nominal')
        cases = {'inf': (num, np.inf), 'indicator_2': (ind, 2.0), 'indicator_nan': (ind, np.nan),
                 'nominal_nan': (nom, np.nan), 'nominal_empty': (nom, '')}
        for name, (c, v) in cases.items():
            X = self.X.copy()
            X[c] = X[c].astype(object) if c == nom else X[c]
            X.iloc[3, X.columns.get_loc(c)] = v
            with self.subTest(name), self.assertRaises(pm.ModelError):
                self.check(X=X)

    def test_target_problems_refused(self):
        for bad in (np.where(np.arange(len(self.y)) == 0, 8, self.y), np.where(np.arange(len(self.y)) == 0, -1, self.y),
                    self.y.astype(float), self.y[:-1]):
            with self.subTest(), self.assertRaises(pm.ModelError):
                self.check(y=bad)

    def test_structure_problems_refused(self):
        swapped = self.cols[:]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        with self.assertRaises(pm.ModelError):
            self.check(X=self.X[swapped], cols=swapped)
        with self.assertRaises(pm.ModelError):
            self.check(sha='0' * 64)
        with self.assertRaises(pm.ModelError):
            self.check(cv=FakeCV(self.cv, break_inner=True))
        with self.assertRaises(pm.ModelError):
            self.check(n=398)

    def test_budget_below_930_refused(self):
        self.ledger.acquire('x')
        self.ledger.record_attempt(pm.STAGE, {'seq': 1})
        self.ledger.release()
        with self.assertRaises(pm.ModelError):
            self.check()


# ---------------------------------------------------------------- ledger and run lock
class TestLedger(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name) / 'budget'

    def tearDown(self):
        self._t.cleanup()

    def test_persistent_counting_and_caps(self):
        led = pm.BudgetLedger(self.d, caps={'ASSIGNMENT4': 3, 'ASSIGNMENT5': 26}, cap_total=5)
        led.acquire('r1')
        for i in range(1, 4):
            led.record_attempt(pm.STAGE, {'seq': i})
        with self.assertRaises(pm.ModelError) as cm:
            led.record_attempt(pm.STAGE, {'seq': 4})
        self.assertEqual(cm.exception.category, 'BUDGET_EXHAUSTED')
        led.release()
        again = pm.BudgetLedger(self.d, caps={'ASSIGNMENT4': 3, 'ASSIGNMENT5': 26}, cap_total=5)
        self.assertEqual((again.consumed(), again.consumed(pm.STAGE), again.remaining()), (3, 3, 0))
        again.acquire('r2')
        again.record_attempt('ASSIGNMENT5', {'seq': 1})
        again.record_attempt('ASSIGNMENT5', {'seq': 2})
        with self.assertRaises(pm.ModelError):                          # total cap
            again.record_attempt('ASSIGNMENT5', {'seq': 3})
        again.release()
        self.assertEqual(len(again.path.read_text(encoding='utf-8').splitlines()), 5)

    def test_authorization_single_use(self):
        led = pm.BudgetLedger(self.d)
        led.acquire('r')
        led.mark_authorization('a' * 64, pm.MODE)
        with self.assertRaises(guard.GuardError):
            led.mark_authorization('a' * 64, pm.EVAL_MODE)
        led.release()
        self.assertTrue(pm.BudgetLedger(self.d).authorization_used('a' * 64))

    def test_run_lock_exclusive_and_ownership_checked_before_every_attempt(self):
        a, b = pm.BudgetLedger(self.d), pm.BudgetLedger(self.d)
        a.acquire('A')
        with self.assertRaises(pm.ModelError):
            b.acquire('B')
        a.lock.write_text(json.dumps({'run_id': 'OTHER'}), encoding='utf-8')     # lock replaced by someone else
        with self.assertRaises(pm.ModelError):
            a.record_attempt(pm.STAGE, {'seq': 1})
        self.assertEqual(a.consumed(), 0)
        a.release()                                                     # not owner: lock left untouched
        self.assertTrue(a.lock.exists())

    def _one(self):
        led = pm.BudgetLedger(self.d)
        led.acquire('r')
        led.record_attempt(pm.STAGE, {'seq': 1})
        led.release()
        return led

    def test_torn_trailing_line_counts_and_blocks_append_without_changing_ledger(self):
        led = self._one()
        with open(led.path, 'a', encoding='utf-8') as fh:
            fh.write('{"type": "FIT_ATT')
        self.assertEqual((led.consumed(pm.STAGE), led.consumed('ASSIGNMENT5'), led.consumed()), (2, 1, 2))
        before = led.path.read_bytes()
        with self.assertRaises(pm.ModelError) as cm:
            led.acquire('next')
        self.assertEqual(cm.exception.category, 'BUDGET_LEDGER_REVIEW_REQUIRED')
        self.assertEqual(led.path.read_bytes(), before)
        self.assertFalse(led.lock.exists())                              # lock released after the refusal

    def test_complete_record_without_newline_is_never_merged_or_undercounted(self):
        """Regression: a valid last record without its newline used to merge with the next record."""
        led = self._one()
        raw = led.path.read_bytes()
        led.path.write_bytes(raw.rstrip(b'\n'))
        self.assertEqual(led.consumed(), 1)
        with self.assertRaises(pm.ModelError):
            led.acquire('next')
        self.assertEqual(led.path.read_bytes(), raw.rstrip(b'\n'))
        self.assertEqual(led.consumed(), 1)

    def test_invalid_records_stop(self):
        bad_lines = [{'type': 'FIT_ATTEMPT', 'run_id': 'x', 'seq': 2, 'utc': 't'},               # stage missing
                     {'type': 'FIT_ATTEMPT', 'stage': 'ASSIGNMENT9', 'run_id': 'x', 'seq': 2, 'utc': 't'},
                     {'type': 'FIT_ATTEMPT', 'stage': 'ASSIGNMENT4', 'seq': 2, 'utc': 't'},       # run id missing
                     {'type': 'OTHER'}, ['list'],
                     {'type': 'AUTHORIZATION_USED', 'authorization_sha256': 'xyz', 'mode': pm.MODE, 'run_id': 'r'}]
        for bad in bad_lines:
            led = self._one()
            with open(led.path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(bad) + '\n')
            with self.subTest(bad=bad), self.assertRaises(pm.ModelError) as cm:
                led.consumed()
            self.assertEqual(cm.exception.category, 'BUDGET_LEDGER_REVIEW_REQUIRED')
            led.path.unlink()
        led = self._one()
        with open(led.path, 'a', encoding='utf-8') as fh:
            fh.write('not json\n{"type": "FIT_ATTEMPT"}\n')
        with self.assertRaises(pm.ModelError):
            led.consumed()

    def test_consumed_never_decreases_under_any_handled_damage(self):
        led = self._one()
        led.acquire('r2')
        led.record_attempt(pm.STAGE, {'seq': 1})
        led.release()
        self.assertEqual(led.consumed(), 2)
        with open(led.path, 'ab') as fh:
            fh.write(b'{"type": "FIT_ATTEMPT", "stage": "ASSIGNMENT4", "run_id": "r3", "seq": 1, "utc": "t"}')
        self.assertEqual(led.consumed(), 3)


# ---------------------------------------------------------------- loop failure policy
class TestLoopFailures(unittest.TestCase):
    def setUp(self):
        self.X, self.y, self.cv = synthetic()
        self._t = tempfile.TemporaryDirectory()
        self.ledger = pm.BudgetLedger(Path(self._t.name) / 'l')
        self.ledger.acquire('t')

    def tearDown(self):
        self.ledger.release()
        self._t.cleanup()

    def test_convergence_warning_stops_and_attempts_stay_counted(self):
        with mock.patch.dict(pm.POISSON_FIXED, {'max_iter': 1}), self.assertRaises(ConvergenceWarning):
            pm.run_loop(self.X, self.y, self.cv, self.ledger)
        self.assertEqual(self.ledger.consumed(), 2)                     # Dummy + first inner Poisson fit

    def test_invalid_prediction_stops(self):
        with mock.patch.object(PoissonRegressor, 'predict', lambda self, X: np.zeros(len(X))), \
                self.assertRaises(pm.ModelError):
            pm.run_loop(self.X, self.y, self.cv, self.ledger)
        self.assertEqual(self.ledger.consumed(), 2)

    def test_any_fit_exception_stops(self):
        with mock.patch.object(PoissonRegressor, 'fit', side_effect=RuntimeError('x')), \
                self.assertRaises(RuntimeError):
            pm.run_loop(self.X, self.y, self.cv, self.ledger)
        self.assertEqual(self.ledger.consumed(), 2)


# ---------------------------------------------------------------- metrics and bootstrap
class TestMetrics(unittest.TestCase):
    def test_mpd_uses_all_individual_losses(self):
        y = np.array([0, 1, 2, 5])
        P = np.array([[0.5, 1.0, 3.0, 2.0], [1.5, 2.0, 1.0, 6.0]])
        m = ev.pair_metrics(y, P)
        manual = np.concatenate([pm.individual_deviance(y, P[0]), pm.individual_deviance(y, P[1])]).mean()
        self.assertAlmostEqual(m['mpd'], manual, places=14)
        self.assertNotAlmostEqual(m['mpd'], pm.individual_deviance(y, P.mean(axis=0)).mean(), places=6)
        self.assertAlmostEqual(m['mae'], np.abs(P - y).mean(), places=14)
        self.assertAlmostEqual(m['d2'], 1 - manual / ev.null_mpd(y), places=14)
        self.assertEqual(len(m['mpd_per_repeat']), 2)

    def test_d2_not_available_for_zero_null(self):
        m = ev.pair_metrics(np.zeros(5, int), np.full((2, 5), 0.3))
        self.assertIsNone(m['d2'])
        self.assertEqual(m['null_mpd'], 0.0)
        self.assertEqual(m['d2_per_repeat'], [None, None])

    def test_spearman_rules(self):
        y = np.array([0, 1, 2, 3, 4])
        both = ev.pair_metrics(y, np.array([[1, 2, 3, 4, 5], [1, 3, 2, 4, 5]], float))
        self.assertAlmostEqual(both['spearman'], np.mean(both['spearman_per_repeat']))
        one = ev.pair_metrics(y, np.array([[1, 2, 3, 4, 5], [2, 2, 2, 2, 2]], float))
        self.assertIsNone(one['spearman'])
        self.assertEqual(one['spearman_defined_repeats'], 1)
        dummy = ev.pair_metrics(y, np.array([[1, 2, 3, 4, 5], [1, 3, 2, 4, 5]], float), learner=False)
        self.assertIsNone(dummy['spearman'])
        self.assertEqual(dummy['spearman_per_repeat'], [None, None])

    def test_calibration_and_above_7(self):
        y = np.array([0, 2, 4, 9 - 9])
        P = np.array([[1.0, 2.0, 8.0, 1.0], [2.0, 2.0, 9.5, 1.0]])
        m = ev.pair_metrics(y, P)
        self.assertEqual([c['predicted_mean'] for c in m['calibration']['per_repeat']], [3.0, 3.625])
        self.assertAlmostEqual(m['calibration']['combined']['difference'], P.mean() - y.mean())
        self.assertEqual(m['above_7'], {'count': 2, 'mean_exceedance': 1.75, 'max_exceedance': 2.5})

    def test_calibration_bins_ties_and_merging(self):
        n = 100
        y = np.arange(n) % 4
        p = np.concatenate([np.full(60, 1.0), np.linspace(2, 3, 40)])
        out = ev.calibration_bins(y, np.vstack([p, p]))
        sizes = [b['n'] for b in out['bins']]
        self.assertEqual(sum(sizes), n)
        self.assertEqual(sizes[0], 60)                                  # tied predictions never split
        self.assertTrue(all(s >= 10 for s in sizes))
        small = ev.calibration_bins(np.arange(25) % 3, np.vstack([np.arange(25.0) + 1] * 2))
        self.assertTrue(all(b['n'] >= 10 for b in small['bins']))
        tiny = ev.calibration_bins(np.arange(6) % 2, np.vstack([np.arange(6.0) + 1] * 2))
        self.assertTrue(tiny['suppressed'])

    def test_bootstrap_shared_draws_null_recomputed_and_validity(self):
        rng = np.random.default_rng(4)
        n = 60
        y = rng.integers(0, 5, n)
        P = {m: rng.uniform(0.3, 4, (2, n)) for m in pm.PRED_COLUMNS}
        a = ev.bootstrap(y, P, n_boot=200, seed=11)
        b = ev.bootstrap(y, P, n_boot=200, seed=11)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        idx = np.random.default_rng(11).integers(0, n, size=(200, n))
        L = {m: np.vstack([pm.individual_deviance(y, P[m][r]) for r in range(2)]).mean(axis=0)
             for m in ('E3_Poisson', 'E2_Poisson')}
        dm = L['E2_Poisson'][idx].mean(axis=1) - L['E3_Poisson'][idx].mean(axis=1)
        self.assertAlmostEqual(a['contrasts']['E3_Poisson_vs_E2_Poisson']['delta_mpd']['ci95'][0],
                               np.percentile(dm, 2.5), places=12)
        # per-draw values compared directly with independent computations
        d = ev.bootstrap_draws(y, P, n_boot=200, seed=11)
        np.testing.assert_array_equal(d['idx'], idx)
        for k in (0, 7, 199):
            yb = y[idx[k]].astype(float)
            null_k = pm.individual_deviance(yb, np.full(n, yb.mean())).mean()     # null recomputed in the draw
            self.assertAlmostEqual(d['null'][k], null_k, places=12)
            for m in ('E3_Poisson', 'E2_Poisson'):
                self.assertAlmostEqual(d['stats'][m]['d2'][k], 1 - L[m][idx[k]].mean() / null_k, places=12)
            self.assertAlmostEqual(d['deltas']['E3_Poisson_vs_E2_Poisson']['delta_d2'][k],
                                   d['stats']['E3_Poisson']['d2'][k] - d['stats']['E2_Poisson']['d2'][k], places=14)
        dd2 = d['stats']['E3_Poisson']['d2'] - d['stats']['E2_Poisson']['d2']                # paired, same draws
        np.testing.assert_allclose(a['contrasts']['E3_Poisson_vs_E2_Poisson']['delta_d2']['ci95'],
                                   np.percentile(dd2, [2.5, 97.5]), rtol=0, atol=1e-14)
        self.assertEqual(a['pairs']['E3_Poisson']['d2']['valid_draws'], 200)
        y_rare = np.zeros(20, int)
        y_rare[0] = 3
        r = ev.bootstrap(y_rare, {m: np.full((2, 20), 0.2) for m in pm.PRED_COLUMNS}, n_boot=400, seed=1)
        self.assertGreater(r['invalid_d2_draws'], 20)
        self.assertIsNone(r['pairs']['E1_Poisson']['d2']['ci95'])
        self.assertIsNotNone(r['pairs']['E1_Poisson']['mpd']['ci95'])
        self.assertIsNone(r['contrasts']['E2_Poisson_vs_E1_Poisson']['delta_d2']['ci95'])

    def test_constant_nonzero_target_has_zero_null_and_d2_not_available(self):
        y = np.full(30, 2)
        P = {m: np.full((2, 30), 1.5) for m in pm.PRED_COLUMNS}
        m = ev.pair_metrics(y, P['E1_Poisson'])
        self.assertEqual(m['null_mpd'], 0.0)
        self.assertIsNone(m['d2'])
        self.assertIsNone(m['spearman'])                                # constant target: protocol N/A
        r = ev.bootstrap(y, P, n_boot=50, seed=2)
        self.assertEqual(r['invalid_d2_draws'], 50)
        self.assertIsNone(r['pairs']['E1_Poisson']['d2']['ci95'])
        self.assertIsNotNone(r['pairs']['E1_Poisson']['mpd']['ci95'])
        self.assertIsNone(r['contrasts']['E2_Poisson_vs_E1_Poisson']['delta_d2']['ci95'])

    def test_numerical_failures_are_not_reported_as_na(self):
        """Non-finite values in scores that must be defined stop instead of becoming N/A."""
        y = np.array([0, 1, 2, 3, 4])
        with mock.patch.object(ev, 'spearmanr', return_value=mock.Mock(statistic=np.nan)), \
                self.assertRaises(pm.ModelError):
            ev.pair_metrics(y, np.array([[1, 2, 3, 4, 5], [1, 3, 2, 4, 5]], float))
        with self.assertRaises(pm.ModelError):
            pm.require_finite([1.0, np.inf], 'x')
        with self.assertRaises(pm.ModelError):
            xai.aggregate([(10, {'g': [np.nan, 1.0]})])
        P = {m: np.full((2, 5), 1.0) for m in pm.PRED_COLUMNS}
        with mock.patch.object(ev, 'xlogy', return_value=np.full((10, 5), np.nan)), self.assertRaises(pm.ModelError):
            ev.bootstrap(y, P, n_boot=10, seed=1)
        train = pd.DataFrame({'outer_j': [0], 'pair': ['Dummy'], 'n_train': [3], 'train_mpd': [1.0]})
        sel = pd.DataFrame(columns=['outer_j', 'block', 'family', 'selected', 'grid_boundary'])
        with self.assertRaises(pm.ModelError):                          # training losses incomplete
            ev.compute_metrics(y, {m: np.full((2, 5), 1.0) for m in pm.PRED_COLUMNS}, train, sel)

    def test_contrasts_fixed(self):
        self.assertEqual([(n, o, m) for n, o, m in ev.CONTRASTS], [
            ('E2_Poisson', 'E1_Poisson', False), ('E3_Poisson', 'E2_Poisson', True),
            ('E4_Poisson', 'E3_Poisson', True), ('E2_HGB', 'E1_HGB', False), ('E3_HGB', 'E2_HGB', False),
            ('E4_HGB', 'E3_HGB', False)])


# ---------------------------------------------------------------- grouped permutation
class _Recorder:
    def __init__(self):
        self.calls = []

    def fit(self, *a, **k):
        raise AssertionError('permutation must never fit')

    def predict(self, X):
        self.calls.append(X.copy())
        return np.full(len(X), 1.0) + 0.01 * np.arange(len(X)) % 3


class TestPermutation(unittest.TestCase):
    def test_three_level_groups_partition_columns(self):
        cols = pm.block_columns('E4')
        g = xai.permutation_groups(cols)
        spec = {d['column']: d for d in st.derived_columns()}
        self.assertEqual(set(g), {'source', 'family', 'block'})
        for lvl in g:
            flat = sum(g[lvl].values(), [])
            with self.subTest(level=lvl):
                self.assertEqual(sorted(flat), sorted(cols))
        self.assertEqual(set(g['block']), {'E1', 'E2', 'E3', 'E4'})
        self.assertIn('FAM_GM_off', g['family'])
        self.assertTrue(all(spec[c]['source_group'] == s for s, cs in g['source'].items() for c in cs))

    def test_permutations_seeded_per_outer_split(self):
        a, b = xai.fold_permutations(3, 50), xai.fold_permutations(3, 50)
        self.assertTrue(all((x == y).all() for x, y in zip(a, b)))
        ref = np.random.default_rng(20261703)
        self.assertTrue((a[0] == ref.permutation(50)).all())
        self.assertFalse((a[0] == xai.fold_permutations(4, 50)[0]).all())
        self.assertEqual(len(a), 10)

    def test_group_moves_together_same_indices_no_fit(self):
        X, y, cv = synthetic()
        cols = pm.block_columns('E2')
        Xv = X.iloc[:40][cols].reset_index(drop=True)
        groups = xai.permutation_groups(cols)
        perms = xai.fold_permutations(0, 40, n_perm=2)
        rec = _Recorder()
        xai.permute_fold(rec, Xv, y[:40], groups, perms)
        fam = groups['family']['FAM_GM_off']
        k = 1 + list(groups['source']).__len__() * 2 + list(groups['family']).index('FAM_GM_off') * 2
        Xp = rec.calls[k]
        for c in fam:
            np.testing.assert_array_equal(Xp[c].to_numpy(), Xv[c].to_numpy()[perms[0]])
        other = [c for c in cols if c not in fam]
        pd.testing.assert_frame_equal(Xp[other], Xv[other])
        self.assertEqual(len(rec.calls), 1 + 2 * sum(len(v) for v in groups.values()))

    def test_participant_weighted_aggregation(self):
        folds = [(10, {'g': [1.0, 3.0]}), (30, {'g': [2.0, 2.0]})]
        r = xai.aggregate(folds)['g']
        self.assertAlmostEqual(r['mpd_increase_weighted_mean'], np.mean([(10 + 60) / 40, (30 + 60) / 40]))
        self.assertEqual((r['n_permutations'], r['n_outer_splits']), (2, 2))


# ---------------------------------------------------------------- console
class TestConsole(unittest.TestCase):
    def test_only_process_fields(self):
        ok = {'stage': pm.MODE, 'status': 'VALID', 'fit_attempts_planned': 930, 'fit_attempts_this_run': 930,
              'fit_attempts_consumed_total': 930, 'budget_assignment4': 930, 'budget_total': 956,
              'integrity_checks_passed': True, 'environment_check_passed': True, 'participant_rows_printed': 0,
              'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}
        self.assertTrue(pm.validate_console(ok))
        for bad in (dict(ok, mpd=0.9), dict(ok, d2=0.1), dict(ok, selection_counts={}), dict(ok, warnings=3),
                    dict(ok, seconds_total=12), dict(ok, budget_total=1000), dict(ok, fit_attempts_this_run=1.5),
                    dict(ok, stage='OTHER'), dict(ok, reason='value 12345'), dict(ok, record_sha256='ab'),
                    dict(ok, reason='Run lock is no longer held by this run; stop.'), dict(ok, reason='ValueError')):
            with self.subTest(bad=set(bad) - set(ok) or bad):
                self.assertFalse(pm.validate_console(bad))
        for cat in pm.REASON_CATEGORIES:
            self.assertTrue(pm.validate_console({'status': 'FAILED', 'reason': cat}))
        out = io.StringIO()
        pm._console(dict(ok, mpd=0.5), out)
        self.assertEqual(json.loads(out.getvalue()), {'status': 'FAILED', 'reason': 'INTERNAL_ERROR'})

    def test_failure_categories_never_carry_exception_text(self):
        """Whatever the exception says, the console shows a fixed category only."""
        exc = ValueError('participant 12345 value 7.3 path C:/x')
        for phase, cat in pm.PHASE_CATEGORY.items():
            self.assertEqual(pm.console_category(exc, phase), cat)
        self.assertEqual(pm.console_category(exc, 'unknown'), 'INTERNAL_ERROR')
        self.assertEqual(pm.console_category(pm.ModelError('x', 'BUDGET_EXHAUSTED'), 'run'), 'BUDGET_EXHAUSTED')
        self.assertEqual(pm.console_category(pm.ModelError('x', 'NOT_A_CATEGORY'), 'run'), 'RUN_FAILED')
        self.assertIn('ValueError', pm.private_reason(exc))
        self.assertNotIn('12345', pm.private_reason(exc))               # foreign messages: type name only


# ---------------------------------------------------------------- locks and templates
class TestLocksAndTemplates(unittest.TestCase):
    def test_base_and_eda_locks_unchanged_and_model_lock_extends_base(self):
        self.assertEqual(guard.verify_code_lock(), BASE_LOCK)
        self.assertEqual(sha256(cfg.CONFIG / 'p2_eda_lock.json'), EDA_LOCK)
        rec = json.loads(pm.MODEL_LOCK_FILE.read_text(encoding='utf-8'))
        self.assertEqual(rec['extends_base_code_lock_sha256'], BASE_LOCK)
        self.assertEqual(set(rec['files']), set(pm.MODEL_LOCK_FILES))
        self.assertEqual(pm.verify_model_lock(), sha256(pm.MODEL_LOCK_FILE))
        base_files = json.loads(cfg.CODE_LOCK_FILE.read_text(encoding='utf-8'))['files']
        self.assertFalse(set(pm.MODEL_LOCK_FILES) & set(base_files))
        self.assertFalse(set(pm.MODEL_LOCK_FILES) & set(p2_qc.code_hashes()))
        self.assertFalse(set(pm.MODEL_LOCK_FILES) & set(cfg.load_protected_hashes()))
        v1_rel, v1_sha = pm.MODEL_LOCK_V1                               # v1 kept unchanged as a historical record
        self.assertEqual(sha256(ROOT / v1_rel), v1_sha)
        self.assertEqual(rec['supersedes'], {'file': v1_rel, 'sha256': v1_sha})
        self.assertNotEqual(pm.MODEL_LOCK_FILE.name, Path(v1_rel).name)
        with self.assertRaises(pm.ModelError):                          # v1 is not valid for the current code
            pm.verify_model_lock(lock_path=ROOT / v1_rel)

    def test_tampered_extension_or_other_base_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for f in pm.MODEL_LOCK_FILES:
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / f, root / f)
            (root / pm.EVAL_FILE).write_text((ROOT / pm.EVAL_FILE).read_text(encoding='utf-8') + '\n#', encoding='utf-8')
            with self.assertRaises(pm.ModelError):
                pm.verify_model_lock(BASE_LOCK, root=root)
        with self.assertRaises(pm.ModelError):
            pm.verify_model_lock('f' * 64)

    def test_templates_bound_to_current_locks_and_not_authorizations(self):
        for mode, spec in pm.AUTH_SPECS.items():
            a = json.loads(pm.template_path(mode).read_text(encoding='utf-8'))
            with self.subTest(mode=mode):
                self.assertEqual(set(a), set(pm.COMMON_AUTH_KEYS) | set(spec['extra']))
                self.assertEqual(a['status'], 'TEMPLATE_NOT_AUTHORIZED')
                self.assertEqual((a['authorization_type'], a['mode'], a['statement']), (spec['type'], mode, spec['statement']))
                self.assertEqual(a['code_lock_sha256'], BASE_LOCK)
                self.assertEqual(a['model_lock_sha256'], sha256(pm.MODEL_LOCK_FILE))
                self.assertEqual(a['g1_record_sha256'], sha256(ROOT / pm.G1_RECORD))
                self.assertEqual(a['protocol_sha256'], cfg.binding_hash('protocol'))
        r = json.loads(ev.REVISION_TEMPLATE.read_text(encoding='utf-8'))
        self.assertEqual(set(r), ev.REVISION_KEYS)
        self.assertEqual(r['statement'], ev.REVISION_STATEMENT)
        self.assertNotEqual(r['status'], 'APPROVED')
        self.assertEqual(set(pm.AUTH_SPECS), {pm.MODE, pm.EVAL_MODE})              # no permutation type
        self.assertFalse((cfg.CONFIG / 'dev_model_permutation_authorization.TEMPLATE.json').exists())

    def test_hygiene(self):
        import re
        net = re.compile(r'^\s*(import|from)\s+(socket|urllib|http|requests|ftplib|smtplib|telnetlib|xmlrpc|'
                         r'asyncio|ssl|webbrowser)\b', re.M)
        for f in (pm.FIT_FILE, pm.EVAL_FILE, pm.XAI_FILE):
            src = (ROOT / f).read_text(encoding='utf-8')
            with self.subTest(f):
                self.assertEqual(net.findall(src), [])
                self.assertNotRegex(src, r'(?<![\w.])print\(')
                self.assertNotIn('pickle', src)
                self.assertNotIn('read_minimal', src)          # never touches the raw archive reader


# ---------------------------------------------------------------- real-chain CLI on synthetic data
def write_auth(path, mode, **values):
    a = json.loads(pm.template_path(mode).read_text(encoding='utf-8'))
    a.update(status='AUTHORIZED', date=dt.date.today().isoformat())
    a.update(values)
    Path(path).write_text(json.dumps(a), encoding='utf-8')
    return Path(path)


class Chain(unittest.TestCase):
    """Synthetic ingest -> key -> lock -> split -> dev, then one exploration, one evaluation and one permutation
    run through the real command line (fake interactive confirmation, temporary ledger)."""

    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls._t.name)
        df = sy.population()
        zp, exp = sy.write_zip(df, t)
        (t / 'tmp').mkdir()
        auth = sy.write_authorization(t / 'a.json', exp['zip_sha256'], ['INGEST_QC', 'SPLIT', 'DEV_MATERIALIZE'])
        ctx = cli.Ctx(expected=exp, schema=sy.schema_for(df), tmp_root=t / 'tmp', out_base=t / 'p2',
                      confirm=lambda m: True, quiet_handlers=False, out=io.StringIO())
        try:
            cli.main(['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(auth), '--archive', str(zp)], ctx)
            cls.ing = next((t / 'p2' / 'runs').glob('INGEST_QC_*'))
            _, ish = p2_qc.verify_valid_run(cls.ing, 'INGEST_QC')
            kd = sy.write_key_decision(t / 'k.json', ish)
            cli.main(['propose-allowlist', '--ingest-run', str(cls.ing), '--key-decision', str(kd)], ctx)
            prop = t / 'p2' / 'allowlist' / 'allowlist_proposal_sd9_out.csv'
            sc = sy.write_scope_approval(t / 's.json', sha256(prop), ish, sha256(kd), False)
            cli.main(['lock-allowlist', '--mode', 'ALLOWLIST_LOCK', '--proposal', str(prop), '--feature-scope-approval',
                      str(sc), '--ingest-run', str(cls.ing), '--key-decision', str(kd)], ctx)
            cls.lock = t / 'p2' / 'allowlist' / 'allowlist_lock_v1.json'
            cli.main(['split', '--mode', 'SPLIT', '--authorization', str(auth), '--ingest-run', str(cls.ing),
                      '--key-decision', str(kd), '--allowlist-lock', str(cls.lock)], ctx)
            cls.split = next((t / 'p2' / 'runs').glob('SPLIT_*'))
            cli.main(['materialize-dev', '--mode', 'DEV_MATERIALIZE', '--authorization', str(auth), '--archive', str(zp),
                      '--ingest-run', str(cls.ing), '--split-run', str(cls.split), '--allowlist-lock', str(cls.lock)], ctx)
            cls.dev = next((t / 'p2' / 'runs').glob('DEV_MATERIALIZE_*'))
        finally:
            guard.restore_network()
        _, cls.dev_sha = p2_qc.verify_valid_run(cls.dev, 'DEV_MATERIALIZE')
        _, cls.split_sha = p2_qc.verify_valid_run(cls.split, 'SPLIT')
        _, cls.ing_sha = p2_qc.verify_valid_run(cls.ing, 'INGEST_QC')
        cls.expl_values = dict(dev_run_valid_sha256=cls.dev_sha, split_run_valid_sha256=cls.split_sha,
                               ingest_run_valid_sha256=cls.ing_sha, allowlist_lock_sha256=sha256(cls.lock))
        a = write_auth(t / 'mx.json', pm.MODE, **cls.expl_values)
        with mock.patch.dict(pm.HGB_FIXED, FAST_HGB), mock.patch.object(pm, 'clone', wraps=sk_clone) as cl:
            cls.rc, cls.console = cls.run_cli('run', pm.MODE, a)
            cls.clone_calls = cl.call_count
        cls.expl = next((t / 'p2' / 'runs').glob(f'{pm.MODE}_*'))
        _, cls.expl_sha = p2_qc.verify_valid_run(cls.expl, pm.MODE)

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    @classmethod
    def run_cli(cls, cmd, mode, auth, out_base=None, confirm=None, extra=()):
        out = io.StringIO()
        ctx = pm.Ctx(out_base=out_base or cls.t / 'p2', confirm=confirm or (lambda m: True), quiet_handlers=False,
                     require_clean_thread_env=False, out=out)
        args = [cmd, '--mode', mode, '--authorization', str(auth), '--dev-run', str(cls.dev), '--split-run',
                str(cls.split), '--ingest-run', str(cls.ing), '--allowlist-lock', str(cls.lock)] + list(extra)
        try:
            rc = pm.main(args, ctx)
        finally:
            guard.restore_network()
        return rc, json.loads(out.getvalue())

    def ledger(self, out_base=None):
        return pm.BudgetLedger(Path(out_base or self.t / 'p2') / pm.LEDGER_DIR)


class TestChainExploration(Chain):
    def test_valid_run_console_and_budget(self):
        self.assertEqual(self.rc, 0, self.console)
        self.assertTrue(pm.validate_console(self.console))
        self.assertEqual((self.console['status'], self.console['fit_attempts_this_run'],
                          self.console['fit_attempts_consumed_total']), ('VALID', 930, 930))
        self.assertEqual(self.ledger().consumed(pm.STAGE), 930)
        self.assertEqual(self.clone_calls, 920)                       # fresh clone for every non-Dummy fit
        rec = json.loads((self.expl / 'RUN_VALID.json').read_text(encoding='utf-8'))
        self.assertEqual(rec['inputs']['model_files_sha256'], pm.current_model_file_hashes())
        self.assertEqual(rec['code_sha256'], p2_qc.code_hashes())
        self.assertFalse((self.ledger().lock).exists())

    def test_outputs_complete(self):
        oof = pm.read_csv_exact(self.expl / pm.OOF_FILE)
        self.assertEqual(len(oof), 2 * cfg.EXPECTED_DEV)
        for r in (0, 1):
            self.assertEqual(sorted(oof[oof['repeat'] == r]['dev_position']), list(range(cfg.EXPECTED_DEV)))
        P = oof[list(pm.PRED_COLUMNS)].to_numpy()
        self.assertTrue(np.isfinite(P).all() and (P > 0).all())
        att = json.loads((self.expl / pm.ATTEMPTS_FILE).read_text(encoding='utf-8'))
        self.assertEqual([a['seq'] for a in att], list(range(1, 931)))
        man = json.loads((self.expl / pm.MODEL_MANIFEST).read_text(encoding='utf-8'))['models']
        self.assertEqual(len(man), 90)
        self.assertEqual({m['pair'] for m in man}, set(pm.PRED_COLUMNS))

    def test_selection_follows_inner_losses(self):
        inner = pm.read_csv_exact(self.expl / pm.INNER_FILE)
        sel = pm.read_csv_exact(self.expl / pm.SELECTION_FILE)
        self.assertEqual(len(sel), 80)
        for _, s in sel.iterrows():
            g = inner[(inner.outer_j == s.outer_j) & (inner.block == s.block) & (inner.family == s.family)]
            self.assertEqual(pm.select_candidate(dict(zip(g.candidate, g.inner_loss)), pm.candidate_order(s.family)),
                             s.selected)

    def test_inner_loss_normalisation_and_stored_model_reproduces_oof(self):
        data, cv, _, _ = pm.load_verified_inputs(self.dev, self.split, self.ing, self.lock)
        cols = pm.block_columns('E1')
        tr, va = cv.outer(0)
        total = 0.0
        for a, b in cv.inner(0):
            est = sk_clone(pm.build_pipeline('Poisson', 'P_ALPHA_1', cols)).fit(data.X.iloc[a][cols], data.y[a])
            total += pm.individual_deviance(data.y[b], est.predict(data.X.iloc[b][cols])).sum()
        inner = pm.read_csv_exact(self.expl / pm.INNER_FILE)
        rec = inner[(inner.outer_j == 0) & (inner.block == 'E1') & (inner.candidate == 'P_ALPHA_1')]['inner_loss']
        self.assertAlmostEqual(float(rec.iloc[0]), total / len(tr), places=12)
        man = json.loads((self.expl / pm.MODEL_MANIFEST).read_text(encoding='utf-8'))['models']
        entry = next(m for m in man if m['outer_j'] == 0 and m['pair'] == 'E1_Poisson')
        mu = pm.load_model(self.expl, entry).predict(data.X.iloc[va][cols])
        oof = pm.read_csv_exact(self.expl / pm.OOF_FILE)
        got = oof[oof['repeat'] == 0].set_index('dev_position').loc[va, 'E1_Poisson'].to_numpy()
        np.testing.assert_array_equal(mu, got)

    def test_reused_authorization_refused_and_budget_unchanged(self):
        a = self.t / 'mx.json'
        rc, out = self.run_cli('run', pm.MODE, a)
        self.assertEqual((rc, out['status'], out['reason']), (2, 'REFUSED', 'AUTHORIZATION_ALREADY_USED'))
        self.assertEqual(self.ledger().consumed(), 930)

    def test_unknown_category_counts_logged_for_every_attempt(self):
        att = json.loads((self.expl / pm.ATTEMPTS_FILE).read_text(encoding='utf-8'))
        self.assertTrue(all(isinstance(a['unknown_category_rows'], dict) for a in att))
        self.assertTrue(all(isinstance(v, int) and v > 0 for a in att for v in a['unknown_category_rows'].values()))
        meta = json.loads((self.expl / pm.META_FILE).read_text(encoding='utf-8'))
        self.assertIn('attempts_with_unknown', meta['unknown_nominal_categories'])

    def test_no_private_artefact_read_before_confirmation(self):
        """Integrity, environment and authorization phase 1 only; nothing under the private run area is
        hashed or opened before the interactive confirmation, and the ledger folder is not even created."""
        a = write_auth(self.t / 'pc.json', pm.MODE, **self.expl_values)
        seen = []
        real_sha = pm.sha256

        def spy(p):
            seen.append(str(Path(p).resolve()))
            return real_sha(p)

        def refuse(mode):
            raise guard.GuardError('Confirmation phrase not given; refused.')
        with tempfile.TemporaryDirectory() as ob, mock.patch.object(pm, 'sha256', side_effect=spy), \
                mock.patch.object(pm, 'verify_valid_run', side_effect=AssertionError('private read')) as vv:
            rc, out = self.run_cli('run', pm.MODE, a, out_base=Path(ob), confirm=refuse)
            self.assertEqual((rc, out['status'], out['reason']), (2, 'REFUSED', 'CONFIRMATION_REFUSED'))
            vv.assert_not_called()
            self.assertFalse((Path(ob) / pm.LEDGER_DIR).exists())
        private = str((self.t / 'p2').resolve())
        self.assertTrue(seen)
        self.assertFalse([p for p in seen if p.startswith(private)])

    def test_environment_requires_project_venv(self):
        with mock.patch.object(sys, 'prefix', str(self.t)), self.assertRaises(pm.ModelError) as cm:
            pm.verify_environment(require_clean=False)
        self.assertEqual(cm.exception.category, 'ENVIRONMENT_CHECK_FAILED')
        with mock.patch.object(pm, '_current_pools_single', side_effect=[True, False]), \
                self.assertRaises(pm.ModelError):
            with pm.single_thread():
                pass

    def test_new_authorization_cannot_exceed_budget(self):
        a = write_auth(self.t / 'mx2.json', pm.MODE, **self.expl_values)
        a.write_text(a.read_text(encoding='utf-8') + ' ', encoding='utf-8')
        rc, out = self.run_cli('run', pm.MODE, a)
        self.assertEqual((rc, out['status']), (1, 'FAILED'))
        self.assertEqual(out['reason'], 'BUDGET_EXHAUSTED')
        self.assertEqual(self.ledger().consumed(), 930)
        self.assertFalse(self.ledger().authorization_used(sha256(a)))

    def test_bad_authorizations_refused(self):
        cases = {'template': pm.template_path(pm.MODE),
                 'limit': write_auth(self.t / 'b1.json', pm.MODE, **dict(self.expl_values, max_real_fit_attempts=931)),
                 'lock': write_auth(self.t / 'b2.json', pm.MODE, **dict(self.expl_values), model_lock_sha256='0' * 64),
                 'dev': write_auth(self.t / 'b3.json', pm.MODE, **dict(self.expl_values, dev_run_valid_sha256='1' * 64))}
        for name, a in cases.items():
            rc, out = self.run_cli('run', pm.MODE, a)
            with self.subTest(name):
                self.assertEqual((rc, out['status'], out['reason']), (2, 'REFUSED', 'AUTHORIZATION_REFUSED'))
        rc, out = self.run_cli('run', pm.EVAL_MODE, self.t / 'mx.json')
        self.assertEqual(rc, 2)

    def test_non_interactive_shell_refused(self):
        a = write_auth(self.t / 'ni.json', pm.MODE, **self.expl_values)
        with tempfile.TemporaryDirectory() as ob:
            rc, out = self.run_cli('run', pm.MODE, a, out_base=Path(ob), confirm=guard.interactive_confirm)
            self.assertEqual((rc, out['status']), (2, 'REFUSED'))
            self.assertEqual(self.ledger(ob).consumed(), 0)

    def test_stale_lock_blocks_and_interrupted_run_stays_counted(self):
        a = write_auth(self.t / 'st.json', pm.MODE, **self.expl_values)
        with tempfile.TemporaryDirectory() as ob:
            led = self.ledger(ob)
            led.lock.write_text(json.dumps({'run_id': 'killed'}), encoding='utf-8')     # left by a killed process
            rc, out = self.run_cli('run', pm.MODE, a, out_base=Path(ob))
            self.assertEqual((rc, out['status'], out['reason']), (1, 'FAILED', 'RUN_LOCK_HELD'))
            self.assertEqual(led.consumed(), 0)
            self.assertFalse(led.authorization_used(sha256(a)))
            led.lock.unlink()
            orig = pm.BudgetLedger.record_attempt

            def flaky(self_, stage, info):
                if info['seq'] == 3:
                    raise KeyboardInterrupt
                return orig(self_, stage, info)
            with mock.patch.object(pm.BudgetLedger, 'record_attempt', flaky), mock.patch.dict(pm.HGB_FIXED, FAST_HGB), \
                    self.assertRaises(KeyboardInterrupt):
                self.run_cli('run', pm.MODE, a, out_base=Path(ob))
            runs = sorted((Path(ob) / 'runs').glob(f'{pm.MODE}_*'))
            self.assertTrue(all(not (r / 'RUN_VALID.json').exists() for r in runs))
            for r in runs:
                with self.assertRaises(p2_qc.QCStop):
                    p2_qc.verify_valid_run(r, pm.MODE)
            self.assertEqual(led.consumed(), 2)
            self.assertTrue(led.authorization_used(sha256(a)))
            self.assertFalse(led.lock.exists())
            b = write_auth(self.t / 'st2.json', pm.MODE, **self.expl_values)
            b.write_text(b.read_text(encoding='utf-8') + '  ', encoding='utf-8')
            rc, out = self.run_cli('run', pm.MODE, b, out_base=Path(ob))
            self.assertEqual((rc, out['status']), (1, 'FAILED'))           # no full rerun within the cap
            self.assertEqual(led.consumed(), 2)

    def test_dev_input_with_test_key_refused_by_content(self):
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / self.dev.name
            shutil.copytree(self.dev, bad)
            plan = json.loads((self.split / 'split_manifest_private.json').read_text(encoding='utf-8'))
            f = bad / iso.DEV_FILE
            df = pd.read_csv(f, keep_default_na=False, na_values=[''])
            df.loc[0, '__key'] = plan['test_keys'][0]
            f.unlink()
            df.to_csv(f, index=False, lineterminator='\n')
            side = json.loads((bad / iso.SIDECAR).read_text(encoding='utf-8'))
            side['file_sha256'] = sha256(f)
            (bad / iso.SIDECAR).write_text(json.dumps(side, indent=1, sort_keys=True), encoding='utf-8')
            rv = json.loads((bad / 'RUN_VALID.json').read_text(encoding='utf-8'))
            rv['files'] = {k: sha256(bad / k) for k in rv['files']}
            (bad / 'RUN_VALID.json').write_text(json.dumps(rv, indent=1, sort_keys=True), encoding='utf-8')
            with self.assertRaises(iso.IsolationError):
                pm.load_verified_inputs(bad, self.split, self.ing, self.lock)

    def test_evaluate_runs_and_real_permutation_is_disabled(self):
        a = write_auth(self.t / 'ev.json', pm.EVAL_MODE, exploration_run_valid_sha256=self.expl_sha,
                       dev_run_valid_sha256=self.dev_sha, eval_revision_sha256=None)
        with mock.patch.object(pm, 'single_thread', wraps=pm.single_thread) as stw:
            rc, out = self.run_cli('evaluate', pm.EVAL_MODE, a, extra=['--exploration-run', str(self.expl)])
        self.assertEqual(rc, 0, out)
        self.assertGreaterEqual(stw.call_count, 1)                      # one-thread section
        self.assertTrue(pm.validate_console(out))
        run = next((self.t / 'p2' / 'runs').glob(f'{pm.EVAL_MODE}_*'))
        p2_qc.verify_valid_run(run, pm.EVAL_MODE)
        m = json.loads((run / ev.METRICS_FILE).read_text(encoding='utf-8'))
        b = json.loads((run / ev.BOOT_FILE).read_text(encoding='utf-8'))
        self.assertEqual((len(m['pairs']), len(m['contrasts']), b['n_boot']), (9, 6, 2000))
        self.assertIsNone(m['pairs']['Dummy']['spearman'])
        self.assertEqual(self.ledger().consumed(), 930)                 # evaluation does not fit
        rc2, _ = self.run_cli('evaluate', pm.EVAL_MODE, a, extra=['--exploration-run', str(self.expl)])
        self.assertEqual(rc2, 2)                                        # single use
        # no real permutation path in this version, whatever the arguments
        out = io.StringIO()
        try:
            rc = pm.main(['permute', '--mode', pm.PERM_MODE, '--pairs', 'E4_Poisson'],
                         pm.Ctx(out_base=self.t / 'p2', confirm=lambda m: True, quiet_handlers=False,
                                require_clean_thread_env=False, out=out))
        finally:
            guard.restore_network()
        self.assertEqual((rc, json.loads(out.getvalue())), (2, {'status': 'REFUSED', 'reason': 'COMMAND_DISABLED'}))
        from p2_errors import DisabledStageError
        with self.assertRaises(DisabledStageError):
            xai.run_permutation(self.expl, self.dev, self.split, self.ing, self.lock, self.t / 'p2', self.ledger(),
                                'a' * 64, ['E4_Poisson'])
        self.assertFalse(list((self.t / 'p2' / 'runs').glob(f'{pm.PERM_MODE}_*')))
        self.assertFalse(pm.REAL_PERMUTATION_ENABLED)
        self.assertEqual(self.ledger().consumed(), 930)

    def test_eval_code_binding(self):
        cur = pm.current_model_file_hashes()
        fit_lock = json.loads((self.expl / 'RUN_VALID.json').read_text(encoding='utf-8'))['inputs']['model_lock_sha256']
        self.assertEqual(fit_lock, sha256(pm.MODEL_LOCK_FILE))
        self.assertIsNone(ev.check_eval_code(self.expl, None, self.expl_sha))     # default: everything unchanged
        new_lock = self.t / 'new_lock.json'
        new_lock.write_text('{"synthetic": "revised lock"}', encoding='utf-8')
        changed = dict(cur, **{pm.EVAL_FILE: 'e' * 64})
        good = {'revision_type': ev.REVISION_TYPE, 'version': 1, 'status': 'APPROVED',
                'approved_by': 'project_owner', 'date': dt.date.today().isoformat(),
                'exploration_run_valid_sha256': self.expl_sha, 'fit_file_sha256': cur[pm.FIT_FILE],
                'previous_eval_file_sha256': cur[pm.EVAL_FILE], 'new_eval_file_sha256': 'e' * 64,
                'previous_model_lock_sha256': fit_lock, 'new_model_lock_sha256': sha256(new_lock),
                'results_seen': True, 'reason': 'Metric formula correction (synthetic test)',
                'scientific_impact_reviewed': True, 'all_models_reevaluated': True,
                'affects_inner_selection_or_training': False, 'statement': ev.REVISION_STATEMENT}
        p = self.t / 'rev.json'
        with mock.patch.object(pm, 'current_model_file_hashes', return_value=changed):
            with self.assertRaises(pm.ModelError):
                ev.check_eval_code(self.expl, None, self.expl_sha, lock_path=new_lock)
            p.write_text(json.dumps(good), encoding='utf-8')
            self.assertEqual(ev.check_eval_code(self.expl, p, self.expl_sha, lock_path=new_lock), sha256(p))
            for bad in (dict(good, affects_inner_selection_or_training=True), dict(good, previous_eval_file_sha256='0' * 64),
                        dict(good, previous_model_lock_sha256='0' * 64), dict(good, new_model_lock_sha256='0' * 64)):
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.subTest(), self.assertRaises(guard.GuardError):
                    ev.check_eval_code(self.expl, p, self.expl_sha, lock_path=new_lock)
            p.write_text(json.dumps(good), encoding='utf-8')
        for other in (pm.FIT_FILE, pm.XAI_FILE, pm.G1_RECORD):        # never acceptable, revision or not
            with mock.patch.object(pm, 'current_model_file_hashes',
                                   return_value=dict(changed, **{other: 'f' * 64})), self.subTest(other=other):
                with self.assertRaises(pm.ModelError):
                    ev.check_eval_code(self.expl, p, self.expl_sha, lock_path=new_lock)
        with self.assertRaises(pm.ModelError):                          # same files, different lock
            ev.check_eval_code(self.expl, None, self.expl_sha, lock_path=new_lock)
        with self.assertRaises(guard.GuardError):                       # unchanged code: no revision accepted
            ev.check_eval_code(self.expl, p, self.expl_sha)

    def test_folder_without_run_valid_is_unusable(self):
        with tempfile.TemporaryDirectory() as t:
            half = Path(t) / self.expl.name
            shutil.copytree(self.expl, half)
            (half / 'RUN_VALID.json').unlink()
            with self.assertRaises(p2_qc.QCStop):
                p2_qc.verify_valid_run(half, pm.MODE)


if __name__ == '__main__':
    unittest.main()
