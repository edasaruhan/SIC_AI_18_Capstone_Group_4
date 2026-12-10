"""Assignment-5 extension tests (scripts/p2_final.py) - synthetic data only, separate from tests/ (304) and
tests_report/ (50).

Run from the project root:
    cmd /c ".venv\\Scripts\\python.exe -B -m unittest discover -s tests_final -v <NUL"

Every refusal is asserted by its console category or error category, so a test cannot pass because a different
control happened to refuse. No real data, no private project files: all runs live in temporary folders.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import p2_final as fx  # noqa: E402  (imports p2_model first: single-thread environment)
import ast  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_cli as cli  # noqa: E402
import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_qc  # noqa: E402
import p2_synth as sy  # noqa: E402
import semantic_transforms as st  # noqa: E402
from p2_final import pm, xai  # noqa: E402
from preflight import sha256  # noqa: E402

FAST_HGB = {'max_iter': 3}          # test speed only; the protocol value is asserted in TestFixedDesign
SRC = (ROOT / fx.FINAL_FILE).read_text(encoding='utf-8')


def fake_v2_ledger(out_base, n=930, tail_ok=True):
    """Synthetic assignment-4 ledger: n FIT_ATTEMPT records of stage ASSIGNMENT4."""
    d = Path(out_base) / pm.LEDGER_DIR
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({'type': 'FIT_ATTEMPT', 'stage': 'ASSIGNMENT4', 'run_id': 'r', 'seq': i + 1, 'utc': 'x'})
             for i in range(n)]
    text = '\n'.join(lines) + ('\n' if tail_ok else '')
    (d / pm.LEDGER_NAME).write_text(text, encoding='utf-8', newline='\n')
    return d


def ledger(out_base):
    return fx.FinalLedger(Path(out_base) / fx.LEDGER_DIR, Path(out_base) / pm.LEDGER_DIR)


def mpd_table(winner=None, e2=None, base=1.0):
    """Synthetic MPD values; the given pairs get the lowest values."""
    mpd = {m: base + 0.01 * i for i, m in enumerate(pm.PRED_COLUMNS)}
    if winner:
        mpd[winner] = 0.5
    if e2:
        mpd[e2] = min(mpd[e2], 0.6) if e2 != winner else 0.5
    return mpd


# ---------------------------------------------------------------- selection rule and fit plan
class TestSelectionRule(unittest.TestCase):
    def test_minimum_wins(self):
        self.assertEqual(fx.select_pair(mpd_table('E3_HGB'), fx.PREFERENCE), 'E3_HGB')

    def test_ties_within_tolerance(self):
        mpd = mpd_table()
        mpd.update({'E4_HGB': 0.5, 'E2_Poisson': 0.5 + 0.5e-12, 'E3_Poisson': 0.5 + 0.9e-12})
        self.assertEqual(fx.select_pair(mpd, fx.PREFERENCE), 'E2_Poisson')        # Poisson > HGB, then fewer blocks
        mpd['Dummy'] = 0.5 + 1e-12
        self.assertEqual(fx.select_pair(mpd, fx.PREFERENCE), 'Dummy')             # Dummy first among ties
        mpd['Dummy'] = 0.5 + 2e-12
        self.assertEqual(fx.select_pair(mpd, fx.PREFERENCE), 'E2_Poisson')        # outside 1e-12: no tie

    def test_preference_order_is_protocol(self):
        self.assertEqual(fx.PREFERENCE, ('Dummy', 'E1_Poisson', 'E2_Poisson', 'E3_Poisson', 'E4_Poisson',
                                         'E1_HGB', 'E2_HGB', 'E3_HGB', 'E4_HGB'))
        self.assertEqual(set(fx.PREFERENCE), set(pm.PRED_COLUMNS))
        self.assertEqual(fx.E2_PREFERENCE, ('Dummy', 'E2_Poisson', 'E2_HGB'))

    def test_e2_choice_ignores_other_blocks(self):
        mpd = mpd_table('E4_HGB')
        mpd['E2_HGB'] = 0.7
        self.assertEqual(fx.select_pair(mpd, fx.E2_PREFERENCE), 'E2_HGB')

    def test_nonfinite_or_missing_stops(self):
        mpd = mpd_table()
        mpd['E1_HGB'] = float('nan')
        with self.assertRaises(fx.FinalError) as c:
            fx.select_pair(mpd, fx.PREFERENCE)
        self.assertEqual(c.exception.category, 'INPUT_VERIFICATION_FAILED')
        del mpd['E1_HGB']
        with self.assertRaises(fx.FinalError):
            fx.select_pair(mpd, fx.PREFERENCE)

    def test_explain_pairs(self):
        self.assertEqual(fx.explain_pairs('E4_Poisson'), ['E4_Poisson'])
        self.assertEqual(fx.explain_pairs('Dummy'), ['E4_Poisson'])
        self.assertEqual(fx.explain_pairs('E3_HGB'), ['E4_Poisson', 'E3_HGB'])

    def test_fit_plan_budget_scenarios(self):
        """26 is an upper bound, reached only with two different Poisson pairs (4 x 3 + 1 each);
        HGB has 3 candidates (3 x 3 + 1)."""
        n = lambda a, b: len(fx.fit_plan(a, b))  # noqa: E731
        self.assertEqual((len(pm.candidate_order('Poisson')), len(pm.candidate_order('HGB'))), (4, 3))
        self.assertEqual(n('E4_Poisson', 'E2_Poisson'), 26)
        self.assertEqual(n('E3_Poisson', 'E2_HGB'), 23)
        self.assertEqual(n('E4_HGB', 'E2_Poisson'), 23)
        self.assertEqual(n('E4_HGB', 'E2_HGB'), 20)
        self.assertEqual(n('E2_Poisson', 'E2_Poisson'), 13)
        self.assertEqual(n('E2_HGB', 'E2_HGB'), 10)
        self.assertEqual(n('E4_Poisson', 'Dummy'), 14)
        self.assertEqual(n('E3_HGB', 'Dummy'), 11)
        self.assertEqual(n('Dummy', 'E2_Poisson'), 14)
        self.assertEqual(n('Dummy', 'Dummy'), 1)
        worst = max(n(a, b) for a in fx.PREFERENCE for b in fx.E2_PREFERENCE)
        self.assertEqual(worst, fx.BUDGET)
        self.assertEqual(fx.BUDGET, 26)
        jobs = fx.fit_plan('E4_Poisson', 'E2_Poisson')
        self.assertEqual([j[0] for j in jobs].count('REFIT'), 2)                  # each pair refit exactly once
        self.assertEqual(jobs[12], ('REFIT', 'E4_Poisson', None, None))


class TestFixedDesign(unittest.TestCase):
    def test_seeds_and_constants(self):
        self.assertEqual((fx.SEED_FINAL, fx.SEED_TEST_BOOT, fx.SEED_S2_BOOT), (20261400, 20261601, 20261602))
        self.assertEqual(pm.HGB_FIXED['max_iter'], 100)
        self.assertEqual(fx.V2_EXPECTED_CONSUMED, 930)
        self.assertEqual(pm.TIE_TOL, 1e-12)

    def test_base_disabled_modes_unchanged_and_names_distinct(self):
        self.assertEqual(cfg.DISABLED_MODES, ('TEST_FINAL', 'SAMPLE2_VALIDATION', 'FINAL_INNER_SPLIT',
                                              'MODEL_TRAINING', 'QC_DIAGNOSE'))
        self.assertFalse(set(fx.FINAL_MODES) & set(cfg.DISABLED_MODES))
        self.assertFalse(set(fx.FINAL_MODES) & {pm.MODE, pm.EVAL_MODE, pm.PERM_MODE})
        with self.assertRaises(guard.GuardError):
            guard.check_mode_enabled('TEST_FINAL')                               # base path stays closed


# ---------------------------------------------------------------- final split (F2)
class TestFinalSplit(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(3).poisson(1.2, 397).clip(0, 7)

    def test_matches_protocol_definition(self):
        folds, idx = fx.final_three_fold(self.y)
        skf = StratifiedKFold(3, shuffle=True, random_state=20261400)
        ref = [(np.sort(a), np.sort(b)) for a, b in skf.split(np.zeros(397), np.minimum(self.y, 3))]
        for (a, b), (ra, rb) in zip(folds, ref):
            np.testing.assert_array_equal(a, ra)
            np.testing.assert_array_equal(b, rb)
        self.assertEqual(sorted(np.concatenate([b for _, b in folds]).tolist()), list(range(397)))
        self.assertEqual(fx.final_three_fold(self.y)[1], idx)                     # deterministic

    def test_inadequate_strata_stop(self):
        y = np.zeros(50, dtype=int)
        y[:2] = 3                                                                  # stratum 3 has 2 < 3 members
        with self.assertRaises(fx.FinalError) as c:
            fx.final_three_fold(y)
        self.assertEqual(c.exception.category, 'PREFIT_CHECK_FAILED')


# ---------------------------------------------------------------- ledger
class LedgerCase(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)
        self.v2 = fake_v2_ledger(self.t)
        self.v2_file = self.v2 / pm.LEDGER_NAME

    def tearDown(self):
        self._t.cleanup()


class TestFinalLedger(LedgerCase):
    def test_v2_check_is_read_only(self):
        before = sha256(self.v2_file)
        led = ledger(self.t)
        led.acquire('run1')
        led.release()
        self.assertEqual(sha256(self.v2_file), before)
        self.assertFalse((self.v2 / pm.RUN_LOCK_NAME).exists())
        self.assertEqual(led.consumed(fx.STAGE), 0)
        base = [e for e in led._entries() if e['type'] == 'V2_BASELINE']
        self.assertEqual(len(base), 1)
        self.assertEqual((base[0]['v2_consumed_assignment4'], base[0]['v2_consumed_total']), (930, 930))
        led.acquire('run2')                                                        # baseline written once only
        led.release()
        self.assertEqual(sum(e['type'] == 'V2_BASELINE' for e in led._entries()), 1)

    def assert_v2_refused(self):
        led = ledger(self.t)
        with self.assertRaises(fx.FinalError) as c:
            led.acquire('run')
        self.assertEqual(c.exception.category, 'V2_LEDGER_CHECK_FAILED')
        self.assertFalse(led.lock.exists())                                        # lock released on refusal

    def test_v2_wrong_count(self):
        fake_v2_ledger(self.t, n=929)
        self.assert_v2_refused()

    def test_v2_incomplete_tail(self):
        fake_v2_ledger(self.t, tail_ok=False)
        self.assert_v2_refused()

    def test_v2_damaged(self):
        self.v2_file.write_text(self.v2_file.read_text(encoding='utf-8') + 'not json\n', encoding='utf-8')
        self.assert_v2_refused()

    def test_v2_missing(self):
        self.v2_file.unlink()
        self.assert_v2_refused()

    def test_v2_run_lock_present(self):
        (self.v2 / pm.RUN_LOCK_NAME).write_text('{}', encoding='utf-8')
        self.assert_v2_refused()

    def test_v2_changed_after_baseline(self):
        led = ledger(self.t)
        led.acquire('a')
        led.release()
        rows = self.v2_file.read_text(encoding='utf-8').split('\n')
        rows[0] = rows[0].replace('"run_id": "r"', '"run_id": "q"')               # same count, other bytes
        self.v2_file.write_text('\n'.join(rows), encoding='utf-8', newline='\n')
        self.assert_v2_refused()

    def test_cap_and_stage(self):
        led = ledger(self.t)
        self.assertEqual((led.caps, led.cap_total), ({'ASSIGNMENT5': 26}, 26))
        led.acquire('a')
        for i in range(26):
            led.record_attempt(fx.STAGE, {'seq': i + 1})
        with self.assertRaises(pm.ModelError) as c:
            led.record_attempt(fx.STAGE, {'seq': 27})
        self.assertEqual(c.exception.category, 'BUDGET_EXHAUSTED')
        with self.assertRaises(pm.ModelError):
            led.record_attempt('ASSIGNMENT4', {'seq': 1})
        led.release()
        self.assertEqual(led.consumed(fx.STAGE), 26)
        self.assertEqual(led.remaining(fx.STAGE), 0)

    def test_torn_last_line_counts_and_blocks(self):
        led = ledger(self.t)
        led.acquire('a')
        led.record_attempt(fx.STAGE, {'seq': 1})
        led.release()
        with open(led.path, 'a', encoding='utf-8') as fh:
            fh.write('{"type": "FIT_ATT')                                          # killed while writing
        self.assertEqual(led.consumed(fx.STAGE), 2)
        with self.assertRaises(pm.ModelError) as c:
            led.acquire('b')
        self.assertEqual(c.exception.category, 'BUDGET_LEDGER_REVIEW_REQUIRED')

    def test_partition_opened_once(self):
        led = ledger(self.t)
        led.acquire('a')
        self.assertFalse(led.partition_opened('TEST'))
        led.mark_partition('TEST')
        with self.assertRaises(fx.FinalError) as c:
            led.mark_partition('TEST')
        self.assertEqual(c.exception.category, 'PARTITION_ALREADY_OPENED')
        led.mark_partition('SAMPLE2')
        led.release()
        self.assertTrue(ledger(self.t).partition_opened('TEST'))

    def test_v2_modes_not_accepted_in_final_ledger(self):
        led = ledger(self.t)
        led.acquire('a')
        with self.assertRaises(pm.ModelError):
            led.mark_authorization('b' * 64, pm.MODE)
        led.mark_authorization('c' * 64, fx.FIT_MODE)
        led.release()


# ---------------------------------------------------------------- fit loop: counting, interruption, no re-fit
class TestFitLoop(LedgerCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, _ = pm.synthetic_dev()
        cls.y = np.asarray(cls.y)
        cls.folds, _ = fx.final_three_fold(cls.y)

    def run_loop(self, final, e2, led):
        with mock.patch.dict(pm.HGB_FIXED, FAST_HGB), pm.single_thread():
            return fx.run_final_fits(self.X, self.y, self.folds, final, e2, led)

    def test_attempts_recorded_before_each_fit(self):
        led = ledger(self.t)
        led.acquire('a')
        seen = []
        real = pm.build_pipeline

        def spy(*a, **k):
            p = real(*a, **k)
            orig = p.fit

            def fit(*fa, **fk):
                seen.append(led.consumed(fx.STAGE))
                return orig(*fa, **fk)
            p.fit = fit
            return p
        with mock.patch.object(pm, 'build_pipeline', spy), mock.patch.object(fx, 'clone', lambda e: e):
            res = self.run_loop('E2_HGB', 'E2_HGB', led)
        led.release()
        self.assertEqual(len(res['attempts']), 10)
        self.assertEqual(seen, list(range(1, 11)))                                 # ledger ahead of every fit call
        self.assertEqual(led.consumed(fx.STAGE), 10)

    def test_dummy_refit_counts(self):
        led = ledger(self.t)
        led.acquire('a')
        res = self.run_loop('Dummy', 'Dummy', led)
        led.release()
        self.assertEqual((len(res['attempts']), led.consumed(fx.STAGE)), (1, 1))
        self.assertEqual(res['chosen'], {'Dummy': 'D0'})

    def test_full_26(self):
        led = ledger(self.t)
        led.acquire('a')
        res = self.run_loop('E4_Poisson', 'E2_Poisson', led)
        led.release()
        self.assertEqual(led.consumed(fx.STAGE), 26)
        self.assertEqual(led.remaining(fx.STAGE), 0)
        self.assertEqual(sorted(res['models']), ['E2_Poisson', 'E4_Poisson'])
        self.assertEqual(sum(a['kind'] == 'REFIT' for a in res['attempts']), 2)

    def test_failed_and_interrupted_attempts_count_and_no_retry(self):
        for exc in (ValueError('synthetic fit failure'), KeyboardInterrupt()):
            with self.subTest(type(exc).__name__):
                out = Path(tempfile.mkdtemp(dir=self.t))
                fake_v2_ledger(out)
                led = ledger(out)
                led.acquire('a')
                calls = {'n': 0}
                real = pm.build_pipeline

                def flaky(*a, **k):
                    p = real(*a, **k)
                    orig = p.fit

                    def fit(*fa, **fk):
                        calls['n'] += 1
                        if calls['n'] == 4:
                            raise exc
                        return orig(*fa, **fk)
                    p.fit = fit
                    return p
                with mock.patch.object(pm, 'build_pipeline', flaky), mock.patch.object(fx, 'clone', lambda e: e):
                    with self.assertRaises(type(exc)):
                        self.run_loop('E4_Poisson', 'E4_Poisson', led)
                led.release()
                self.assertEqual(calls['n'], 4)                                    # no automatic retry
                self.assertEqual(led.consumed(fx.STAGE), 4)                        # the failed attempt counts

    def test_recall_cannot_refit_when_budget_short(self):
        """A second FINAL_FIT after an interrupted one: refused before any fit when the remaining budget is below
        the plan (no partial resume)."""
        out = Path(tempfile.mkdtemp(dir=self.t))
        fake_v2_ledger(out)
        led = ledger(out)
        led.acquire('a')
        for i in range(7):
            led.record_attempt(fx.STAGE, {'seq': i + 1})
        led.release()
        self.assertLess(ledger(out).remaining(fx.STAGE), 26)
        # the run-level check (run_final_fit) is exercised in the chain; here the ledger itself refuses the 20th
        led = ledger(out)
        led.acquire('b')
        with mock.patch.dict(pm.HGB_FIXED, FAST_HGB), pm.single_thread():
            with self.assertRaises(pm.ModelError) as c:
                fx.run_final_fits(self.X, self.y, self.folds, 'E4_Poisson', 'E2_HGB', led)
        led.release()
        self.assertEqual(c.exception.category, 'BUDGET_EXHAUSTED')
        self.assertEqual(ledger(out).consumed(fx.STAGE), 26)                       # never above the cap


# ---------------------------------------------------------------- sample-2 data stop classification
class TestSample2Prepare(unittest.TestCase):
    """Data stop only for checks that depend on not-yet-checked sample-2 data; code, specification or record
    inconsistencies are FinalError without a stop record."""

    @classmethod
    def setUpClass(cls):
        df = population()
        s2 = df[df['SAMPLE'] == 2].copy()
        cls.s2 = s2[[c for c in s2.columns if c in fx.rd.load_columns()]]
        cls.keys = cls.s2[cfg.KEY_CANDIDATE].to_numpy(dtype=float)
        cls.n = int(fx.co.eligibility_mask(cls.s2, 2).sum())

    def prep(self, s2=None, expected=None, ok=True, keys=None):
        s2 = self.s2 if s2 is None else s2
        return fx.prepare_sample2(s2, ok, self.keys if keys is None else keys, self.n if expected is None else expected)

    def test_valid(self):
        X, y, rec = self.prep()
        self.assertEqual(list(X.columns), pm.block_columns('E2'))
        self.assertEqual(len(y), self.n)
        self.assertTrue(set(np.unique(y)) <= set(range(8)))
        self.assertTrue(all(r['status'] != 'FAIL' for r in rec['qc']))

    def assert_stop(self, failed, **kw):
        with self.assertRaises(fx.Sample2DataStop) as c:
            self.prep(**kw)
        self.assertEqual(c.exception.category, 'SAMPLE2_DATA_STOP')
        self.assertEqual(c.exception.failed[0], failed)
        self.assertTrue(fx.data_stop_checks_valid(c.exception.failed))             # only permitted identifiers

    def assert_infra(self, category, **kw):
        with self.assertRaises(fx.FinalError) as c:
            self.prep(**kw)
        self.assertNotIsInstance(c.exception, fx.Sample2DataStop)
        self.assertEqual(c.exception.category, category)

    def test_qc02s_mismatch_is_data_stop(self):
        self.assert_stop('QC-02S', expected=self.n + 1)

    def test_qc_error_is_data_stop(self):
        s2 = self.s2.copy()
        s2['F2'] = 2.0                                                             # QC-04 ERROR on every row
        self.assert_stop('QC-04', s2=s2)

    def test_target_item_failure_is_data_stop(self):
        with mock.patch.object(fx.co, 'target', side_effect=fx.CohortError('target items invalid')):
            self.assert_stop('QC-18S')

    def test_permitted_identifiers(self):
        """Fixed identifiers and the three permitted shapes only."""
        self.assertEqual(fx.S2_DATA_STOP_CHECKS, ('QC-02S', 'QC-18S') + tuple(f'QC-{i:02d}' for i in range(3, 15)) +
                         ('E2_VALUES', 'NUMERIC_INFINITE', 'BINARY_NAN_VALUE', 'BINARY_VALUE', 'NOMINAL_VALUE'))
        for ok in (['QC-02S'], ['QC-18S'], ['QC-04'], ['QC-03', 'QC-09', 'QC-14'], ['E2_VALUES', 'NOMINAL_VALUE'],
                   ['E2_VALUES', 'NUMERIC_INFINITE', 'BINARY_VALUE']):
            self.assertTrue(fx.data_stop_checks_valid(ok), ok)
        for bad in ([], ['QC-99'], ['E2_TRANSFORM'], ['E2_SCHEMA'], ['ISO-DISJOINT'], ['QC-19S'], ['QC-15'],
                    ['QC-16'], ['QC-04', 'QC-04'], ['QC-05', 'QC-04'], ['E2_VALUES'], ['NOMINAL_VALUE'],
                    ['E2_VALUES', 'QC-04'], ['QC-02S', 'QC-04'], [4], 'QC-04', None):
            self.assertFalse(fx.data_stop_checks_valid(bad), bad)

    def test_qc_failure_outside_permitted_range_is_not_a_data_stop(self):
        fake = [{'check_id': 'QC-16', 'status': 'FAIL', 'n': 1}]
        with mock.patch.object(fx.st, 'run_qc', return_value=fake):
            self.assert_infra('RUN_FAILED')

    def test_partition_mismatch_is_not_a_data_stop(self):
        """The partition was verified at ingest under the same archive hash: a mismatch is an inconsistency."""
        self.assert_infra('INPUT_VERIFICATION_FAILED', ok=False)

    def test_duplicate_key_is_not_a_data_stop(self):
        s2 = self.s2.copy()
        k = s2[cfg.KEY_CANDIDATE].to_numpy().copy()
        k[1] = k[0]
        s2[cfg.KEY_CANDIDATE] = k
        self.assert_infra('INPUT_VERIFICATION_FAILED', s2=s2, keys=k)

    def test_ingest_key_mismatch_is_not_a_data_stop(self):
        self.assert_infra('INPUT_VERIFICATION_FAILED', keys=self.keys[:-1])

    def test_spec_error_is_not_a_data_stop(self):
        with mock.patch.object(fx.st, 'apply_transforms', side_effect=fx.st.SpecError('spec')):
            self.assert_infra('RUN_FAILED')

    def test_transform_qc_error_after_qc_passed_is_not_a_data_stop(self):
        with mock.patch.object(fx.st, 'apply_transforms', side_effect=fx.st.QualityControlError('qc')):
            self.assert_infra('RUN_FAILED')

    def test_e2_schema_mismatch_is_not_a_data_stop(self):
        X, _, _ = self.prep()
        with mock.patch.object(fx.st, 'apply_transforms', return_value=X.iloc[:, 1:]):
            self.assert_infra('RUN_FAILED')

    def test_missing_source_column_is_not_a_data_stop(self):
        req = fx.st.required_sources(cfg.SAMPLE2)
        self.assert_infra('INPUT_VERIFICATION_FAILED', s2=self.s2.drop(columns=[req[-1]]))

    def test_infrastructure_errors_propagate_unchanged(self):
        for exc in (OSError('disk'), MemoryError(), ValueError('x')):
            with self.subTest(type(exc).__name__), \
                    mock.patch.object(fx.st, 'run_qc', side_effect=exc), self.assertRaises(type(exc)) as c:
                self.prep()
            self.assertNotIsInstance(c.exception, fx.Sample2DataStop)


# ---------------------------------------------------------------- single opening: row-selective reader
class SpyReader:
    """Wraps the real reader; records every call (columns, rows) so that the test can prove which rows were
    materialized."""

    def __init__(self):
        import pyreadstat
        self.real = pyreadstat.read_sav
        self.calls = []

    def __call__(self, path, **kw):
        df, meta = self.real(path, **kw)
        self.calls.append({'usecols': kw.get('usecols'), 'offset': kw.get('row_offset', 0), 'n': len(df),
                           'metadataonly': kw.get('metadataonly', False)})
        return df, meta


class TestRowSelectiveReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        t = Path(cls._t.name)
        cls.df = population()
        cls.zip, cls.exp = sy.write_zip(cls.df, t)
        cls.schema = sy.schema_for(cls.df)
        (t / 'tmp').mkdir()
        cls.tmp = t / 'tmp'

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def read(self, sample):
        spy = SpyReader()
        out, ok = fx.read_sample_rows(self.zip, sample, self.exp, schema=self.schema, reader=spy, tmp_root=self.tmp)
        return out, ok, spy

    def test_only_requested_rows_materialized(self):
        for sample, other in ((cfg.SAMPLE2, cfg.MAIN_SAMPLE), (cfg.MAIN_SAMPLE, cfg.SAMPLE2)):
            with self.subTest(sample=sample):
                out, ok, spy = self.read(sample)
                self.assertTrue(ok)
                want = np.flatnonzero(self.df['SAMPLE'].to_numpy() == sample)
                self.assertEqual(list(out.index), want.tolist())                 # index = source row position
                self.assertTrue((out['SAMPLE'] == sample).all())
                pos_other = set(np.flatnonzero(self.df['SAMPLE'].to_numpy() == other).tolist())
                for c in spy.calls:
                    if c['metadataonly']:
                        self.assertEqual(c['n'], 0)
                    elif c['usecols'] == ['SAMPLE']:
                        continue                                                  # subsample indicator only
                    else:
                        rows = set(range(c['offset'], c['offset'] + c['n']))
                        self.assertFalse(rows & pos_other, 'a row of the other subsample was materialized')
                full = self.df.loc[want, list(out.columns)]
                pd.testing.assert_frame_equal(out, full, check_dtype=False)

    def test_interleaved_rows_give_several_runs(self):
        _, _, spy = self.read(cfg.SAMPLE2)
        data_calls = [c for c in spy.calls if not c['metadataonly'] and c['usecols'] != ['SAMPLE']]
        self.assertGreater(len(data_calls), 1)
        self.assertEqual(sum(c['n'] for c in data_calls), int((self.df['SAMPLE'] == 2).sum()))

    def test_runs_helper(self):
        self.assertEqual(fx._runs([0, 1, 2, 5, 7, 8]), [(0, 3), (5, 1), (7, 2)])
        self.assertEqual(fx._runs([]), [])

    def test_wrong_rows_returned_refused(self):
        spy = SpyReader()

        def lying(path, **kw):
            kw.pop('row_offset', None)
            kw.pop('row_limit', None)
            return spy(path, **kw)
        with self.assertRaises(fx.FinalError) as c:
            fx.read_sample_rows(self.zip, cfg.SAMPLE2, self.exp, schema=self.schema, reader=lying, tmp_root=self.tmp)
        self.assertEqual(c.exception.category, 'INPUT_VERIFICATION_FAILED')


# ---------------------------------------------------------------- one verified read per run (RunBundle)
class TestRunBundle(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name) / 'runs' / 'FINAL_SELECTION_x'
        self.d.mkdir(parents=True)
        p2_qc.write_json(self.d, 'a.json', {'v': 1})
        p2_qc.write_json(self.d, 'b.json', {'v': 2})
        p2_qc.finalize_valid(self.d, fx.SELECT_MODE, ['a.json', 'b.json'], {'x': 1})

    def tearDown(self):
        self._t.cleanup()

    def test_same_result_as_locked_verifier(self):
        b = fx.read_run(self.d, fx.SELECT_MODE)
        rec, sha = p2_qc.verify_valid_run(self.d, fx.SELECT_MODE)
        self.assertEqual((b.rec, b.sha), (rec, sha))
        self.assertEqual(b.json('a.json'), {'v': 1})

    def test_keep_limits_memory_but_hashes_everything(self):
        b = fx.read_run(self.d, fx.SELECT_MODE, keep={'a.json'})
        self.assertEqual(set(b.blobs), {'a.json'})
        (self.d / 'b.json').write_text('{"v": 3}', encoding='utf-8')
        with self.assertRaises(fx.FinalError):
            fx.read_run(self.d, fx.SELECT_MODE, keep={'a.json'})

    def test_bytes_used_are_bytes_hashed(self):
        b = fx.read_run(self.d, fx.SELECT_MODE)
        (self.d / 'a.json').write_text('{"v": 9}', encoding='utf-8')               # replaced after the read
        self.assertEqual(b.json('a.json'), {'v': 1})                               # the verified bytes are used

    def test_refusals(self):
        with self.assertRaises(fx.FinalError):
            fx.read_run(self.d, fx.TEST_MODE)                                      # wrong mode
        with self.assertRaises(fx.FinalError):
            fx.read_run(self.d, fx.SELECT_MODE, keep={'missing.json'})
        with mock.patch.object(p2_qc, 'code_hashes', return_value={}):
            with self.assertRaises(fx.FinalError) as c:
                fx.read_run(self.d, fx.SELECT_MODE)
        self.assertEqual(c.exception.category, 'INTEGRITY_CHECK_FAILED')

    def test_bundle_reused_and_path_checked(self):
        b = fx.read_run(self.d, fx.SELECT_MODE)
        with mock.patch.object(fx, 'read_run', side_effect=AssertionError('second read')):
            self.assertIs(fx._vrun(self.d, fx.SELECT_MODE, {'k': b}, 'k'), b)
            with self.assertRaises(fx.FinalError):
                fx._vrun(self.d.parent, fx.SELECT_MODE, {'k': b}, 'k')
            with self.assertRaises(fx.FinalError):
                fx._vrun(self.d, fx.TEST_MODE, {'k': b}, 'k')


# ---------------------------------------------------------------- p2_model run as a script in its own process
SCRIPT_DRIVER = r'''
"""Test helper (written to a temporary folder): executes scripts/p2_model.py as the __main__ module of this
separate process, as "python scripts/p2_model.py ..." does, without its command-line entry point, then runs one
task with a synthetic context. Models are therefore pickled by the locked joblib.dump path with __main__ class
references, exactly as in the real assignment-4 exploration run."""
import io
import json
import sys
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
src_path = Path(spec['p2_model'])
src = src_path.read_text(encoding='utf-8')
entry = "if __name__ == '__main__':\n    raise SystemExit(main())"
if src.count(entry) != 1:
    raise SystemExit('entry point not found')
g = sys.modules['__main__'].__dict__
g['__file__'] = str(src_path)
exec(compile(src.replace(entry, ''), str(src_path), 'exec'), g)
assert EmptyTrainingColumnToZero.__module__ == '__main__'
result = {}
if spec['task'] == 'cli':
    HGB_FIXED.update(spec.get('hgb', {}))
    ctx = Ctx(out_base=Path(spec['out_base']), confirm=lambda m: True, quiet_handlers=False,
              require_clean_thread_env=False, out=io.StringIO())
    result['rc'] = main(spec['args'], ctx)
    result['out'] = ctx.out.getvalue()
elif spec['task'] == 'unit_models':
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    out = Path(spec['out_dir'])
    rng = np.random.default_rng(5)
    X = pd.DataFrame({'a': rng.normal(size=60), 'b': np.r_[np.full(30, np.nan), rng.normal(size=30)]})
    y = rng.poisson(2.0, size=60).astype(float)
    pipe = Pipeline([('pre', ColumnTransformer([('num', EmptyTrainingColumnToZero(), ['a', 'b'])], remainder='drop',
                                               sparse_threshold=0.0)),
                     ('model', HistGradientBoostingRegressor(loss='poisson', max_iter=5, random_state=0))])
    pipe.fit(X, y)
    joblib.dump(pipe, out / 'script_mode_hgb.joblib')
    result['pred'] = [float(v) for v in pipe.predict(X)]

    class OtherMainClass:
        pass

    joblib.dump(OtherMainClass(), out / 'other_main_class.joblib')
sys.stdout.write('\n' + json.dumps(result) + '\n')
'''


def unit_frame():
    """The frame of the 'unit_models' task (same generator and calls)."""
    rng = np.random.default_rng(5)
    return pd.DataFrame({'a': rng.normal(size=60), 'b': np.r_[np.full(30, np.nan), rng.normal(size=30)]})


def run_as_script(task, **spec):
    """Runs the driver in a separate Python process (same interpreter) and returns its JSON result."""
    with tempfile.TemporaryDirectory() as d:
        drv, sp = Path(d) / 'p2_model_script_driver.py', Path(d) / 'spec.json'
        drv.write_text(SCRIPT_DRIVER, encoding='utf-8')
        sp.write_text(json.dumps(dict(spec, task=task, p2_model=str(ROOT / pm.FIT_FILE))), encoding='utf-8')
        r = subprocess.run([sys.executable, '-B', str(drv), str(sp)], cwd=str(ROOT), capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=3600)
    if r.returncode != 0:
        raise AssertionError('script-mode driver failed: ' + r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main_has_alias():
    return any(hasattr(sys.modules['__main__'], n) for n in fx.MAIN_ALIASES)


class TestScriptModeModels(unittest.TestCase):
    """First real F5 attempt: RUN_FAILED, AttributeError. A model pickled while p2_model was the __main__
    script refers to __main__.EmptyTrainingColumnToZero; the extension must open it through the real joblib path
    and leave __main__ as it was."""

    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        d = Path(cls._t.name)
        cls.res = run_as_script('unit_models', out_dir=str(d))
        cls.hgb = (d / 'script_mode_hgb.joblib').read_bytes()
        cls.other = (d / 'other_main_class.joblib').read_bytes()
        cls.X = unit_frame()

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def setUp(self):
        self.assertFalse(main_has_alias())

    @staticmethod
    def bundle(b):
        entry = {'file': 'models/outer_j00_E4_HGB.joblib', 'sha256': hashlib.sha256(b).hexdigest()}
        return SimpleNamespace(blobs={entry['file']: b}), entry

    def test_script_mode_bytes_refer_to_main(self):
        self.assertIn(b'EmptyTrainingColumnToZero', self.hgb)
        self.assertIn(b'__main__', self.hgb)
        self.assertNotIn(b'p2_model', self.hgb)

    def test_plain_joblib_load_reproduces_failure(self):
        """Without the alias the stored model cannot be opened here (the real F5 failure)."""
        with self.assertRaises(AttributeError) as c:
            joblib.load(io.BytesIO(self.hgb))
        self.assertIn('EmptyTrainingColumnToZero', str(c.exception))

    def test_bundle_loader_opens_and_predicts_identically(self):
        """Opened through _load_bundle_model (joblib.load on the verified bytes); the class is the locked
        p2_model class; predictions equal those of the saving process; __main__ is clean afterwards."""
        m = fx._load_bundle_model(*self.bundle(self.hgb))
        self.assertIs(type(m.named_steps['pre'].transformers_[0][1]), pm.EmptyTrainingColumnToZero)
        self.assertTrue(np.array_equal(m.predict(self.X), np.asarray(self.res['pred'])))
        self.assertFalse(main_has_alias())

    def test_alias_restored_when_unpickling_fails(self):
        """The alias exists only during the load and is removed also when the load raises."""
        seen = []

        def failing_load(f):
            seen.append(main_has_alias())
            raise RuntimeError('simulated unpickling failure')

        with mock.patch.object(fx.joblib, 'load', side_effect=failing_load):
            with self.assertRaises(RuntimeError):
                fx._load_bundle_model(*self.bundle(self.hgb))
        self.assertEqual(seen, [True])
        self.assertFalse(main_has_alias())

    def test_existing_identical_binding_is_kept(self):
        main = sys.modules['__main__']
        main.EmptyTrainingColumnToZero = pm.EmptyTrainingColumnToZero
        try:
            fx._load_bundle_model(*self.bundle(self.hgb))
            self.assertIs(main.EmptyTrainingColumnToZero, pm.EmptyTrainingColumnToZero)
        finally:
            del main.EmptyTrainingColumnToZero

    def test_other_main_class_is_not_aliased(self):
        """Only the named class is bound; any other __main__ reference still fails."""
        with self.assertRaises(AttributeError):
            fx._load_bundle_model(*self.bundle(self.other))
        self.assertFalse(main_has_alias())

    def test_conflicting_main_binding_refused(self):
        """A different object under the class name in __main__ stops the run and is left untouched."""
        main = sys.modules['__main__']

        class Impostor:
            pass

        main.EmptyTrainingColumnToZero = Impostor
        try:
            with mock.patch.object(fx.joblib, 'load', side_effect=AssertionError('loaded')) as ld:
                with self.assertRaises(fx.FinalError) as c:
                    fx._load_bundle_model(*self.bundle(self.hgb))
            self.assertEqual((c.exception.category, ld.call_count), ('INTEGRITY_CHECK_FAILED', 0))
            self.assertIs(main.EmptyTrainingColumnToZero, Impostor)
        finally:
            del main.EmptyTrainingColumnToZero


# ---------------------------------------------------------------- authorization and console
def write_auth(path, mode, **values):
    a = json.loads(fx.template_path(mode).read_text(encoding='utf-8'))
    a.update(status='AUTHORIZED', date=dt.date.today().isoformat())
    a.update(values)
    Path(path).write_text(json.dumps(a), encoding='utf-8')
    return Path(path)


class TestAuthorization(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)
        self.static = {'code_lock_sha256': guard.verify_code_lock(), 'model_lock_sha256': pm.verify_model_lock(),
                       'g1_record_sha256': sha256(ROOT / pm.G1_RECORD)}
        self.static['final_lock_sha256'] = fx.verify_final_lock(self.static['code_lock_sha256'],
                                                                self.static['model_lock_sha256'])

    def tearDown(self):
        self._t.cleanup()

    def static_for(self, mode):
        s = dict(self.static)
        if mode == fx.FIT_MODE:
            s['max_real_fit_attempts'] = 26
        if mode in (fx.TEST_MODE, fx.S2_MODE):
            s['archive_sha256'] = fx.EXPECTED['zip_sha256']
        return s

    def binding(self, mode):
        b = {k: 'a' * 64 for k in fx.AUTH_SPECS[mode]['extra'] if k in fx.RUN_BINDING_KEYS}
        if 'sample2_status' in fx.AUTH_SPECS[mode]['extra']:
            b['sample2_status'] = fx.S2_COMPLETED
        return b

    def test_templates_match_specs(self):
        for mode, spec in fx.AUTH_SPECS.items():
            with self.subTest(mode):
                t = json.loads(fx.template_path(mode).read_text(encoding='utf-8'))
                self.assertEqual(set(t), set(fx.COMMON_AUTH_KEYS) | set(spec['extra']))
                self.assertEqual((t['authorization_type'], t['mode'], t['statement'], t['status']),
                                 (spec['type'], mode, spec['statement'], 'TEMPLATE_NOT_AUTHORIZED'))
                self.assertIn('single use', t['statement'])
                for k, v in self.static_for(mode).items():
                    self.assertEqual(t[k], v)

    def test_valid_and_refusals(self):
        for mode in fx.AUTH_SPECS:
            with self.subTest(mode):
                ok = write_auth(self.t / f'{mode}.json', mode, **self.binding(mode))
                fx.validate_final_authorization(ok, mode, self.static_for(mode))
                cases = {'template': fx.template_path(mode),
                         'status': write_auth(self.t / 's.json', mode, status='TEMPLATE_NOT_AUTHORIZED',
                                              **self.binding(mode)),
                         'future': write_auth(self.t / 'f.json', mode, date='2999-01-01', **self.binding(mode)),
                         'statement': write_auth(self.t / 'st.json', mode, statement='x', **self.binding(mode)),
                         'final_lock': write_auth(self.t / 'l.json', mode, final_lock_sha256='b' * 64,
                                                  **self.binding(mode)),
                         'binding_form': write_auth(self.t / 'b.json', mode,
                                                    **{k: 'not-a-hash' for k in self.binding(mode)})}
                other = next(m for m in fx.AUTH_SPECS if m != mode)
                cases['other_mode'] = write_auth(self.t / 'o.json', other, **self.binding(other))
                for name, p in cases.items():
                    with self.subTest(case=name), self.assertRaises(guard.GuardError):
                        fx.validate_final_authorization(p, mode, self.static_for(mode))

    def test_export_sample2_status_values(self):
        a = write_auth(self.t / 'e.json', fx.EXPORT_MODE, **dict(self.binding(fx.EXPORT_MODE), sample2_status='MAYBE'))
        with self.assertRaises(guard.GuardError):
            fx.validate_final_authorization(a, fx.EXPORT_MODE, self.static_for(fx.EXPORT_MODE))
        for v in (fx.S2_COMPLETED, fx.S2_NOT_COMPLETED):
            a = write_auth(self.t / f'{v}.json', fx.EXPORT_MODE, **dict(self.binding(fx.EXPORT_MODE), sample2_status=v))
            fx.validate_final_authorization(a, fx.EXPORT_MODE, self.static_for(fx.EXPORT_MODE))

    def test_authorization_hash_is_of_validated_bytes(self):
        a = write_auth(self.t / 'h.json', fx.SELECT_MODE, **self.binding(fx.SELECT_MODE))
        _, h = fx.validate_final_authorization(a, fx.SELECT_MODE, self.static_for(fx.SELECT_MODE))
        self.assertEqual(h, sha256(a))
        bom = self.t / 'bom.json'
        bom.write_bytes(b'\xef\xbb\xbf' + a.read_bytes())
        with self.assertRaises(guard.GuardError):
            fx.validate_final_authorization(bom, fx.SELECT_MODE, self.static_for(fx.SELECT_MODE))

    def test_fit_limit_bound(self):
        a = write_auth(self.t / 'x.json', fx.FIT_MODE, max_real_fit_attempts=27, **self.binding(fx.FIT_MODE))
        with self.assertRaises(guard.GuardError):
            fx.validate_final_authorization(a, fx.FIT_MODE, self.static_for(fx.FIT_MODE))

    def test_console_whitelist(self):
        self.assertTrue(fx.validate_console({'stage': fx.FIT_MODE, 'status': 'VALID', 'fit_attempts_this_run': 26}))
        self.assertFalse(fx.validate_console({'status': 'VALID', 'mpd': 0.5}))
        self.assertFalse(fx.validate_console({'status': 'FAILED', 'reason': 'some text'}))
        self.assertFalse(fx.validate_console({'status': 'VALID', 'fit_attempts_this_run': 27}))
        self.assertTrue(fx.validate_console({'status': 'FAILED', 'reason': 'SAMPLE2_DATA_STOP'}))


# ---------------------------------------------------------------- F8 export builder (K5-3)
def fake_result(pair, rng):
    v = lambda: float(rng.uniform(0.5, 1.5))  # noqa: E731
    metrics = {'pair': pair, 'metrics': {'mpd': v(), 'mae': v(), 'spearman': v(), 'd2': v(), 'null_mpd': v(),
                                         'calibration': {'combined': {'observed_mean': v(), 'predicted_mean': v(),
                                                                      'difference': v()}},
                                         'above_7': {'count': 3}}}
    summ = lambda: {'valid_draws': 2000, 'ci95': [v(), v()]}  # noqa: E731
    boot = {'pairs': {pair: {'mpd': summ(), 'mae': summ(), 'd2': summ(), 'calibration_difference': summ()}}}
    return {'metrics': metrics, 'boot': boot}


def fake_perm(pairs):
    imp = {'source:GM_2': {'mpd_increase_weighted_mean': 0.01, 'spread_min': 0.0, 'spread_max': 0.02},
           'block:E2': {'mpd_increase_weighted_mean': 0.05, 'spread_min': 0.04, 'spread_max': 0.06}}
    return {'pairs': {p: {'importance': imp} for p in pairs}}


class TestExportBuilder(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def build(self, final, e2, s2_done=True):
        sel = {'final_pair': final, 'e2_pair': e2}
        rows, notes = fx.export_rows(sel, fake_perm(fx.explain_pairs(final)), fake_result(final, self.rng),
                                     fake_result(e2, self.rng) if s2_done else None)
        texts = {n: fx.csv_text(n, rows[n], notes[n]) for n in fx.EXPORT_TABLES}
        for n, t in texts.items():
            fx.check_candidate_text(n, t)
        return rows, notes, texts

    def test_whitelist_has_no_private_measure(self):
        for name, spec in fx.EXPORT_TABLES.items():
            for c in spec['columns']:
                self.assertFalse([t for t in fx.FORBIDDEN_TOKENS if t in c.lower()], (name, c))
        self.assertEqual(fx.EXPORT_TABLES['final_mpd']['tier'], 'PRIMARY_CANDIDATE')
        for n in ('final_secondary_metrics', 'final_calibration_difference', 'final_permutation_importance'):
            self.assertEqual(fx.EXPORT_TABLES[n]['tier'], 'REVIEW_REQUIRED_BEFORE_CANDIDACY')

    def test_learner_rows(self):
        rows, _, texts = self.build('E3_Poisson', 'E2_HGB')
        self.assertEqual([r['evaluation'] for r in rows['final_mpd']], ['TEST', 'SAMPLE2'])
        self.assertEqual({r['pair'] for r in rows['final_permutation_importance']}, {'E4_Poisson', 'E3_Poisson'})
        joined = ''.join(texts.values()).lower()
        for t in ('d2', 'null', 'observed', 'above_7'):
            self.assertNotIn(t, joined)
        self.assertTrue(all(t.startswith('# Kaynak veri') for t in texts.values()))
        self.assertTrue(all('MANUAL_DISCLOSURE_REVIEW_REQUIRED' in t.split('\n')[1] for t in texts.values()))
        self.assertRegex(texts['final_mpd'].split('\n')[-2], r'^SAMPLE2,E2_HGB,\d\.\d{3},\d\.\d{3},\d\.\d{3}$')

    def test_dummy_branches_have_no_metric_rows(self):
        rows, notes, _ = self.build('Dummy', 'Dummy')
        self.assertEqual(rows['final_mpd'], [])
        self.assertEqual(rows['final_secondary_metrics'], [])
        self.assertEqual(rows['final_calibration_difference'], [])
        self.assertEqual(len(notes['final_mpd']), 2)
        self.assertEqual({r['pair'] for r in rows['final_permutation_importance']}, {'E4_Poisson'})
        rows, _, _ = self.build('E4_HGB', 'Dummy')
        self.assertEqual([r['evaluation'] for r in rows['final_mpd']], ['TEST'])

    def test_sample2_not_completed(self):
        rows, notes, _ = self.build('E4_Poisson', 'E2_Poisson', s2_done=False)
        self.assertEqual([r['evaluation'] for r in rows['final_mpd']], ['TEST'])
        self.assertIn('SAMPLE2: not completed', notes['final_mpd'][0])

    def test_two_pair_permutation_after_sorted_json_roundtrip(self):
        """Regression: the permutation record is written with sorted keys, so every second explained
        pair (all of them sort before E4_Poisson) came back first and the export refused the run."""
        twos = [f for f in fx.PREFERENCE if len(fx.explain_pairs(f)) == 2]
        self.assertEqual(len(twos), len(fx.PREFERENCE) - 2)                       # all but Dummy and E4_Poisson
        with tempfile.TemporaryDirectory() as t:
            for i, final in enumerate(twos):
                with self.subTest(final):
                    order = fx.explain_pairs(final)
                    p2_qc.write_json(t, f'perm{i}.json', fake_perm(order))
                    perm = json.loads((Path(t) / f'perm{i}.json').read_text(encoding='utf-8'))
                    self.assertNotEqual(list(perm['pairs']), order)                # the stored order differs
                    rows, _ = fx.export_rows({'final_pair': final, 'e2_pair': 'E2_Poisson'}, perm,
                                             fake_result(final, self.rng), fake_result('E2_Poisson', self.rng))
                    got = list(dict.fromkeys(r['pair'] for r in rows['final_permutation_importance']))
                    self.assertEqual(got, order)                                   # protocol order in the output

    def test_permutation_pairs_must_match_as_a_set(self):
        sel = {'final_pair': 'E3_HGB', 'e2_pair': 'E2_Poisson'}
        for pairs in (['E4_Poisson'], ['E4_Poisson', 'E3_HGB', 'E2_HGB'], ['E4_Poisson', 'E2_HGB']):
            with self.subTest(pairs=pairs), self.assertRaises(fx.FinalError):
                fx.export_rows(sel, fake_perm(pairs), fake_result('E3_HGB', self.rng), None)

    def test_gates(self):
        rows, notes, texts = self.build('E4_Poisson', 'E2_Poisson')
        bad = texts['final_mpd'].replace('mpd_ci95_high', 'd2')
        with self.assertRaises(fx.FinalError):
            fx.check_candidate_text('final_mpd', bad)
        with self.assertRaises(fx.FinalError):
            fx._fmt(float('nan'))
        r = dict(rows['final_mpd'][0], d2=0.1)
        with self.assertRaises(fx.FinalError):
            fx.csv_text('final_mpd', [r], [])
        sel = {'final_pair': 'E4_Poisson', 'e2_pair': 'E2_Poisson'}
        with self.assertRaises(fx.FinalError):
            fx.export_rows(sel, fake_perm(['E4_Poisson']), fake_result('E3_HGB', self.rng), None)


# ---------------------------------------------------------------- static code rules
class TestStaticRules(unittest.TestCase):
    def test_no_print_network_pickle(self):
        self.assertNotRegex(SRC, r'(?<![\w.])print\(')
        self.assertIsNone(re.search(r'^\s*(import|from)\s+(socket|urllib|requests|http|ftplib|smtplib)\b', SRC, re.M))
        self.assertNotIn('import pickle', SRC)

    def test_no_second_read_helpers(self):
        """Run records and stored models are read once (RunBundle); the locked verify_valid_run and load_model
        (hash, then a second read) are not called by the extension. The remaining locked readers are
        load_verified_inputs, verify_lock and private_sav_copy."""
        tree = ast.parse(SRC)
        names = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', None)
                 for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for banned in ('verify_valid_run', 'load_model', 'read_minimal', 'read_csv_path', 'verify_lock',
                       'load_split'):
            self.assertNotIn(banned, names)
        self.assertNotRegex(SRC, r'pd\.read_csv\(Path\(')

    def test_locked_runner_not_called(self):
        tree = ast.parse(SRC)
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertNotIn('run_permutation', calls)
        self.assertNotIn('run_exploration', calls)
        self.assertNotIn('REAL_PERMUTATION_ENABLED', SRC.split('"""', 2)[2])      # never toggled
        self.assertFalse(pm.REAL_PERMUTATION_ENABLED)

    def test_main_alias_scope(self):
        """Exactly one class name is aliased, and only the loader of stored assignment-4 models uses it (the
        frozen final models are pickled in this process under p2_model and are opened without it)."""
        self.assertEqual(fx.MAIN_ALIASES, ('EmptyTrainingColumnToZero',))
        tree = ast.parse(SRC)
        users = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                 for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == '_main_class_aliases'}
        self.assertEqual(users, {'_load_bundle_model'})

    def test_lock_covers_extension(self):
        rec = json.loads(fx.FINAL_LOCK_FILE.read_text(encoding='utf-8'))
        self.assertEqual(set(rec['files']), set(fx.FINAL_LOCK_FILES))
        self.assertEqual(rec['extends_base_code_lock_sha256'], sha256(cfg.CODE_LOCK_FILE))
        self.assertEqual(rec['extends_model_lock_sha256'], sha256(pm.MODEL_LOCK_FILE))
        fx.verify_final_lock(sha256(cfg.CODE_LOCK_FILE), sha256(pm.MODEL_LOCK_FILE))

    def test_lock_detects_change(self):
        with tempfile.TemporaryDirectory() as t:
            rec = json.loads(fx.FINAL_LOCK_FILE.read_text(encoding='utf-8'))
            rec['files'][fx.FINAL_FILE] = '0' * 64
            p = Path(t) / 'lock.json'
            p.write_text(json.dumps(rec), encoding='utf-8')
            with self.assertRaises(fx.FinalError) as c:
                fx.verify_final_lock(sha256(cfg.CODE_LOCK_FILE), sha256(pm.MODEL_LOCK_FILE), p)
            self.assertEqual(c.exception.category, 'INTEGRITY_CHECK_FAILED')


# ---------------------------------------------------------------- real-chain CLI on synthetic data
def population():
    """p2_synth population with varied sample-2 targets (sample-2 rows of base_row are all identical)."""
    df = sy.population()
    rng = np.random.default_rng(29)
    s2 = df['SAMPLE'] == 2
    for t in st.TARGET_ITEMS:
        df.loc[s2, t] = np.where(rng.random(int(s2.sum())) < 0.5, 1.0, rng.integers(2, 5, int(s2.sum())).astype(float))
    return df


class Chain(unittest.TestCase):
    """Synthetic ingest -> split -> dev -> exploration (930) -> evaluate, then every assignment-5 mode through the
    real command line (fake interactive confirmation, temporary folders and ledgers)."""

    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls._t.name)
        df = population()
        cls.n_s2 = int(fx.co.eligibility_mask(df[df['SAMPLE'] == 2], 2).sum())
        zp, exp = sy.write_zip(df, t)
        cls.zip, cls.exp, cls.schema = zp, exp, sy.schema_for(df)
        (t / 'tmp').mkdir()
        auth = sy.write_authorization(t / 'a.json', exp['zip_sha256'], ['INGEST_QC', 'SPLIT', 'DEV_MATERIALIZE'])
        ctx = cli.Ctx(expected=exp, schema=cls.schema, tmp_root=t / 'tmp', out_base=t / 'p2',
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
        chain = dict(dev_run_valid_sha256=cls.dev_sha, split_run_valid_sha256=cls.split_sha,
                     ingest_run_valid_sha256=cls.ing_sha, allowlist_lock_sha256=sha256(cls.lock))
        run_args = ['--dev-run', str(cls.dev), '--split-run', str(cls.split), '--ingest-run', str(cls.ing),
                    '--allowlist-lock', str(cls.lock)]
        # exploration and evaluate run with p2_model as the __main__ script of a separate process, as in the
        # real assignment-4 runs, so the stored HGB pipelines carry __main__ class references.
        a = cls.model_auth(t / 'mx.json', pm.MODE, **chain)
        r = run_as_script('cli', out_base=str(t / 'p2'), hgb=FAST_HGB,
                          args=['run', '--mode', pm.MODE, '--authorization', str(a)] + run_args)
        assert r['rc'] == 0, r
        cls.expl = next((t / 'p2' / 'runs').glob(f'{pm.MODE}_*'))
        _, cls.expl_sha = p2_qc.verify_valid_run(cls.expl, pm.MODE)
        a = cls.model_auth(t / 'ev.json', pm.EVAL_MODE, exploration_run_valid_sha256=cls.expl_sha,
                           dev_run_valid_sha256=cls.dev_sha, eval_revision_sha256=None)
        r = run_as_script('cli', out_base=str(t / 'p2'),
                          args=['evaluate', '--mode', pm.EVAL_MODE, '--authorization', str(a), '--exploration-run',
                                str(cls.expl)] + run_args)
        assert r['rc'] == 0, r
        cls.eval = next((t / 'p2' / 'runs').glob(f'{pm.EVAL_MODE}_*'))
        cls.v2_sha = sha256(t / 'p2' / pm.LEDGER_DIR / pm.LEDGER_NAME)
        # ---- assignment 5, in run order: F1, F5, F2-F4, F6, F7
        cls.sel, cls.sel_out = cls.final_step('select', fx.SELECT_MODE, evaluate_run=cls.eval,
                                              exploration_run=cls.expl)
        cls.sel_sha = p2_qc.verify_valid_run(cls.sel, fx.SELECT_MODE)[1]
        cls.perm, cls.perm_out = cls.final_step('permute', fx.PERM_MODE, selection_run=cls.sel,
                                                exploration_run=cls.expl, dev_run=cls.dev, split_run=cls.split,
                                                ingest_run=cls.ing, allowlist_lock=cls.lock)
        with mock.patch.dict(pm.HGB_FIXED, FAST_HGB):
            cls.fit, cls.fit_out = cls.final_step('fit', fx.FIT_MODE, selection_run=cls.sel, dev_run=cls.dev,
                                                  split_run=cls.split, ingest_run=cls.ing, allowlist_lock=cls.lock)
        cls.test, cls.test_out = cls.final_step('test', fx.TEST_MODE, final_fit_run=cls.fit, permutation_run=cls.perm,
                                                archive=cls.zip, ingest_run=cls.ing, split_run=cls.split,
                                                allowlist_lock=cls.lock)
        cls.s2, cls.s2_out = cls.final_step('sample2', fx.S2_MODE, final_fit_run=cls.fit, permutation_run=cls.perm,
                                            archive=cls.zip, ingest_run=cls.ing, allowlist_lock=cls.lock)
        cls.export, cls.export_out = cls.final_step('export', fx.EXPORT_MODE, override={'sample2_status': fx.S2_COMPLETED},
                                                    selection_run=cls.sel, permutation_run=cls.perm,
                                                    test_run=cls.test, sample2_run=cls.s2)

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    # ---- helpers
    @classmethod
    def model_auth(cls, path, mode, **values):
        a = json.loads(pm.template_path(mode).read_text(encoding='utf-8'))
        a.update(status='AUTHORIZED', date=dt.date.today().isoformat(), **values)
        Path(path).write_text(json.dumps(a), encoding='utf-8')
        return Path(path)

    @classmethod
    def ctx(cls, out_base=None, confirm=None, **kw):
        return fx.Ctx(out_base=out_base or cls.t / 'p2', confirm=confirm or (lambda m: True), quiet_handlers=False,
                      require_clean_thread_env=False, expected=cls.exp, schema=cls.schema, tmp_root=cls.t / 'tmp',
                      expected_s2=kw.pop('expected_s2', cls.n_s2), out=io.StringIO(), **kw)

    @classmethod
    def cli(cls, cmd, mode, auth, ctx=None, **paths):
        ctx = ctx or cls.ctx()
        args = [cmd, '--mode', mode, '--authorization', str(auth)]
        for k, v in paths.items():
            args += ['--' + k.replace('_', '-'), str(v)]
        try:
            rc = fx.main(args, ctx)
        finally:
            guard.restore_network()
        return rc, json.loads(ctx.out.getvalue())

    @classmethod
    def bindings(cls, mode, paths):
        m = {'evaluate_run': ('evaluate_run_valid_sha256', pm.EVAL_MODE),
             'exploration_run': ('exploration_run_valid_sha256', pm.MODE),
             'selection_run': ('selection_run_valid_sha256', fx.SELECT_MODE),
             'dev_run': ('dev_run_valid_sha256', 'DEV_MATERIALIZE'),
             'final_fit_run': ('final_fit_run_valid_sha256', fx.FIT_MODE),
             'permutation_run': ('final_permutation_run_valid_sha256', fx.PERM_MODE),
             'test_run': ('final_test_run_valid_sha256', fx.TEST_MODE),
             'sample2_run': ('sample2_record_sha256', fx.S2_MODE)}
        out = {}
        for k, v in paths.items():
            if k in m and m[k][0] in fx.AUTH_SPECS[mode]['extra']:
                out[m[k][0]] = p2_qc.verify_valid_run(v, m[k][1])[1]
        if mode in (fx.TEST_MODE, fx.S2_MODE):
            out['archive_sha256'] = cls.exp['zip_sha256']
        return out

    _n = 0

    @classmethod
    def auth(cls, mode, paths, **override):
        cls._n += 1
        return write_auth(cls.t / f'auth_{mode}_{cls._n}.json', mode, **dict(cls.bindings(mode, paths), **override))

    @classmethod
    def final_step(cls, cmd, mode, override=None, **paths):
        rc, out = cls.cli(cmd, mode, cls.auth(mode, paths, **(override or {})), **paths)
        assert rc == 0, out
        runs = sorted((cls.t / 'p2' / 'runs').glob(f'{mode}_*'))
        return runs[-1], out

    def final_ledger(self, out_base=None):
        return ledger(out_base or self.t / 'p2')


class TestChain(Chain):
    def test_all_modes_valid(self):
        for out in (self.sel_out, self.perm_out, self.fit_out, self.test_out, self.s2_out, self.export_out):
            self.assertEqual(out['status'], 'VALID')
            self.assertTrue(fx.validate_console(out))
            self.assertEqual(out['share_status'], 'MANUAL_DISCLOSURE_REVIEW_REQUIRED')
        self.assertEqual(sha256(self.t / 'p2' / pm.LEDGER_DIR / pm.LEDGER_NAME), self.v2_sha)  # v2 untouched
        self.assertEqual(pm.BudgetLedger(self.t / 'p2' / pm.LEDGER_DIR).consumed(), 930)

    def test_selection_record(self):
        sel = json.loads((self.sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))
        mpd = sel['candidates_mpd_private']
        self.assertEqual(sel['final_pair'], fx.select_pair(mpd, fx.PREFERENCE))
        self.assertEqual(sel['e2_pair'], fx.select_pair(mpd, fx.E2_PREFERENCE))
        metrics = json.loads((self.eval / 'metrics_private.json').read_text(encoding='utf-8'))
        self.assertEqual(mpd, {m: metrics['pairs'][m]['mpd'] for m in pm.PRED_COLUMNS})
        self.assertEqual(self.final_ledger().consumed(fx.STAGE), sel['planned_fit_attempts'])

    def test_fit_budget_and_freeze(self):
        sel = json.loads((self.sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))
        planned = len(fx.fit_plan(sel['final_pair'], sel['e2_pair']))
        self.assertLessEqual(planned, 26)
        self.assertEqual((self.fit_out['fit_attempts_planned'], self.fit_out['fit_attempts_this_run'],
                          self.fit_out['fit_attempts_consumed_assignment5']), (planned, planned, planned))
        freeze = json.loads((self.fit / fx.FREEZE_FILE).read_text(encoding='utf-8'))
        self.assertEqual(freeze['selection_run_valid_sha256'], self.sel_sha)
        self.assertEqual(sorted(freeze['models']), sorted(fx.fit_pairs(sel['final_pair'], sel['e2_pair'])))
        split = json.loads((self.fit / fx.SPLIT_FILE).read_text(encoding='utf-8'))
        dev = pd.read_csv(self.dev / 'dev_partition_private.csv')
        self.assertEqual(split['index_sha256'], fx.final_three_fold(dev['__y'].to_numpy())[1])
        rec = json.loads((self.fit / 'RUN_VALID.json').read_text(encoding='utf-8'))
        for m in freeze['models'].values():
            self.assertEqual(rec['files'][m['file']], m['sha256'])

    def test_permutation_pairs_and_no_fit(self):
        sel = json.loads((self.sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))
        perm = json.loads((self.perm / fx.PERM_FILE).read_text(encoding='utf-8'))
        self.assertEqual(set(perm['pairs']), set(sel['explain_pairs']))           # stored with sorted keys
        for pair, r in perm['pairs'].items():
            self.assertEqual(set(r['groups']), set(xai.LEVELS))
            any_g = next(iter(r['importance'].values()))
            self.assertEqual((any_g['n_permutations'], any_g['n_outer_splits']),
                             (10, cfg.OUTER_SPLITS * cfg.OUTER_REPEATS))

    def test_test_and_sample2_outputs(self):
        tm = json.loads((self.test / fx.TEST_METRICS_FILE).read_text(encoding='utf-8'))
        freeze = json.loads((self.fit / fx.FREEZE_FILE).read_text(encoding='utf-8'))
        self.assertEqual(tm['pair'], freeze['final_pair'])
        self.assertEqual(tm['n_test_private'], cfg.EXPECTED_TEST)
        boot = json.loads((self.test / fx.TEST_BOOT_FILE).read_text(encoding='utf-8'))
        self.assertEqual(boot['seed'], 20261601)
        s2 = json.loads((self.s2 / fx.S2_METRICS_FILE).read_text(encoding='utf-8'))
        self.assertEqual(s2['pair'], freeze['e2_pair'])
        self.assertEqual(json.loads((self.s2 / fx.S2_BOOT_FILE).read_text(encoding='utf-8'))['seed'], 20261602)
        led = self.final_ledger()
        self.assertTrue(led.partition_opened('TEST') and led.partition_opened('SAMPLE2'))

    def test_no_participant_values_on_console(self):
        for out in (self.sel_out, self.perm_out, self.fit_out, self.test_out, self.s2_out):
            text = json.dumps(out)
            self.assertNotIn(sy.TXT_CANARY, text)
            self.assertIsNone(re.search(r'73000\d\d', text))
            self.assertIsNone(re.search(r'\d\.\d', text))                          # no decimals (metrics)

    def paths_test(self):
        return dict(final_fit_run=self.fit, permutation_run=self.perm, archive=self.zip, ingest_run=self.ing,
                    split_run=self.split, allowlist_lock=self.lock)

    def test_authorization_reuse_refused(self):
        paths = dict(evaluate_run=self.eval, exploration_run=self.expl)
        used = sorted(self.t.glob(f'auth_{fx.SELECT_MODE}_*.json'))[0]
        rc, out = self.cli('select', fx.SELECT_MODE, used, **paths)
        self.assertEqual((rc, out['reason']), (2, 'AUTHORIZATION_ALREADY_USED'))

    def test_test_partition_never_reopened(self):
        out = self.chain_copy(with_final=True)
        yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat()       # new bytes: a new authorization
        a = self.auth(fx.TEST_MODE, self.paths_test(), date=yesterday)
        with mock.patch.object(fx, 'read_sample_rows', side_effect=AssertionError('rows read')) as r:
            rc, o = self.cli('test', fx.TEST_MODE, a, ctx=self.ctx(out), **self.paths_test())
        self.assertEqual((rc, o['reason']), (1, 'PARTITION_ALREADY_OPENED'))
        self.assertEqual(r.call_count, 0)
        self.assertFalse(ledger(out).authorization_used(sha256(a)))                # refused before consumption
        runs = list((out / 'runs').glob(f'{fx.TEST_MODE}_*'))
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / 'RUN_INVALID.json').exists())

    def fit_paths(self):
        return dict(selection_run=self.sel, dev_run=self.dev, split_run=self.split, ingest_run=self.ing,
                    allowlist_lock=self.lock)

    def no_fit(self):
        return (mock.patch.object(pm, 'build_pipeline', side_effect=AssertionError('fit attempted')),
                mock.patch.object(fx, 'DummyRegressor', side_effect=AssertionError('fit attempted')))

    def test_fit_recall_same_authorization_refused(self):
        a = sorted(self.t.glob(f'auth_{fx.FIT_MODE}_*.json'))[0]
        before = self.final_ledger().consumed(fx.STAGE)
        p1, p2 = self.no_fit()
        with p1 as bp, p2 as dr:
            rc, o = self.cli('fit', fx.FIT_MODE, a, **self.fit_paths())
        self.assertEqual((rc, o['reason']), (2, 'AUTHORIZATION_ALREADY_USED'))
        self.assertEqual((bp.call_count, dr.call_count, self.final_ledger().consumed(fx.STAGE)), (0, 0, before))

    def test_fit_recall_short_budget_refused_before_any_fit(self):
        """After an interrupted FINAL_FIT (attempts counted), a new call is refused before the first fit when the
        remaining budget is below the plan: no partial resume, no automatic re-fit."""
        out = self.chain_copy()
        planned = json.loads((self.sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))['planned_fit_attempts']
        d = out / fx.LEDGER_DIR
        d.mkdir()
        lines = [json.dumps({'type': 'FIT_ATTEMPT', 'stage': fx.STAGE, 'run_id': 'interrupted', 'seq': i + 1,
                             'utc': 'x'}) for i in range(fx.BUDGET - planned + 1)]
        (d / pm.LEDGER_NAME).write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
        p1, p2 = self.no_fit()
        with p1 as bp, p2 as dr:
            rc, o = self.cli('fit', fx.FIT_MODE, self.auth(fx.FIT_MODE, self.fit_paths()), ctx=self.ctx(out),
                             **self.fit_paths())
        self.assertEqual((rc, o['reason']), (1, 'BUDGET_EXHAUSTED'))
        self.assertEqual((bp.call_count, dr.call_count), (0, 0))
        self.assertEqual(ledger(out).consumed(fx.STAGE), fx.BUDGET - planned + 1)
        run = next((out / 'runs').glob(f'{fx.FIT_MODE}_*'))
        self.assertTrue((run / 'RUN_INVALID.json').exists())
        self.assertFalse((run / fx.SPLIT_FILE).exists())

    def chain_copy(self, with_final=False):
        """A second out_base with a copied v2 ledger and a fresh (or copied) assignment-5 ledger."""
        out = Path(tempfile.mkdtemp(dir=self.t))
        for name, copy in ((pm.LEDGER_DIR, True), (fx.LEDGER_DIR, with_final)):
            if copy:
                (out / name).mkdir()
                (out / name / pm.LEDGER_NAME).write_bytes((self.t / 'p2' / name / pm.LEDGER_NAME).read_bytes())
        return out

    def test_different_selection_runs_refused_before_rows(self):
        """A permutation run bound to another selection run is refused before any test row is read."""
        out = self.chain_copy()
        rc, _ = self.cli('select', fx.SELECT_MODE, self.auth(fx.SELECT_MODE, dict(evaluate_run=self.eval,
                                                                                  exploration_run=self.expl)),
                         ctx=self.ctx(out), evaluate_run=self.eval, exploration_run=self.expl)
        self.assertEqual(rc, 0)
        sel2 = next((out / 'runs').glob(f'{fx.SELECT_MODE}_*'))
        pp = dict(selection_run=sel2, exploration_run=self.expl, dev_run=self.dev, split_run=self.split,
                  ingest_run=self.ing, allowlist_lock=self.lock)
        rc, _ = self.cli('permute', fx.PERM_MODE, self.auth(fx.PERM_MODE, pp), ctx=self.ctx(out), **pp)
        self.assertEqual(rc, 0)
        perm2 = next((out / 'runs').glob(f'{fx.PERM_MODE}_*'))
        for cmd, mode in (('test', fx.TEST_MODE), ('sample2', fx.S2_MODE)):
            with self.subTest(mode):
                paths = self.paths_test() if mode == fx.TEST_MODE else \
                    dict(final_fit_run=self.fit, permutation_run=self.perm, archive=self.zip, ingest_run=self.ing,
                         allowlist_lock=self.lock)
                paths['permutation_run'] = perm2
                with mock.patch.object(fx, 'read_sample_rows', side_effect=AssertionError('rows read')) as r1:
                    rc, o = self.cli(cmd, mode, self.auth(mode, paths), ctx=self.ctx(out), **paths)
                self.assertEqual((rc, o['reason']), (1, 'PRECONDITION_FAILED'))
                self.assertEqual(r1.call_count, 0)
                self.assertFalse(ledger(out).partition_opened('TEST' if mode == fx.TEST_MODE else 'SAMPLE2'))

    def test_sample2_data_stop_branch(self):
        """F8 branch: a valid data mismatch stops F7 with RUN_INVALID plus a value-free stop record; the main model
        and the test results are unchanged."""
        out = self.chain_copy()
        # a fresh assignment-5 ledger in `out` has no SAMPLE2 opening yet; the fit/perm runs come from the main chain
        paths = dict(final_fit_run=self.fit, permutation_run=self.perm, archive=self.zip, ingest_run=self.ing,
                     allowlist_lock=self.lock)
        before = {p: sha256(p) for p in self.fit.rglob('*') if p.is_file()}
        rc, o = self.cli('sample2', fx.S2_MODE, self.auth(fx.S2_MODE, paths), ctx=self.ctx(out, expected_s2=self.n_s2 + 1),
                         **paths)
        self.assertEqual((rc, o['reason']), (1, 'SAMPLE2_DATA_STOP'))
        self.assertEqual(set(o), {'status', 'reason', 'fit_attempts_consumed_assignment5', 'budget_assignment5'})
        self.assertEqual((o['status'], o['budget_assignment5'], o['fit_attempts_consumed_assignment5']),
                         ('FAILED', 26, 0))                                        # F7 consumes no fit
        run = next((out / 'runs').glob(f'{fx.S2_MODE}_*'))
        inv = json.loads((run / 'RUN_INVALID.json').read_text(encoding='utf-8'))
        self.assertEqual(inv['failed_checks'], ['QC-02S'])
        stop = json.loads((run / fx.S2_STOP_FILE).read_text(encoding='utf-8'))
        self.assertEqual((stop['stop_class'], stop['failed_checks']), ('SAMPLE2_DATA_STOP', ['QC-02S']))
        self.assertEqual((stop['mode'], stop['run_id']), (fx.S2_MODE, run.name))
        self.assertEqual(stop['code_sha256'], p2_qc.code_hashes())
        tin = json.loads((self.test / 'RUN_VALID.json').read_text(encoding='utf-8'))['inputs']
        for k in ('selection_run_valid_sha256', 'final_permutation_run_valid_sha256', 'final_fit_run_valid_sha256',
                  'ingest_run_valid_sha256', 'allowlist_lock_sha256', 'archive_sha256'):
            self.assertEqual(stop['inputs'][k], tin[k], k)
        self.assertEqual(stop['inputs']['final_files_sha256'], fx.current_final_file_hashes())
        self.assertFalse((run / fx.S2_METRICS_FILE).exists())
        self.assertEqual({p: sha256(p) for p in self.fit.rglob('*') if p.is_file()}, before)
        self.assertTrue(ledger(out).partition_opened('SAMPLE2'))                  # opened once; never again
        # F8 accepts the data-stop record of the same final-fit run
        hstop = sha256(run / fx.S2_STOP_FILE)
        ep = dict(selection_run=self.sel, permutation_run=self.perm, test_run=self.test, sample2_run=run)
        a = self.auth(fx.EXPORT_MODE, {k: v for k, v in ep.items() if k != 'sample2_run'},
                      sample2_record_sha256=hstop, sample2_status=fx.S2_NOT_COMPLETED)
        rc, o = self.cli('export', fx.EXPORT_MODE, a, ctx=self.ctx(out), **ep)
        self.assertEqual((rc, o['status']), (0, 'VALID'), o)
        exp = next((out / 'runs').glob(f'{fx.EXPORT_MODE}_*'))
        mpd = (exp / fx.EXPORT_DIR / 'final_mpd.csv').read_text(encoding='utf-8')
        self.assertIn('SAMPLE2: not completed (data stop: QC-02S)', mpd)
        self.assertNotIn('\nSAMPLE2,', mpd)
        # the same status claim with a mismatching record is refused
        a2 = self.auth(fx.EXPORT_MODE, {k: v for k, v in ep.items() if k != 'sample2_run'},
                       sample2_record_sha256=hstop, sample2_status=fx.S2_COMPLETED)
        rc, o = self.cli('export', fx.EXPORT_MODE, a2, ctx=self.ctx(out), **ep)
        self.assertEqual(rc, 1)

    def test_export_stop_record_chain_checks(self):
        """The data-stop record gets the same chain checks as a completed sample-2 run: a stop record of another
        selection, another code state or another folder is refused even with a matching authorization hash."""
        out = self.chain_copy()
        paths = dict(final_fit_run=self.fit, permutation_run=self.perm, archive=self.zip, ingest_run=self.ing,
                     allowlist_lock=self.lock)
        rc, _ = self.cli('sample2', fx.S2_MODE, self.auth(fx.S2_MODE, paths),
                         ctx=self.ctx(out, expected_s2=self.n_s2 + 1), **paths)
        self.assertEqual(rc, 1)
        src = next((out / 'runs').glob(f'{fx.S2_MODE}_*'))
        def inv_checks(v):
            return lambda s: s.setdefault('_inv', {}).update(failed_checks=v)
        cases = {
            'unknown_code': (lambda s: s.update(failed_checks=['QC-99']), 'INPUT_VERIFICATION_FAILED'),
            'old_transform_code': (lambda s: s.update(failed_checks=['E2_TRANSFORM']), 'INPUT_VERIFICATION_FAILED'),
            'key_code': (lambda s: s.update(failed_checks=['ISO-DISJOINT']), 'INPUT_VERIFICATION_FAILED'),
            'list_mismatch': (lambda s: s.update(failed_checks=['QC-04']), 'INPUT_VERIFICATION_FAILED'),
            'invalid_list_mismatch': (inv_checks(['QC-04']), 'INPUT_VERIFICATION_FAILED'),
            'invalid_list_missing': (inv_checks(None), 'INPUT_VERIFICATION_FAILED'),
            'selection': (lambda s: s['inputs'].update(selection_run_valid_sha256='a' * 64), 'PRECONDITION_FAILED'),
            'final_fit': (lambda s: s['inputs'].update(final_fit_run_valid_sha256='a' * 64), 'PRECONDITION_FAILED'),
            'ingest': (lambda s: s['inputs'].update(ingest_run_valid_sha256='a' * 64), 'PRECONDITION_FAILED'),
            'archive': (lambda s: s['inputs'].update(archive_sha256='a' * 64), 'PRECONDITION_FAILED'),
            'code': (lambda s: s.update(code_sha256={}), 'INTEGRITY_CHECK_FAILED'),
            'extension': (lambda s: s['inputs'].update(final_files_sha256={}), 'INTEGRITY_CHECK_FAILED'),
            'run_id': (lambda s: s.update(run_id='FINAL_SAMPLE2_other'), 'INPUT_VERIFICATION_FAILED'),
            'class': (lambda s: s.update(stop_class='OTHER'), 'INPUT_VERIFICATION_FAILED'),
            'no_checks': (lambda s: s.update(failed_checks=[]), 'INPUT_VERIFICATION_FAILED'),
        }
        for name, (change, reason) in cases.items():
            with self.subTest(name):
                d = out / 'runs' / f'{src.name}_{name}'
                d.mkdir()
                inv = json.loads((src / 'RUN_INVALID.json').read_text(encoding='utf-8'))
                stop = json.loads((src / fx.S2_STOP_FILE).read_text(encoding='utf-8'))
                stop['run_id'] = d.name
                change(stop)
                inv.update(stop.pop('_inv', {}))
                (d / 'RUN_INVALID.json').write_text(json.dumps(inv), encoding='utf-8')
                (d / fx.S2_STOP_FILE).write_text(json.dumps(stop), encoding='utf-8')
                ep = dict(selection_run=self.sel, permutation_run=self.perm, test_run=self.test, sample2_run=d)
                a = self.auth(fx.EXPORT_MODE, {k: v for k, v in ep.items() if k != 'sample2_run'},
                              sample2_record_sha256=sha256(d / fx.S2_STOP_FILE), sample2_status=fx.S2_NOT_COMPLETED)
                rc, o = self.cli('export', fx.EXPORT_MODE, a, ctx=self.ctx(out), **ep)
                self.assertEqual((rc, o['reason']), (1, reason))
        self.assertFalse(list((out / 'runs').glob(f'{fx.EXPORT_MODE}_*')))
        ep = dict(selection_run=self.sel, permutation_run=self.perm, test_run=self.test, sample2_run=src)
        a = self.auth(fx.EXPORT_MODE, {k: v for k, v in ep.items() if k != 'sample2_run'},
                      sample2_record_sha256=sha256(src / fx.S2_STOP_FILE), sample2_status=fx.S2_NOT_COMPLETED)
        rc, o = self.cli('export', fx.EXPORT_MODE, a, ctx=self.ctx(out), **ep)
        self.assertEqual((rc, o['status']), (0, 'VALID'), o)                     # unchanged record: accepted

    def test_invalid_stop_identifier_writes_no_stop_record(self):
        """A Sample2DataStop with a non-permitted identifier (code error) leaves no stop record."""
        out = self.chain_copy()
        paths = dict(final_fit_run=self.fit, permutation_run=self.perm, archive=self.zip, ingest_run=self.ing,
                     allowlist_lock=self.lock)
        with mock.patch.object(fx, 'prepare_sample2', side_effect=fx.Sample2DataStop(['E2_TRANSFORM'])):
            rc, o = self.cli('sample2', fx.S2_MODE, self.auth(fx.S2_MODE, paths), ctx=self.ctx(out), **paths)
        self.assertEqual((rc, o['reason']), (1, 'RUN_FAILED'))
        run = next((out / 'runs').glob(f'{fx.S2_MODE}_*'))
        self.assertTrue((run / 'RUN_INVALID.json').exists())
        self.assertFalse((run / fx.S2_STOP_FILE).exists())
        self.assertTrue(ledger(out).partition_opened('SAMPLE2'))                  # opened; never again

    def test_export_refuses_infrastructure_failure_record(self):
        """A RUN_INVALID sample-2 folder without a data-stop record is not a finding: export refuses it."""
        out = self.chain_copy()
        fake = out / 'runs' / 'FINAL_SAMPLE2_infra'
        fake.mkdir(parents=True)
        p2_qc.mark_invalid(fake, fx.S2_MODE, 'RUN_FAILED: OSError: OSError')
        ep = dict(selection_run=self.sel, permutation_run=self.perm, test_run=self.test, sample2_run=fake)
        a = self.auth(fx.EXPORT_MODE, {k: v for k, v in ep.items() if k != 'sample2_run'},
                      sample2_record_sha256='c' * 64, sample2_status=fx.S2_NOT_COMPLETED)
        rc, o = self.cli('export', fx.EXPORT_MODE, a, ctx=self.ctx(out), **ep)
        self.assertEqual((rc, o['reason']), (1, 'INPUT_VERIFICATION_FAILED'))
        self.assertFalse(list((out / 'runs').glob(f'{fx.EXPORT_MODE}_*')))

    def test_export_outputs(self):
        files = sorted(p.name for p in (self.export / fx.EXPORT_DIR).iterdir())
        self.assertEqual(files, sorted(f'{n}.csv' for n in fx.EXPORT_TABLES))
        rec = json.loads((self.export / 'RUN_VALID.json').read_text(encoding='utf-8'))
        self.assertEqual(set(rec['files']), {f'{fx.EXPORT_DIR}/{f}' for f in files} | {fx.EXPORT_MANIFEST})
        self.assertEqual(rec['inputs']['sample2_status'], fx.S2_COMPLETED)
        man = json.loads((self.export / fx.EXPORT_MANIFEST).read_text(encoding='utf-8'))
        self.assertEqual(man['share_status'], 'MANUAL_DISCLOSURE_REVIEW_REQUIRED')
        sel = json.loads((self.sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))
        text = (self.export / fx.EXPORT_DIR / 'final_mpd.csv').read_text(encoding='utf-8')
        body = [ln for ln in text.split('\n') if ln and not ln.startswith('#')]
        self.assertEqual(body[0], ','.join(fx.EXPORT_TABLES['final_mpd']['columns']))
        mpd_rows = body[1:]
        expect = [p for p in (sel['final_pair'], sel['e2_pair']) if p != 'Dummy']
        self.assertEqual([r.split(',')[1] for r in mpd_rows], expect)
        tm = json.loads((self.test / fx.TEST_METRICS_FILE).read_text(encoding='utf-8'))
        if sel['final_pair'] != 'Dummy':
            self.assertEqual(mpd_rows[0].split(',')[2], f"{tm['metrics']['mpd']:.3f}")
        self.assertEqual(self.final_ledger().consumed(fx.STAGE), sel['planned_fit_attempts'])   # export: no fit

    def test_two_pair_chain_export(self):
        """Regression through the real command line: a final pair other than E4_Poisson gives two
        explained pairs; F5 stores them with sorted keys; F6, F7 and F8 must still accept the chain, and the
        export lists the importances in protocol order (E4_Poisson first). The chain's models were
        pickled by p2_model running as a script, so this F5 opens script-mode HGB models through the alias."""
        out = self.chain_copy()
        final, e2 = 'E3_HGB', 'E2_Poisson'
        forced = lambda mpd, order: final if tuple(order) == fx.PREFERENCE else e2  # noqa: E731
        sp = dict(evaluate_run=self.eval, exploration_run=self.expl)
        with mock.patch.object(fx, 'select_pair', side_effect=forced):
            rc, o = self.cli('select', fx.SELECT_MODE, self.auth(fx.SELECT_MODE, sp), ctx=self.ctx(out), **sp)
        self.assertEqual(rc, 0, o)
        runs = lambda m: sorted((out / 'runs').glob(f'{m}_*'))[-1]  # noqa: E731
        sel = runs(fx.SELECT_MODE)
        self.assertEqual(json.loads((sel / fx.SELECTION_FILE).read_text(encoding='utf-8'))['explain_pairs'],
                         ['E4_Poisson', final])
        pp = dict(selection_run=sel, exploration_run=self.expl, dev_run=self.dev, split_run=self.split,
                  ingest_run=self.ing, allowlist_lock=self.lock)
        rc, o = self.cli('permute', fx.PERM_MODE, self.auth(fx.PERM_MODE, pp), ctx=self.ctx(out), **pp)
        self.assertEqual(rc, 0, o)
        perm = runs(fx.PERM_MODE)
        self.assertEqual(list(json.loads((perm / fx.PERM_FILE).read_text(encoding='utf-8'))['pairs']),
                         sorted(['E4_Poisson', final]))                            # stored order differs
        fp = dict(selection_run=sel, dev_run=self.dev, split_run=self.split, ingest_run=self.ing,
                  allowlist_lock=self.lock)
        with mock.patch.dict(pm.HGB_FIXED, FAST_HGB):
            rc, o = self.cli('fit', fx.FIT_MODE, self.auth(fx.FIT_MODE, fp), ctx=self.ctx(out), **fp)
        self.assertEqual((rc, o['fit_attempts_planned']), (0, 23), o)
        fit = runs(fx.FIT_MODE)
        tp = dict(final_fit_run=fit, permutation_run=perm, archive=self.zip, ingest_run=self.ing,
                  split_run=self.split, allowlist_lock=self.lock)
        rc, o = self.cli('test', fx.TEST_MODE, self.auth(fx.TEST_MODE, tp), ctx=self.ctx(out), **tp)
        self.assertEqual(rc, 0, o)
        s2p = {k: v for k, v in tp.items() if k != 'split_run'}
        rc, o = self.cli('sample2', fx.S2_MODE, self.auth(fx.S2_MODE, s2p), ctx=self.ctx(out), **s2p)
        self.assertEqual(rc, 0, o)
        ep = dict(selection_run=sel, permutation_run=perm, test_run=runs(fx.TEST_MODE),
                  sample2_run=runs(fx.S2_MODE))
        rc, o = self.cli('export', fx.EXPORT_MODE, self.auth(fx.EXPORT_MODE, ep, sample2_status=fx.S2_COMPLETED),
                         ctx=self.ctx(out), **ep)
        self.assertEqual((rc, o['status']), (0, 'VALID'), o)
        exp = runs(fx.EXPORT_MODE)
        body = lambda n: [ln for ln in (exp / fx.EXPORT_DIR / f'{n}.csv').read_text(encoding='utf-8').split('\n')
                          if ln and not ln.startswith('#')][1:]  # noqa: E731
        self.assertEqual([r.split(',')[:2] for r in body('final_mpd')], [['TEST', final], ['SAMPLE2', e2]])
        imp_pairs = list(dict.fromkeys(r.split(',')[0] for r in body('final_permutation_importance')))
        self.assertEqual(imp_pairs, ['E4_Poisson', final])

    def test_chain_models_pickled_as_script(self):
        """The chain's stored models look like the real ones: every model with the
        HGB transformer refers to __main__, none to p2_model."""
        man = json.loads((self.expl / pm.MODEL_MANIFEST).read_text(encoding='utf-8'))['models']
        n_cls = n_main = n_mod = 0
        for m in man:
            b = (self.expl / m['file']).read_bytes()
            if b'EmptyTrainingColumnToZero' in b:
                n_cls += 1
                n_main += b'__main__' in b
                n_mod += b'p2_model' in b
        self.assertEqual((len(man), n_main, n_mod), (cfg.OUTER_SPLITS * cfg.OUTER_REPEATS * 9, n_cls, 0))
        self.assertGreater(n_cls, 0)

    def test_permutation_of_script_mode_hgb_without_alias_fails_as_in_real_run(self):
        """With the alias switched off, F5 on an HGB final pair reproduces the real first attempt
        (RUN_FAILED, AttributeError in RUN_INVALID, authorization consumed, no output, no fit). The same chain with
        the alias is test_two_pair_chain_export (VALID)."""
        out = self.chain_copy()
        forced = lambda mpd, order: 'E3_HGB' if tuple(order) == fx.PREFERENCE else 'E2_Poisson'  # noqa: E731
        sp = dict(evaluate_run=self.eval, exploration_run=self.expl)
        with mock.patch.object(fx, 'select_pair', side_effect=forced):
            rc, _ = self.cli('select', fx.SELECT_MODE, self.auth(fx.SELECT_MODE, sp), ctx=self.ctx(out), **sp)
        self.assertEqual(rc, 0)
        sel = next((out / 'runs').glob(f'{fx.SELECT_MODE}_*'))
        pp = dict(selection_run=sel, exploration_run=self.expl, dev_run=self.dev, split_run=self.split,
                  ingest_run=self.ing, allowlist_lock=self.lock)
        a = self.auth(fx.PERM_MODE, pp)
        with mock.patch.object(fx, 'MAIN_ALIASES', ()):
            rc, o = self.cli('permute', fx.PERM_MODE, a, ctx=self.ctx(out), **pp)
        self.assertEqual((rc, o['reason'], o['fit_attempts_consumed_assignment5']), (1, 'RUN_FAILED', 0))
        runs = list((out / 'runs').glob(f'{fx.PERM_MODE}_*'))
        self.assertEqual(len(runs), 1)
        self.assertEqual([f.name for f in runs[0].iterdir()], ['RUN_INVALID.json'])
        inv = json.loads((runs[0] / 'RUN_INVALID.json').read_text(encoding='utf-8'))
        self.assertEqual(inv['reason'], 'RUN_FAILED: AttributeError: AttributeError')
        self.assertTrue(ledger(out).authorization_used(sha256(a)))
        self.assertFalse(main_has_alias())

    def test_wrong_mode_and_unknown_command(self):
        a = sorted(self.t.glob(f'auth_{fx.SELECT_MODE}_*.json'))[0]
        rc, out = self.cli('select', fx.FIT_MODE, a, evaluate_run=self.eval, exploration_run=self.expl)
        self.assertEqual((rc, out['reason']), (2, 'AUTHORIZATION_REFUSED'))
        ctx = self.ctx()
        self.assertEqual(fx.main(['run-test-final'], ctx), 2)
        self.assertEqual(json.loads(ctx.out.getvalue())['reason'], 'INVALID_ARGUMENTS')

    def test_confirmation_refused_reads_nothing(self):
        out = self.chain_copy()
        paths = dict(evaluate_run=self.eval, exploration_run=self.expl)

        def no(_m):
            raise guard.GuardError('Confirmation phrase not given; refused.')
        rc, o = self.cli('select', fx.SELECT_MODE, self.auth(fx.SELECT_MODE, paths), ctx=self.ctx(out, confirm=no),
                         **paths)
        self.assertEqual((rc, o['status']), (2, 'REFUSED'))
        self.assertFalse((out / fx.LEDGER_DIR).exists())
        self.assertFalse((out / 'runs').exists())

    def test_scope_lock_single_read_matches_locked_verifier(self):
        rec, sha = fx.al.verify_lock(self.lock, self.ing_sha)
        self.assertEqual(fx.read_scope_lock(self.lock, self.ing_sha), (rec, sha))
        with self.assertRaises(fx.FinalError) as c:
            fx.read_scope_lock(self.lock, 'a' * 64)
        self.assertEqual(c.exception.category, 'INPUT_VERIFICATION_FAILED')
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / rec['allowlist_file']).write_bytes((self.lock.parent / rec['allowlist_file']).read_bytes() + b'x')
            (d / self.lock.name).write_bytes(self.lock.read_bytes())
            with self.assertRaises(fx.FinalError):
                fx.read_scope_lock(d / self.lock.name, self.ing_sha)                # proposal changed

    def test_changed_extension_file_refused(self):
        with mock.patch.object(fx, 'current_final_file_hashes', return_value={fx.FINAL_FILE: '0' * 64}):
            with self.assertRaises(fx.FinalError) as c:
                fx.verify_final_chain(self.fit, self.perm)
        self.assertEqual(c.exception.category, 'INTEGRITY_CHECK_FAILED')


if __name__ == '__main__':
    unittest.main()
