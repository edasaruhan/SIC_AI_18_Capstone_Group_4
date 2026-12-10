"""Reader, cohort/target and QC-runner tests on fully synthetic SAV files and frames."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metadata_inventory as mi
import p2_cohort as co
import p2_config as cfg
import p2_disclosure as disc
import p2_qc
import p2_reader as rd
import p2_synth as sy
import semantic_transforms as st
from p2_errors import CohortError, DisabledStageError, OutputExistsError, QCStop, ReaderError
from preflight import IntegrityError, sha256
from test_semantic_layer import NAN, base_row, frame


class SpyReader:
    def __init__(self):
        import pyreadstat
        self.real = pyreadstat.read_sav
        self.calls = []

    def __call__(self, path, **kw):
        self.calls.append(kw)
        return self.real(path, **kw)


class SyntheticSav(unittest.TestCase):
    population_kw = {}

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)
        self.df = self.make_population()
        self.zip, self.expected = sy.write_zip(self.df, self.t)
        self.schema = sy.schema_for(self.df)
        self.tmp_root = self.t / 'tmproot'
        self.tmp_root.mkdir()

    def make_population(self):
        return sy.population(**self.population_kw)

    def tearDown(self):
        self._t.cleanup()

    def ingest(self, **kw):
        kw.setdefault('expected', self.expected)
        kw.setdefault('schema', self.schema)
        kw.setdefault('tmp_root', self.tmp_root)
        return p2_qc.run_ingest_qc(self.zip, self.t / 'p2', **kw)


class ReaderTests(SyntheticSav):
    def test_minimal_load_and_isolation(self):
        spy = SpyReader()
        zip_before = sha256(self.zip)
        raw = rd.read_minimal(self.zip, self.expected, schema=self.schema, reader=spy, tmp_root=self.tmp_root)
        self.assertEqual(sha256(self.zip), zip_before)
        self.assertEqual(list(self.tmp_root.iterdir()), [])                  # private copy removed
        self.assertTrue(spy.calls[0]['metadataonly'])
        loaded = spy.calls[1]['usecols']
        self.assertEqual(set(loaded), rd.load_columns())
        self.assertEqual(len(loaded), 81)                                       # R1-15: SD_9 fields not loaded
        self.assertFalse([c for c in loaded if c.startswith('TXT_') or c in ('COUNTY', 'DISTRICT', 'SD_8a', 'SD_6')
                          or c.startswith('SD_9')])
        self.assertEqual(set(raw.main.columns), rd.load_columns())
        self.assertTrue((raw.main['SAMPLE'] == 1).all())
        self.assertEqual(len(raw.s2_keys), int((self.df['SAMPLE'] == 2).sum()))
        self.assertEqual(raw.s2_keys.ndim, 1)                                  # sample 2: keys only
        self.assertTrue(raw.partition_ok)
        self.assertTrue(np.all(np.diff(raw.main.index) > 0))                  # index = source row order
        self.assertTrue(raw.main.index.isin(np.flatnonzero(self.df['SAMPLE'] == 1)).all())
        self.assertNotIn('7300', repr(raw))
        self.assertEqual(raw.integrity['before'], raw.integrity['after'])

    def test_load_set_refuses_text_geography_and_excluded(self):
        for bad in ('TXT_OG_2.98', 'COUNTY', 'DISTRICT', 'SD_8a', 'GB_C1.1', 'OG_5.1J'):
            with self.subTest(bad), self.assertRaises(ReaderError):
                rd.check_load_set(sorted(rd.load_columns()) + [bad])
        self.assertTrue(rd.check_load_set(rd.load_columns()))

    def test_schema_mismatch_stops_before_data_read(self):
        variants = {
            'type': [(n, 'string' if n == 'SD_7' else t) for n, t in self.schema],
            'order': [self.schema[1], self.schema[0]] + self.schema[2:],
            'name': [('RENAMED', t) if n == 'SD_7' else (n, t) for n, t in self.schema],
        }
        for label, schema in variants.items():
            with self.subTest(label):
                spy = SpyReader()
                with self.assertRaises(ReaderError) as cm:
                    rd.read_minimal(self.zip, self.expected, schema=schema, reader=spy, tmp_root=self.tmp_root)
                self.assertIn('QC-01', str(cm.exception))
                self.assertEqual(len(spy.calls), 1)                            # no data read happened
                self.assertEqual(list(self.tmp_root.iterdir()), [])

    def test_archive_hash_mismatch_stops(self):
        bad = dict(self.expected, zip_sha256='0' * 64)
        spy = SpyReader()
        with self.assertRaises(IntegrityError):
            rd.read_minimal(self.zip, bad, schema=self.schema, reader=spy, tmp_root=self.tmp_root)
        self.assertEqual(spy.calls, [])
        bad = dict(self.expected, sav_sha256='0' * 64)
        with self.assertRaises(IntegrityError):
            rd.read_minimal(self.zip, bad, schema=self.schema, reader=spy, tmp_root=self.tmp_root)

    def test_archive_changed_during_read_detected(self):
        def tampering_reader(path, **kw):
            res = SpyReader().real(path, **kw)
            if not kw.get('metadataonly'):
                with open(self.zip, 'ab') as f:
                    f.write(b'x')
            return res
        with self.assertRaises(IntegrityError):
            rd.read_minimal(self.zip, self.expected, schema=self.schema, reader=tampering_reader,
                            tmp_root=self.tmp_root)
        self.assertEqual(list(self.tmp_root.iterdir()), [])

    def test_real_dictionary_schema_metadata_only(self):
        schema = rd.load_expected_schema()
        self.assertEqual(len(schema), 181)
        self.assertEqual(sum(t == 'string' for _, t in schema), 4)
        self.assertEqual(rd.load_columns() - {n for n, _ in schema}, set())
        with self.assertRaises(ReaderError):
            rd.load_expected_schema(expected_sha256='0' * 64)

    def test_temp_mechanism_is_the_p0_one(self):
        self.assertIs(rd.mi._safe_remove_dir, mi._safe_remove_dir)
        with rd.private_sav_copy(self.zip, self.expected, self.tmp_root) as sav:
            self.assertTrue(sav.parent.name.startswith(mi.TEMP_PREFIX))
            self.assertTrue((sav.parent / mi.MARKER).exists())
        self.assertEqual(list(self.tmp_root.iterdir()), [])


class CohortTargetTests(unittest.TestCase):
    def test_eligibility_rules(self):
        cases = {
            'eligible': ({}, True),
            'age 18': ({st.AGE: 18}, False), 'age 35': ({st.AGE: 35}, False), 'age 25.5': ({st.AGE: 25.5}, False),
            'age blank': ({st.AGE: NAN}, False), 'age 19': ({st.AGE: 19}, True), 'age 34': ({st.AGE: 34}, True),
            'GM_3a_off 1': ({'GM_3a_off': 1}, False), 'GM_3a_off 99': ({'GM_3a_off': 99}, False),
            'GM_3a_on valid only': ({'GM_3a_off': 1, 'GM_3a_on': 7}, True),
            'target 0': ({'OG_5.2A': 0}, False), 'target 5': ({'OG_5.7A': 5}, False),
            'target blank': ({'OG_5.1A': NAN}, False), 'sample 2': ({'SAMPLE': 2}, False),
            'F2 not a filter': ({'F2': 2}, True),
        }
        for label, (upd, exp) in cases.items():
            with self.subTest(label):
                r = base_row(); r.update(upd)
                self.assertEqual(bool(co.eligibility_mask(frame([r]), 1).iloc[0]), exp)

    def test_target_sum(self):
        rows = []
        for items in ([1] * 7, [4] * 7, [1, 2, 3, 4, 1, 1, 2], [2, 1, 1, 1, 1, 1, 1]):
            r = base_row(); r.update(dict(zip(st.TARGET_ITEMS, items))); rows.append(r)
        self.assertEqual(co.target(frame(rows)).tolist(), [0, 7, 4, 1])
        r = base_row(); r['OG_5.1A'] = NAN
        with self.assertRaises(CohortError):
            co.target(frame([r]))                       # no target imputation
        self.assertEqual(co.strata([0, 1, 2, 3, 4, 7]).tolist(), [0, 1, 2, 3, 3, 3])

    def test_expected_count_compared_not_forced(self):
        df = frame([base_row() for _ in range(5)])
        df['QUESTIONNAIRE'] = range(1, 6)
        self.assertEqual(len(co.build_main_cohort(df, 5).frame), 5)
        for n in (4, 6, 497):
            with self.subTest(n), self.assertRaises(CohortError):
                co.build_main_cohort(df, n)

    def test_key_candidate_checks_report_booleans_only(self):
        ok = co.key_candidate_checks([1, 2, 3], [4, 5])
        self.assertTrue(all(ok.values()) and all(isinstance(v, bool) for v in ok.values()))
        self.assertFalse(co.qc19_passes(co.key_candidate_checks([1, 1, 3])))
        self.assertFalse(co.qc19_passes(co.key_candidate_checks([1, NAN, 3])))
        self.assertFalse(co.key_candidate_checks([1, 2, 3], [3, 9])['disjoint_main_s2'])
        self.assertFalse(co.key_candidate_checks([1, 2.5, 3])['main_integer_valued'])
        iso = co.isolation_passes(co.key_candidate_checks([1, 2], [2, 2]), True)
        self.assertEqual(iso, {'ISO-PARTITION': True, 'ISO-S2-KEY': False, 'ISO-DISJOINT': False})

    def test_row_order_record(self):
        df = frame([base_row() for _ in range(4)])
        df['QUESTIONNAIRE'] = [11, 12, 13, 14]
        df.index = [3, 8, 9, 20]
        c = co.build_main_cohort(df, 4)
        m = co.row_order_record(c)
        self.assertEqual(m['source_row'].tolist(), [3, 8, 9, 20])
        self.assertEqual(list(m.columns), ['source_row', 'key', 'y', 'stratum'])
        c.frame = c.frame.iloc[::-1]
        with self.assertRaises(CohortError):
            co.row_order_record(c)


class QCRegistryTests(unittest.TestCase):
    def test_registry_matches_p1_closure(self):
        r = p2_qc.check_registry(cfg.ROOT / 'private/post_clearance_qc_v0.3.csv')
        self.assertEqual(r, {'checks': 29, 'error': 22, 'warning': 6, 'retired': ['QC-15'], 'deferred': ['QC-02S']})
        with self.assertRaises(QCStop):
            p2_qc.check_registry(cfg.ROOT / 'private/post_clearance_qc_v0.3.csv', expected_sha256='0' * 64)

    def test_sample2_detailed_checks_not_executable(self):
        with self.assertRaises(DisabledStageError):
            p2_qc.run_deferred('QC-02S')
        with self.assertRaises(DisabledStageError):
            p2_qc.run_semantic_qc(frame([base_row(2)]), 2)

    def test_semantic_checks_reuse_existing_run_qc(self):
        self.assertIs(p2_qc.st.run_qc, st.run_qc)
        self.assertEqual(sorted(p2_qc.SEMANTIC_IDS), sorted([f'QC-{i:02d}' for i in range(3, 18) if i != 15] +
                                                             [f'QC-W{i}' for i in range(1, 7)]))

    def test_outputs_never_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            p2_qc.write_json(t, 'a.json', {})
            with self.assertRaises(OutputExistsError):
                p2_qc.write_json(t, 'a.json', {})
            p2_qc.write_csv(t, 'a.csv', pd.DataFrame({'a': [1]}))
            with self.assertRaises(OutputExistsError):
                p2_qc.write_csv(t, 'a.csv', pd.DataFrame({'a': [2]}))


class IngestRunTests(SyntheticSav):
    def test_valid_run_outputs_and_safe_summary(self):
        run_dir, summary = self.ingest()
        rec, _ = p2_qc.verify_valid_run(run_dir, 'INGEST_QC')
        self.assertEqual(set(rec['files']), {'cohort_manifest_private.csv', 's2_isolation_keys_private.csv',
                                             'qc_log_private.json', 'key_candidate_report_private.json',
                                             'safe_summary.json'})
        m = pd.read_csv(run_dir / 'cohort_manifest_private.csv')
        self.assertEqual(len(m), 497)
        self.assertEqual(summary['status'], 'VALID')
        self.assertEqual(summary['key_candidate'], 'CANDIDATE_PASSED_CHECKS')
        warn = {c['check_id']: c.get('disclosed_count') for c in summary['checks'] if c['check_status'] == 'WARN'}
        self.assertEqual(warn, {'QC-W1': '12', 'QC-W2': '10', 'QC-W3': '<10'})
        log = json.loads((run_dir / 'qc_log_private.json').read_text())
        self.assertEqual({r['check_id']: r['n'] for r in log['results'] if r['status'] == 'WARN'}['QC-W3'], 1)
        text = json.dumps(summary)
        self.assertNotIn('7300', text)
        self.assertNotIn('CANARY', text)
        key = json.loads((run_dir / 'key_candidate_report_private.json').read_text())
        self.assertEqual(key['decision'], 'USER_DECISION_REQUIRED')

    def test_code_change_between_stages_detected(self):
        from unittest import mock
        run_dir, _ = self.ingest()
        p2_qc.verify_valid_run(run_dir, 'INGEST_QC')
        changed = dict(p2_qc.code_hashes(), **{'scripts/p2_split.py': '0' * 64})
        with mock.patch.object(p2_qc, 'code_hashes', return_value=changed):
            with self.assertRaises(QCStop) as cm:
                p2_qc.verify_valid_run(run_dir, 'INGEST_QC')
        self.assertIn('code changed', str(cm.exception))
        rec = json.loads((run_dir / 'RUN_VALID.json').read_text())
        self.assertEqual(set(rec['code_sha256']), set(p2_qc.CODE_FILES))

    def test_tampered_output_invalidates_run(self):
        run_dir, _ = self.ingest()
        with open(run_dir / 'cohort_manifest_private.csv', 'a') as f:
            f.write('1,1,1,1\n')
        with self.assertRaises(QCStop):
            p2_qc.verify_valid_run(run_dir, 'INGEST_QC')
        with self.assertRaises(QCStop):
            p2_qc.verify_valid_run(run_dir, 'SPLIT')

    def test_count_mismatch_stops_without_outputs(self):
        with self.assertRaises(QCStop) as cm:
            self.ingest(expected_n=498)
        self.assertIn('QC-02', str(cm.exception))
        self.assert_invalid_only(['QC-02'])

    def assert_invalid_only(self, failed):
        run_dir = next((self.t / 'p2' / 'runs').iterdir())
        names = {p.name for p in run_dir.iterdir()}
        self.assertEqual(names, {'RUN_INVALID.json', 'qc_log_private.json', 'safe_summary.json'})
        inv = json.loads((run_dir / 'RUN_INVALID.json').read_text())
        self.assertEqual(inv['failed_checks'], failed)
        with self.assertRaises(QCStop):
            p2_qc.verify_valid_run(run_dir, 'INGEST_QC')
        s = json.loads((run_dir / 'safe_summary.json').read_text())
        self.assertEqual(s['status'], 'INVALID')
        self.assertNotIn('7300', json.dumps(s))


class IngestErrorCases(SyntheticSav):
    """Each case corrupts the synthetic population so one ERROR check must stop the run."""
    def corrupt_first_eligible(self, upd):
        df = sy.population()
        idx = df.index[co.eligibility_mask(df, 1)][0]
        for k, v in upd.items():
            df.loc[idx, k] = v
        return df

    def run_case(self, df, failed_ids, expected_n=497):
        self.df = df
        self.zip.unlink()
        self.zip, self.expected = sy.write_zip(df, self.t)
        with self.assertRaises(QCStop) as cm:
            self.ingest(expected_n=expected_n)
        for f in failed_ids:
            self.assertIn(f, str(cm.exception))
        run_dir = next((self.t / 'p2' / 'runs').iterdir())
        self.assertFalse((run_dir / 'cohort_manifest_private.csv').exists())
        self.assertTrue((run_dir / 'RUN_INVALID.json').exists())
        return str(cm.exception)

    def test_f2_semantic_error_stops(self):
        self.run_case(self.corrupt_first_eligible({'F2': 2}), ['QC-04'])

    def test_routing_error_stops(self):
        self.run_case(self.corrupt_first_eligible({'GM_1b': 2, 'GM_4.1_on': 3}), ['QC-10'])

    def test_former_qc15_pattern_no_longer_stops(self):
        # R1-15: SD_9 excluded, QC-15 retired, SD_9 fields not loaded
        self.df = self.corrupt_first_eligible({'SD_9.9': 1, 'SD_9.1': 1})
        self.zip.unlink()
        self.zip, self.expected = sy.write_zip(self.df, self.t)
        run_dir, summary = self.ingest()
        self.assertEqual(summary['failed_checks'], [])
        self.assertNotIn('QC-15', [c['check_id'] for c in summary['checks']])
        self.assertEqual(len(st.block_columns('E1')), 17)

    def test_duplicate_key_stops(self):
        df = sy.population()
        elig = df.index[co.eligibility_mask(df, 1)]
        df.loc[elig[1], 'QUESTIONNAIRE'] = df.loc[elig[0], 'QUESTIONNAIRE']
        self.run_case(df, ['QC-19', 'no fallback key'])

    def test_sample2_key_overlap_stops(self):
        df = sy.population()
        s2 = df.index[df['SAMPLE'] == 2][0]
        df.loc[s2, 'QUESTIONNAIRE'] = df.loc[df.index[df['SAMPLE'] == 1][0], 'QUESTIONNAIRE']
        self.run_case(df, ['ISO-DISJOINT'])

    def test_invalid_partition_stops(self):
        df = sy.population()
        df.loc[df.index[df['SAMPLE'] == 2][0], 'SAMPLE'] = 3
        self.run_case(df, ['ISO-PARTITION'])

    def test_warning_only_does_not_stop(self):
        df = sy.population()           # contains W1-W3 cases by construction
        self.df = df
        run_dir, summary = self.ingest()
        self.assertEqual(summary['failed_checks'], [])
        self.assertTrue((run_dir / 'RUN_VALID.json').exists())


class DisclosureTests(unittest.TestCase):
    def test_cell_and_subgroup_thresholds(self):
        self.assertEqual(disc.suppress_table({'a': 20, 'b': 5})['cells'], {'a': 'SUPPRESSED', 'b': 'SUPPRESSED'})
        self.assertEqual(disc.suppress_table({'a': 12, 'b': 10}), {'total': None, 'cells': {'a': 'SUPPRESSED',
                                                                                           'b': 'SUPPRESSED'}})
        t = disc.suppress_table({'a': 50, 'b': 40, 'c': 3, 'd': 30})
        self.assertEqual(t['cells'], {'a': 50, 'b': 40, 'c': 'SUPPRESSED', 'd': 'SUPPRESSED'})  # complementary
        t = disc.suppress_table({'a': 50, 'b': 40, 'c': 3, 'd': 2, 'e': 60})
        hidden = [k for k, v in t['cells'].items() if v == 'SUPPRESSED']
        self.assertGreaterEqual(sum({'a': 50, 'b': 40, 'c': 3, 'd': 2, 'e': 60}[k] for k in hidden), 10)
        self.assertEqual(disc.suppress_table({'a': 100, 'b': 0})['cells']['b'], 'SUPPRESSED')

    def test_disclose_count(self):
        self.assertEqual(disc.disclose_count(12, 497), '12')
        self.assertEqual(disc.disclose_count(3, 497), '<10')
        self.assertEqual(disc.disclose_count(0, 497), 'SUPPRESSED')
        self.assertEqual(disc.disclose_count(490, 497), 'SUPPRESSED')    # complement below 10
        self.assertEqual(disc.disclose_count(15, 20), 'SUPPRESSED')      # population below 30

    def test_ledger_blocks_differencing_and_contradiction(self):
        with tempfile.TemporaryDirectory() as t:
            led = disc.ReleaseLedger(Path(t) / 'ledger.json')
            self.assertEqual(led.record([{'population': 'cohort', 'measure': 'W1', 'value': 15}]), [])
            bad = led.record([{'population': 'dev', 'measure': 'W1', 'value': 12}], nesting={('dev', 'cohort')})
            self.assertEqual(bad[0][0], 'DIFFERENCE_BELOW_THRESHOLD')
            self.assertEqual(led.record([{'population': 'dev', 'measure': 'W1', 'value': 3}],
                                        nesting={('dev', 'cohort')}), [])  # 15-3=12 shows nothing small
            bad = led.record([{'population': 'cohort', 'measure': 'W1', 'value': 16}])
            self.assertEqual(bad[0][0], 'CONTRADICTS_EARLIER_RELEASE')
            again = disc.ReleaseLedger(Path(t) / 'ledger.json')            # persisted locally
            self.assertEqual(len(again.entries), 2)

    def test_summary_always_requires_manual_review(self):
        s = p2_qc._safe_summary('VALID', [{'check_id': 'QC-W1', 'severity': 'WARNING', 'status': 'WARN', 'n': 4}])
        self.assertEqual(s['share_status'], 'MANUAL_DISCLOSURE_REVIEW_REQUIRED')
        self.assertEqual(s['checks'][0]['disclosed_count'], '<10')


if __name__ == '__main__':
    unittest.main()
