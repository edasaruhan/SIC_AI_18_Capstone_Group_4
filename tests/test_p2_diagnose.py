"""QC_DIAGNOSE tests. Fully synthetic data; the real archive, the failed real run and private logs are never read."""
import io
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
import p2_cli as cli
import p2_cohort as co
import p2_config as cfg
import p2_diagnose as dg
import p2_disclosure as disc
import p2_guard as guard
import p2_qc
import p2_reader as rd
import p2_synth as sy
import semantic_transforms as st
from p2_errors import QCStop, ReaderError
from preflight import sha256
from test_semantic_layer import base_row, frame

OFF_ITEMS = [f'GM_4a.{k}_off' for k in st.GM4A_ITEMS['off']]


def injected_population(seed=7):
    """Synthetic cohort with the four failures injected (each sub-pattern >= 10 rows)."""
    df = sy.population(seed=seed)
    el = df.index[co.eligibility_mask(df, 1)]
    a = df.loc[el]
    df.loc[a.index[a[st.SD9_AUX].isna()][:40], 'SD_9.3'] = np.nan                    # checkbox-like SD_9
    df.loc[a.index[a['GM_3b_off'] == 1][:15], OFF_ITEMS] = 2                          # GM_4a asked despite GM_3b=1
    df.loc[el[100:112], 'SD_3a_FATHER'] = 9                                           # undocumented code
    rows = a.index[(a['GM_1a'] == 1) & a['GM_3a_off'].isin(range(2, 8))][200:211]
    df.loc[rows, 'GM_4.1_off'] = np.nan                                               # GM_4.1 blank
    return df


class CheckMaskEquivalence(unittest.TestCase):
    def test_pre_r1_masks_differ_from_r1_rules(self):
        """The diagnostic keeps the pre-R1 definitions; R1 accepts these rows, so the mode is disabled from R1 on."""
        cases = {}
        r = base_row(); r['GM_3b_off'] = 1; cases['QC-09'] = r                 # answered beyond the printed skip
        r = base_row(); r['GM_4.1_off'] = np.nan; cases['QC-10'] = r           # blank GM_4.1
        r = base_row(); r['SD_3b_MOTHER'] = 9; cases['QC-12'] = r              # undocumented code
        r = base_row(); r['SD_9.4'] = np.nan; cases['QC-15'] = r               # SD_9 pattern
        for cid, row in cases.items():
            with self.subTest(cid):
                df = frame([row])
                self.assertTrue(bool(dg.check_masks(df)[cid].iloc[0]))
                r1 = {x['check_id']: x['status'] for x in st.run_qc(df, 1)}
                self.assertNotEqual(r1.get(cid), 'FAIL')
        self.assertIn('QC_DIAGNOSE', cfg.DISABLED_MODES)
        self.assertNotIn('QC_DIAGNOSE', cfg.REAL_DATA_MODES)

    def test_tables_partition_and_match_failures(self):
        df = injected_population()
        df = df.loc[co.eligibility_mask(df, 1)]
        masks = dg.check_masks(df)
        T = dg.tables(df.drop(columns=st.TARGET_ITEMS))
        for tid, t in T.items():
            if not t.get('code_values'):
                with self.subTest(tid):
                    self.assertEqual(sum(t['cells'].values()), t['population'])
        self.assertEqual(T['T15A_SD9']['population'] - T['T15A_SD9']['cells']['PATTERN_A']
                         - T['T15A_SD9']['cells']['PATTERN_B'], int(masks['QC-15'].sum()))
        off_fail = T['T09A_OFF']['population'] - T['T09A_OFF']['cells']['REST']
        on_fail = T['T09A_ON']['population'] - T['T09A_ON']['cells']['REST']
        self.assertGreaterEqual(off_fail + on_fail, int(masks['QC-09'].sum()))
        self.assertEqual(T['T09A_OFF']['cells']['NOT_ROUTED_GM3B_1_ANSWERED'], 15)
        self.assertEqual(T['T12B_SD_3A_FATHER']['cells'], {'CODE_9': 12})
        self.assertEqual(T['T10A_OFF']['cells']['GM1_YES_BLANK_GM3A_2_TO_7'], 11)
        self.assertEqual(T['T15A_SD9']['cells']['NOT_DECLINED_PARTIAL_ONLY_CODE_1'], 40)


class LoadScopeTests(unittest.TestCase):
    def test_minimal_diagnostic_columns(self):
        cols = dg.diagnostic_columns()
        self.assertEqual(len(cols), 54)
        self.assertEqual(len(set(cols)), 54)
        self.assertTrue({'GM_4a.98_off', 'GM_4a.98_on'} <= set(cols))
        for bad in ('QUESTIONNAIRE', 'COUNTY', 'DISTRICT', 'F2', 'GM_2_off', 'GB_A1.1', 'SD_8a', 'SD_6'):
            self.assertNotIn(bad, cols)
        self.assertFalse([c for c in cols if c.startswith('TXT_')])
        with self.assertRaises(ReaderError):                                  # R1-15: SD_9 excluded
            rd.check_load_set(cols, cfg.DIAGNOSTIC_NUMERIC_EXTRA)

    def test_extra_fields_are_strictly_limited(self):
        with self.assertRaises(ReaderError):
            rd.check_load_set(['SAMPLE', 'GM_4a.98_off'])                       # not without the extra list
        with self.assertRaises(ReaderError):
            rd.check_load_set(['SAMPLE', 'TXT_GM_4a.98_off'], ('TXT_GM_4a.98_off',))
        with self.assertRaises(ReaderError):
            rd.check_load_set(['SAMPLE', 'TXT_GM_4a.98_off'], cfg.DIAGNOSTIC_NUMERIC_EXTRA)
        with self.assertRaises(ReaderError):
            rd.check_load_set(['SAMPLE', 'SD_6'], ('SD_6',))
        self.assertEqual(st.classify('GM_4a.98_off')['inclusion'], 'EXCLUDED')     # P1-10 unchanged
        self.assertNotIn('GM_4a.98_off', st.block_columns('E4'))

    def test_tables_need_no_target_columns(self):
        df = injected_population()
        df = df.loc[co.eligibility_mask(df, 1), [c for c in dg.diagnostic_columns() if c not in st.TARGET_ITEMS]]
        T = dg.tables(df)
        self.assertFalse([t for t in T if 'OG' in t or 'TARGET' in t])


class BandedDisclosureTests(unittest.TestCase):
    def test_zero_and_small_cells_look_the_same(self):
        _, a = disc.banded_table({'X': 0, 'Y': 15, 'REST': 482}, total=497, total_known=True)
        _, b = disc.banded_table({'X': 7, 'Y': 15, 'REST': 475}, total=497, total_known=True)
        self.assertEqual(a, b)
        self.assertEqual(a['X'], disc.SUPPRESSED)
        self.assertEqual(a['Y'], '10-49')

    def test_population_threshold(self):
        pop, cells = disc.banded_table({'A': 15, 'B': 14})
        self.assertEqual(pop, disc.SUPPRESSED)
        self.assertTrue(all(v == disc.SUPPRESSED for v in cells.values()))

    def test_band_aware_complementary_suppression(self):
        cells = {'A': 250, 'B': 100, 'C': 100, 'D': 10, 'E': 10, 'F': 10, 'G': 10, 'H': 7}
        _, shown = disc.banded_table(cells, total=497, total_known=True)
        hidden = [k for k, v in shown.items() if v == disc.SUPPRESSED]
        self.assertIn('H', hidden)
        self.assertGreater(len(hidden), 1)                                       # 'H' could otherwise be narrowed
        vis = [k for k in cells if k not in hidden]
        lo = sum(disc.band(cells[k])[1] for k in vis)
        self.assertGreaterEqual(497 - lo, 9)                                     # 'H' stays 0-9 for a reader
        _, alone = disc.banded_table({'A': 250, 'B': 100, 'C': 100, 'D': 40, 'H': 7}, total=497, total_known=True)
        self.assertEqual(alone['H'], disc.SUPPRESSED)
        self.assertEqual(sum(v == disc.SUPPRESSED for v in alone.values()), 1)   # no narrowing: nothing extra

    def test_code_values_named_only_with_enough_cases(self):
        v = dg.safe_table('T12B_SD_3A_FATHER', {'population': 45, 'cells': {'CODE_9': 30, 'CODE_7': 15},
                                                 'code_values': True})
        self.assertEqual({c['cell']: c['range'] for c in v['cells']},
                         {'CODE_9': '10-49', 'CODE_7': '10-49', 'OTHER_CODES': 'SUPPRESSED'})
        v = dg.safe_table('T12B_SD_3A_FATHER', {'population': 40, 'cells': {'CODE_9': 31, 'CODE_7': 6, 'CODE_5': 3},
                                                 'code_values': True})
        labels = {c['cell'] for c in v['cells']}
        self.assertEqual(labels, {'CODE_9', 'OTHER_CODES'})                      # rare codes never named
        v = dg.safe_table('T12B_SD_3A_FATHER', {'population': 12, 'cells': {'CODE_9': 12}, 'code_values': True})
        self.assertEqual(v['population'], disc.SUPPRESSED)                       # subgroup below 30

    def test_hidden_parent_hides_child(self):
        df = injected_population()
        df = df.loc[co.eligibility_mask(df, 1)].drop(columns=st.TARGET_ITEMS)
        T = dg.tables(df)
        T['T09A_OFF']['cells']['ROUTED_ALL_NAMED_BLANK'] = 5
        T['T09A_OFF']['cells']['REST'] -= 5
        T['T09C_OFF'] = {'population': 35, 'cells': {'A98_ANSWERED_DK99': 0, 'A98_ANSWERED_NO_DK99': 35,
                                                     'A98_BLANK_DK99': 0, 'A98_BLANK_NO_DK99': 0}}
        views = {v['table']: v for v in dg.safe_tables(T)}
        self.assertEqual(views['T09C_OFF']['population'], disc.SUPPRESSED)

    def test_ledger_contradiction_suppresses(self):
        df = injected_population()
        df = df.loc[co.eligibility_mask(df, 1)].drop(columns=st.TARGET_ITEMS)
        T = dg.tables(df)
        with tempfile.TemporaryDirectory() as t:
            led = disc.ReleaseLedger(Path(t) / 'l.json')
            first = {v['table']: v for v in dg.safe_tables(T, led)}
            T['T09A_OFF']['cells']['NOT_ROUTED_GM3B_1_ANSWERED'] += 1
            T['T09A_OFF']['cells']['REST'] -= 1
            second = {v['table']: v for v in dg.safe_tables(T, led)}
        self.assertNotEqual(first['T09A_OFF']['population'], disc.SUPPRESSED)
        self.assertEqual(second['T09A_OFF']['population'], disc.SUPPRESSED)

    def test_safe_schema_rejects_exact_values(self):
        good = {'diagnostics': [{'table': 'T09A_OFF', 'population': '250-499',
                                 'cells': [{'cell': 'REST', 'range': '250-499'}]}]}
        guard.validate_safe_payload(good)
        for bad in ({'table': 'T09A_OFF', 'population': '497', 'cells': []},
                    {'table': 'T09A_OFF', 'population': '250-499', 'cells': [{'cell': 'REST', 'range': '12'}]},
                    {'table': 'T09A_OFF', 'population': '250-499', 'cells': [{'cell': 'key 7300001', 'range': '10-49'}]},
                    {'table': 'OG_5_TARGET', 'population': '250-499', 'cells': []}):
            with self.subTest(bad), self.assertRaises(guard.GuardError):
                guard.validate_safe_payload({'diagnostics': [bad]})


class EndToEndAfterR1(unittest.TestCase):
    """The injected population no longer stops INGEST_QC under R1 (warnings only); qc-diagnose is refused."""

    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls._t.name)
        cls.df = injected_population()
        cls.zip, cls.expected = sy.write_zip(cls.df, t)
        (t / 'tmp').mkdir()
        cls.auth = sy.write_authorization(t / 'auth.json', cls.expected['zip_sha256'], ['INGEST_QC'])
        cls.out = io.StringIO()
        cls.ctx = cli.Ctx(expected=cls.expected, schema=sy.schema_for(cls.df), tmp_root=t / 'tmp',
                          out_base=t / 'p2', confirm=lambda m: True, quiet_handlers=False, out=cls.out)
        try:
            cls.rc_ingest = cli.main(['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(cls.auth),
                                      '--archive', str(cls.zip)], cls.ctx)
            cls.rc_diag = cli.main(['qc-diagnose', '--mode', 'QC_DIAGNOSE', '--authorization', str(cls.auth),
                                    '--archive', str(cls.zip), '--failed-run', str(t)], cls.ctx)
        finally:
            guard.restore_network()
        cls.lines = [json.loads(x) for x in cls.out.getvalue().splitlines()]

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def test_ingest_valid_with_r1_warnings(self):
        self.assertEqual(self.rc_ingest, 0)
        s = self.lines[0]
        self.assertEqual((s['status'], s['failed_checks'], s['columns_loaded']), ('VALID', [], 81))
        warn = {c['check_id']: c.get('disclosed_count') for c in s['checks'] if c['check_status'] == 'WARN'}
        self.assertEqual(warn['QC-W5'], '11')                                     # blank GM_4.1, GM_3a 2-7
        self.assertEqual(warn['QC-W6'], '12')                                     # undocumented SD_3a code
        self.assertNotIn('QC-W4', warn)                                           # GM_3b=1 answers are no conflict

    def test_qc_diagnose_refused_after_r1(self):
        self.assertEqual(self.rc_diag, 2)
        self.assertEqual(self.lines[1]['status'], 'REFUSED')
        self.assertIn('disabled', self.lines[1]['reason'])
        self.assertFalse([p for p in (self.t / 'p2' / 'runs').iterdir() if p.name.startswith('QC_DIAGNOSE_')])

    def test_no_private_content_on_console(self):
        text = self.out.getvalue()
        for s in ('7300', 'CANARY', str(self.t), 'Traceback', 'OG_5'):
            self.assertNotIn(s, text)


if __name__ == '__main__':
    unittest.main()
