"""DEV_EDA tests. Fully synthetic; no real data, no private project files."""
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_allowlist as al
import p2_cli as cli
import p2_config as cfg
import p2_disclosure as disc
import p2_eda as eda
import p2_guard as guard
import p2_isolation as iso
import p2_qc
import p2_synth as sy
import semantic_transforms as st
from preflight import sha256
from test_semantic_layer import NAN, frame

BASE_LOCK_AT_P2_2 = 'bc9873bca81b6bb4e08e291617abaab68412746eaaf40714370848f8b7eaf0da'


def varied_X(n=397, seed=5):
    """Synthetic transformed dev frame with variety (R1 transforms applied to invented raw rows)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = sy.eligible_row(i, rng)
        r.update({'SD_1': int(rng.choice([1, 2, 3], p=[.48, .48, .04])), 'REGION': int(rng.integers(1, 8)),
                  'SD_4': int(rng.integers(1, 5)), 'SD_5': int(rng.integers(1, 6)), 'SD_7': int(rng.integers(1, 7)),
                  'SD_8': int(rng.choice([1, 2, 3, 4, 7, 9]))})
        for v in ('SD_3', 'SD_3a_FATHER', 'SD_3b_MOTHER'):
            u = rng.random()
            r[v] = NAN if u < .06 else 5 if u < .12 else int(rng.integers(1, 5))
        r.update({f'GB_A1.{k}': int(rng.integers(1, 8)) for k in range(1, 26)})
        r.update({f'GB_A2.{k}': int(rng.integers(1, 6)) for k in st.GB_A2_ITEMS})
        rows.append(r)
    X = st.apply_transforms(frame(rows), 1)
    y = rng.integers(0, 8, size=n)
    return X.reset_index(drop=True), y


def safe_cells(safe, tid):
    return {c['cell']: c['count'] for t in safe if t['table'] == tid for c in t['cells']}


class Pipeline(unittest.TestCase):
    """Synthetic ingest -> key -> P2.2 lock -> split -> dev materialisation, built once."""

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
            cls.rc = [cli.main(['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(auth), '--archive', str(zp)], ctx)]
            cls.ing = next((t / 'p2' / 'runs').glob('INGEST_QC_*'))
            _, ish = p2_qc.verify_valid_run(cls.ing, 'INGEST_QC')
            kd = sy.write_key_decision(t / 'k.json', ish)
            cls.rc.append(cli.main(['propose-allowlist', '--ingest-run', str(cls.ing), '--key-decision', str(kd)], ctx))
            prop = t / 'p2' / 'allowlist' / 'allowlist_proposal_sd9_out.csv'
            sc = sy.write_scope_approval(t / 's.json', sha256(prop), ish, sha256(kd), False)
            cls.rc.append(cli.main(['lock-allowlist', '--mode', 'ALLOWLIST_LOCK', '--proposal', str(prop),
                                    '--feature-scope-approval', str(sc), '--ingest-run', str(cls.ing),
                                    '--key-decision', str(kd)], ctx))
            cls.lock = t / 'p2' / 'allowlist' / 'allowlist_lock_v1.json'
            cls.rc.append(cli.main(['split', '--mode', 'SPLIT', '--authorization', str(auth), '--ingest-run', str(cls.ing),
                                    '--key-decision', str(kd), '--allowlist-lock', str(cls.lock)], ctx))
            cls.split = next((t / 'p2' / 'runs').glob('SPLIT_*'))
            cls.rc.append(cli.main(['materialize-dev', '--mode', 'DEV_MATERIALIZE', '--authorization', str(auth),
                                    '--archive', str(zp), '--ingest-run', str(cls.ing), '--split-run', str(cls.split),
                                    '--allowlist-lock', str(cls.lock)], ctx))
            cls.dev = next((t / 'p2' / 'runs').glob('DEV_MATERIALIZE_*'))
            _, cls.dev_sha = p2_qc.verify_valid_run(cls.dev, 'DEV_MATERIALIZE')
        finally:
            guard.restore_network()

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def auth(self, name='ea.json', **upd):
        a = json.loads(eda.EDA_AUTH_TEMPLATE.read_text(encoding='utf-8'))
        a.update(status='AUTHORIZED', date='2026-12-05', dev_run_valid_sha256=self.dev_sha)
        a.update(upd)
        p = self.t / name
        p.write_text(json.dumps(a), encoding='utf-8')
        return p

    def run_cli(self, auth, out_base=None, confirm=None):
        out = io.StringIO()
        calls = []
        ctx = eda.Ctx(out_base=out_base or self.t / 'p2', confirm=confirm or (lambda m: calls.append(m)),
                      quiet_handlers=False, out=out)
        try:
            rc = eda.main(['run', '--mode', 'DEV_EDA', '--authorization', str(auth), '--dev-run', str(self.dev),
                           '--split-run', str(self.split), '--ingest-run', str(self.ing),
                           '--allowlist-lock', str(self.lock)], ctx)
        finally:
            guard.restore_network()
        return rc, json.loads(out.getvalue()), calls


class B01CodeLockTransition(Pipeline):
    def test_base_lock_unchanged_and_extension_separate(self):
        self.assertEqual(guard.verify_code_lock(), BASE_LOCK_AT_P2_2)
        base_files = json.loads(cfg.CODE_LOCK_FILE.read_text(encoding='utf-8'))['files']
        self.assertNotIn('scripts/p2_eda.py', base_files)
        self.assertNotIn('scripts/p2_eda.py', p2_qc.code_hashes())
        rec = json.loads(eda.EDA_LOCK_FILE.read_text(encoding='utf-8'))
        self.assertEqual(rec['extends_base_code_lock_sha256'], BASE_LOCK_AT_P2_2)
        self.assertEqual(eda.verify_eda_lock(), sha256(eda.EDA_LOCK_FILE))
        self.assertEqual(self.rc, [0, 0, 0, 0, 0])

    def test_existing_runs_stay_valid_without_rerun_or_relaxing(self):
        for d, mode in ((self.ing, 'INGEST_QC'), (self.split, 'SPLIT'), (self.dev, 'DEV_MATERIALIZE')):
            with self.subTest(mode):
                rec, _ = p2_qc.verify_valid_run(d, mode)              # same_code=True, unchanged verifier
                self.assertEqual(rec['code_sha256'], p2_qc.code_hashes())
        from unittest import mock
        changed = dict(p2_qc.code_hashes(), **{'scripts/p2_qc.py': '0' * 64})
        with mock.patch.object(p2_qc, 'code_hashes', return_value=changed), self.assertRaises(p2_qc.QCStop):
            p2_qc.verify_valid_run(self.dev, 'DEV_MATERIALIZE')     # verifier still strict

    def test_tampered_extension_or_other_base_refused(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for rel in list(cfg.CODE_LOCK_FILES) + list(eda.EDA_LOCK_FILES):
                (t / rel).parent.mkdir(parents=True, exist_ok=True)
                (t / rel).write_bytes((cfg.ROOT / rel).read_bytes())
            (t / 'config').mkdir(exist_ok=True)
            shutil.copy(cfg.CODE_LOCK_FILE, t / 'config' / 'p2_code_lock.json')
            lock = t / 'eda_lock.json'
            lock.write_bytes(eda.EDA_LOCK_FILE.read_bytes())
            base = guard.verify_code_lock(t / 'config' / 'p2_code_lock.json', t)
            eda.verify_eda_lock(base, lock, t)
            with open(t / 'scripts/p2_eda.py', 'a', encoding='utf-8') as f:
                f.write('\n# changed\n')
            with self.assertRaises(eda.EdaError):
                eda.verify_eda_lock(base, lock, t)
        with self.assertRaises(eda.EdaError):
            eda.verify_eda_lock('f' * 64)


class B04AuthorizationIsolationAcceptance(Pipeline):
    def test_authorization_refusals(self):
        cases = {'template': eda.EDA_AUTH_TEMPLATE, 'other dev run': self.auth('a1.json', dev_run_valid_sha256='1' * 64),
                 'other eda lock': self.auth('a2.json', eda_lock_sha256='1' * 64),
                 'other base lock': self.auth('a3.json', code_lock_sha256='1' * 64),
                 'other mode': self.auth('a4.json', mode='SPLIT'), 'statement': self.auth('a5.json', statement='ok'),
                 'future date': self.auth('a6.json', date='2099-01-01')}
        for label, a in cases.items():
            with self.subTest(label):
                rc, o, calls = self.run_cli(a, out_base=self.t / f'p2_{label.replace(" ", "_")}')
                self.assertEqual((rc, o['status']), (2, 'REFUSED'))
                self.assertEqual(calls, [])
        self.assertFalse(list((self.t / 'p2' / 'runs').glob('DEV_EDA_*')))

    def test_run_isolation_and_acceptance(self):
        out_base = self.t / 'p2_acc'
        shutil.copytree(self.t / 'p2', out_base, dirs_exist_ok=True)
        lock_before = sha256(self.lock)
        rc, o, calls = self.run_cli(self.auth('ok.json'), out_base=out_base)
        self.assertEqual((rc, o['status'], calls), (0, 'DESCRIPTIVE', ['DEV_EDA']))
        self.assertEqual(o['block_counts'], {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111})
        self.assertEqual((o['input_columns'], o['real_fit_attempts'], o['lock_unchanged']), (111, 0, True))
        self.assertEqual(sha256(self.lock), lock_before)
        run = next((out_base / 'runs').glob('DEV_EDA_*'))
        rec = json.loads((run / 'RUN_DESCRIPTIVE.json').read_text())
        self.assertFalse(rec['feeds_later_stages'])
        with self.assertRaises(p2_qc.QCStop):
            p2_qc.verify_valid_run(run, 'DEV_MATERIALIZE')
        plan = json.loads((self.split / 'split_manifest_private.json').read_text())
        priv = (run / 'eda_private.json').read_text() + (run / 'safe_summary.json').read_text()
        for k in plan['test_keys'][:20]:
            self.assertNotIn(str(int(k)), priv)
        text = json.dumps(o)
        for s in ('7300', 'CANARY', str(self.t), 'Traceback'):
            self.assertNotIn(s, text)
        self.assertNotIn('tables', o)                                     # console: status line only

    def test_dev_access_keeps_no_test_values(self):
        acc = iso.DevDataAccess(self.dev, self.split, self.ing)
        self.assertEqual(set(vars(acc)), {'root', '_dev_keys', '_forbidden'})

    def test_module_never_reads_test_sample2_or_archive(self):
        src = (cfg.SCRIPTS / 'p2_eda.py').read_text(encoding='utf-8')
        for s in ('split_manifest_private', 'partition_keys_private', 's2_isolation_keys', 'read_minimal',
                  'read_selected', 'zipfile', 'pyreadstat', '.fit(', 'Regressor', 'OneHotEncoder', 'SimpleImputer'):
            self.assertNotIn(s, src)
        self.assertNotRegex(src, r'(?<![\w.])print\(')
        self.assertNotRegex(src, r'^\s*(import|from)\s+(socket|urllib|http|requests)\b')

    def test_deterministic(self):
        outs = []
        for i in range(2):
            run_dir, summary = eda.run_eda(self.dev, self.split, self.ing, self.lock, self.t / f'det{i}', ledger=None)
            outs.append((json.loads((run_dir / 'eda_private.json').read_text())['tables'], summary['tables']))
        self.assertEqual(outs[0], outs[1])

    def test_ledger_links_from_ingest_suppress_w1_cell(self):
        led = disc.ReleaseLedger(self.t / 'p2' / 'disclosure_ledger_private.json')
        self.assertTrue(any(e['measure'] == 'QC-W1_n' for e in led.entries))
        X, y = varied_X()
        safe, _ = eda.disclose(eda.build_tables(X, y), led, set())
        self.assertEqual(safe_cells(safe, 'T4_GM_2_OFF')['F0_NO_OCCASIONS'], 'SUPPRESSED')


class B02Disclosure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = varied_X()
        cls.T = eda.build_tables(cls.X, cls.y)

    def test_complementary_suppression(self):
        self.assertEqual(eda._complementary({'A': 200, 'B': 190, 'C': 3, 'D': 4}, set()), {'B', 'C', 'D'})
        self.assertEqual(eda._complementary({'A': 380, 'B': 17}, set()), set())
        self.assertEqual(eda._complementary({'A': 380, 'B': 17}, {'B'}), {'A', 'B'})

    def test_no_small_or_zero_value_in_safe_output(self):
        safe, _ = eda.disclose(self.T, None, set())
        for t in safe:
            for c in t['cells']:
                if c['count'] != 'SUPPRESSED':
                    self.assertGreaterEqual(c['count'], 10)
        eda.validate_safe_summary({'tables': safe, 'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED',
                                   'real_fit_attempts': 0})

    def test_equivalent_cells_share_suppression(self):
        T = json.loads(json.dumps(self.T))
        T['T2_EDU_SELF']['cells']['UNDOCUMENTED_CODE'] = 4
        T['T2_EDU_SELF']['cells']['EDU_1'] += T['T3_SD_3_UNDOC']['cells']['IND_1'] - 4
        T['T3_SD_3_UNDOC']['cells'] = {'IND_1': 4, 'IND_0': 393}
        safe, _ = eda.disclose(T, None, set())
        self.assertEqual(safe_cells(safe, 'T3_SD_3_UNDOC')['IND_1'], 'SUPPRESSED')
        self.assertEqual(safe_cells(safe, 'T2_EDU_SELF')['UNDOCUMENTED_CODE'], 'SUPPRESSED')

    def test_cross_table_difference_blocked(self):
        T = json.loads(json.dumps(self.T))
        T['T3_GM_4a.1_off_NR']['cells'] = {'IND_1': 25, 'IND_0': 372}
        cells = T['T4_GM4A_1_OFF']['cells']
        cells['PLAYED_12M'] += cells['NONRESPONSE'] - 20
        cells['NONRESPONSE'] = 20
        safe, _ = eda.disclose(T, None, set())
        self.assertEqual(safe_cells(safe, 'T3_GM_4a.1_off_NR')['IND_1'], 'SUPPRESSED')   # 25 - 20 = 5 hidden

    def test_dev_cohort_differencing_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            led = disc.ReleaseLedger(Path(t) / 'l.json')
            led.record([{'population': 'main_cohort', 'measure': 'QC-W6_n', 'value': 40},
                        {'population': 'T09A_OFF', 'measure': 'NOT_ROUTED_GM3B_1_ANSWERED', 'value': 15},
                        {'population': 'T10A_ON', 'measure': 'GM1_YES_BLANK_GM3A_1', 'value': 12}])
            safe, _ = eda.disclose(self.T, led, set())
        for tid, cell in (('T2_EDU_FATHER', 'UNDOCUMENTED_CODE'), ('T3_SD_3b_MOTHER_UNDOC', 'IND_1'),
                          ('T2_EMPLOY', 'UNDOCUMENTED_CODE'), ('T4_GM4A_3_OFF', 'NOT_ASKED'),
                          ('T4_GM_3B_OFF', 'F0_NO_OCCASIONS'), ('T4_GM41_ON', 'BLANK'), ('T3_GM_4.1_on_BLANK', 'IND_1')):
            with self.subTest(tid):
                self.assertEqual(safe_cells(safe, tid)[cell], 'SUPPRESSED')
        clean, _ = eda.disclose(self.T, None, set())
        self.assertNotEqual(safe_cells(clean, 'T2_EDU_FATHER')['UNDOCUMENTED_CODE'], 'SUPPRESSED')   # >= 10 here

    def test_unverified_prior_release_family_suppressed(self):
        safe, _ = eda.disclose(self.T, None, eda.load_register())
        t1 = [t for t in safe if t['table'] == 'T1_TARGET'][0]
        self.assertEqual(t1['population'], 'SUPPRESSED')
        self.assertEqual(t1['stats']['mean'], 'SUPPRESSED')
        self.assertIn('TARGET_DISTRIBUTION', eda.load_register())

    def test_statistics_only_without_hidden_cells(self):
        safe, _ = eda.disclose(self.T, None, set())
        for t in safe:
            if 'stats' in t:
                hidden = any(c['count'] == 'SUPPRESSED' for c in t['cells'])
                with self.subTest(t['table']):
                    self.assertEqual(t['stats']['mean'] == 'SUPPRESSED', hidden or t['stats']['n_valid'] == 'SUPPRESSED')
                    if not hidden:
                        self.assertRegex(t['stats']['mean'], r'^\d+\.\d$')

    def test_ledger_contradiction_suppresses_table(self):
        with tempfile.TemporaryDirectory() as t:
            led = disc.ReleaseLedger(Path(t) / 'l.json')
            safe, entries = eda.disclose(self.T, led, set())
            led.record(entries)
            T = json.loads(json.dumps(self.T))
            T['T2_AGE']['cells']['AGE_19_22'] += 1
            T['T2_AGE']['cells']['AGE_23_26'] -= 1
            safe2, _ = eda.disclose(T, led, set())
        self.assertNotEqual([t for t in safe if t['table'] == 'T2_AGE'][0]['population'], 'SUPPRESSED')
        self.assertEqual([t for t in safe2 if t['table'] == 'T2_AGE'][0]['population'], 'SUPPRESSED')

    def test_schema_rejects_unsafe_values(self):
        base = {'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED', 'real_fit_attempts': 0}
        bad_tables = [
            [{'table': 'T2_AGE', 'denominator': 'DEV_PARTICIPANTS', 'population': 397,
              'cells': [{'cell': 'AGE_19_22', 'count': 5, 'percent': '1.3'}]}],
            [{'table': 'T2_AGE', 'denominator': 'DEV_PARTICIPANTS', 'population': 497, 'cells': []}],
            [{'table': 'T2_AGE', 'denominator': 'DEV_PARTICIPANTS', 'population': 397,
              'cells': [{'cell': 'key 7300001', 'count': 12, 'percent': '3.0'}]}],
            [{'table': 'T2_AGE', 'denominator': 'DEV_PARTICIPANTS', 'population': 397, 'cells': [],
              'stats': {'n_valid': 12, 'mean': '1.0', 'sd': '1.0', 'interpretation': 'x'}}],
        ]
        for tables in bad_tables:
            with self.subTest(tables[0]['cells'][:1]), self.assertRaises(guard.GuardError):
                eda.validate_safe_summary(dict(base, tables=tables))
        with self.assertRaises(guard.GuardError):
            eda.validate_safe_summary(dict(base, tables=[], share_status='SHAREABLE'))


class B03Semantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = varied_X()
        cls.T = eda.build_tables(cls.X, cls.y)

    def test_every_table_partitions_all_dev_participants(self):
        for tid, t in self.T.items():
            with self.subTest(tid):
                self.assertEqual(sum(t['cells'].values()), 397)
                self.assertNotIn(eda.OUT_OF_RANGE, t['cells'])

    def test_states_are_kept_apart(self):
        T = self.T
        for g1, M in (('GM_1A', 'OFF'), ('GM_1B', 'ON')):
            no = T[f'T4_{g1}']['cells']['NO']
            for tid in (f'T4_GM_2_{M}', f'T4_GM_3B_{M}', f'T4_GM41_{M}', f'T4_GM4A_1_{M}'):
                self.assertEqual(T[tid]['cells']['NOT_IN_MODE'], no)
            self.assertEqual(T[f'T4_GM_3A_{M}']['cells']['F0_NO_OCCASIONS'], T[f'T4_GM_3B_{M}']['cells']['NONE_IN_12M'])
        X = self.X
        undoc = int((X['SD_3_UNDOC'] == 1).sum())
        self.assertEqual(T['T2_EDU_SELF']['cells']['UNDOCUMENTED_CODE'], undoc)
        self.assertEqual(T['T2_EDU_SELF']['cells']['NONRESPONSE'], int((X['SD_3_NR'] == 1).sum()))
        self.assertGreater(undoc, 0)
        structural = int(((X['GM_1a'] == 0)).sum())
        self.assertEqual(T['T4_GM_2_OFF']['cells']['NOT_IN_MODE'], structural)   # structural zeros not in F0

    def test_out_of_category_value_stops(self):
        X = self.X.copy()
        X.loc[0, 'SD_2_NUM'] = 40
        with self.assertRaises(eda.EdaError):
            eda.build_tables(X, self.y)

    def test_bands_fixed_in_code(self):
        self.assertEqual([b[:2] for b in eda.AGE_BANDS], [(19, 22), (23, 26), (27, 30), (31, 34)])
        self.assertEqual(eda.TARGET_CELLS[-1], 'Y4PLUS')
        self.assertEqual([b[:2] for b in eda.GB_A1_BINS], [(1, 2), (3, 5), (6, 7)])
        self.assertIn('coded ordinal responses', eda.ORDINAL_NOTE)

    def test_no_feature_or_rule_change(self):
        before = (list(st.block_columns('E4')), sha256(cfg.SCRIPTS / 'semantic_transforms.py'))
        eda.build_tables(self.X, self.y)
        self.assertEqual(before, (list(st.block_columns('E4')), sha256(cfg.SCRIPTS / 'semantic_transforms.py')))
        self.assertEqual({b: len(al.block_inputs(b, False)) for b in st.BLOCK_ORDER},
                         {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111})


if __name__ == '__main__':
    unittest.main()
