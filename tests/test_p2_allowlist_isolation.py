"""Allowlist, leakage, dev isolation and end-to-end CLI privacy tests. Synthetic data only; the real
P1 tables are read as hash-checked metadata (no participant data)."""
import contextlib
import io
import json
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
import p2_guard as guard
import p2_isolation as iso
import p2_qc
import p2_synth as sy
import semantic_transforms as st
from p2_errors import AllowlistError, DisabledStageError, IsolationError, OutputExistsError
from preflight import sha256
from test_semantic_layer import base_row, frame


class AllowlistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = al.load_tables()

    def test_p1_tables_consistent_with_specification(self):
        self.assertEqual(al.consistency_check(self.tables), {'derived_columns': 111, 'core': 111, 'conditional': 0})

    def test_e2_shared_map_consistent_with_implementation(self):
        self.assertEqual(al.e2_consistency_check(self.tables), {'e2_map_rows': 41, 'raw_sources': 41, 'qc_only': 0})
        bad_cases = {
            'missing row': lambda e: e.iloc[1:],
            'role': lambda e: e.assign(role=e['role'].where(e.index != 0, 'TARGET_ONLY')),
            'derived': lambda e: e.assign(derived_columns=e['derived_columns'].where(e.index != 2, 'GM_2_off')),
            'branch': lambda e: e.assign(transform_function=e['transform_function'].where(e.index != 0, 'custom')),
            'sample2 use': lambda e: e.assign(sample2_procedure=e['sample2_procedure'].where(e.index != 0, 'any time')),
            'E3 field': lambda e: pd.concat([e, e.iloc[[0]].assign(raw_variable='GB_A1.1')], ignore_index=True),
        }
        for label, f in bad_cases.items():
            with self.subTest(label), self.assertRaises(AllowlistError):
                al.e2_consistency_check(dict(self.tables, e2_map=f(self.tables['e2_map'].copy())))

    def test_e1_e2_transform_identical_for_both_subsamples(self):
        """Synthetic only: the same E1/E2 answers give the same E1/E2 inputs in sample 1 and sample 2."""
        rows1, rows2 = [], []
        for i in range(12):
            r = base_row(1)
            r[st.AGE] = 19 + i
            if i % 3 == 1:
                r.update({'GM_3b_off': 1}); r.update({f'GM_4a.{k}_off': np.nan for k in st.GM4A_ITEMS['off']})
            r2 = base_row(2)
            for c in al.source_dependencies(True)['raw_input_sources']:
                if c in r and not c.startswith(('GB_A1', 'GB_A2')):
                    r2[c] = r[c]
            rows1.append(r); rows2.append(r2)
        out1 = st.apply_transforms(frame(rows1), 1)
        out2 = st.apply_transforms(frame(rows2), 2)
        self.assertEqual(list(out2.columns), st.block_columns('E2'))
        pd.testing.assert_frame_equal(out1[st.block_columns('E2')], out2)

    def test_block_counts(self):
        exp = {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111}                     # R1
        self.assertEqual({b: len(al.block_inputs(b, False)) for b in st.BLOCK_ORDER}, exp)
        self.assertEqual(al.expected_counts(False), exp)
        for bad in (None, True):                                                # True refused: SD_9 excluded (R1-15)
            with self.subTest(bad), self.assertRaises(AllowlistError):
                al.block_inputs('E4', bad)

    def test_raw_and_qc_only_dependencies_separated(self):
        for sd9 in (False,):
            d = al.source_dependencies(sd9)
            self.assertFalse(set(d['raw_input_sources']) & set(d['qc_only_sources']))
            self.assertEqual({'SAMPLE', 'F2'}, set(d['qc_only_sources']))
            forbidden = {'QUESTIONNAIRE', 'COUNTY', 'DISTRICT', 'SAMPLE', 'F2', 'SD_9.9', 'SD_8a', 'SD_6',
                         *st.TARGET_ITEMS}
            self.assertFalse(forbidden & set(d['raw_input_sources']))
            self.assertFalse([s for s in d['raw_input_sources'] if s.startswith(('TXT_', 'OG_', 'GB_C'))])
        self.assertEqual(len(al.source_dependencies(False)['raw_input_sources']), 71)

    def test_leakage_guard_rejects_reserved_and_unspecified(self):
        al.assert_no_leakage(al.block_inputs('E4', False))
        for bad in ('__y', '__key', '__source_row', 'QUESTIONNAIRE', 'OG_5.1A', 'SAMPLE', 'F2', 'SD_9.9', 'y',
                    'stratum', 'COUNTY', 'TXT_OG_2.98', 'GB_A1.14', 'SD_6'):
            with self.subTest(bad), self.assertRaises(AllowlistError):
                al.assert_no_leakage(al.block_inputs('E1', False) + [bad])

    def test_transformed_inputs_carry_no_target_key_or_row_vectors(self):
        rows = []
        for i in range(30):
            r = base_row()
            r[st.AGE] = 19 + (i % 16)
            r.update(dict(zip(st.TARGET_ITEMS, [1 + (i + k) % 4 for k in range(7)])))
            rows.append(r)
        df = frame(rows)
        df.index = np.arange(100, 130)
        X = st.apply_transforms(df, 1)
        self.assertFalse(set(X.columns) & al.RESERVED_NAMES)
        y = (df[st.TARGET_ITEMS] >= 2).sum(axis=1).to_numpy()
        al.assert_no_value_leak(X, y, df['QUESTIONNAIRE'], df.index)
        X2 = X.copy()
        X2['SD_7'] = y                                            # simulated leak through a valid name
        with self.assertRaises(AllowlistError):
            al.assert_no_value_leak(X2, y)

    def test_proposal_lock_and_verify(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            p, psha = al.propose(t / 'al', False, self.tables)
            with self.assertRaises(OutputExistsError):
                al.propose(t / 'al', False, self.tables)
            ingest, key, code = 'a' * 64, 'k' * 64, guard.verify_code_lock()
            with self.assertRaises(guard.GuardError):
                al.lock(p, t / 'missing.json', ingest, key, code, t / 'al')
            wrong = sy.write_scope_approval(t / 'd_wrong.json', 'f' * 64, ingest, key, False)
            with self.assertRaises(guard.GuardError):
                al.lock(p, wrong, ingest, key, code, t / 'al')
            mismatch = sy.write_scope_approval(t / 'd_sd9.json', psha, ingest, key, True)
            with self.assertRaises(AllowlistError):
                al.lock(p, mismatch, ingest, key, code, t / 'al')       # proposal excludes SD_9
            ok = sy.write_scope_approval(t / 'd.json', psha, ingest, key, False)
            with self.assertRaises(guard.GuardError):
                al.lock(p, ok, ingest, 'z' * 64, code, t / 'al')        # other key decision
            lock_path, _ = al.lock(p, ok, ingest, key, code, t / 'al')
            rec, _ = al.verify_lock(lock_path, ingest, key)
            self.assertEqual(rec['block_counts'], {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111})
            self.assertEqual((rec['status'], rec['stage'], rec['final_d2_acceptance']),
                             ('FEATURE_SCOPE_LOCKED', 'P2.2', False))
            with self.assertRaises(AllowlistError):
                al.verify_lock(lock_path, 'b' * 64)
            with self.assertRaises(AllowlistError):
                al.verify_lock(lock_path, ingest, 'z' * 64)
            with self.assertRaises(OutputExistsError):
                al.lock(p, ok, ingest, key, code, t / 'al')
            with open(p, 'a') as f:
                f.write('\n')
            with self.assertRaises(AllowlistError):
                al.verify_lock(lock_path)
        with self.assertRaises(AllowlistError):
            al.verify_lock(Path(tempfile.gettempdir()) / 'no_such_lock.json')


class EndToEndSyntheticPipeline(unittest.TestCase):
    """P2.1 ingest-qc -> key decision -> P2.2 propose + lock -> P2.3 split -> materialize-dev -> DevDataAccess,
    all on a synthetic SAV, through the fail-closed CLI; every console line is checked for canaries."""

    @classmethod
    def setUpClass(cls):
        cls._t = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls._t.name)
        cls.df = sy.population()
        cls.zip, cls.expected = sy.write_zip(cls.df, t)
        (t / 'tmproot').mkdir()
        cls.out = io.StringIO()
        cls.err = io.StringIO()
        cls.auth = sy.write_authorization(t / 'auth.json', cls.expected['zip_sha256'],
                                          ['INGEST_QC', 'SPLIT', 'DEV_MATERIALIZE'])
        cls.ctx = cli.Ctx(expected=cls.expected, schema=sy.schema_for(cls.df), tmp_root=t / 'tmproot',
                          out_base=t / 'p2', confirm=lambda m: True, quiet_handlers=False, out=cls.out)
        try:
            with contextlib.redirect_stderr(cls.err):
                cls.rc = [cls.cli(['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(cls.auth),
                                   '--archive', str(cls.zip)])]
                cls.ingest = cls.run_of('INGEST_QC')
                _, cls.ingest_sha = p2_qc.verify_valid_run(cls.ingest, 'INGEST_QC')
                kd = cls.kd = sy.write_key_decision(t / 'key.json', cls.ingest_sha)
                # stage order: split before the P2.2 lock is refused
                cls.early_split_rc = cls.cli(['split', '--mode', 'SPLIT', '--authorization', str(cls.auth),
                                              '--ingest-run', str(cls.ingest), '--key-decision', str(kd),
                                              '--allowlist-lock', str(t / 'p2' / 'allowlist' / 'allowlist_lock_v1.json')])
                cls.early_out = cls.out.getvalue().splitlines()[-1]
                cls.rc.append(cls.cli(['propose-allowlist', '--ingest-run', str(cls.ingest), '--key-decision', str(kd)]))
                prop = t / 'p2' / 'allowlist' / 'allowlist_proposal_sd9_out.csv'
                from preflight import sha256 as _sha
                scope = sy.write_scope_approval(t / 'scope.json', sha256(prop), cls.ingest_sha, _sha(kd), False)
                cls.rc.append(cls.cli(['lock-allowlist', '--mode', 'ALLOWLIST_LOCK', '--proposal', str(prop),
                                       '--feature-scope-approval', str(scope), '--ingest-run', str(cls.ingest),
                                       '--key-decision', str(kd)]))
                cls.lock = t / 'p2' / 'allowlist' / 'allowlist_lock_v1.json'
                cls.rc.append(cls.cli(['split', '--mode', 'SPLIT', '--authorization', str(cls.auth),
                                       '--ingest-run', str(cls.ingest), '--key-decision', str(kd),
                                       '--allowlist-lock', str(cls.lock)]))
                cls.split = cls.run_of('SPLIT')
                cls.rc.append(cls.cli(['materialize-dev', '--mode', 'DEV_MATERIALIZE', '--authorization',
                                       str(cls.auth), '--archive', str(cls.zip), '--ingest-run', str(cls.ingest),
                                       '--split-run', str(cls.split), '--allowlist-lock', str(cls.lock)]))
                cls.dev = cls.run_of('DEV_MATERIALIZE')
        finally:
            guard.restore_network()

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    @classmethod
    def cli(cls, argv):
        return cli.main(argv, cls.ctx)

    @classmethod
    def run_of(cls, mode):
        runs = [p for p in (cls.t / 'p2' / 'runs').iterdir() if p.name.startswith(mode + '_')]
        assert len(runs) == 1
        return runs[0]

    def test_all_stages_succeeded_in_owner_order(self):
        self.assertEqual(self.rc, [0, 0, 0, 0, 0])
        lines = [json.loads(x) for x in self.out.getvalue().splitlines()]
        self.assertEqual([x.get('status') for x in lines], ['VALID', 'FAILED', 'OK', 'OK', 'VALID', 'VALID'])
        self.assertEqual(lines[2]['allowlist'], 'PROPOSED_PENDING_SCOPE_APPROVAL')
        self.assertEqual(lines[3]['allowlist'], 'FEATURE_SCOPE_LOCKED')
        self.assertEqual(lines[4]['dev_count'], {'expected': 397, 'match': True})
        self.assertEqual(list((self.t / 'tmproot').iterdir()), [])

    def test_stage_order_enforced(self):
        self.assertEqual(self.early_split_rc, 1)                      # split before the P2.2 lock
        self.assertIn('P2.2', json.loads(self.early_out)['reason'])
        self.assertEqual([p.name.split('_')[0] for p in (self.t / 'p2' / 'runs').iterdir()].count('SPLIT'), 1)
        rec = json.loads((self.split / 'RUN_VALID.json').read_text())
        self.assertEqual(rec['inputs']['allowlist_lock_sha256'], sha256(self.lock))
        lock = json.loads(self.lock.read_text())
        self.assertFalse(lock['final_d2_acceptance'])
        out = io.StringIO()
        ctx = cli.Ctx(**{**self.ctx.__dict__, 'out': out})
        before = sorted(p.name for p in (self.t / 'p2' / 'allowlist').iterdir())
        try:                                                           # proposal without key decision refused
            rc = cli.main(['propose-allowlist', '--ingest-run', str(self.ingest), '--key-decision',
                           str(self.t / 'none.json')], ctx)
        finally:
            guard.restore_network()
        self.assertEqual(rc, 2)
        self.assertEqual(sorted(p.name for p in (self.t / 'p2' / 'allowlist').iterdir()), before)
        self.assertEqual(list((self.t / 'tmproot').iterdir()), [])

    def test_no_private_content_on_console(self):
        text = self.out.getvalue() + self.err.getvalue()
        self.assertNotIn('CANARY', text)
        self.assertNotIn('7300', text)                              # no key value
        self.assertNotIn(str(self.t), text)                         # no local path
        self.assertNotIn('Traceback', text)
        for line in self.out.getvalue().splitlines():
            guard.validate_safe_payload(json.loads(line))

    def test_released_numbers_recorded_in_private_ledger(self):
        led = json.loads((self.t / 'p2' / 'disclosure_ledger_private.json').read_text())
        self.assertEqual(sorted((e['measure'], e['value']) for e in led), [('QC-W1_n', 12), ('QC-W2_n', 10)])

    def test_dev_loader_returns_only_dev_participants(self):
        plan = json.loads((self.split / 'split_manifest_private.json').read_text())
        dev = iso.DevDataAccess(self.dev, self.split, self.ingest).load()
        self.assertEqual(dev.keys.tolist(), plan['dev_keys'])
        self.assertFalse(set(dev.keys) & set(plan['test_keys']))
        rec, _ = al.verify_lock(self.lock)
        self.assertEqual(list(dev.X.columns), rec['columns'])
        self.assertEqual(dev.X.shape, (397, 111))
        self.assertFalse(set(dev.X.columns) & al.RESERVED_NAMES)
        self.assertTrue(((dev.y >= 0) & (dev.y <= 7)).all())
        self.assertNotIn('7300', repr(dev))
        m = pd.read_csv(self.ingest / 'cohort_manifest_private.csv').set_index('key')
        self.assertEqual(dev.y.tolist(), m.loc[dev.keys, 'y'].tolist())

    def test_cv_indices_shared_with_dev_order(self):
        import p2_split as sp
        plan = json.loads((self.split / 'split_manifest_private.json').read_text())
        cv = sp.SharedCV(plan)
        tr, va = cv.outer(0)
        self.assertEqual(len(tr) + len(va), 397)

    def test_loader_refuses_paths_outside_dev_run(self):
        acc = iso.DevDataAccess(self.dev, self.split, self.ingest)
        for p in (self.ingest / 'cohort_manifest_private.csv', self.ingest / 's2_isolation_keys_private.csv',
                  self.split / 'partition_keys_private.csv', self.dev / '..' / 'x.csv'):
            with self.subTest(p.name), self.assertRaises(IsolationError):
                acc.load(p)

    def test_mislabelled_file_with_test_or_s2_keys_refused_by_content(self):
        plan = json.loads((self.split / 'split_manifest_private.json').read_text())
        s2 = pd.read_csv(self.ingest / 's2_isolation_keys_private.csv')['key'].tolist()
        for label, intruder in (('test', plan['test_keys'][0]), ('sample2', s2[0])):
            with self.subTest(label):
                fake = self.t / f'fake_dev_{label}'
                shutil.copytree(self.dev, fake)
                d = pd.read_csv(fake / iso.DEV_FILE)
                d.loc[0, '__key'] = intruder
                (fake / iso.DEV_FILE).unlink()
                d.to_csv(fake / iso.DEV_FILE, index=False, lineterminator='\n')
                side = json.loads((fake / iso.SIDECAR).read_text())
                side['file_sha256'] = sha256(fake / iso.DEV_FILE)            # labels look perfect
                (fake / iso.SIDECAR).write_text(json.dumps(side))
                rec = json.loads((fake / 'RUN_VALID.json').read_text())
                rec['files'] = {f: sha256(fake / f) for f in rec['files']}
                (fake / 'RUN_VALID.json').write_text(json.dumps(rec))
                with self.assertRaises(IsolationError):
                    iso.DevDataAccess(fake, self.split, self.ingest).load()

    def test_partition_label_must_be_dev(self):
        fake = self.t / 'fake_label'
        shutil.copytree(self.dev, fake)
        side = json.loads((fake / iso.SIDECAR).read_text())
        side['partition'] = 'TEST'
        (fake / iso.SIDECAR).write_text(json.dumps(side))
        rec = json.loads((fake / 'RUN_VALID.json').read_text())
        rec['files'] = {f: sha256(fake / f) for f in rec['files']}
        (fake / 'RUN_VALID.json').write_text(json.dumps(rec))
        with self.assertRaises(IsolationError):
            iso.DevDataAccess(fake, self.split, self.ingest).load()

    def test_locked_partitions_disabled(self):
        for name in ('TEST', 'SAMPLE2'):
            with self.subTest(name), self.assertRaises(DisabledStageError):
                iso.open_locked_partition(name)

    def test_test_rows_never_materialized(self):
        plan = json.loads((self.split / 'split_manifest_private.json').read_text())
        files = [p for p in (self.t / 'p2').rglob('*') if p.is_file()]
        test_keys = {float(k) for k in plan['test_keys']}
        for p in files:
            if p.suffix != '.csv' or p.name in ('cohort_manifest_private.csv', 'partition_keys_private.csv'):
                continue
            d = pd.read_csv(p)
            col = '__key' if '__key' in d.columns else ('key' if 'key' in d.columns else None)
            if col:
                with self.subTest(p.name):
                    self.assertFalse(set(d[col].astype(float)) & test_keys)

    def test_rerun_never_overwrites(self):
        before = {p: sha256(p) for p in (self.t / 'p2').rglob('*') if p.is_file()}
        out = io.StringIO()
        ctx = cli.Ctx(**{**self.ctx.__dict__, 'out': out})
        try:
            rc = cli.main(['propose-allowlist', '--ingest-run', str(self.ingest), '--key-decision', str(self.kd)], ctx)
        finally:
            guard.restore_network()
        self.assertEqual(rc, 1)
        after = {p: sha256(p) for p in before}
        self.assertEqual(before, after)

    def test_materialize_refuses_mismatched_runs(self):
        out = io.StringIO()
        ctx = cli.Ctx(**{**self.ctx.__dict__, 'out': out})
        try:
            rc = cli.main(['materialize-dev', '--mode', 'DEV_MATERIALIZE', '--authorization', str(self.auth),
                           '--archive', str(self.zip), '--ingest-run', str(self.split), '--split-run',
                           str(self.split), '--allowlist-lock', str(self.lock)], ctx)
        finally:
            guard.restore_network()
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out.getvalue())['status'], 'FAILED')


if __name__ == '__main__':
    unittest.main()
