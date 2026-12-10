"""Guard tests: authorization, disabled modes, interactive confirmation, network block, sync paths,
protected-file integrity, safe console output. Synthetic inputs only; no participant data."""
import contextlib
import datetime as dt
import io
import json
import re
import socket
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_cli as cli
import p2_config as cfg
import p2_guard as guard
import p2_synth as sy
from preflight import sha256

BINDING = {  # owner-given hashes (documents); R1 versions for the P1 tables and modules
    'protocol': 'cd7519f5d943759318bfb9b009b8e3e81e739da3b5e583efd2657440b12ed170',
    'clearance': '791ee3391a2a7a544752f4e68b6ead43c47374daf40e58c8a79b32c020c3c052',
    'clearance_approval': 'e8210bc966c93bc851e3126a7dc04a836d63a376aedc6c0f08056b58b5a95fac',
    'p1_closure_report': '7c6206c3f60d79c2b671f333e6f1d34bd4440d1880a13ecd2ddd2559074457db',
    'p1_closure_approval': 'a5d091c302e52eeabe21fdf041554d2088cf73e2084315261e06b100282dde5d',
    'data_dictionary': 'e39e86fee9954681eaa82025ab274b48fd3463a0938d32beb8350a05f063f02e',
    'allowlist_draft': 'd6bbfd8276d2701269a3f9cc9e5a4c5fa17ee591a44bfc6d40bb509d4cb8c0e0',
    'transform_map': 'd2e632843f6e1b10185a8fdc4e8882d091b9eda98607c0a9c9d574f13bb677b7',
    'e2_map': 'e94b0e8807d737e55a623872e1b085d0c9fe0c2b90d432eb46deeb10fed989f6',
    'permutation_groups': '58733d045e33a0c848dec19add3c35d3d662f2dab9959a766a5687011858f194',
    'qc_table': '31c23fdaca135f39484e677d0fd29920db6109f558ba7f32f951b1e412b24c3d',
    'semantic_transforms': '101051aaae7dd3cc7f7717904a63e8a68b29ef914a4ea8abba6c69e95dbc7522',
    'build_p12_artifacts': '663680c31f316b42f7d7858f63a18d0ed56cca4b451c3b39d14e993d018c0fb1',
}
P13_TABLES = {  # P1.3 versions stay protected and unchanged as historical records
    'private/data_dictionary_v0.3.csv': '5a94665c2826fcbf53f93d1769a9c9b973601e8cd4ced2b35eb356d9a65eb82b',
    'private/feature_allowlist_draft_v0.2.csv': '754607a67aef15511008c7c0c36344c4e45afbd400f590f511582bedd129f261',
    'private/post_clearance_qc_v0.2.csv': '17375768c1606cb4a94eac798e4c04fba4b1a03bf0af773fc6f34a994af5936a',
}
ARCHIVE = '0' * 64
NEW_SCRIPTS = ['p2_config.py', 'p2_errors.py', 'p2_guard.py', 'p2_reader.py', 'p2_cohort.py', 'p2_qc.py',
               'p2_disclosure.py', 'p2_split.py', 'p2_allowlist.py', 'p2_isolation.py', 'p2_cli.py', 'p2_diagnose.py']


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def auth(self, modes=('INGEST_QC',), **kw):
        return sy.write_authorization(self.t / 'a.json', ARCHIVE, modes, **kw)

    def test_valid_authorization_accepted(self):
        r = guard.validate_authorization(self.auth(), 'INGEST_QC', ARCHIVE)
        self.assertEqual(r['mode'], 'INGEST_QC')

    def test_refusals_fail_closed(self):
        cases = {
            'missing file': (lambda: self.t / 'none.json', 'INGEST_QC'),
            'mode not listed': (lambda: self.auth(('SPLIT',)), 'INGEST_QC'),
            'template status': (lambda: self.auth(status='TEMPLATE_NOT_AUTHORIZED'), 'INGEST_QC'),
            'other approver': (lambda: self.auth(authorized_by='assistant'), 'INGEST_QC'),
            'statement changed': (lambda: self.auth(statement='ok'), 'INGEST_QC'),
            'protocol hash': (lambda: self.auth(protocol_sha256='1' * 64), 'INGEST_QC'),
            'clearance hash': (lambda: self.auth(clearance_sha256='1' * 64), 'INGEST_QC'),
            'archive hash': (lambda: self.auth(archive_sha256='1' * 64), 'INGEST_QC'),
            'code lock hash': (lambda: self.auth(code_lock_sha256='1' * 64), 'INGEST_QC'),
            'future date': (lambda: self.auth(date=(dt.date.today() + dt.timedelta(days=2)).isoformat()), 'INGEST_QC'),
            'bad date': (lambda: self.auth(date='soon'), 'INGEST_QC'),
            'disabled mode listed': (lambda: self.auth(('INGEST_QC', 'TEST_FINAL')), 'INGEST_QC'),
            'disabled mode requested': (lambda: self.auth(('INGEST_QC',)), 'SAMPLE2_VALIDATION'),
            'unknown mode': (lambda: self.auth(('INGEST_QC',)), 'EVERYTHING'),
        }
        for label, (make, mode) in cases.items():
            with self.subTest(label):
                with self.assertRaises(guard.GuardError):
                    guard.validate_authorization(make(), mode, ARCHIVE)

    def test_extra_or_missing_field_refused(self):
        p = self.auth()
        a = json.loads(p.read_text())
        a['extra'] = 1
        p.write_text(json.dumps(a))
        with self.assertRaises(guard.GuardError):
            guard.validate_authorization(p, 'INGEST_QC', ARCHIVE)
        del a['extra'], a['statement']
        p.write_text(json.dumps(a))
        with self.assertRaises(guard.GuardError):
            guard.validate_authorization(p, 'INGEST_QC', ARCHIVE)

    def test_shipped_template_is_not_an_authorization(self):
        tpl = json.loads(cfg.AUTH_TEMPLATE_FILE.read_text(encoding='utf-8'))
        self.assertEqual(tpl['status'], 'TEMPLATE_NOT_AUTHORIZED')
        self.assertEqual(tpl['modes'], [])
        with self.assertRaises(guard.GuardError):
            guard.validate_authorization(cfg.AUTH_TEMPLATE_FILE, 'INGEST_QC', tpl['archive_sha256'])

    def test_decision_templates_are_not_decisions(self):
        with self.assertRaises(guard.GuardError):
            guard.validate_key_decision(cfg.CONFIG / 'local_key_decision.TEMPLATE.json', 'a' * 64)
        with self.assertRaises(guard.GuardError):
            guard.validate_feature_scope_approval(cfg.CONFIG / 'feature_scope_approval.TEMPLATE.json', 'p' * 64,
                                                  'a' * 64, 'k' * 64, guard.verify_code_lock())

    def test_disabled_modes_refused_even_when_listed_nowhere(self):
        for m in cfg.DISABLED_MODES:
            with self.subTest(m), self.assertRaises(guard.GuardError):
                guard.check_mode_enabled(m)

    def test_key_and_d2_records_validated(self):
        k = sy.write_key_decision(self.t / 'k.json', 'a' * 64)
        self.assertEqual(guard.validate_key_decision(k, 'a' * 64)['key'], cfg.KEY_CANDIDATE)
        k = sy.write_key_decision(self.t / 'k_upper.json', 'A' * 64)     # Get-FileHash style
        self.assertEqual(guard.validate_key_decision(k, 'a' * 64)['key'], cfg.KEY_CANDIDATE)
        for bad in ({'key': 'ROW_NUMBER'}, {'status': 'PROPOSED'}, {'ingest_run_valid_sha256': 'b' * 64}):
            with self.subTest(bad), self.assertRaises(guard.GuardError):
                guard.validate_key_decision(sy.write_key_decision(self.t / 'k2.json', 'a' * 64, **bad), 'a' * 64)
        lock = guard.verify_code_lock()
        d = sy.write_scope_approval(self.t / 'd.json', 'p' * 64, 'a' * 64, 'k' * 64, False)
        self.assertFalse(guard.validate_feature_scope_approval(d, 'p' * 64, 'a' * 64, 'k' * 64, lock)
                         ['include_conditional_sd9'])
        for bad in ({'include_conditional_sd9': None}, {'allowlist_proposal_sha256': 'q' * 64},
                    {'status': 'D2_APPROVED'}, {'key_decision_sha256': 'x' * 64}, {'code_lock_sha256': '1' * 64},
                    {'statement': 'I approve the final D2 acceptance.'}):
            with self.subTest(bad), self.assertRaises(guard.GuardError):
                guard.validate_feature_scope_approval(
                    sy.write_scope_approval(self.t / 'd2.json', 'p' * 64, 'a' * 64, 'k' * 64, False, **bad),
                    'p' * 64, 'a' * 64, 'k' * 64, lock)

    def test_scope_approval_is_not_final_d2_acceptance(self):
        self.assertIn('not the final D2 acceptance', guard.SCOPE_STATEMENT)
        self.assertNotIn('D2', guard.SCOPE_TYPE)
        self.assertFalse(hasattr(guard, 'validate_d2_approval'))
        self.assertFalse((cfg.CONFIG / 'd2_allowlist_approval.TEMPLATE.json').exists())


class ConfirmNetworkSyncTests(unittest.TestCase):
    def test_interactive_confirmation(self):
        err = io.StringIO()
        with self.assertRaises(guard.GuardError):
            guard.interactive_confirm('INGEST_QC', stdin=io.StringIO('I AUTHORIZE INGEST_QC\n'), prompt_out=err)
        with self.assertRaises(guard.GuardError):
            guard.interactive_confirm('INGEST_QC', stdin=FakeTTY('yes\n'), prompt_out=err)
        self.assertTrue(guard.interactive_confirm('INGEST_QC', stdin=FakeTTY('I AUTHORIZE INGEST_QC\n'), prompt_out=err))

    def test_network_blocked_in_process(self):
        try:
            guard.block_network()
            with self.assertRaises(guard.NetworkBlockedError):
                socket.create_connection(('127.0.0.1', 9))
            with self.assertRaises(guard.NetworkBlockedError):
                socket.getaddrinfo('localhost', 80)
            s = socket.socket()
            try:
                with self.assertRaises(guard.NetworkBlockedError):
                    s.connect(('127.0.0.1', 9))
            finally:
                s.close()
        finally:
            guard.restore_network()

    def test_synchronised_paths_refused(self):
        for p in (r'C:\Users\x\OneDrive\proj', '/home/x/Dropbox/proj', r'D:\Google Drive\p'):
            with self.subTest(p), self.assertRaises(guard.GuardError):
                guard.check_not_synced(p)
        guard.check_not_synced(tempfile.gettempdir())

    def test_new_code_has_no_network_telemetry_or_raw_print(self):
        net = re.compile(r'^\s*(import|from)\s+(socket|urllib|http|requests|ftplib|smtplib|telnetlib|xmlrpc|'
                         r'asyncio|ssl|webbrowser)\b', re.M)
        for f in NEW_SCRIPTS:
            src = (cfg.SCRIPTS / f).read_text(encoding='utf-8')
            with self.subTest(f):
                hits = net.findall(src)
                self.assertEqual(hits, [('import', 'socket')] if f == 'p2_guard.py' else [])
                self.assertNotRegex(src, r'(?<![\w.])print\(')
                self.assertNotIn('to_clipboard', src)
                self.assertNotIn('pickle', src)


class ProtectedFilesTests(unittest.TestCase):
    def test_binding_hashes_match_owner_values_and_files(self):
        for name, h in BINDING.items():
            with self.subTest(name):
                self.assertEqual(cfg.binding_hash(name), h)
                rel = json.loads(cfg.PROTECTED_HASHES_FILE.read_text(encoding='utf-8'))['binding'][name]
                self.assertEqual(sha256(cfg.ROOT / rel), h)

    def test_all_protected_files_unchanged(self):
        self.assertEqual(guard.verify_protected()['protected_files_verified'], 59)    # 53 + 6 R1 tables
        for rel, h in P13_TABLES.items():
            self.assertEqual(sha256(cfg.ROOT / rel), h)

    def test_changed_protected_file_detected(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'f.txt'
            p.write_text('a')
            h = {'f.txt': sha256(p)}
            guard.verify_protected(t, h)
            p.write_text('b')
            with self.assertRaises(guard.GuardError):
                guard.verify_protected(t, h)
            p.unlink()
            with self.assertRaises(guard.GuardError):
                guard.verify_protected(t, h)


class CodeIntegrityTests(unittest.TestCase):
    """P2 code and config are fixed by the code lock; authorizations and stages are bound to it."""

    def test_code_lock_covers_p2_code_and_config(self):
        lock = json.loads(cfg.CODE_LOCK_FILE.read_text(encoding='utf-8'))
        self.assertEqual(set(lock['files']), set(cfg.CODE_LOCK_FILES))
        self.assertEqual({f for f in lock['files'] if f.startswith('scripts/')}, {'scripts/' + f for f in NEW_SCRIPTS})
        self.assertIn('config/p2_protected_hashes.json', lock['files'])
        self.assertEqual(guard.verify_code_lock(), sha256(cfg.CODE_LOCK_FILE))

    def test_changed_code_or_lock_detected(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for rel in cfg.CODE_LOCK_FILES:
                (t / rel).parent.mkdir(parents=True, exist_ok=True)
                (t / rel).write_bytes((cfg.ROOT / rel).read_bytes())
            lock = t / 'lock.json'
            lock.write_bytes(cfg.CODE_LOCK_FILE.read_bytes())
            guard.verify_code_lock(lock, t)
            with open(t / 'scripts/p2_split.py', 'a', encoding='utf-8') as f:
                f.write('\n# changed\n')
            with self.assertRaises(guard.GuardError):
                guard.verify_code_lock(lock, t)
            data = json.loads(lock.read_text())
            del data['files']['scripts/p2_split.py']
            lock.write_text(json.dumps(data))
            with self.assertRaises(guard.GuardError):
                guard.verify_code_lock(lock, t)
        with self.assertRaises(guard.GuardError):
            guard.verify_code_lock(cfg.CONFIG / 'no_such_lock.json')

    def test_templates_carry_current_code_lock(self):
        lock = guard.verify_code_lock()
        for name in ('real_data_authorization.TEMPLATE.json', 'feature_scope_approval.TEMPLATE.json'):
            with self.subTest(name):
                self.assertEqual(json.loads((cfg.CONFIG / name).read_text(encoding='utf-8'))['code_lock_sha256'], lock)


class SafeOutputTests(unittest.TestCase):
    def test_schema_rejects_values_paths_and_unknown_fields(self):
        bad = [
            {'participant_key': 7300001},
            {'status': 'PASS', 'reason': 'key 7300001 duplicated'},
            {'reason': r'C:\Users\someone\file.sav'},
            {'checks': [{'check_id': 'QC-W1', 'disclosed_count': '7'}]},
            {'checks': [{'check_id': 'QC-W1', 'disclosed_count': 7300001}]},
            {'expected': 498},
            {'status': 'CANARY_TXT_SECRET'},
            {'key_checks': {'main_unique': 'yes'}},
        ]
        for b in bad:
            with self.subTest(b), self.assertRaises(guard.GuardError):
                guard.validate_safe_payload(b)
        guard.validate_safe_payload({'status': 'OK', 'checks': [{'check_id': 'QC-W1', 'severity': 'WARNING',
                                                                 'check_status': 'WARN', 'disclosed_count': '<10'}],
                                     'eligible_count': {'expected': 497, 'match': True}})

    def test_safe_print_replaces_unsafe_payload(self):
        out = io.StringIO()
        guard.safe_print({'status': 'OK', 'reason': 'value 7300001'}, out)
        self.assertNotIn('7300001', out.getvalue())
        self.assertIn('FAILED', out.getvalue())

    def test_safe_reason_hides_foreign_exception_text(self):
        try:
            int('CANARY_TXT_SECRET')
        except ValueError as exc:
            self.assertEqual(guard.safe_reason(exc), 'ValueError')
        self.assertEqual(guard.safe_reason(KeyError('7300001')), 'KeyError')

    def test_quiet_handlers_print_no_text(self):
        old_hook, old_show = sys.excepthook, __import__('warnings').showwarning
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                guard.install_quiet_handlers()
                try:
                    raise ValueError('CANARY_TXT_SECRET 7300001')
                except ValueError:
                    sys.excepthook(*sys.exc_info())
                import warnings
                warnings.showwarning('CANARY_TXT_SECRET', UserWarning, 'x.py', 1)
        finally:
            sys.excepthook = old_hook
            __import__('warnings').showwarning = old_show
        self.assertNotIn('CANARY', err.getvalue())
        self.assertNotIn('7300001', err.getvalue())


class CliRefusalTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)
        self.out = io.StringIO()
        self.calls = []
        self.ctx = cli.Ctx(out=self.out, out_base=self.t / 'p2', confirm=lambda m: self.calls.append(m),
                           block_network=False, quiet_handlers=False)

    def tearDown(self):
        self._t.cleanup()

    def run_cli(self, argv):
        self.out.seek(0)
        self.out.truncate()
        return cli.main(argv, self.ctx), json.loads(self.out.getvalue())

    def test_status_reads_no_data(self):
        rc, o = self.run_cli(['status'])
        self.assertEqual((rc, o['status'], o['protected_files_verified'], o['allowlist'], o['code_lock_verified']),
                         (0, 'OK', 59, 'NOT_LOCKED', True))

    def test_real_data_commands_refused_without_mode_or_authorization(self):
        secret = str(self.t / 'SECRET_DIR_7300001' / 'archive.zip')
        auth = sy.write_authorization(self.t / 'a.json', ARCHIVE, ['INGEST_QC'])
        cases = [
            ['ingest-qc', '--archive', secret],
            ['ingest-qc', '--authorization', str(auth), '--archive', secret],
            ['ingest-qc', '--mode', 'SPLIT', '--authorization', str(auth), '--archive', secret],
            ['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(self.t / 'none.json'), '--archive', secret],
            ['ingest-qc', '--mode', 'INGEST_QC', '--authorization', str(auth), '--archive', secret],  # archive hash
            ['split', '--mode', 'SPLIT', '--authorization', str(auth), '--ingest-run', secret, '--key-decision', secret,
             '--allowlist-lock', secret],
            ['materialize-dev', '--mode', 'DEV_MATERIALIZE', '--authorization', str(auth), '--archive', secret,
             '--ingest-run', secret, '--split-run', secret, '--allowlist-lock', secret],
            ['ingest-qc', '--mode', 'INGEST_QC', '--unknown', secret],
        ]
        for argv in cases:
            with self.subTest(argv[:3]):
                rc, o = self.run_cli(argv)
                self.assertEqual((rc, o['status']), (2, 'REFUSED'))
                self.assertNotIn('7300001', self.out.getvalue())
                self.assertNotIn('SECRET_DIR', self.out.getvalue())
        self.assertEqual(self.calls, [])          # never reached the confirmation step
        self.assertFalse((self.t / 'p2').exists())

    def test_disabled_commands_refused_with_any_arguments(self):
        auth = sy.write_authorization(self.t / 'a.json', ARCHIVE, ['INGEST_QC', 'SPLIT', 'DEV_MATERIALIZE'])
        for c in ('test-final', 'sample2-validate', 'final-inner-split', 'train', 'qc-diagnose'):
            with self.subTest(c):
                rc, o = self.run_cli([c, '--mode', cli.COMMAND_MODE[c], '--authorization', str(auth)])
                self.assertEqual((rc, o['status']), (2, 'REFUSED'))
                self.assertIn('disabled', o['reason'])

    def test_lock_allowlist_requires_mode_and_scope_record(self):
        rc, o = self.run_cli(['lock-allowlist', '--mode', 'ALLOWLIST_LOCK', '--proposal', str(self.t / 'p.csv'),
                              '--feature-scope-approval', str(self.t / 'd.json'), '--ingest-run', str(self.t),
                              '--key-decision', str(self.t / 'k.json')])
        self.assertEqual(rc, 1)
        self.assertEqual(o['status'], 'FAILED')   # no valid ingest run: nothing locked
        self.assertFalse((self.t / 'p2' / 'allowlist' / 'allowlist_lock_v1.json').exists())


if __name__ == '__main__':
    unittest.main()
