"""YouthShield AI P2 command line (fail closed). Real-data commands run only after the project owner's
separate explicit authorization, on the owner's local terminal.

Stage order:
  P2.1 ingest-qc (QC, cohort; semantic revision R1) -> owner's key decision -> P2.2 propose-allowlist + lock-allowlist (feature
  scope) -> P2.3 split (shared CV) -> materialize-dev (dev only) ->
  descriptive dev EDA (scripts/p2_eda.py). Each stage refuses to run without the
  verified outputs/records of the previous ones.

Every real-data command needs ALL of:
  --mode <MODE> equal to the command's mode, a valid --authorization file listing that mode (bound to the
  protocol, clearance, archive and P2 code-lock hashes), unchanged protected files, an unchanged P2 code
  lock, a non-synchronised location and a typed confirmation on an interactive terminal. Network
  connections are blocked in-process. Every stage also checks that the previous stages ran the same code.
Disabled whatever the authorization says: test-final, sample2-validate, final-inner-split, train, and
qc-diagnose (pre-R1 diagnostic; its definitions do not match the R1 rules).
Private files, processes and console output of real-data runs are not to be opened in AI tools.

Console output: one schema-validated aggregate JSON line; never rows, keys, free text, paths or tracebacks.
Private outputs: private/p2/runs/<MODE>_<UTC>_<random>/ (never overwritten; RUN_VALID / RUN_INVALID marker).
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
from p2_errors import DisabledStageError, SAFE_MESSAGE_TYPES  # noqa: E402
from preflight import EXPECTED  # noqa: E402

COMMAND_MODE = {'ingest-qc': 'INGEST_QC', 'qc-diagnose': 'QC_DIAGNOSE', 'split': 'SPLIT', 'materialize-dev': 'DEV_MATERIALIZE',
                'lock-allowlist': cfg.ALLOWLIST_LOCK_MODE, 'test-final': 'TEST_FINAL',
                'sample2-validate': 'SAMPLE2_VALIDATION', 'final-inner-split': 'FINAL_INNER_SPLIT',
                'train': 'MODEL_TRAINING'}


@dataclass
class Ctx:
    """Injectable dependencies. Only the Python API can change them (tests); no CLI flag can."""
    root: Path = cfg.ROOT
    hashes: dict = None
    expected: dict = field(default_factory=lambda: dict(EXPECTED))
    schema: list = None
    reader: Callable = None
    tmp_root: Path = None
    out_base: Path = cfg.P2_PRIVATE
    confirm: Callable = guard.interactive_confirm
    expected_n: int = cfg.EXPECTED_MAIN_ELIGIBLE
    expected_dev: int = cfg.EXPECTED_DEV
    expected_test: int = cfg.EXPECTED_TEST
    protocol_sha256: str = None
    clearance_sha256: str = None
    code_lock: Path = None
    code_lock_sha256: str = None
    block_network: bool = True
    quiet_handlers: bool = True
    out: object = None


class _Parser(argparse.ArgumentParser):
    """argparse errors would echo argument text (possibly paths); exit silently instead."""

    def error(self, message):  # noqa: ARG002
        raise SystemExit(2)


def parser():
    p = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status', help='no data access: protected-file and code-lock integrity, guard state')

    def real(name, archive=True):
        s = sub.add_parser(name)
        s.add_argument('--mode', required=True)
        s.add_argument('--authorization', required=True, type=Path)
        if archive:
            s.add_argument('--archive', required=True, type=Path)
        return s

    real('ingest-qc')
    s = real('qc-diagnose')
    s.add_argument('--failed-run', required=True, type=Path)
    s = real('split', archive=False)
    s.add_argument('--ingest-run', required=True, type=Path)
    s.add_argument('--key-decision', required=True, type=Path)
    s.add_argument('--allowlist-lock', required=True, type=Path)
    s = real('materialize-dev')
    s.add_argument('--ingest-run', required=True, type=Path)
    s.add_argument('--split-run', required=True, type=Path)
    s.add_argument('--allowlist-lock', required=True, type=Path)
    s = sub.add_parser('propose-allowlist', help='P2.2; no participant data; private proposal for feature-scope review')
    s.add_argument('--ingest-run', required=True, type=Path)
    s.add_argument('--key-decision', required=True, type=Path)
    s = sub.add_parser('lock-allowlist', help='P2.2 feature-scope lock (not the final D2 acceptance)')
    s.add_argument('--mode', required=True)
    s.add_argument('--proposal', required=True, type=Path)
    s.add_argument('--feature-scope-approval', required=True, type=Path)
    s.add_argument('--ingest-run', required=True, type=Path)
    s.add_argument('--key-decision', required=True, type=Path)
    for name in ('test-final', 'sample2-validate', 'final-inner-split', 'train'):
        d = sub.add_parser(name, help='disabled in P2.0')
        d.add_argument('rest', nargs=argparse.REMAINDER)
    return p


def _preamble(args, ctx, needs_auth=True):
    mode = COMMAND_MODE[args.command]
    guard.check_mode_enabled(mode)
    if getattr(args, 'mode', None) != mode:
        raise guard.GuardError('Processing mode missing or not equal to the command; refused.')
    guard.verify_protected(ctx.root, ctx.hashes)
    ctx.code_lock_sha256 = guard.verify_code_lock(ctx.code_lock, ctx.root)
    if needs_auth:
        guard.validate_authorization(args.authorization, mode, ctx.expected['zip_sha256'],
                                     ctx.protocol_sha256, ctx.clearance_sha256, ctx.code_lock_sha256)
    paths = [ctx.root, ctx.out_base] + [getattr(args, a) for a in ('archive',) if getattr(args, a, None)]
    guard.check_not_synced(*paths)
    ctx.confirm(mode)
    if ctx.block_network:
        guard.block_network()
    if ctx.quiet_handlers:
        guard.install_quiet_handlers()
    return mode


def run(args, ctx):
    if args.command in ('test-final', 'sample2-validate', 'final-inner-split', 'train'):
        guard.check_mode_enabled(COMMAND_MODE[args.command])          # always raises
        raise DisabledStageError('Disabled in P2.0.')                  # pragma: no cover
    if args.command == 'status':
        v = guard.verify_protected(ctx.root, ctx.hashes)
        guard.verify_code_lock(ctx.code_lock, ctx.root)
        import p2_qc
        p2_qc.check_registry(Path(ctx.root) / 'private/post_clearance_qc_v0.3.csv')
        locked = (Path(ctx.out_base) / 'allowlist' / 'allowlist_lock_v1.json').is_file()
        return {'status': 'OK', 'protected_files_verified': v['protected_files_verified'],
                'code_lock_verified': True, 'participant_rows_printed': 0, 'real_fit_attempts': 0,
                'allowlist': 'FEATURE_SCOPE_LOCKED' if locked else 'NOT_LOCKED'}
    if args.command == 'ingest-qc':
        _preamble(args, ctx)
        import p2_disclosure as disc
        import p2_qc
        Path(ctx.out_base).mkdir(parents=True, exist_ok=True)
        ledger = disc.ReleaseLedger(Path(ctx.out_base) / 'disclosure_ledger_private.json')
        _, summary = p2_qc.run_ingest_qc(args.archive, ctx.out_base, expected=ctx.expected, schema=ctx.schema,
                                         reader=ctx.reader, tmp_root=ctx.tmp_root, expected_n=ctx.expected_n,
                                         inputs={'authorization': 'validated'}, ledger=ledger)
        return summary
    if args.command == 'qc-diagnose':
        _preamble(args, ctx)
        import p2_diagnose
        import p2_disclosure as disc
        Path(ctx.out_base).mkdir(parents=True, exist_ok=True)
        ledger = disc.ReleaseLedger(Path(ctx.out_base) / 'disclosure_ledger_private.json')
        _, summary = p2_diagnose.run_diagnose(args.archive, ctx.out_base, args.failed_run, expected=ctx.expected,
                                              schema=ctx.schema, reader=ctx.reader, tmp_root=ctx.tmp_root,
                                              expected_n=ctx.expected_n, ledger=ledger)
        return summary
    if args.command == 'split':
        _preamble(args, ctx)
        import p2_split
        _, summary = p2_split.run_split(args.ingest_run, ctx.out_base, args.key_decision, args.allowlist_lock,
                                        ctx.expected_dev, ctx.expected_test)
        return summary
    if args.command == 'propose-allowlist':
        import p2_allowlist as al
        import p2_qc
        guard.verify_protected(ctx.root, ctx.hashes)
        guard.verify_code_lock(ctx.code_lock, ctx.root)
        _, ingest_sha = p2_qc.verify_valid_run(args.ingest_run, 'INGEST_QC')
        guard.validate_key_decision(args.key_decision, ingest_sha)          # stage order: key decision first
        al.propose(Path(ctx.out_base) / 'allowlist', False)               # R1-15: SD_9 excluded
        return {'status': 'OK', 'allowlist': 'PROPOSED_PENDING_SCOPE_APPROVAL',
                'sd9_included': False, 'participant_rows_printed': 0, 'real_fit_attempts': 0}
    if args.command == 'lock-allowlist':
        _preamble(args, ctx, needs_auth=False)
        import p2_allowlist as al
        import p2_qc
        _, ingest_sha = p2_qc.verify_valid_run(args.ingest_run, 'INGEST_QC')
        key = guard.validate_key_decision(args.key_decision, ingest_sha)
        al.lock(args.proposal, args.feature_scope_approval, ingest_sha, key['key_decision_sha256'],
                ctx.code_lock_sha256, Path(ctx.out_base) / 'allowlist')
        return {'status': 'OK', 'allowlist': 'FEATURE_SCOPE_LOCKED', 'participant_rows_printed': 0,
                'real_fit_attempts': 0}
    if args.command == 'materialize-dev':
        _preamble(args, ctx)
        import p2_isolation
        p2_isolation.materialize_dev(args.archive, ctx.out_base, args.ingest_run, args.split_run,
                                     args.allowlist_lock, expected=ctx.expected, schema=ctx.schema,
                                     reader=ctx.reader, tmp_root=ctx.tmp_root, expected_n=ctx.expected_n)
        return {'stage': 'DEV_MATERIALIZE', 'status': 'VALID', 'participant_rows_printed': 0,
                'real_fit_attempts': 0, 'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}
    raise guard.GuardError('Unknown command; refused.')  # pragma: no cover


def main(argv=None, ctx=None):
    ctx = ctx or Ctx()
    out = ctx.out or sys.stdout
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('test-final', 'sample2-validate', 'final-inner-split', 'train', 'qc-diagnose'):
        try:                                   # disabled whatever follows; arguments are not even parsed
            guard.check_mode_enabled(COMMAND_MODE[argv[0]])
        except guard.GuardError as exc:
            guard.safe_print({'status': 'REFUSED', 'reason': guard.safe_reason(exc)}, out)
            return 2
    try:
        args = parser().parse_args(argv)
    except SystemExit as exc:
        guard.safe_print({'status': 'REFUSED', 'reason': 'Invalid or missing arguments; refused.'}, out)
        return 2 if exc.code else 0
    try:
        payload = run(args, ctx)
    except guard.GuardError as exc:
        guard.safe_print({'status': 'REFUSED', 'reason': guard.safe_reason(exc)}, out)
        return 2
    except DisabledStageError as exc:
        guard.safe_print({'status': 'REFUSED', 'reason': guard.safe_reason(exc)}, out)
        return 2
    except SAFE_MESSAGE_TYPES as exc:
        guard.safe_print({'status': 'FAILED', 'reason': guard.safe_reason(exc)}, out)
        return 1
    except Exception as exc:  # noqa: BLE001 - never print a traceback or exception text
        guard.safe_print({'status': 'FAILED', 'reason': type(exc).__name__}, out)
        return 1
    guard.safe_print(payload, out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
