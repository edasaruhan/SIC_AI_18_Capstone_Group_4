"""Fail-closed guards for real-data commands.

- explicit user authorization file + processing mode + interactive confirmation;
- hard-disabled modes (locked test, sample 2, final inner split, model training);
- protected-file integrity (config/p2_protected_hashes.json; reuses preflight.sha256);
- P2 code integrity: config/p2_code_lock.json fixes the hashes of the P2 scripts and config; every
  authorization and feature-scope approval is bound to that lock, and every stage compares the code hashes
  recorded by the previous stage with the running code;
- no network: socket connections are blocked in-process for real-data runs;
- no cloud-synchronised locations;
- safe console output: only schema-validated aggregate JSON, never tracebacks, values or paths.

Nothing in this module reads participant data.
"""
import datetime as _dt
import json
import re
import socket
import sys
import warnings
from pathlib import Path

import p2_config as cfg
from preflight import sha256


class GuardError(RuntimeError):
    """Refusal with a fixed, path-free and value-free message (safe to print)."""


# ---------------------------------------------------------------- authorization
AUTH_TYPE = 'YOUTHSHIELD_REAL_DATA_AUTHORIZATION'
AUTH_STATEMENT = ('I, the project owner, explicitly authorize the listed real-data processing modes for '
                  'YouthShield AI on my local machine under protocol v1.0 and clearance v1.1.')
AUTH_KEYS = {'authorization_type', 'version', 'status', 'authorized_by', 'date', 'modes',
             'protocol_sha256', 'clearance_sha256', 'archive_sha256', 'code_lock_sha256', 'statement'}
# Feature-scope approval: approves the locked allowlist only.
SCOPE_TYPE = 'YOUTHSHIELD_FEATURE_SCOPE_APPROVAL'
SCOPE_KEYS = {'approval_type', 'version', 'status', 'approved_by', 'date', 'allowlist_proposal_sha256',
              'include_conditional_sd9', 'ingest_run_valid_sha256', 'key_decision_sha256', 'code_lock_sha256',
              'statement'}
SCOPE_STATEMENT = ('I, the project owner, approve this exact allowlist proposal as the locked feature scope (P2.2). '
                   'This is not the final D2 acceptance.')


def _read_json(path, what):
    p = Path(path)
    if not p.is_file():
        raise GuardError(f'{what} file not found; real-data command refused.')
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise GuardError(f'{what} file is not valid JSON; refused.') from None


def _check_date(value, what):
    try:
        d = _dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        raise GuardError(f'{what}: date must be YYYY-MM-DD; refused.') from None
    if d > _dt.date.today():
        raise GuardError(f'{what}: date lies in the future; refused.')


def _h(value):
    """Hash fields are compared as lower-case hex (PowerShell Get-FileHash prints upper case)."""
    return value.lower() if isinstance(value, str) else value


def check_mode_enabled(mode):
    """Disabled modes are refused before anything else, whatever the authorization says."""
    if mode in cfg.DISABLED_MODES:
        raise GuardError(f'Mode {mode} is disabled in this code version; refused.')
    if mode not in cfg.REAL_DATA_MODES and mode != cfg.ALLOWLIST_LOCK_MODE:
        raise GuardError('Unknown processing mode; refused.')


def verify_code_lock(lock_path=None, root=None):
    """All files listed in the P2 code lock are byte-identical to it. Returns the lock file's SHA-256."""
    lock_path = Path(lock_path or cfg.CODE_LOCK_FILE)
    root = Path(root or cfg.ROOT)
    if not lock_path.is_file():
        raise GuardError('P2 code lock missing; stop.')
    files = json.loads(lock_path.read_text(encoding='utf-8')).get('files', {})
    if set(files) != set(cfg.CODE_LOCK_FILES):
        raise GuardError('P2 code lock lists unexpected files; stop.')
    bad = sum(1 for rel, h in files.items() if not (root / rel).is_file() or sha256(root / rel) != h)
    if bad:
        raise GuardError(f'{bad} P2 code or config file(s) differ from the code lock; stop.')
    return sha256(lock_path)


def validate_authorization(path, mode, expected_archive_sha256, protocol_sha256=None, clearance_sha256=None,
                           code_lock_sha256=None):
    """Validate a user-written authorization file for one real-data mode. Fail closed on anything odd."""
    check_mode_enabled(mode)
    if mode not in cfg.REAL_DATA_MODES:
        raise GuardError('Mode is not a real-data mode; refused.')
    if Path(path).resolve() == cfg.AUTH_TEMPLATE_FILE.resolve():
        raise GuardError('The template is not an authorization; refused.')
    a = _read_json(path, 'Authorization')
    if not isinstance(a, dict) or set(a) != AUTH_KEYS:
        raise GuardError('Authorization fields differ from the required schema; refused.')
    if a['authorization_type'] != AUTH_TYPE or a['version'] != 1:
        raise GuardError('Authorization type/version not recognised; refused.')
    if a['status'] != 'AUTHORIZED' or a['authorized_by'] != 'project_owner':
        raise GuardError('Authorization status is not AUTHORIZED by the project owner; refused.')
    if a['statement'] != AUTH_STATEMENT:
        raise GuardError('Authorization statement differs from the required text; refused.')
    _check_date(a['date'], 'Authorization')
    modes = a['modes']
    if not isinstance(modes, list) or not all(isinstance(m, str) for m in modes):
        raise GuardError('Authorization modes must be a list of mode names; refused.')
    if any(m in cfg.DISABLED_MODES for m in modes) or not set(modes) <= set(cfg.REAL_DATA_MODES):
        raise GuardError('Authorization lists a disabled or unknown mode; refused.')
    if mode not in modes:
        raise GuardError(f'Mode {mode} is not authorized; refused.')
    protocol_sha256 = protocol_sha256 or cfg.binding_hash('protocol')
    clearance_sha256 = clearance_sha256 or cfg.binding_hash('clearance')
    if _h(a['protocol_sha256']) != protocol_sha256 or _h(a['clearance_sha256']) != clearance_sha256:
        raise GuardError('Authorization is bound to a different protocol/clearance version; refused.')
    if _h(a['archive_sha256']) != expected_archive_sha256:
        raise GuardError('Authorization is bound to a different archive; refused.')
    if _h(a['code_lock_sha256']) != (code_lock_sha256 or verify_code_lock()):
        raise GuardError('Authorization is bound to a different P2 code version; refused.')
    return {'mode': mode, 'authorization_sha256': sha256(path)}


def validate_feature_scope_approval(path, proposal_sha256, ingest_valid_sha256, key_decision_sha256,
                                    code_lock_sha256):
    """Validate the user-written feature-scope approval for locking one exact allowlist proposal."""
    a = _read_json(path, 'Feature-scope approval')
    if not isinstance(a, dict) or set(a) != SCOPE_KEYS:
        raise GuardError('Feature-scope approval fields differ from the required schema; refused.')
    if a['approval_type'] != SCOPE_TYPE or a['version'] != 1 or a['status'] != 'FEATURE_SCOPE_APPROVED' \
            or a['approved_by'] != 'project_owner' or a['statement'] != SCOPE_STATEMENT:
        raise GuardError('Feature-scope approval is not a valid project-owner approval; refused.')
    _check_date(a['date'], 'Feature-scope approval')
    if not isinstance(a['include_conditional_sd9'], bool):
        raise GuardError('Feature-scope approval must state the SD_9 decision explicitly (true/false); refused.')
    if _h(a['allowlist_proposal_sha256']) != proposal_sha256:
        raise GuardError('Feature-scope approval refers to a different allowlist proposal; refused.')
    if _h(a['ingest_run_valid_sha256']) != ingest_valid_sha256:
        raise GuardError('Feature-scope approval refers to a different QC run; refused.')
    if _h(a['key_decision_sha256']) != key_decision_sha256:
        raise GuardError('Feature-scope approval refers to a different key decision; refused.')
    if _h(a['code_lock_sha256']) != code_lock_sha256:
        raise GuardError('Feature-scope approval is bound to a different P2 code version; refused.')
    return {'include_conditional_sd9': a['include_conditional_sd9'], 'scope_approval_sha256': sha256(path)}


KEY_TYPE = 'YOUTHSHIELD_LOCAL_KEY_DECISION'
KEY_KEYS = {'decision_type', 'version', 'status', 'approved_by', 'date', 'key', 'ingest_run_valid_sha256', 'statement'}
KEY_STATEMENT = ('I, the project owner, approve this field as the local participant key for private manifests only; '
                 'it is never a model input or an external output.')


def validate_key_decision(path, ingest_valid_sha256):
    """The user's decision on the local key after reviewing the key-candidate report. No fallback key."""
    a = _read_json(path, 'Key decision')
    if not isinstance(a, dict) or set(a) != KEY_KEYS:
        raise GuardError('Key decision fields differ from the required schema; refused.')
    if a['decision_type'] != KEY_TYPE or a['version'] != 1 or a['status'] != 'KEY_APPROVED' \
            or a['approved_by'] != 'project_owner' or a['statement'] != KEY_STATEMENT:
        raise GuardError('Key decision is not a valid project-owner approval; refused.')
    _check_date(a['date'], 'Key decision')
    if a['key'] != cfg.KEY_CANDIDATE:
        raise GuardError('Only the reviewed key candidate is supported; another key needs an audited revision.')
    if _h(a['ingest_run_valid_sha256']) != ingest_valid_sha256:
        raise GuardError('Key decision refers to a different QC run; refused.')
    return {'key': a['key'], 'key_decision_sha256': sha256(path)}


def interactive_confirm(mode, stdin=None, prompt_out=None):
    """Require a typed confirmation on an interactive terminal (non-interactive shells fail closed)."""
    stdin = stdin or sys.stdin
    prompt_out = prompt_out or sys.stderr
    if stdin is None or not stdin.isatty():
        raise GuardError('Real-data commands need an interactive local terminal; refused.')
    phrase = f'I AUTHORIZE {mode}'
    prompt_out.write(f'Type exactly "{phrase}" to continue: ')
    prompt_out.flush()
    if stdin.readline().strip() != phrase:
        raise GuardError('Confirmation phrase not given; refused.')
    return True


# ---------------------------------------------------------------- environment guards
class NetworkBlockedError(RuntimeError):
    pass


def _blocked(*_a, **_k):
    raise NetworkBlockedError('Network access is blocked during real-data processing.')


_ORIGINAL = {}


def block_network():
    """Block outgoing socket connections and name resolution in this process (defence in depth)."""
    if _ORIGINAL:
        return
    _ORIGINAL.update(connect=socket.socket.connect, connect_ex=socket.socket.connect_ex,
                     create_connection=socket.create_connection, getaddrinfo=socket.getaddrinfo)
    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked


def restore_network():
    """Only used by tests."""
    if not _ORIGINAL:
        return
    socket.socket.connect = _ORIGINAL['connect']
    socket.socket.connect_ex = _ORIGINAL['connect_ex']
    socket.create_connection = _ORIGINAL['create_connection']
    socket.getaddrinfo = _ORIGINAL['getaddrinfo']
    _ORIGINAL.clear()


def check_not_synced(*paths):
    for p in paths:
        parts = [s.lower() for s in Path(p).resolve().parts]
        if any(m in part for part in parts for m in cfg.SYNC_MARKERS):
            raise GuardError('A path lies in a cloud-synchronised folder; real-data command refused.')


def verify_protected(root=cfg.ROOT, hashes=None):
    """Every protected file exists and is byte-identical to config/p2_protected_hashes.json."""
    hashes = hashes if hashes is not None else cfg.load_protected_hashes()
    bad = 0
    for rel, h in hashes.items():
        p = (Path(root) / rel)
        if not p.is_file() or sha256(p) != h:
            bad += 1
    if bad:
        raise GuardError(f'{bad} protected file(s) missing or changed; stop.')
    return {'protected_files_verified': len(hashes)}


# ---------------------------------------------------------------- safe console output
STATUS_ENUM = {'PASS', 'FAIL', 'WARN', 'OK', 'FAILED', 'REFUSED', 'NOT_RUN', 'DEFERRED_ASSIGNMENT5', 'VALID',
               'INVALID', 'MATCH', 'MISMATCH', 'USER_DECISION_REQUIRED', 'MANUAL_DISCLOSURE_REVIEW_REQUIRED',
               'LOCAL_PRIVATE_ONLY', 'CANDIDATE_PASSED_CHECKS', 'CANDIDATE_FAILED_CHECKS', 'LOCKED', 'NOT_LOCKED',
               'PROPOSED_PENDING_SCOPE_APPROVAL', 'FEATURE_SCOPE_LOCKED', 'DIAGNOSTIC'}
_CHECK_ID = re.compile(r'^(QC-[0-9]{2}S?|QC-W[1-6]|ISO-[A-Z0-9-]{2,20})$')
_MODE = re.compile(r'^[A-Z_]{3,30}$')
_DISCLOSED = re.compile(r'^(<10|SUPPRESSED|[1-9][0-9]{1,5})$')
DESIGN_CONSTANTS = {cfg.EXPECTED_MAIN_ELIGIBLE, cfg.EXPECTED_SAMPLE2_ELIGIBLE, cfg.EXPECTED_DEV, cfg.EXPECTED_TEST,
                    cfg.EXPECTED_ROWS, cfg.EXPECTED_COLUMNS, cfg.OUTER_SPLITS, cfg.OUTER_REPEATS, cfg.INNER_SPLITS,
                    cfg.OUTER_SPLITS * cfg.OUTER_REPEATS, 0, 1, 14, 76, 96, 106, 8, 89, 114, 26, 53, 54,
                    17, 81, 101, 111, 29, 41, 59}
# key -> kind; anything else is refused
SAFE_SCHEMA = {
    'status': 'status', 'stage': 'mode', 'mode': 'mode', 'reason': 'fixed_text', 'share_status': 'status',
    'checks': 'check_list', 'check_id': 'check_id', 'severity': 'mode', 'check_status': 'status',
    'disclosed_count': 'disclosed', 'failed_checks': 'check_id_list', 'warning_checks': 'check_id_list',
    'deferred_checks': 'check_id_list', 'participant_rows_printed': 'design', 'real_fit_attempts': 'design',
    'expected': 'design', 'match': 'bool', 'eligible_count': 'match_obj', 'dev_count': 'match_obj',
    'test_count': 'match_obj', 'key_candidate': 'status', 'key_checks': 'bool_map', 'split_checks': 'bool_map',
    'isolation_checks': 'bool_map', 'manifest_hash_recorded': 'bool', 'run_marker': 'status',
    'protected_files_verified': 'design', 'code_lock_verified': 'bool', 'network_blocked': 'bool', 'columns_loaded': 'design',
    'outer_splits': 'design', 'inner_splits_per_outer': 'design', 'allowlist': 'status', 'model_input_counts': 'design_map',
    'sd9_included': 'bool', 'output_policy': 'fixed_text',
    'reproduced': 'bool_map', 'diagnostics': 'diag_list',
}
_TABLE_ID = re.compile(r'^T(09[A-E]_(OFF|ON)|10[AB]_(OFF|ON)|12[AB]_[A-Z0-9_]{2,20}|15[ABC]_SD9)$')
_CELL = re.compile(r'^[A-Z][A-Z0-9_]{1,40}$')
_RANGE = {'10-49', '50-99', '100-249', '250-499', 'SUPPRESSED'}
_FIXED_TEXT = re.compile(r'^[A-Za-z0-9 ,.;:()/_=<>\-]{0,240}$')
_BOOL_KEY = re.compile(r'^[a-z0-9_]{2,60}$')


def _fail():
    raise GuardError('Console payload failed the safe-output schema; nothing printed.')


def validate_safe_payload(obj, kind='root'):
    """Recursively check that a console payload only holds schema-approved aggregate content."""
    if kind == 'root':
        if not isinstance(obj, dict):
            _fail()
        for k, v in obj.items():
            if k not in SAFE_SCHEMA:
                _fail()
            validate_safe_payload(v, SAFE_SCHEMA[k])
        return True
    if kind == 'status':
        ok = obj in STATUS_ENUM
    elif kind == 'mode':
        ok = isinstance(obj, str) and bool(_MODE.match(obj))
    elif kind == 'fixed_text':
        ok = isinstance(obj, str) and bool(_FIXED_TEXT.match(obj)) and not re.search(r'\d{4,}', obj) \
            and ':\\' not in obj and '/' not in obj[:3]
    elif kind == 'check_id':
        ok = isinstance(obj, str) and bool(_CHECK_ID.match(obj))
    elif kind == 'check_id_list':
        ok = isinstance(obj, list) and all(isinstance(x, str) and _CHECK_ID.match(x) for x in obj)
    elif kind == 'design':
        ok = isinstance(obj, int) and not isinstance(obj, bool) and obj in DESIGN_CONSTANTS
    elif kind == 'design_map':
        ok = isinstance(obj, dict) and all(isinstance(k, str) and _MODE.match(k.upper()) for k in obj) and \
            all(isinstance(v, int) and v in DESIGN_CONSTANTS for v in obj.values())
    elif kind == 'bool':
        ok = isinstance(obj, bool)
    elif kind == 'bool_map':
        ok = isinstance(obj, dict) and all(isinstance(k, str) and _BOOL_KEY.match(k) and isinstance(v, bool)
                                           for k, v in obj.items())
    elif kind == 'disclosed':
        ok = isinstance(obj, str) and bool(_DISCLOSED.match(obj)) and \
            (not obj.isdigit() or int(obj) >= cfg.MIN_CELL)
    elif kind == 'match_obj':
        ok = isinstance(obj, dict) and set(obj) <= {'expected', 'match'} and \
            all(validate_safe_payload({k: v}) for k, v in obj.items())
    elif kind == 'diag_list':
        ok = isinstance(obj, list) and all(
            isinstance(t, dict) and set(t) == {'table', 'population', 'cells'} and isinstance(t['table'], str)
            and bool(_TABLE_ID.match(t['table'])) and t['population'] in _RANGE and isinstance(t['cells'], list)
            and all(isinstance(c, dict) and set(c) == {'cell', 'range'} and isinstance(c['cell'], str)
                    and bool(_CELL.match(c['cell'])) and c['range'] in _RANGE for c in t['cells'])
            for t in obj)
    elif kind == 'check_list':
        ok = isinstance(obj, list) and all(isinstance(x, dict) and set(x) <= {'check_id', 'severity', 'check_status',
                                                                           'disclosed_count'} for x in obj)
        if ok:
            for x in obj:
                validate_safe_payload(x)
    else:
        ok = False
    if not ok:
        _fail()
    return True


def safe_print(payload, out=None):
    """Print one JSON line after schema validation; otherwise print a fixed refusal line."""
    out = out or sys.stdout
    try:
        validate_safe_payload(payload)
        text = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    except GuardError as exc:
        text = json.dumps({'status': 'FAILED', 'reason': str(exc)}, ensure_ascii=True)
    out.write(text + '\n')
    out.flush()


def safe_reason(exc):
    """Fixed messages for our own error types; anything else is reduced to its type name."""
    from preflight import IntegrityError
    own = (GuardError, IntegrityError)
    try:
        import p2_errors
        own = own + p2_errors.SAFE_MESSAGE_TYPES
    except ImportError:  # pragma: no cover
        pass
    if isinstance(exc, own):
        msg = str(exc)
        if _FIXED_TEXT.match(msg) and not re.search(r'\d{4,}', msg):
            return msg
        return type(exc).__name__
    return type(exc).__name__


def install_quiet_handlers():
    """No tracebacks and no warning texts on the console during real-data runs (they may hold values)."""
    def hook(exc_type, exc, tb):  # noqa: ARG001
        sys.stderr.write(json.dumps({'status': 'FAILED', 'reason': exc_type.__name__}) + '\n')

    def show(message, category, *_a, **_k):  # noqa: ARG001
        sys.stderr.write(json.dumps({'warning': category.__name__}) + '\n')

    sys.excepthook = hook
    warnings.showwarning = show
