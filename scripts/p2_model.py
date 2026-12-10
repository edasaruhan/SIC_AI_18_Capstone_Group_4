"""DEV_MODEL_EXPLORATION: nested-CV model exploration on the verified DEV partition (G2, extension).

Protocol v1.0 sections 3-7.

Extension, not a base change: no file under the base code lock is modified. This module, p2_model_eval.py,
p2_model_xai.py and the G1 environment record are fixed by config/p2_model_lock_v2.json, which names the base lock
it extends. Every real command verifies the protected files, the base lock, the model lock and the environment
against the G1 record before anything else.

Fit side (this file): fixed grid and preference order (protocol 3), family pipelines (protocol 5), serial nested
loop with a fresh clone for every fit, inner loss = sum of inner validation individual deviances / N_outer_train,
tie tolerance 1e-12 then preference order, shared Dummy once per outer split. The individual deviance and the
inner selection live here, so any change that could affect selection or training changes this file.

Budget: every real fit attempt is written to a private append-only ledger (flush + fsync) before the fit
call; failed and interrupted attempts stay counted; caps 930 (assignment 4) and 956 (total) are enforced in code;
no extension, no automatic retry, no partial resume, no ledger reset. One run lock per ledger folder; the runner
checks before every attempt that the lock still belongs to it. Authorizations are single use.

G1-B01: HGB pipelines use EmptyTrainingColumnToZero on the
non-nominal columns: columns without any valid value in the fit's training data become 0 in training and
evaluation transforms; partially missing columns keep native NaN; no column is dropped or reordered.

Failure policy: any exception, ConvergenceWarning, non-finite or non-positive prediction, non-finite loss stops
the whole run (RUN_INVALID). RUN_VALID is written last; a folder without it is never usable (abrupt stop).
Console output: process facts only; all metrics, selections, warnings and private hashes stay private.

Remediation v2: validated ledger records and no append next to an incomplete record; project .venv check and a
one-thread section around every computation; evaluation bound to the whole fit-time model lock; real permutation
disabled in this version; no private artefact read before the interactive confirmation; unknown nominal
categories counted in the private attempt log; non-finite aggregate scores stop; console failure reasons limited
to fixed categories.
"""
import os
import sys

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'NUMEXPR_NUM_THREADS')
NUMERIC_PRELOADED = any(m in sys.modules for m in ('numpy', 'scipy', 'sklearn', 'pandas'))
for _v in THREAD_VARS:                      # before any numerical import (protocol 3/7, G1)
    os.environ[_v] = '1'

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import xlogy  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import PoissonRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

import p2_allowlist as al  # noqa: E402
import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_isolation as iso  # noqa: E402
import p2_split as sp  # noqa: E402
import semantic_transforms as st  # noqa: E402
from p2_errors import P2Error, SAFE_MESSAGE_TYPES  # noqa: E402
from p2_qc import _now, canonical_hash, finalize_valid, mark_invalid, new_run_dir, verify_valid_run, \
    write_csv, write_json  # noqa: E402
from preflight import sha256  # noqa: E402

# ---------------------------------------------------------------- fixed design (protocol 2-4)
MODE = 'DEV_MODEL_EXPLORATION'
EVAL_MODE = 'DEV_MODEL_EVALUATE'
PERM_MODE = 'DEV_MODEL_PERMUTATION'
STAGE = 'ASSIGNMENT4'
# v2 after the G2 remediation. The v1 lock (config/p2_model_lock.json, de6cfa1c...) is kept unchanged
# as a historical record and is no longer valid for any run.
MODEL_LOCK_FILE = cfg.CONFIG / 'p2_model_lock_v2.json'
MODEL_LOCK_V1 = ('config/p2_model_lock.json', 'de6cfa1cfd666993c2425a0d581f7ab87bc8797da8d857ebbcf313b94d7a3ca2')
FIT_FILE = 'scripts/p2_model.py'
EVAL_FILE = 'scripts/p2_model_eval.py'
XAI_FILE = 'scripts/p2_model_xai.py'
G1_RECORD = 'config/g1_env_record.json'
MODEL_LOCK_FILES = (FIT_FILE, EVAL_FILE, XAI_FILE, G1_RECORD)
G1_RECORD_TYPE = 'YOUTHSHIELD_G1_ENVIRONMENT_RECORD'

BUDGET_ASSIGNMENT4 = 930
BUDGET_ASSIGNMENT5 = 26
BUDGET_TOTAL = 956
STAGE_CAPS = {'ASSIGNMENT4': BUDGET_ASSIGNMENT4, 'ASSIGNMENT5': BUDGET_ASSIGNMENT5}
TIE_TOL = 1e-12
SEED_HGB = 20261500
SEED_BOOTSTRAP_DEV = 20261600
SEED_PERM_BASE = 20261700
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 10
SYNTH_SEED = 7                      # synthetic smoke data only; not a protocol seed

POISSON_FIXED = {'solver': 'lbfgs', 'max_iter': 2000, 'tol': 1e-6}
POISSON_GRID = (('P_ALPHA_10', 10.0), ('P_ALPHA_1', 1.0), ('P_ALPHA_0.1', 0.1), ('P_ALPHA_0.01', 0.01))
HGB_FIXED = {'loss': 'poisson', 'learning_rate': 0.05, 'max_iter': 100, 'early_stopping': False,
             'random_state': SEED_HGB, 'categorical_features': None}
HGB_GRID = (('H1', {'max_leaf_nodes': 7, 'max_depth': 3, 'min_samples_leaf': 20, 'l2_regularization': 1.0}),
            ('H3', {'max_leaf_nodes': 15, 'max_depth': 4, 'min_samples_leaf': 30, 'l2_regularization': 5.0}),
            ('H2', {'max_leaf_nodes': 15, 'max_depth': 4, 'min_samples_leaf': 20, 'l2_regularization': 1.0}))
FAMILIES = ('Poisson', 'HGB')
BLOCKS = st.BLOCK_ORDER
PAIRS = tuple(f'{b}_{f}' for b in BLOCKS for f in FAMILIES)
PRED_COLUMNS = ('Dummy',) + PAIRS
NUMERIC_KINDS = ('continuous', 'count', 'ordinal')
TARGET_MAX = 7

OOF_FILE = 'oof_predictions_private.csv'
TRAIN_LOSS_FILE = 'train_loss_private.csv'
INNER_FILE = 'inner_losses_private.csv'
SELECTION_FILE = 'selection_private.csv'
ATTEMPTS_FILE = 'fit_attempts_private.json'
MODEL_MANIFEST = 'model_manifest_private.json'
META_FILE = 'run_meta_private.json'
MODELS_DIR = 'models'
LEDGER_DIR = 'model_budget'
LEDGER_NAME = 'fit_budget_ledger_private.jsonl'
RUN_LOCK_NAME = 'MODEL_RUN_LOCK.json'


class ModelError(P2Error):
    """Stop. `category` is the only failure information that reaches the console."""

    def __init__(self, message, category=None):
        super().__init__(message)
        self.category = category        # None: the console category follows the phase in which it was raised


# Fixed console failure categories. Details stay in private records only.
REASON_CATEGORIES = frozenset({
    'INVALID_ARGUMENTS', 'INTEGRITY_CHECK_FAILED', 'ENVIRONMENT_CHECK_FAILED', 'AUTHORIZATION_REFUSED',
    'AUTHORIZATION_ALREADY_USED', 'CONFIRMATION_REFUSED', 'COMMAND_DISABLED', 'INPUT_VERIFICATION_FAILED',
    'RUN_LOCK_HELD', 'RUN_LOCK_LOST', 'BUDGET_LEDGER_REVIEW_REQUIRED', 'PREFIT_CHECK_FAILED', 'BUDGET_EXHAUSTED',
    'RUN_FAILED', 'INTERNAL_ERROR'})
REAL_PERMUTATION_ENABLED = False    # real permutation is assignment-5 work, disabled in this version


def require_finite(value, what='value'):
    """Aggregate scores that must be defined are never silently non-finite."""
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ModelError(f'Non-finite {what}; stop.')
    return value


PHASE_CATEGORY = {'arguments': 'INVALID_ARGUMENTS', 'integrity': 'INTEGRITY_CHECK_FAILED',
                  'environment': 'ENVIRONMENT_CHECK_FAILED', 'authorization': 'AUTHORIZATION_REFUSED',
                  'confirmation': 'CONFIRMATION_REFUSED', 'inputs': 'INPUT_VERIFICATION_FAILED', 'run': 'RUN_FAILED'}


def console_category(exc, phase):
    """The only failure information printed: a fixed category."""
    cat = getattr(exc, 'category', None)
    return cat if cat in REASON_CATEGORIES else PHASE_CATEGORY.get(phase, 'INTERNAL_ERROR')


def private_reason(exc, phase='run'):
    """Failure detail for private run records only (RUN_INVALID)."""
    detail = guard.safe_reason(exc) if isinstance(exc, SAFE_MESSAGE_TYPES + (guard.GuardError,)) else type(exc).__name__
    return f'{console_category(exc, phase)}: {type(exc).__name__}: {detail}'


def grid(family):
    return {'Poisson': POISSON_GRID, 'HGB': HGB_GRID}[family]


def candidate_order(family):
    return [c for c, _ in grid(family)]


# ---------------------------------------------------------------- loss and selection (fit side)
def validate_predictions(mu):
    mu = np.asarray(mu, dtype=float)
    if mu.ndim != 1 or mu.size == 0 or not np.all(np.isfinite(mu)) or not np.all(mu > 0):
        raise ModelError('Invalid prediction (non-finite or not strictly positive); stop.')
    return mu


def individual_deviance(y, mu):
    """Protocol 4: d(y, mu) = 2[y log(y/mu) - y + mu]; y = 0 gives 2 mu. No epsilon, no clipping."""
    mu = validate_predictions(mu)
    y = np.asarray(y, dtype=float)
    if y.shape != mu.shape:
        raise ModelError('Target and prediction lengths differ; stop.')
    d = 2.0 * (xlogy(y, y / mu) - y + mu)
    if not np.all(np.isfinite(d)):
        raise ModelError('Non-finite loss; stop.')
    return d


def select_candidate(losses, order):
    """Minimum inner loss; ties within TIE_TOL resolved by the predefined preference order."""
    if set(losses) != set(order) or not all(np.isfinite(losses[c]) for c in order):
        raise ModelError('Inner losses incomplete or non-finite; stop.')
    vals = [losses[c] for c in order]
    best = min(vals)
    return next(c for c in order if losses[c] <= best + TIE_TOL)


def job_plan(n_outer):
    """Every planned real fit attempt, in execution order (protocol 3 pseudo code)."""
    jobs = []
    for j in range(n_outer):
        jobs.append(('DUMMY', j, 'ALL', 'Dummy', 'D0', None))
        for b in BLOCKS:
            for f in FAMILIES:
                for c in candidate_order(f):
                    jobs += [('INNER', j, b, f, c, k) for k in range(cfg.INNER_SPLITS)]
                jobs.append(('OUTER', j, b, f, None, None))
    return jobs


# ---------------------------------------------------------------- columns and pipelines (protocol 5)
def column_kinds():
    return {d['column']: d['kind'] for d in st.derived_columns()}


def block_columns(block):
    return list(al.block_inputs(block, False))


def split_kinds(cols, kinds=None):
    kinds = kinds or column_kinds()
    if any(kinds.get(c) not in NUMERIC_KINDS + ('binary_nan', 'binary', 'indicator', 'nominal') for c in cols):
        raise ModelError('Column of unknown kind; stop.')
    pick = lambda ks: [c for c in cols if kinds[c] in ks]  # noqa: E731
    return pick(NUMERIC_KINDS), pick(('binary_nan',)), pick(('binary', 'indicator')), pick(('nominal',))


class EmptyTrainingColumnToZero(TransformerMixin, BaseEstimator):
    """G1-B01: columns without any valid value in the training data of this fit become 0 (mask learned in fit
    only, applied in every transform). Other columns, including partially missing ones, pass unchanged with
    native NaN. Shape and column order never change."""

    def fit(self, X, y=None):  # noqa: ARG002
        A = np.asarray(X, dtype=float)
        if A.ndim != 2:
            raise ModelError('Two-dimensional input expected; stop.')
        self.empty_mask_ = np.all(np.isnan(A), axis=0)
        self.n_features_in_ = A.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, 'empty_mask_')
        A = np.array(X, dtype=float, copy=True)
        if A.ndim != 2 or A.shape[1] != self.n_features_in_:
            raise ModelError('Column count differs from the fitted data; stop.')
        A[:, self.empty_mask_] = 0.0
        return A

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f'x{i}' for i in range(self.n_features_in_)], dtype=object)


def _ohe():
    return OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=False)


def build_pipeline(family, candidate, cols, kinds=None):
    kinds = kinds or column_kinds()
    num, bnan, pas, nom = split_kinds(cols, kinds)
    parts = []
    if family == 'Poisson':
        if num:
            parts.append(('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                                           ('scale', StandardScaler())]), num))
        if bnan:
            parts.append(('bnan', SimpleImputer(strategy='median', keep_empty_features=True), bnan))
        if pas:
            parts.append(('pass', 'passthrough', pas))
        model = PoissonRegressor(alpha=dict(POISSON_GRID)[candidate], **POISSON_FIXED)
    elif family == 'HGB':
        nonnom = [c for c in cols if kinds[c] != 'nominal']          # block order kept
        if nonnom:
            parts.append(('num', EmptyTrainingColumnToZero(), nonnom))
        model = HistGradientBoostingRegressor(**HGB_FIXED, **dict(HGB_GRID)[candidate])
    else:
        raise ModelError('Unknown model family; stop.')
    if nom:
        parts.append(('nom', _ohe(), nom))
    pre = ColumnTransformer(parts, remainder='drop', sparse_threshold=0.0)
    return Pipeline([('pre', pre), ('model', model)])


class _Watch:
    """ConvergenceWarning is an error; every other warning is recorded by category (private log)."""

    def __enter__(self):
        self._cm = warnings.catch_warnings(record=True)
        self.records = self._cm.__enter__()
        warnings.simplefilter('always')
        warnings.simplefilter('error', ConvergenceWarning)
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        return False

    def categories(self):
        return sorted({w.category.__name__ for w in self.records})


# ---------------------------------------------------------------- budget ledger and run lock
class BudgetLedger:
    """Private append-only ledger. FIT_ATTEMPT lines are written (flush + fsync) before each fit call.
    A trailing torn line (process killed while writing) is counted as one consumed attempt; damage
    elsewhere stops everything for owner review. Nothing here ever deletes or rewrites ledger lines."""

    def __init__(self, folder, caps=None, cap_total=BUDGET_TOTAL):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / LEDGER_NAME
        self.lock = self.dir / RUN_LOCK_NAME
        self.caps, self.cap_total = dict(caps or STAGE_CAPS), cap_total
        self._run = None
        self._n_stage = self._n_total = None

    _HEX64 = re.compile(r'^[0-9a-f]{64}$')

    def _valid_entry(self, e):
        """Every line is a known record type with its mandatory fields and a known stage."""
        if not isinstance(e, dict):
            return False
        if e.get('type') == 'FIT_ATTEMPT':
            return (e.get('stage') in self.caps and isinstance(e.get('run_id'), str) and e['run_id'] != ''
                    and type(e.get('seq')) is int and e['seq'] >= 1 and isinstance(e.get('utc'), str))
        if e.get('type') == 'AUTHORIZATION_USED':
            return (isinstance(e.get('authorization_sha256'), str) and bool(self._HEX64.match(e['authorization_sha256']))
                    and e.get('mode') in (MODE, EVAL_MODE, PERM_MODE) and isinstance(e.get('run_id'), str))
        return False

    def tail_complete(self):
        """True when the ledger is empty or ends with a newline (no incomplete last record)."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return True
        with open(self.path, 'rb') as fh:
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) == b'\n'

    def _entries(self):
        """Parsed records. An incomplete last line (process killed while writing, or a complete record without its
        newline) counts as one consumed attempt in every stage (never fewer); any other damage stops."""
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding='utf-8')
        lines = text.split('\n')
        out = []
        for i, line in enumerate(lines):
            last = i == len(lines) - 1
            if line == '' and last:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                e = None
            if last:                                         # no newline after it: incomplete by definition
                if e is not None and not self._valid_entry(e):
                    raise ModelError('Budget ledger is damaged; stop (owner review needed).',
                                     'BUDGET_LEDGER_REVIEW_REQUIRED')
                out.append({'type': 'FIT_ATTEMPT', 'stage': 'UNKNOWN_INCOMPLETE_LINE'}
                           if e is None or e.get('type') != 'FIT_ATTEMPT' else dict(e, incomplete_line=True))
                if e is not None and e.get('type') == 'AUTHORIZATION_USED':
                    out.append(e)
                continue
            if e is None or not self._valid_entry(e):
                raise ModelError('Budget ledger is damaged; stop (owner review needed).', 'BUDGET_LEDGER_REVIEW_REQUIRED')
            out.append(e)
        return out

    def consumed(self, stage=None):
        e = [x for x in self._entries() if x.get('type') == 'FIT_ATTEMPT']
        if stage is None:
            return len(e)
        return sum(1 for x in e if x.get('stage') in (stage, 'UNKNOWN_INCOMPLETE_LINE'))

    def remaining(self, stage=STAGE):
        if stage not in self.caps:
            raise ModelError('Unknown budget stage; stop.')
        return max(0, min(self.caps[stage] - self.consumed(stage), self.cap_total - self.consumed()))

    def authorization_used(self, auth_sha):
        return any(x.get('type') == 'AUTHORIZATION_USED' and x.get('authorization_sha256') == auth_sha
                   for x in self._entries())

    def acquire(self, run_id):
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ModelError('Another model run holds the run lock, or a stale lock remains; the owner must '
                             'verify that no run is active and remove it; stop.', 'RUN_LOCK_HELD') from None
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'run_id': run_id, 'created_utc': _now()}))
            fh.flush()
            os.fsync(fh.fileno())
        self._run = run_id
        try:
            if not self.tail_complete():                 # never append next to an incomplete record
                raise ModelError('Budget ledger ends with an incomplete record; it is left unchanged; owner review '
                                 'needed; stop.', 'BUDGET_LEDGER_REVIEW_REQUIRED')
            self._n_stage = {s: self.consumed(s) for s in self.caps}
            self._n_total = self.consumed()
        except BaseException:
            self.release()
            raise

    def owns(self):
        try:
            return self._run is not None and json.loads(self.lock.read_text(encoding='utf-8')).get('run_id') == self._run
        except (OSError, ValueError):
            return False

    def release(self):
        if self.owns():
            self.lock.unlink()
        self._run = None

    def _append(self, obj):
        if not self.owns():
            raise ModelError('Run lock is no longer held by this run; stop.', 'RUN_LOCK_LOST')
        if not self.tail_complete():
            raise ModelError('Budget ledger ends with an incomplete record; stop.', 'BUDGET_LEDGER_REVIEW_REQUIRED')
        if not self._valid_entry(json.loads(json.dumps(obj, default=str))):
            raise ModelError('Ledger record is incomplete; stop.', 'INTERNAL_ERROR')
        with open(self.path, 'a', encoding='utf-8', newline='\n') as fh:
            fh.write(json.dumps(obj, sort_keys=True, default=str) + '\n')
            fh.flush()
            os.fsync(fh.fileno())

    def mark_authorization(self, auth_sha, mode):
        if self.authorization_used(auth_sha):
            err = guard.GuardError('This authorization was already used; a new authorization is needed; refused.')
            err.category = 'AUTHORIZATION_ALREADY_USED'
            raise err
        self._append({'type': 'AUTHORIZATION_USED', 'authorization_sha256': guard._h(auth_sha), 'mode': mode,
                      'run_id': self._run, 'utc': _now()})

    def record_attempt(self, stage, info):
        if stage not in self.caps:
            raise ModelError('Unknown budget stage; stop.')
        if self._n_stage[stage] + 1 > self.caps[stage] or self._n_total + 1 > self.cap_total:
            raise ModelError('Fit budget exhausted; stop (no extension mechanism exists).', 'BUDGET_EXHAUSTED')
        self._append(dict(info, type='FIT_ATTEMPT', stage=stage, run_id=self._run, utc=_now()))
        self._n_stage[stage] += 1
        self._n_total += 1


# ---------------------------------------------------------------- environment (G1 binding)
def installed_freeze():
    import importlib.metadata as md
    out = set()
    for d in md.distributions():
        name = (d.metadata['Name'] or '').strip().lower().replace('_', '-')
        if name and name not in ('pip', 'setuptools', 'wheel', 'distribute'):
            out.add(f'{name}=={d.version}')
    return sorted(out)


def thread_pools_single():
    with threadpool_limits(limits=1):
        pools = threadpool_info()
    return bool(pools) and all(p.get('num_threads') == 1 for p in pools)


def _current_pools_single():
    pools = threadpool_info()
    return bool(pools) and all(p.get('num_threads') == 1 for p in pools)


class single_thread:
    """One-thread limit held for a whole computation and verified when it starts and when it ends."""

    def __enter__(self):
        self._cm = threadpool_limits(limits=1)
        self._cm.__enter__()
        if not _current_pools_single():
            self._cm.__exit__(None, None, None)
            raise ModelError('Thread pools are not limited to one thread; stop.', 'ENVIRONMENT_CHECK_FAILED')
        return self

    def __exit__(self, exc_type, exc, tb):
        ok = _current_pools_single()
        self._cm.__exit__(exc_type, exc, tb)
        if exc_type is None and not ok:
            raise ModelError('Thread limit was not kept during the computation; stop.', 'ENVIRONMENT_CHECK_FAILED')
        return False


def interpreter_is_project_venv(root=None):
    root = Path(root or cfg.ROOT)
    return sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == (root / '.venv').resolve()


def verify_environment(g1_path=None, require_clean=True, root=None):
    g1_path = Path(g1_path or cfg.ROOT / G1_RECORD)
    rec = json.loads(g1_path.read_text(encoding='utf-8'))
    checks = {
        'interpreter_is_project_venv': interpreter_is_project_venv(root),
        'g1_record_pass': rec.get('record_type') == G1_RECORD_TYPE and rec.get('status') == 'PASS',
        'python_version': platform.python_version() == rec['python']['version'],
        'freeze_equals_g1': installed_freeze() == rec['freeze'],
        'thread_env_one': all(os.environ.get(v) == '1' for v in THREAD_VARS),
        'thread_env_before_numeric_import': (not NUMERIC_PRELOADED) or not require_clean,
        'thread_pools_one': thread_pools_single(),
    }
    if not all(checks.values()):
        raise ModelError('Environment differs from the G1 record; stop.', 'ENVIRONMENT_CHECK_FAILED')
    return sha256(g1_path)


# ---------------------------------------------------------------- locks and authorizations
def current_model_file_hashes(root=None):
    root = Path(root or cfg.ROOT)
    return {f: sha256(root / f) for f in MODEL_LOCK_FILES}


def verify_model_lock(base_lock_sha256=None, lock_path=None, root=None):
    root = Path(root or cfg.ROOT)
    lock_path = Path(lock_path or MODEL_LOCK_FILE)
    base = base_lock_sha256 or guard.verify_code_lock(root=root)
    bad = 'INTEGRITY_CHECK_FAILED'
    if not lock_path.is_file():
        raise ModelError('Model extension lock missing; stop.', bad)
    rec = json.loads(lock_path.read_text(encoding='utf-8'))
    if rec.get('extends_base_code_lock_sha256') != base:
        raise ModelError('Model extension was built on a different base code lock; stop.', bad)
    files = rec.get('files', {})
    if set(files) != set(MODEL_LOCK_FILES):
        raise ModelError('Model extension lock lists unexpected files; stop.', bad)
    if any(not (root / f).is_file() or sha256(root / f) != h for f, h in files.items()):
        raise ModelError('A model extension file differs from its lock; stop.', bad)
    return sha256(lock_path)


COMMON_AUTH_KEYS = ('authorization_type', 'version', 'status', 'authorized_by', 'date', 'mode', 'protocol_sha256',
                    'clearance_sha256', 'code_lock_sha256', 'model_lock_sha256', 'g1_record_sha256', 'statement')
# Fields that bind private run artefacts; they are compared only after the interactive confirmation.
RUN_BINDING_KEYS = ('dev_run_valid_sha256', 'split_run_valid_sha256', 'ingest_run_valid_sha256', 'allowlist_lock_sha256',
                    'exploration_run_valid_sha256', 'eval_revision_sha256')
# DEV_MODEL_PERMUTATION has no authorization type in this version: real permutation is assignment-5 work
# (scripts/p2_final.py, bound to the final selection record).
AUTH_SPECS = {
    MODE: {'type': 'YOUTHSHIELD_DEV_MODEL_EXPLORATION_AUTHORIZATION',
           'template': 'dev_model_exploration_authorization.TEMPLATE.json',
           'extra': ('dev_run_valid_sha256', 'split_run_valid_sha256', 'ingest_run_valid_sha256',
                     'allowlist_lock_sha256', 'max_real_fit_attempts'),
           'statement': ('I, the project owner, explicitly authorize one nested-CV model exploration run on the verified '
                         'DEV partition only, within the fixed protocol grid and a hard limit of 930 real fit attempts, '
                         'without test or sample-2 data. Failed attempts count. This authorization is single use.')},
    EVAL_MODE: {'type': 'YOUTHSHIELD_DEV_MODEL_EVALUATE_AUTHORIZATION',
                'template': 'dev_model_evaluate_authorization.TEMPLATE.json',
                'extra': ('exploration_run_valid_sha256', 'dev_run_valid_sha256', 'eval_revision_sha256'),
                'statement': ('I, the project owner, explicitly authorize one evaluation of the given valid exploration '
                              'run on the verified DEV partition only, without any fit, test or sample-2 data. '
                              'Outputs stay private. This authorization is single use.')},
}


def template_path(mode):
    return cfg.CONFIG / AUTH_SPECS[mode]['template']


def _hex_or_none(v, allow_none):
    return (v is None and allow_none) or (isinstance(v, str) and bool(re.match(r'^[0-9a-fA-F]{64}$', v)))


def check_auth_values(a, expected):
    h = guard._h
    for k, v in expected.items():
        got = a[k]
        if v is None or isinstance(v, (int, list)) and not isinstance(v, bool):
            ok = got == v and type(got) is type(v)
        else:
            ok = h(got) == h(v)
        if not ok:
            raise guard.GuardError('Model authorization is bound to a different code, run or limit; refused.')


def validate_model_authorization(path, mode, expected, protocol_sha256=None, clearance_sha256=None):
    """Phase 1 (before the interactive confirmation): schema, owner statement, date, protocol/clearance, code
    locks, G1 record and limits. Run-artefact bindings are only checked for form here; their values are compared
    after the confirmation (check_auth_values), so no private artefact is read before it."""
    spec = AUTH_SPECS[mode]
    if Path(path).resolve() == template_path(mode).resolve():
        raise guard.GuardError('The template is not an authorization; refused.')
    a = guard._read_json(path, 'Model authorization')
    if not isinstance(a, dict) or set(a) != set(COMMON_AUTH_KEYS) | set(spec['extra']):
        raise guard.GuardError('Model authorization fields differ from the required schema; refused.')
    if a['authorization_type'] != spec['type'] or a['version'] != 1 or a['mode'] != mode:
        raise guard.GuardError('Model authorization type, version or mode not recognised; refused.')
    if a['status'] != 'AUTHORIZED' or a['authorized_by'] != 'project_owner' or a['statement'] != spec['statement']:
        raise guard.GuardError('Model authorization is not a valid project-owner authorization; refused.')
    guard._check_date(a['date'], 'Model authorization')
    h = guard._h
    if h(a['protocol_sha256']) != (protocol_sha256 or cfg.binding_hash('protocol')) or \
            h(a['clearance_sha256']) != (clearance_sha256 or cfg.binding_hash('clearance')):
        raise guard.GuardError('Model authorization is bound to a different protocol/clearance version; refused.')
    if any(k in expected for k in RUN_BINDING_KEYS):
        raise guard.GuardError('Run bindings are compared only after the confirmation; refused.')
    for k in spec['extra']:
        if k in RUN_BINDING_KEYS and not _hex_or_none(a[k], allow_none=(k == 'eval_revision_sha256')):
            raise guard.GuardError('Model authorization run binding is not a SHA-256 value; refused.')
    check_auth_values(a, expected)
    return a, sha256(path)


# ---------------------------------------------------------------- pre-fit checks (no attempt counted)
def check_cv(cv, y, n):
    if len(cv) != cfg.OUTER_SPLITS * cfg.OUTER_REPEATS:
        raise ModelError('Outer split count differs from the protocol; stop.')
    full = list(range(n))
    for r in range(cfg.OUTER_REPEATS):
        vals = np.concatenate([cv.outer(j)[1] for j in range(len(cv)) if j // cfg.OUTER_SPLITS == r])
        if sorted(vals.tolist()) != full:
            raise ModelError('An outer repeat does not evaluate every dev participant exactly once; stop.')
    for j in range(len(cv)):
        tr, va = cv.outer(j)
        if set(tr) & set(va) or sorted(np.concatenate([tr, va]).tolist()) != full or y[tr].sum() <= 0:
            raise ModelError('Outer split invalid or training target sum not positive; stop.')
        inner = cv.inner(j)
        if len(inner) != cfg.INNER_SPLITS:
            raise ModelError('Inner split count differs from the protocol; stop.')
        ivals = []
        for a, b in inner:
            if not (set(a) | set(b)) <= set(tr) or set(a) & set(b) or y[a].sum() <= 0:
                raise ModelError('Inner split leaves the outer training part or target sum not positive; stop.')
            ivals += list(b)
        if sorted(ivals) != sorted(tr.tolist()):
            raise ModelError('Inner validation parts do not cover the outer training part once; stop.')


def training_parts(cv):
    for j in range(len(cv)):
        yield ('OUTER', j, None), cv.outer(j)[0]
        for k, (a, _) in enumerate(cv.inner(j)):
            yield ('INNER', j, k), a


def empty_training_columns(X, cv, kinds=None):
    """Counts (private) of training parts in which a non-nominal column has no valid value (G1-B01)."""
    kinds = kinds or column_kinds()
    out = {}
    for b in BLOCKS:
        cols = [c for c in block_columns(b) if kinds[c] != 'nominal']
        A = X[cols].to_numpy(dtype=float)
        parts = pairs = 0
        for _, idx in training_parts(cv):
            m = int(np.all(np.isnan(A[idx]), axis=0).sum())
            parts += m > 0
            pairs += m
        out[b] = {'training_parts_with_empty_column': int(parts), 'part_column_pairs': int(pairs)}
    return out


def prefit_checks(X, y, cv, lock_columns, split_index_sha, ledger, stage=STAGE, expected_n=None):
    kinds = column_kinds()
    if list(X.columns) != list(lock_columns) or list(lock_columns) != block_columns('E4'):
        raise ModelError('Dev columns or their order differ from the feature-scope lock; stop.')
    if {b: len(block_columns(b)) for b in BLOCKS} != al.CORE_COUNTS:
        raise ModelError('Feature scope differs from the locked 17/81/101/111; stop.')
    n = len(X)
    if expected_n is not None and n != expected_n:
        raise ModelError('Dev partition size differs from the protocol; stop.')
    y = np.asarray(y)
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() > TARGET_MAX:
        raise ModelError('Target is not an integer 0-7 vector of the dev size; stop.')
    num, bnan, pas, nom = split_kinds(list(X.columns), kinds)
    if num and np.isinf(X[num].to_numpy(dtype=float)).any():
        raise ModelError('Infinite numeric value; stop.')
    if bnan:
        B = X[bnan].to_numpy(dtype=float)
        if not np.all(np.isnan(B) | np.isin(B, (0.0, 1.0))):
            raise ModelError('Binary field with missing values holds a value other than 0/1; stop.')
    if pas:
        P = X[pas].to_numpy(dtype=float)
        if np.isnan(P).any() or not np.isin(P, (0.0, 1.0)).all():
            raise ModelError('Binary or indicator column is not 0/1 without missing values; stop.')
    for c in nom:
        s = X[c]
        if s.isna().any() or not s.map(lambda v: isinstance(v, str) and v != '').all():
            raise ModelError('Missing or empty nominal value; stop.')
    if cv.index_sha256 != split_index_sha:
        raise ModelError('Shared CV indices differ from the split run record; stop.')
    check_cv(cv, y, n)
    planned = len(job_plan(len(cv)))
    if planned != BUDGET_ASSIGNMENT4:
        raise ModelError('Planned fit attempts differ from 930; stop.')
    if ledger.remaining(stage) < planned:
        raise ModelError('Remaining fit budget is below the planned 930 attempts; stop (no extension).',
                         'BUDGET_EXHAUSTED')
    return {'planned_attempts': planned, 'empty_training_columns': empty_training_columns(X, cv, kinds)}


# ---------------------------------------------------------------- nested loop
def unknown_category_counts(est, X_eval):
    """Protocol 5: rows per nominal column whose evaluation value was not seen in the fit's training data
    (encoded as all zeros by handle_unknown='ignore'). Counts only, private log; category values are never kept."""
    steps = getattr(est, 'named_steps', None)
    if not steps or 'nom' not in steps['pre'].named_transformers_:
        return {}
    ohe = steps['pre'].named_transformers_['nom']
    out = {}
    for col, cats in zip(ohe.feature_names_in_, ohe.categories_):
        n = int((~X_eval[col].isin(list(cats))).sum())
        if n:
            out[str(col)] = n
    return out


@dataclass
class LoopResult:
    oof: dict
    oof_j: np.ndarray
    models: dict
    attempts: list
    inner_rows: list
    selection_rows: list
    train_rows: list


def run_loop(X, y, cv, ledger, stage=STAGE, clock=time.perf_counter):
    kinds = column_kinds()
    cols = {b: block_columns(b) for b in BLOCKS}
    y = np.asarray(y)
    n, n_outer = len(y), len(cv)
    oof = {p: np.full((cfg.OUTER_REPEATS, n), np.nan) for p in PRED_COLUMNS}
    oof_j = np.full((cfg.OUTER_REPEATS, n), -1)
    models, attempts, inner_rows, selection_rows, train_rows = {}, [], [], [], []
    seq = 0

    def attempt(kind, j, b, f, c, k, n_train):
        nonlocal seq
        seq += 1
        info = {'seq': seq, 'kind': kind, 'outer_j': j, 'block': b, 'family': f, 'candidate': c, 'inner_k': k,
                'n_train': int(n_train)}
        ledger.record_attempt(stage, info)
        return info

    def log(info, est, t0, w, X_eval=None):
        info.update(seconds=round(clock() - t0, 4), warnings=w.categories(),
                    params=est.get_params() if isinstance(est, DummyRegressor) else est[-1].get_params(),
                    unknown_category_rows={} if X_eval is None else unknown_category_counts(est, X_eval))
        attempts.append(info)

    for j in range(n_outer):
        tr, va = cv.outer(j)
        r = j // cfg.OUTER_SPLITS
        info = attempt('DUMMY', j, 'ALL', 'Dummy', 'D0', None, len(tr))
        t0 = clock()
        with _Watch() as w:
            d = DummyRegressor(strategy='mean').fit(np.zeros((len(tr), 1)), y[tr])
            mu_va = validate_predictions(d.predict(np.zeros((len(va), 1))))
            mu_tr = validate_predictions(d.predict(np.zeros((len(tr), 1))))
        log(info, d, t0, w)
        oof['Dummy'][r, va] = mu_va
        oof_j[r, va] = j
        models[(j, 'Dummy')] = d
        train_rows.append({'outer_j': j, 'pair': 'Dummy', 'n_train': len(tr),
                           'train_mpd': require_finite(float(individual_deviance(y[tr], mu_tr).mean()),
                                                       'training deviance')})
        for b in BLOCKS:
            Xb = X[cols[b]]
            for f in FAMILIES:
                losses = {}
                for c in candidate_order(f):
                    base = build_pipeline(f, c, cols[b], kinds)
                    total = 0.0
                    for k, (a, bb) in enumerate(cv.inner(j)):
                        info = attempt('INNER', j, b, f, c, k, len(a))
                        t0 = clock()
                        with _Watch() as w:
                            est = clone(base).fit(Xb.iloc[a], y[a])
                            mu = est.predict(Xb.iloc[bb])
                        total += float(individual_deviance(y[bb], mu).sum())
                        log(info, est, t0, w, Xb.iloc[bb])
                    losses[c] = require_finite(total / len(tr), 'inner loss')
                    inner_rows.append({'outer_j': j, 'block': b, 'family': f, 'candidate': c, 'inner_loss': losses[c]})
                chosen = select_candidate(losses, candidate_order(f))
                info = attempt('OUTER', j, b, f, chosen, None, len(tr))
                t0 = clock()
                with _Watch() as w:
                    est = clone(build_pipeline(f, chosen, cols[b], kinds)).fit(Xb.iloc[tr], y[tr])
                    mu_va = validate_predictions(est.predict(Xb.iloc[va]))
                    mu_tr = validate_predictions(est.predict(Xb.iloc[tr]))
                log(info, est, t0, w, Xb.iloc[va])
                pair = f'{b}_{f}'
                oof[pair][r, va] = mu_va
                models[(j, pair)] = est
                order = candidate_order(f)
                selection_rows.append({'outer_j': j, 'block': b, 'family': f, 'selected': chosen,
                                       'grid_boundary': f == 'Poisson' and chosen in (order[0], order[-1])})
                train_rows.append({'outer_j': j, 'pair': pair, 'n_train': len(tr),
                                   'train_mpd': require_finite(float(individual_deviance(y[tr], mu_tr).mean()),
                                                               'training deviance')})
    if any(np.isnan(v).any() for v in oof.values()) or (oof_j < 0).any():
        raise ModelError('Out-of-fold predictions incomplete; stop.')
    return LoopResult(oof, oof_j, models, attempts, inner_rows, selection_rows, train_rows)


def write_csv_exact(d, name, df):
    """Like p2_qc.write_csv (never overwrites) with round-trip float precision (%.17g)."""
    p = Path(d) / name
    try:
        with p.open('x', encoding='utf-8', newline='') as f:
            df.to_csv(f, index=False, lineterminator='\n', float_format='%.17g')
    except FileExistsError:
        raise ModelError('Output file already exists; nothing overwritten.') from None
    return p


def read_csv_exact(path):
    return pd.read_csv(path, float_precision='round_trip')


def write_outputs(run_dir, res):
    run_dir = Path(run_dir)
    R, n = res.oof_j.shape
    rows = {'dev_position': np.tile(np.arange(n), R), 'repeat': np.repeat(np.arange(R), n),
            'outer_j': res.oof_j.reshape(-1)}
    rows.update({p: res.oof[p].reshape(-1) for p in PRED_COLUMNS})
    write_csv_exact(run_dir, OOF_FILE, pd.DataFrame(rows))
    write_csv_exact(run_dir, TRAIN_LOSS_FILE, pd.DataFrame(res.train_rows))
    write_csv_exact(run_dir, INNER_FILE, pd.DataFrame(res.inner_rows))
    write_csv_exact(run_dir, SELECTION_FILE, pd.DataFrame(res.selection_rows))
    with (run_dir / ATTEMPTS_FILE).open('x', encoding='utf-8') as fh:
        json.dump(res.attempts, fh, indent=1, sort_keys=True, default=str)
    (run_dir / MODELS_DIR).mkdir(exist_ok=False)
    manifest = []
    for (j, pair), est in sorted(res.models.items()):
        rel = f'{MODELS_DIR}/outer_j{j:02d}_{pair}.joblib'
        if (run_dir / rel).exists():
            raise ModelError('Model file already exists; nothing overwritten.')
        joblib.dump(est, run_dir / rel)
        manifest.append({'outer_j': j, 'pair': pair, 'file': rel, 'sha256': sha256(run_dir / rel)})
    write_json(run_dir, MODEL_MANIFEST, {'models': manifest})
    return [OOF_FILE, TRAIN_LOSS_FILE, INNER_FILE, SELECTION_FILE, ATTEMPTS_FILE, MODEL_MANIFEST] + \
        [m['file'] for m in manifest]


def load_model(run_dir, entry):
    p = Path(run_dir) / entry['file']
    if not p.is_file() or sha256(p) != entry['sha256']:
        raise ModelError('A stored model differs from its manifest; stop.')
    return joblib.load(p)


# ---------------------------------------------------------------- real run (owner terminal only)
def load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n=cfg.EXPECTED_DEV):
    _, ingest_sha = verify_valid_run(ingest_dir, 'INGEST_QC')
    split_rec, split_sha = verify_valid_run(split_dir, 'SPLIT')
    dev_rec, dev_sha = verify_valid_run(dev_dir, 'DEV_MATERIALIZE')
    lock_rec, lock_sha = al.verify_lock(lock_path, ingest_sha)
    if split_rec['inputs'].get('allowlist_lock_sha256') != lock_sha or \
            dev_rec['inputs'].get('allowlist_lock_sha256') != lock_sha or \
            dev_rec['inputs'].get('split_run_valid_sha256') != split_sha:
        raise ModelError('Split, dev run and feature-scope lock do not belong together; stop.', 'INPUT_VERIFICATION_FAILED')
    plan, _ = iso.load_split(split_dir, ingest_sha)
    cv = sp.SharedCV(plan)
    data = iso.DevDataAccess(dev_dir, split_dir, ingest_dir).load()       # only analytic source
    if expected_n is not None and data.X.shape[0] != expected_n:
        raise ModelError('Dev partition size differs from the protocol; stop.', 'INPUT_VERIFICATION_FAILED')
    shas = {'ingest_run_valid_sha256': ingest_sha, 'split_run_valid_sha256': split_sha,
            'dev_run_valid_sha256': dev_sha, 'allowlist_lock_sha256': lock_sha,
            'index_sha256': split_rec['inputs']['index_sha256'],
            'dev_keys_sha256': canonical_hash([float(k) for k in data.keys])}
    return data, cv, lock_rec, shas


def run_exploration(dev_dir, split_dir, ingest_dir, lock_path, out_base, ledger, auth_sha, *,
                    expected_n=cfg.EXPECTED_DEV, model_lock_sha=None, g1_sha=None):
    data, cv, lock_rec, shas = load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n)
    run_dir = new_run_dir(out_base, MODE)
    t_start = time.perf_counter()
    try:
        ledger.acquire(run_dir.name)
    except ModelError as exc:
        mark_invalid(run_dir, MODE, private_reason(exc))
        raise
    try:
        with single_thread():
            try:
                pre = prefit_checks(data.X, data.y, cv, lock_rec['columns'], shas['index_sha256'], ledger,
                                    expected_n=expected_n)
            except ModelError as exc:
                if exc.category is None:
                    exc.category = 'PREFIT_CHECK_FAILED'
                raise
            consumed_before = ledger.consumed()
            ledger.mark_authorization(auth_sha, MODE)
            res = run_loop(data.X, data.y, cv, ledger)
            files = write_outputs(run_dir, res)
        consumed = ledger.consumed() - consumed_before
        if consumed != BUDGET_ASSIGNMENT4 or len(res.attempts) != BUDGET_ASSIGNMENT4:
            raise ModelError('Recorded fit attempts differ from 930; stop.')
        unknown = [a for a in res.attempts if a['unknown_category_rows']]
        meta = {'mode': MODE, 'stage': STAGE, 'planned_attempts': pre['planned_attempts'],
                'attempts_this_run': consumed, 'consumed_total_after': ledger.consumed(),
                'empty_training_columns_g1_b01': pre['empty_training_columns'],
                'unknown_nominal_categories': {'attempts_with_unknown': len(unknown),
                                               'note': 'encoded as all zeros (handle_unknown=ignore); counts per '
                                                       'attempt in fit_attempts_private.json; values not kept'},
                'seconds_total': round(time.perf_counter() - t_start, 1),
                'environment': {'python': platform.python_version(), 'freeze_sha256': canonical_hash(installed_freeze())},
                'design': {'poisson_fixed': POISSON_FIXED, 'poisson_grid': POISSON_GRID, 'hgb_fixed': HGB_FIXED,
                           'hgb_grid': HGB_GRID, 'tie_tolerance': TIE_TOL}}
        write_json(run_dir, META_FILE, meta)
        inputs = dict(shas, authorization_sha256=auth_sha, model_lock_sha256=model_lock_sha or sha256(MODEL_LOCK_FILE),
                      model_files_sha256=current_model_file_hashes(), g1_record_sha256=g1_sha)
        finalize_valid(run_dir, MODE, files + [META_FILE], inputs)
    except BaseException as exc:
        if not (run_dir / 'RUN_VALID.json').exists() and not (run_dir / 'RUN_INVALID.json').exists():
            mark_invalid(run_dir, MODE, private_reason(exc))
        raise
    finally:
        ledger.release()
    return run_dir, {'stage': MODE, 'status': 'VALID', 'fit_attempts_planned': BUDGET_ASSIGNMENT4,
                     'fit_attempts_this_run': consumed, 'fit_attempts_consumed_total': ledger.consumed(),
                     'budget_assignment4': BUDGET_ASSIGNMENT4, 'budget_total': BUDGET_TOTAL,
                     'integrity_checks_passed': True, 'environment_check_passed': True,
                     'participant_rows_printed': 0, 'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}


# ---------------------------------------------------------------- synthetic smoke (outside the budget)
def synthetic_dev(n_cohort=cfg.EXPECTED_MAIN_ELIGIBLE, seed=SYNTH_SEED):
    """Invented frame with the locked E4 columns and kinds, plus a synthetic split plan. No participant data."""
    rng = np.random.default_rng(seed)
    spec = {d['column']: d for d in st.derived_columns()}
    cols = block_columns('E4')
    n = n_cohort
    data = {}
    sparse = [c for c in cols if spec[c]['kind'] == 'ordinal'][-2:]
    for c in cols:
        k = spec[c]['kind']
        if k == 'continuous':
            v = rng.integers(19, 35, n).astype(float)
        elif k == 'count':
            v = rng.integers(1, 7, n).astype(float)
            v[rng.random(n) < 0.03] = np.nan
        elif k == 'ordinal':
            v = rng.integers(0, 7, n).astype(float)
            v[rng.random(n) < rng.uniform(0, 0.3)] = np.nan
        elif k in ('binary', 'indicator'):
            v = (rng.random(n) < 0.2).astype(float)
        elif k == 'binary_nan':
            v = (rng.random(n) < 0.3).astype(float)
            v[rng.random(n) < 0.1] = np.nan
        else:
            src = spec[c]['primary_source']
            toks = sorted(set(st.TOKENS[src].values()) | {st.BLANK_TOKEN[src]})
            v = rng.choice(toks, n).astype(object)
        data[c] = v
    data[sparse[0]] = np.full(n, np.nan)                       # empty in every training part (G1-B01)
    v = np.full(n, np.nan)
    v[rng.choice(n, 3, replace=False)] = 2.0                   # empty in some training parts only
    data[sparse[1]] = v
    X = pd.DataFrame(data)[cols]
    z = 0.04 * (X[cols[0]] - 26) + 0.25 * np.nan_to_num(X['GM_2_off'].to_numpy(dtype=float)) / 6
    y = np.minimum(rng.poisson(np.exp(-0.2 + z.to_numpy())), TARGET_MAX).astype(np.int64)
    m = pd.DataFrame({'source_row': np.arange(n), 'key': np.arange(1, n + 1, dtype=float), 'y': y,
                      'stratum': np.minimum(y, cfg.STRATA_CAP)})
    plan = sp.build_split_plan(m)
    dev = np.asarray(plan['dev_positions'])
    return X.iloc[dev].reset_index(drop=True), y[dev], sp.SharedCV(plan)


def synthetic_smoke(xai_folds=1):
    import p2_model_eval as ev
    import p2_model_xai as xai
    t0 = time.perf_counter()
    X, y, cv = synthetic_dev()
    with tempfile.TemporaryDirectory() as t, single_thread():
        ledger = BudgetLedger(Path(t) / 'synthetic_ledger')
        pre = prefit_checks(X, y, cv, block_columns('E4'), cv.index_sha256, ledger, expected_n=cfg.EXPECTED_DEV)
        ledger.acquire('SYNTHETIC_SMOKE')
        try:
            t_fit = time.perf_counter()
            res = run_loop(X, y, cv, ledger)
            fit_seconds = time.perf_counter() - t_fit
            consumed = ledger.consumed()
        finally:
            ledger.release()
        t_ev = time.perf_counter()
        metrics = ev.compute_metrics(y, res.oof, pd.DataFrame(res.train_rows), pd.DataFrame(res.selection_rows))
        boot = ev.bootstrap(y, res.oof)
        ev_seconds = time.perf_counter() - t_ev
        t_x = time.perf_counter()
        groups = xai.permutation_groups(block_columns('E4'))
        folds = []
        for j in range(xai_folds):
            va = cv.outer(j)[1]
            base, inc = xai.permute_fold(res.models[(j, 'E4_Poisson')], X.iloc[va][block_columns('E4')], y[va],
                                         groups, xai.fold_permutations(j, len(va)))
            folds.append((len(va), inc))
        agg = xai.aggregate(folds)
        xai_seconds = time.perf_counter() - t_x
    warn = sorted({w for a in res.attempts for w in a['warnings']})
    return {
        'stage': 'SYNTHETIC_SMOKE', 'status': 'PASS' if consumed == BUDGET_ASSIGNMENT4 == len(res.attempts) else 'FAILED',
        'synthetic': True, 'fit_attempts_this_run': consumed,
        'attempts_by_kind': {k: sum(1 for a in res.attempts if a['kind'] == k) for k in ('DUMMY', 'INNER', 'OUTER')},
        'outer_models': len(res.models), 'oof_complete': True,
        'g1_b01_parts_with_empty_column_E4': pre['empty_training_columns']['E4']['training_parts_with_empty_column'],
        'warning_categories': warn, 'metrics_pairs': len(metrics['pairs']), 'contrasts': len(boot['contrasts']),
        'bootstrap_draws': boot['n_boot'], 'xai_groups': len(agg), 'xai_folds': xai_folds,
        'seconds': {'fit': round(fit_seconds, 1), 'evaluate': round(ev_seconds, 1), 'xai': round(xai_seconds, 1),
                    'total': round(time.perf_counter() - t0, 1)}}


# ---------------------------------------------------------------- console
CONSOLE_INT = {'fit_attempts_planned', 'fit_attempts_this_run', 'fit_attempts_consumed_total', 'budget_assignment4',
               'budget_total', 'participant_rows_printed'}
CONSOLE_BOOL = {'integrity_checks_passed', 'environment_check_passed'}
CONSOLE_STAGES = {MODE, EVAL_MODE, PERM_MODE, 'MODEL_STATUS'}
CONSOLE_STATUS = {'OK', 'VALID', 'FAILED', 'REFUSED'}
CONSOLE_SHARE = {'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}


def validate_console(payload):
    """Only process facts may reach the console: mode, status, budget, integrity booleans, error category."""
    allowed = CONSOLE_INT | CONSOLE_BOOL | {'stage', 'status', 'share_status', 'reason'}
    if not isinstance(payload, dict) or set(payload) - allowed:
        return False
    for k, v in payload.items():
        if k in CONSOLE_INT and not (type(v) is int and 0 <= v <= BUDGET_TOTAL):
            return False
        if k in CONSOLE_BOOL and type(v) is not bool:
            return False
    if payload.get('stage', MODE) not in CONSOLE_STAGES or payload.get('status') not in CONSOLE_STATUS:
        return False
    if 'share_status' in payload and payload['share_status'] not in CONSOLE_SHARE:
        return False
    if 'reason' in payload and payload['reason'] not in REASON_CATEGORIES:    # fixed categories only
        return False
    return True


def _console(payload, out):
    if not validate_console(payload):
        payload = {'status': 'FAILED', 'reason': 'INTERNAL_ERROR'}
    out.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + '\n')
    out.flush()


# ---------------------------------------------------------------- command line
@dataclass
class Ctx:
    root: Path = cfg.ROOT
    out_base: Path = cfg.P2_PRIVATE
    confirm: Callable = guard.interactive_confirm
    block_network: bool = True
    quiet_handlers: bool = True
    model_lock: Path = None
    require_clean_thread_env: bool = True
    expected_n: int = cfg.EXPECTED_DEV
    out: object = None
    protocol_sha256: str = None
    clearance_sha256: str = None
    hashes: dict = field(default=None)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # noqa: ARG002
        raise SystemExit(2)


RUN_ARGS = ('--authorization', '--dev-run', '--split-run', '--ingest-run', '--allowlist-lock')


def parser():
    p = _Parser(description='G2 model exploration (dev partition only).')
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    sub.add_parser('synthetic-smoke')
    for name, extra in (('run', ()), ('evaluate', ('--exploration-run',))):
        r = sub.add_parser(name)
        r.add_argument('--mode', required=True)
        for a in RUN_ARGS + extra:
            r.add_argument(a, required=True, type=Path)
        if name == 'evaluate':
            r.add_argument('--eval-revision', type=Path, default=None)
    sub.add_parser('permute')                    # disabled; any further arguments are ignored in main
    return p


def main(argv=None, ctx=None):
    """Order: integrity and environment -> authorization checks that need no private artefact ->
    interactive confirmation, network block, quiet handlers -> only then private artefacts (ledger, RUN_VALID
    markers and their outputs, allowlist lock, exploration run) are read and compared with the authorization."""
    ctx = ctx or Ctx()
    out = ctx.out or sys.stdout
    tokens = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parser().parse_args(tokens[:1] if tokens[:1] == ['permute'] else tokens)
    except SystemExit:
        _console({'status': 'REFUSED', 'reason': 'INVALID_ARGUMENTS'}, out)
        return 2
    ledger = None
    phase = 'integrity'
    try:
        guard.verify_protected(ctx.root, ctx.hashes)
        base = guard.verify_code_lock(root=ctx.root)
        ml = verify_model_lock(base, ctx.model_lock, ctx.root)
        phase = 'environment'
        g1 = verify_environment(Path(ctx.root) / G1_RECORD, ctx.require_clean_thread_env, ctx.root)
        if args.command == 'status':
            _console({'stage': 'MODEL_STATUS', 'status': 'OK', 'integrity_checks_passed': True,
                      'environment_check_passed': True, 'participant_rows_printed': 0}, out)
            return 0
        if args.command == 'synthetic-smoke':
            phase = 'run'
            if ctx.block_network:
                guard.block_network()
            s = synthetic_smoke()
            out.write(json.dumps(s, ensure_ascii=True, sort_keys=True) + '\n')
            return 0 if s['status'] == 'PASS' else 1
        phase = 'authorization'
        if args.command == 'permute':                   # no real permutation path in this version
            err = guard.GuardError('Real grouped permutation is assignment-5 work; disabled in this code version.')
            err.category = 'COMMAND_DISABLED'
            raise err
        mode = {'run': MODE, 'evaluate': EVAL_MODE}[args.command]
        if args.mode != mode:
            raise guard.GuardError('Processing mode missing or not equal to the command; refused.')
        static = {'code_lock_sha256': base, 'model_lock_sha256': ml, 'g1_record_sha256': g1}
        if mode == MODE:
            static['max_real_fit_attempts'] = BUDGET_ASSIGNMENT4
        auth, auth_sha = validate_model_authorization(args.authorization, mode, static, ctx.protocol_sha256,
                                                      ctx.clearance_sha256)
        guard.check_not_synced(ctx.root, ctx.out_base)
        phase = 'confirmation'
        ctx.confirm(mode)
        if ctx.block_network:
            guard.block_network()
        if ctx.quiet_handlers:
            guard.install_quiet_handlers()
        # ---------------- private artefacts may be read from here on
        phase = 'authorization'
        ledger = BudgetLedger(Path(ctx.out_base) / LEDGER_DIR)
        if ledger.authorization_used(auth_sha):
            err = guard.GuardError('This authorization was already used; a new authorization is needed; refused.')
            err.category = 'AUTHORIZATION_ALREADY_USED'
            raise err
        phase = 'inputs'
        _, dev_sha = verify_valid_run(args.dev_run, 'DEV_MATERIALIZE')
        if mode == MODE:
            _, split_sha = verify_valid_run(args.split_run, 'SPLIT')
            _, ingest_sha = verify_valid_run(args.ingest_run, 'INGEST_QC')
            runs = {'dev_run_valid_sha256': dev_sha, 'split_run_valid_sha256': split_sha,
                    'ingest_run_valid_sha256': ingest_sha, 'allowlist_lock_sha256': sha256(args.allowlist_lock)}
        else:
            import p2_model_eval as ev
            _, expl_sha = verify_valid_run(args.exploration_run, MODE)
            rev_sha = ev.check_eval_code(args.exploration_run, args.eval_revision, expl_sha)
            runs = {'dev_run_valid_sha256': dev_sha, 'exploration_run_valid_sha256': expl_sha,
                    'eval_revision_sha256': rev_sha}
        phase = 'authorization'
        check_auth_values(auth, runs)
        phase = 'run'
        if mode == MODE:
            _, summary = run_exploration(args.dev_run, args.split_run, args.ingest_run, args.allowlist_lock,
                                         ctx.out_base, ledger, auth_sha, expected_n=ctx.expected_n,
                                         model_lock_sha=ml, g1_sha=g1)
        else:
            _, summary = ev.run_evaluate(args.exploration_run, args.dev_run, args.split_run, args.ingest_run,
                                         args.allowlist_lock, ctx.out_base, ledger, auth_sha,
                                         revision_sha=runs['eval_revision_sha256'], expected_n=ctx.expected_n)
    except guard.GuardError as exc:
        _console({'status': 'REFUSED', 'reason': console_category(exc, phase)}, out)
        return 2
    except Exception as exc:  # noqa: BLE001
        _console(_failure(ledger, console_category(exc, phase)), out)
        return 1
    _console(summary, out)
    return 0


def _failure(ledger, reason):
    p = {'status': 'FAILED', 'reason': reason}
    if ledger is not None:
        try:
            p.update(fit_attempts_consumed_total=ledger.consumed(), budget_assignment4=BUDGET_ASSIGNMENT4,
                     budget_total=BUDGET_TOTAL)
        except Exception:  # noqa: BLE001
            pass
    return p


if __name__ == '__main__':
    raise SystemExit(main())
