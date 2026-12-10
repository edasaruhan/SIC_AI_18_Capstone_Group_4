"""Assignment 5 (model refinement and test submission): final selection, explanation, final fit, locked test,
sample-2 validation. Extension, not a base change.

Protocol v1.0 sections 2 (T02-T03), 3, 4, 5, 6 and 8.

Extension rules
- No locked file is modified. This module and its test file are fixed by config/p2_final_lock.json, which names the
  base code lock and the model lock v2 it extends. Every real command verifies the protected files, the base lock,
  the model lock v2, this lock and the environment (G1 record) before anything else.
- Locked modules are imported and reused, never changed: pipelines, grid, individual deviance, candidate selection
  (p2_model); metrics and bootstrap (p2_model_eval); permutation groups, indices, fold scoring and aggregation
  (p2_model_xai). The locked run_permutation is NOT called: it checks REAL_PERMUTATION_ENABLED (still False in v2)
  and writes the v2 ledger; this module orchestrates the same helpers with its own ledger.
- The base configuration's disabled modes (TEST_FINAL, SAMPLE2_VALIDATION, FINAL_INNER_SPLIT, MODEL_TRAINING) stay
  disabled in the base command line. This module defines separate, audited modes with their own names.

Modes (each needs its own single-use owner authorization)
- FINAL_SELECTION (F1, no fit): dev out-of-fold MPD of the 8 learner pairs and D0 from a valid evaluate run; minimum
  within 1e-12, then Dummy > Poisson > HGB, then fewer blocks; E2 selection among Dummy, E2-Poisson, E2-HGB with the
  same rule. Private selection record.
- FINAL_PERMUTATION (F5, no fit): grouped permutation on dev out-of-fold data with the stored assignment-4 outer
  pipelines, for E4-Poisson and the final pair (one run if equal; Dummy has zero importance and is not permuted).
- FINAL_FIT (F2-F4, at most 26 fits): final StratifiedKFold(3, shuffle, 20261400) on min(y, 3) over the whole dev
  set, strata adequacy and budget checked before the first fit; existing grid; inner loss = sum of the three
  validation folds' individual deviances / N_dev; refit on the whole dev set; freeze record with the hashes of the
  final pipelines, the selection record and the split.
- FINAL_TEST (F6, no fit): verifies before reading any test row that the final-fit and permutation runs belong to
  the same selection run; opens the locked test partition once; same deterministic transforms; frozen pipeline
  predicts; MPD, MAE, Spearman, calibration means; bootstrap 20261601.
- FINAL_SAMPLE2 (F7, no fit): same preconditions; QC-02S, sample-2 QC (QC-03..14, W1-W6), E2 schema and value
  checks; frozen E2 pipeline predicts; bootstrap 20261602. A data-driven stop (SAMPLE2_DATA_STOP) leaves a
  value-free stop record next to RUN_INVALID; infrastructure failures do not.
- FINAL_REPORT_EXPORT (F8, no fit, no data): share candidates (K5-3) from the selection, permutation and test runs
  and either a valid sample-2 run or a data-stop record of the same final-fit run. MPD is the primary candidate;
  MAE, Spearman, calibration difference and permutation importances are written as review-required candidates;
  D2, null, Dummy, target, above-7, selection-frequency and grid information is never written.

Budget: a separate assignment-5 ledger, cap 26; every fit attempt is written (flush + fsync) before the fit
call; failed and interrupted attempts stay counted; no automatic retry, no partial resume, no reset. Every run checks
the v2 ledger read-only (930/930, complete tail, no active v2 run, hash equal to the first recorded baseline), so the
total stays within 956. The test and sample-2 partitions are each opened at most once (ledger record written before
the first row is read).

Console output: process facts only; selections, metrics, warnings and private hashes stay in private records.

Stored assignment-4 models: the exploration run was started as
"python scripts/p2_model.py", so p2_model was the __main__ module and the HGB pipelines were pickled with the class
reference __main__.EmptyTrainingColumnToZero. In this process __main__ is p2_final, so F5 binds that single name to
the locked p2_model class only while one stored model is unpickled, and restores __main__ afterwards, also on error
(_main_class_aliases). Scope of the protection: pickle stores the class by name, not by code. The source identity
of the bound class rests on the model-files check: the exploration record's model_files_sha256 must equal the
current hashes of the model lock files, which include scripts/p2_model.py (F5 refuses otherwise,
INTEGRITY_CHECK_FAILED), and the model lock v2 is verified at start-up. Each model file's bytes are bound by the
manifest hash, which the exploration RUN_VALID covers. The alias adds only the name EmptyTrainingColumnToZero to
__main__; it adds no other name. Whether any other __main__ reference in a pickle resolves depends only on what the
__main__ module of this process (p2_final) already defines; the alias neither adds nor checks such names.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p2_model as pm  # noqa: E402  (first: fixes the one-thread environment before any numerical import)

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import p2_allowlist as al  # noqa: E402
import p2_cohort as co  # noqa: E402
import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_isolation as iso  # noqa: E402
import p2_model_eval as ev  # noqa: E402
import p2_model_xai as xai  # noqa: E402
import p2_qc  # noqa: E402
import p2_reader as rd  # noqa: E402
import p2_split as sp  # noqa: E402
import semantic_transforms as st  # noqa: E402
from p2_errors import CohortError, SAFE_MESSAGE_TYPES  # noqa: E402
from p2_qc import _now, canonical_hash, finalize_valid, mark_invalid, new_run_dir, \
    write_json  # noqa: E402
from preflight import EXPECTED, sha256, verify_archive  # noqa: E402

# ---------------------------------------------------------------- fixed design
SELECT_MODE = 'FINAL_SELECTION'
PERM_MODE = 'FINAL_PERMUTATION'
FIT_MODE = 'FINAL_FIT'
TEST_MODE = 'FINAL_TEST'
S2_MODE = 'FINAL_SAMPLE2'
EXPORT_MODE = 'FINAL_REPORT_EXPORT'
FINAL_MODES = (SELECT_MODE, PERM_MODE, FIT_MODE, TEST_MODE, S2_MODE, EXPORT_MODE)
S2_COMPLETED, S2_NOT_COMPLETED = 'COMPLETED', 'NOT_COMPLETED_DATA_STOP'
STAGE = 'ASSIGNMENT5'
BUDGET = pm.BUDGET_ASSIGNMENT5                      # 26: upper bound, not a target
V2_EXPECTED_CONSUMED = pm.BUDGET_ASSIGNMENT4        # 930
SEED_FINAL = cfg.SEED_FINAL_INNER                   # 20261400
SEED_TEST_BOOT = 20261601
SEED_S2_BOOT = 20261602

FINAL_LOCK_FILE = cfg.CONFIG / 'p2_final_lock.json'
FINAL_FILE = 'scripts/p2_final.py'
FINAL_TEST_FILE = 'tests_final/test_p2_final.py'
FINAL_LOCK_FILES = (FINAL_FILE, FINAL_TEST_FILE)

LEDGER_DIR = 'final_budget'
SELECTION_FILE = 'final_selection_private.json'
PERM_FILE = xai.PERM_FILE
SPLIT_FILE = 'final_split_private.json'
ATTEMPTS_FILE = 'final_fit_attempts_private.json'
INNER_FILE = 'final_inner_losses_private.json'
FREEZE_FILE = 'freeze_record_private.json'
MODELS_DIR = 'final_models'
TEST_METRICS_FILE = 'test_metrics_private.json'
TEST_BOOT_FILE = 'test_bootstrap_private.json'
S2_QC_FILE = 'sample2_qc_private.json'
S2_METRICS_FILE = 'sample2_metrics_private.json'
S2_BOOT_FILE = 'sample2_bootstrap_private.json'
S2_STOP_KIND = 'SAMPLE2_DATA_STOP_RECORD'          # bundle kind of a data-stop folder (not a mode)
# The only check identifiers a data stop may name. A stop record is either one of the single
# checks, the failed subset of QC-03..QC-14, or E2_VALUES followed by the failed value-type checks.
S2_QC_DATA_CHECKS = tuple(f'QC-{i:02d}' for i in range(3, 15))
S2_VALUE_CHECKS = ('NUMERIC_INFINITE', 'BINARY_NAN_VALUE', 'BINARY_VALUE', 'NOMINAL_VALUE')
S2_DATA_STOP_CHECKS = ('QC-02S', 'QC-18S') + S2_QC_DATA_CHECKS + ('E2_VALUES',) + S2_VALUE_CHECKS


def data_stop_checks_valid(failed):
    """True only for a list of the fixed identifiers in one of the three permitted shapes (no duplicates)."""
    if not isinstance(failed, list) or not failed or not all(isinstance(c, str) for c in failed) or \
            len(set(failed)) != len(failed):
        return False
    if failed in (['QC-02S'], ['QC-18S']):
        return True
    if all(c in S2_QC_DATA_CHECKS for c in failed):
        return failed == sorted(failed)
    return failed[0] == 'E2_VALUES' and len(failed) > 1 and all(c in S2_VALUE_CHECKS for c in failed[1:])
S2_STOP_FILE = 'sample2_stop_private.json'

# Protocol 3: minimum within 1e-12, then Dummy > Poisson > HGB, then fewer blocks. Dummy represents E1.
PREFERENCE = ('Dummy',) + tuple(f'{b}_Poisson' for b in pm.BLOCKS) + tuple(f'{b}_HGB' for b in pm.BLOCKS)
E2_PREFERENCE = ('Dummy', 'E2_Poisson', 'E2_HGB')
EXPLAIN_ALWAYS = 'E4_Poisson'                       # protocol 6: explained in every case

REASONS = frozenset(pm.REASON_CATEGORIES | {'PRECONDITION_FAILED', 'PARTITION_ALREADY_OPENED', 'SAMPLE2_DATA_STOP',
                                            'V2_LEDGER_CHECK_FAILED'})


class FinalError(pm.ModelError):
    """Stop. `category` is the only failure information that reaches the console."""


class Sample2DataStop(FinalError):
    """Data-driven sample-2 stop (protocol 5): the additional validation stops; the main model is not changed."""

    def __init__(self, failed):
        super().__init__('Sample-2 additional validation stopped by a data check; main model unchanged.',
                         'SAMPLE2_DATA_STOP')
        self.failed = list(failed)


PHASE_CATEGORY = dict(pm.PHASE_CATEGORY)


def console_category(exc, phase):
    cat = getattr(exc, 'category', None)
    return cat if cat in REASONS else PHASE_CATEGORY.get(phase, 'INTERNAL_ERROR')


def private_reason(exc, phase='run'):
    detail = guard.safe_reason(exc) if isinstance(exc, SAFE_MESSAGE_TYPES + (guard.GuardError,)) else type(exc).__name__
    return f'{console_category(exc, phase)}: {type(exc).__name__}: {detail}'


# ---------------------------------------------------------------- selection rule (F1) and fit plan
def select_pair(mpd, order):
    """First model in `order` whose MPD is within TIE_TOL of the minimum over `order`."""
    if any(m not in mpd for m in order) or not all(np.isfinite(mpd[m]) for m in order):
        raise FinalError('Out-of-fold MPD missing or non-finite for a candidate; stop.', 'INPUT_VERIFICATION_FAILED')
    best = min(mpd[m] for m in order)
    return next(m for m in order if mpd[m] <= best + pm.TIE_TOL)


def explain_pairs(final_pair):
    """Protocol 6: E4-Poisson always; the final pair too unless it is the same pair or Dummy (zero importance)."""
    return [EXPLAIN_ALWAYS] + ([final_pair] if final_pair not in (EXPLAIN_ALWAYS, 'Dummy') else [])


def fit_pairs(final_pair, e2_pair):
    return [final_pair] if final_pair == e2_pair else [final_pair, e2_pair]


def fit_plan(final_pair, e2_pair):
    """Every planned real fit attempt in execution order (26 is the upper bound)."""
    jobs = []
    for pair in fit_pairs(final_pair, e2_pair):
        if pair == 'Dummy':
            jobs.append(('REFIT', pair, 'D0', None))
            continue
        fam = pair.split('_')[1]
        for c in pm.candidate_order(fam):
            jobs += [('INNER', pair, c, k) for k in range(cfg.INNER_SPLITS)]
        jobs.append(('REFIT', pair, None, None))
    return jobs


# ---------------------------------------------------------------- final three-fold split (F2)
def final_three_fold(y):
    """StratifiedKFold(3, shuffle=True, random_state=20261400) on min(y, 3) over all dev positions. Inadequate strata
    or a non-positive training target sum stop (no other seed or fold count is tried, protocol T03)."""
    y = np.asarray(y)
    s = co.strata(y)
    try:
        sp._require_min(s, cfg.INNER_SPLITS, 'the final three-fold split')
    except pm.P2Error:
        raise FinalError('Strata not adequate for the final three-fold split; stop (no other seed or folds).',
                         'PREFIT_CHECK_FAILED') from None
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        skf = StratifiedKFold(n_splits=cfg.INNER_SPLITS, shuffle=True, random_state=SEED_FINAL)
        folds = [(np.sort(a), np.sort(b)) for a, b in skf.split(np.zeros(len(y)), s)]
    n = len(y)
    vals = np.concatenate([b for _, b in folds])
    if sorted(vals.tolist()) != list(range(n)):
        raise FinalError('Final validation folds do not cover every dev participant once; stop.', 'PREFIT_CHECK_FAILED')
    for a, b in folds:
        if set(a.tolist()) & set(b.tolist()) or len(a) + len(b) != n or y[a].sum() <= 0:
            raise FinalError('Final fold invalid or training target sum not positive; stop.', 'PREFIT_CHECK_FAILED')
    index_sha = canonical_hash([[a.tolist(), b.tolist()] for a, b in folds])
    return folds, index_sha



# ---------------------------------------------------------------- frame checks (dev, test, sample 2)
def frame_value_issues(X, kinds=None):
    """Value checks of protocol 5 types (same rules as the locked pre-fit check). Returns failed check names."""
    kinds = kinds or pm.column_kinds()
    num, bnan, pas, nom = pm.split_kinds(list(X.columns), kinds)
    bad = []
    if num and np.isinf(X[num].to_numpy(dtype=float)).any():
        bad.append('NUMERIC_INFINITE')
    if bnan:
        B = X[bnan].to_numpy(dtype=float)
        if not np.all(np.isnan(B) | np.isin(B, (0.0, 1.0))):
            bad.append('BINARY_NAN_VALUE')
    if pas:
        P = X[pas].to_numpy(dtype=float)
        if np.isnan(P).any() or not np.isin(P, (0.0, 1.0)).all():
            bad.append('BINARY_VALUE')
    for c in nom:
        s = X[c]
        if s.isna().any() or not s.map(lambda v: isinstance(v, str) and v != '').all():
            bad.append('NOMINAL_VALUE')
            break
    return bad


def check_dev_frame(X, y, lock_columns, expected_n):
    if list(X.columns) != list(lock_columns) or list(lock_columns) != pm.block_columns('E4'):
        raise FinalError('Dev columns or their order differ from the feature-scope lock; stop.', 'PREFIT_CHECK_FAILED')
    if {b: len(pm.block_columns(b)) for b in pm.BLOCKS} != al.CORE_COUNTS:
        raise FinalError('Feature scope differs from the locked 17/81/101/111; stop.', 'PREFIT_CHECK_FAILED')
    y = np.asarray(y)
    if expected_n is not None and len(X) != expected_n:
        raise FinalError('Dev partition size differs from the protocol; stop.', 'PREFIT_CHECK_FAILED')
    if y.shape != (len(X),) or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() > pm.TARGET_MAX:
        raise FinalError('Target is not an integer 0-7 vector of the dev size; stop.', 'PREFIT_CHECK_FAILED')
    if frame_value_issues(X):
        raise FinalError('Dev values violate the column types; stop.', 'PREFIT_CHECK_FAILED')


# ---------------------------------------------------------------- assignment-5 ledger
class FinalLedger(pm.BudgetLedger):
    """Separate append-only ledger (cap 26). Reuses the locked ledger mechanics: validated records, write before
    each fit, torn last line counted, no append next to an incomplete record, run lock, single-use authorizations.
    Adds: read-only v2 ledger check with a first-use baseline, and one-time partition opening records."""

    def __init__(self, folder, v2_folder):
        super().__init__(folder, caps={STAGE: BUDGET}, cap_total=BUDGET)
        self.v2_dir = Path(v2_folder)

    def _valid_entry(self, e):
        if not isinstance(e, dict):
            return False
        t = e.get('type')
        if t == 'AUTHORIZATION_USED':
            return (isinstance(e.get('authorization_sha256'), str) and bool(self._HEX64.match(e['authorization_sha256']))
                    and e.get('mode') in FINAL_MODES and isinstance(e.get('run_id'), str))
        if t == 'V2_BASELINE':
            return (isinstance(e.get('v2_ledger_sha256'), str) and bool(self._HEX64.match(e['v2_ledger_sha256']))
                    and type(e.get('v2_consumed_assignment4')) is int and type(e.get('v2_consumed_total')) is int
                    and isinstance(e.get('run_id'), str))
        if t == 'PARTITION_OPENED':
            return e.get('partition') in ('TEST', 'SAMPLE2') and isinstance(e.get('run_id'), str)
        return super()._valid_entry(e)

    def verify_v2(self):
        """Read-only: the assignment-4 ledger holds exactly 930 attempts, ends complete, no v2 run is active."""
        bad = 'V2_LEDGER_CHECK_FAILED'
        path = self.v2_dir / pm.LEDGER_NAME
        if not path.is_file():
            raise FinalError('Assignment-4 budget ledger not found; stop.', bad)
        if (self.v2_dir / pm.RUN_LOCK_NAME).exists():
            raise FinalError('A v2 model run lock exists; stop (owner review).', bad)
        before = sha256(path)
        v2 = pm.BudgetLedger(self.v2_dir)
        try:
            complete = v2.tail_complete()
            a4, total = v2.consumed('ASSIGNMENT4'), v2.consumed()
        except pm.ModelError:
            raise FinalError('Assignment-4 budget ledger is damaged; stop (owner review).', bad) from None
        if not complete or a4 != V2_EXPECTED_CONSUMED or total != V2_EXPECTED_CONSUMED or sha256(path) != before:
            raise FinalError('Assignment-4 budget ledger differs from 930/930; stop (owner review).', bad)
        return before, a4, total

    def acquire(self, run_id):
        super().acquire(run_id)
        try:
            v2_sha, a4, total = self.verify_v2()
            base = [e for e in self._entries() if e.get('type') == 'V2_BASELINE']
            if base:
                if any(e['v2_ledger_sha256'] != v2_sha for e in base):
                    raise FinalError('Assignment-4 ledger changed since the assignment-5 baseline; stop.',
                                     'V2_LEDGER_CHECK_FAILED')
            else:
                self._append({'type': 'V2_BASELINE', 'v2_ledger_sha256': v2_sha, 'v2_consumed_assignment4': a4,
                              'v2_consumed_total': total, 'run_id': self._run, 'utc': _now()})
        except BaseException:
            self.release()
            raise

    def partition_opened(self, part):
        return any(e.get('type') == 'PARTITION_OPENED' and e.get('partition') == part for e in self._entries())

    def mark_partition(self, part):
        if self.partition_opened(part):
            raise FinalError('This partition was already opened once; it is never opened again; stop.',
                             'PARTITION_ALREADY_OPENED')
        self._append({'type': 'PARTITION_OPENED', 'partition': part, 'run_id': self._run, 'utc': _now()})


# ---------------------------------------------------------------- locks and authorizations
def current_final_file_hashes(root=None):
    root = Path(root or cfg.ROOT)
    return {f: sha256(root / f) for f in FINAL_LOCK_FILES}


def verify_final_lock(base_lock_sha256, model_lock_sha256, lock_path=None, root=None):
    root = Path(root or cfg.ROOT)
    lock_path = Path(lock_path or FINAL_LOCK_FILE)
    bad = 'INTEGRITY_CHECK_FAILED'
    if not lock_path.is_file():
        raise FinalError('Final extension lock missing; stop.', bad)
    rec = json.loads(lock_path.read_text(encoding='utf-8'))
    if rec.get('extends_base_code_lock_sha256') != base_lock_sha256 or \
            rec.get('extends_model_lock_sha256') != model_lock_sha256:
        raise FinalError('Final extension was built on a different base or model lock; stop.', bad)
    files = rec.get('files', {})
    if set(files) != set(FINAL_LOCK_FILES):
        raise FinalError('Final extension lock lists unexpected files; stop.', bad)
    if any(not (root / f).is_file() or sha256(root / f) != h for f, h in files.items()):
        raise FinalError('A final extension file differs from its lock; stop.', bad)
    return sha256(lock_path)


COMMON_AUTH_KEYS = pm.COMMON_AUTH_KEYS + ('final_lock_sha256',)
RUN_BINDING_KEYS = ('evaluate_run_valid_sha256', 'exploration_run_valid_sha256', 'selection_run_valid_sha256',
                    'dev_run_valid_sha256', 'final_fit_run_valid_sha256', 'final_permutation_run_valid_sha256',
                    'final_test_run_valid_sha256', 'sample2_record_sha256')
_ONCE = ' This authorization is single use.'
AUTH_SPECS = {
    SELECT_MODE: {'type': 'YOUTHSHIELD_FINAL_SELECTION_AUTHORIZATION',
                  'extra': ('evaluate_run_valid_sha256', 'exploration_run_valid_sha256'),
                  'statement': 'I, the project owner, explicitly authorize one final selection from the given valid '
                               'evaluation run under the predefined protocol rule, without any fit, test or sample-2 '
                               'data. Outputs stay private.' + _ONCE},
    PERM_MODE: {'type': 'YOUTHSHIELD_FINAL_PERMUTATION_AUTHORIZATION',
                'extra': ('selection_run_valid_sha256', 'exploration_run_valid_sha256', 'dev_run_valid_sha256'),
                'statement': 'I, the project owner, explicitly authorize one grouped permutation run on dev '
                             'out-of-fold data with the stored outer pipelines for the pairs named by the given '
                             'selection run, without any fit, test or sample-2 data. Outputs stay private.' + _ONCE},
    FIT_MODE: {'type': 'YOUTHSHIELD_FINAL_FIT_AUTHORIZATION',
               'extra': ('selection_run_valid_sha256', 'dev_run_valid_sha256', 'max_real_fit_attempts'),
               'statement': 'I, the project owner, explicitly authorize one final three-fold tuning and refit run on '
                            'the verified DEV partition for the pairs named by the given selection run, within the '
                            'fixed grid and a hard limit of 26 real fit attempts, without test or sample-2 data. '
                            'Failed attempts count.' + _ONCE},
    TEST_MODE: {'type': 'YOUTHSHIELD_FINAL_TEST_AUTHORIZATION',
                'extra': ('final_fit_run_valid_sha256', 'final_permutation_run_valid_sha256', 'archive_sha256'),
                'statement': 'I, the project owner, explicitly authorize the single evaluation of the locked test '
                             'partition with the frozen final pipeline of the given final-fit run, after the given '
                             'permutation run, without any fit. The test partition is opened once. Outputs stay '
                             'private.' + _ONCE},
    S2_MODE: {'type': 'YOUTHSHIELD_FINAL_SAMPLE2_AUTHORIZATION',
              'extra': ('final_fit_run_valid_sha256', 'final_permutation_run_valid_sha256', 'archive_sha256'),
              'statement': 'I, the project owner, explicitly authorize the single sample-2 additional validation '
                           'with the frozen E2 pipeline of the given final-fit run, after the given permutation run, '
                           'without any fit. Sample 2 is opened once. Outputs stay private.' + _ONCE},
    EXPORT_MODE: {'type': 'YOUTHSHIELD_FINAL_REPORT_EXPORT_AUTHORIZATION',
                  'extra': ('selection_run_valid_sha256', 'final_permutation_run_valid_sha256',
                            'final_test_run_valid_sha256', 'sample2_record_sha256', 'sample2_status'),
                  'statement': 'I, the project owner, explicitly authorize one export of share candidates from the '
                               'given final runs, without any fit or data access. The export is not a sharing '
                               'approval; every output needs its own disclosure review.' + _ONCE},
}


def template_path(mode):
    return cfg.CONFIG / f'{mode.lower()}_authorization.TEMPLATE.json'


def check_auth_values(a, expected):
    h = guard._h
    for k, v in expected.items():
        got = a[k]
        ok = (got == v and type(got) is type(v)) if v is None or (isinstance(v, int) and not isinstance(v, bool)) \
            else h(got) == h(v)
        if not ok:
            raise guard.GuardError('Final authorization is bound to a different code, run or limit; refused.')


def validate_final_authorization(path, mode, expected, protocol_sha256=None, clearance_sha256=None):
    """Before the interactive confirmation: schema, owner statement, date, protocol/clearance, locks, G1 record,
    archive and limits. Run bindings are checked for form only; values are compared after the confirmation."""
    spec = AUTH_SPECS[mode]
    if Path(path).resolve() == template_path(mode).resolve():
        raise guard.GuardError('The template is not an authorization; refused.')
    p = Path(path)
    if not p.is_file():
        raise guard.GuardError('Final authorization file not found; refused.')
    raw = p.read_bytes()                                # one read: the hashed bytes are the validated bytes
    try:
        a = json.loads(raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise guard.GuardError('Final authorization file is not valid JSON; refused.') from None
    if not isinstance(a, dict) or set(a) != set(COMMON_AUTH_KEYS) | set(spec['extra']):
        raise guard.GuardError('Final authorization fields differ from the required schema; refused.')
    if a['authorization_type'] != spec['type'] or a['version'] != 1 or a['mode'] != mode:
        raise guard.GuardError('Final authorization type, version or mode not recognised; refused.')
    if a['status'] != 'AUTHORIZED' or a['authorized_by'] != 'project_owner' or a['statement'] != spec['statement']:
        raise guard.GuardError('Final authorization is not a valid project-owner authorization; refused.')
    guard._check_date(a['date'], 'Final authorization')
    h = guard._h
    if h(a['protocol_sha256']) != (protocol_sha256 or cfg.binding_hash('protocol')) or \
            h(a['clearance_sha256']) != (clearance_sha256 or cfg.binding_hash('clearance')):
        raise guard.GuardError('Final authorization is bound to a different protocol/clearance version; refused.')
    if any(k in expected for k in RUN_BINDING_KEYS):
        raise guard.GuardError('Run bindings are compared only after the confirmation; refused.')
    for k in spec['extra']:
        if k in RUN_BINDING_KEYS and not (isinstance(a[k], str) and re.fullmatch(r'[0-9a-fA-F]{64}', a[k])):
            raise guard.GuardError('Final authorization run binding is not a SHA-256 value; refused.')
    if 'sample2_status' in spec['extra'] and a['sample2_status'] not in (S2_COMPLETED, S2_NOT_COMPLETED):
        raise guard.GuardError('Final authorization sample-2 status not recognised; refused.')
    check_auth_values(a, expected)
    return a, hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- run plumbing
def _bind(rec, keys, values, what):
    if any(rec['inputs'].get(k) != values[k] for k in keys):
        raise FinalError(f'{what} belongs to different inputs; stop.', 'INPUT_VERIFICATION_FAILED')


def _same_code(rec, what):
    """Runs of this extension must have been produced by the same extension and model files that run now."""
    if rec['inputs'].get('final_files_sha256') != current_final_file_hashes() or \
            rec['inputs'].get('model_files_sha256') != pm.current_model_file_hashes():
        raise FinalError(f'Extension or model files changed since the {what}; stop.', 'INTEGRITY_CHECK_FAILED')


def _common_inputs(auth_sha, final_lock_sha, model_lock_sha, g1_sha):
    return {'authorization_sha256': auth_sha, 'final_lock_sha256': final_lock_sha,
            'final_files_sha256': current_final_file_hashes(), 'model_lock_sha256': model_lock_sha,
            'model_files_sha256': pm.current_model_file_hashes(), 'g1_record_sha256': g1_sha}


def _execute(mode, out_base, ledger, body):
    """One run folder, the run lock for the whole run, RUN_VALID last; any failure leaves RUN_INVALID."""
    run_dir = new_run_dir(out_base, mode)
    try:
        ledger.acquire(run_dir.name)
    except pm.ModelError as exc:
        mark_invalid(run_dir, mode, private_reason(exc))
        raise
    try:
        files, inputs, summary = body(run_dir)
        finalize_valid(run_dir, mode, files, inputs)
    except BaseException as exc:
        if not (run_dir / 'RUN_VALID.json').exists() and not (run_dir / 'RUN_INVALID.json').exists():
            mark_invalid(run_dir, mode, private_reason(exc), getattr(exc, 'failed', ()))
        raise
    finally:
        ledger.release()
    return run_dir, summary


def _summary(mode, **extra):
    return dict({'stage': mode, 'status': 'VALID', 'integrity_checks_passed': True, 'environment_check_passed': True,
                 'participant_rows_printed': 0, 'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}, **extra)


@dataclass(frozen=True)
class RunBundle:
    """One verified read of a finished run (same checks as the locked verify_valid_run, but every file is read
    once: the bytes that are hashed are the bytes that are used). `blobs` holds only the files asked for; the
    other listed files are hashed while streaming and not kept (their values are never used)."""
    path: Path
    mode: str
    rec: dict
    sha: str
    blobs: dict

    def json(self, name):
        return json.loads(self.blobs[name].decode('utf-8'))


def _stream_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_run(d, mode, keep=None):
    """keep: None keeps every listed file; otherwise only the named files are kept in memory."""
    d = Path(d)
    bad = 'INPUT_VERIFICATION_FAILED'
    marker = d / 'RUN_VALID.json'
    if (d / 'RUN_INVALID.json').exists() or not marker.is_file():
        raise FinalError(f'No valid {mode} run at the given location; stop.', bad)
    raw = marker.read_bytes()
    try:
        rec = json.loads(raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise FinalError('Run record is not valid JSON; stop.', bad) from None
    if not isinstance(rec, dict) or rec.get('status') != 'VALID' or rec.get('mode') != mode or \
            not isinstance(rec.get('files'), dict) or not isinstance(rec.get('inputs'), dict):
        raise FinalError(f'Run is not a valid {mode} run; stop.', bad)
    if rec.get('code_sha256') != p2_qc.code_hashes():
        raise FinalError(f'Application code changed since the {mode} run; stop.', 'INTEGRITY_CHECK_FAILED')
    blobs = {}
    for name, h in rec['files'].items():
        p = d / name
        if not p.is_file():
            raise FinalError('A run output is missing; stop.', bad)
        if keep is None or name in keep:
            b = p.read_bytes()
            got = hashlib.sha256(b).hexdigest()
            blobs[name] = b
        else:
            got = _stream_sha(p)
        if got != h:
            raise FinalError('A run output changed after finalization; stop.', bad)
    if keep is not None and set(keep) - set(blobs):
        raise FinalError('A required run output is not listed in its record; stop.', bad)
    return RunBundle(d, mode, rec, hashlib.sha256(raw).hexdigest(), dict(blobs))


def _vrun(d, mode, bundles=None, key=None, keep=None):
    """The bundle already read for the authorization comparison is reused (no second read); otherwise one read."""
    if bundles is not None and key in bundles:
        b = bundles[key]
        if b.mode != mode or Path(b.path).resolve() != Path(d).resolve():
            raise FinalError('Run record and authorization binding refer to different runs; stop.',
                             'INPUT_VERIFICATION_FAILED')
        return b
    return read_run(d, mode, keep)


def predict_pair(model, pair, X):
    if pair == 'Dummy':
        return pm.validate_predictions(model.predict(np.zeros((len(X), 1))))
    return pm.validate_predictions(model.predict(X[pm.block_columns(pair.split('_')[0])]))


def fixed_model_metrics(y, mu, pair, seed):
    """Protocol 4 with R = 1 (fixed model): MPD, MAE, single Spearman, calibration means; bootstrap with the given
    seed. Private; D2, null and Dummy values are never share candidates (K5-3)."""
    P = np.asarray(mu, dtype=float)[None, :]
    with pm.single_thread():
        metrics = ev.pair_metrics(y, P, learner=pair != 'Dummy')
        boot = ev.bootstrap(y, {pair: P}, seed=seed, contrasts=())
    return metrics, boot


# ---------------------------------------------------------------- F1 final selection
def run_selection(evaluate_dir, exploration_dir, out_base, ledger, auth_sha, common, bound=None):
    b_eval = _vrun(evaluate_dir, pm.EVAL_MODE, bound, 'evaluate_run_valid_sha256', keep={ev.METRICS_FILE})
    b_expl = _vrun(exploration_dir, pm.MODE, bound, 'exploration_run_valid_sha256', keep=())
    eval_rec, eval_sha, expl_rec, expl_sha = b_eval.rec, b_eval.sha, b_expl.rec, b_expl.sha
    if eval_rec['inputs'].get('exploration_run_valid_sha256') != expl_sha:
        raise FinalError('Evaluate run belongs to a different exploration run; stop.', 'INPUT_VERIFICATION_FAILED')
    if expl_rec['inputs'].get('model_files_sha256') != pm.current_model_file_hashes():
        raise FinalError('Model files changed since the exploration run; stop.', 'INTEGRITY_CHECK_FAILED')
    metrics = b_eval.json(ev.METRICS_FILE)
    mpd = {m: float(metrics['pairs'][m]['mpd']) for m in pm.PRED_COLUMNS}
    chain = {k: expl_rec['inputs'][k] for k in ('ingest_run_valid_sha256', 'split_run_valid_sha256',
                                                'dev_run_valid_sha256', 'allowlist_lock_sha256', 'index_sha256',
                                                'dev_keys_sha256')}

    def body(run_dir):
        ledger.mark_authorization(auth_sha, SELECT_MODE)
        final = select_pair(mpd, PREFERENCE)
        e2 = select_pair(mpd, E2_PREFERENCE)
        record = {'final_pair': final, 'e2_pair': e2, 'explain_pairs': explain_pairs(final),
                  'fit_pairs': fit_pairs(final, e2), 'planned_fit_attempts': len(fit_plan(final, e2)),
                  'budget_assignment5': BUDGET, 'tie_tolerance': pm.TIE_TOL,
                  'rule': 'minimum dev out-of-fold MPD; ties within 1e-12 by Dummy > Poisson > HGB, then fewer '
                          'blocks; Dummy represents E1; E2 among Dummy, E2_Poisson, E2_HGB with the same rule',
                  'preference': list(PREFERENCE), 'e2_preference': list(E2_PREFERENCE),
                  'note': 'Selection scores are optimistic (selection on the same out-of-fold data); the locked test '
                          'is the final check only. MPD values here are private.',
                  'candidates_mpd_private': mpd}
        write_json(run_dir, SELECTION_FILE, record)
        inputs = dict(chain, evaluate_run_valid_sha256=eval_sha, exploration_run_valid_sha256=expl_sha, **common)
        return [SELECTION_FILE], inputs, _summary(SELECT_MODE)

    return _execute(SELECT_MODE, out_base, ledger, body)


def load_selection(selection_dir, bound=None):
    b = _vrun(selection_dir, SELECT_MODE, bound, 'selection_run_valid_sha256')
    rec, sha = b.rec, b.sha
    _same_code(rec, 'selection run')
    sel = b.json(SELECTION_FILE)
    if sel['final_pair'] not in PREFERENCE or sel['e2_pair'] not in E2_PREFERENCE or \
            sel['explain_pairs'] != explain_pairs(sel['final_pair']) or \
            sel['fit_pairs'] != fit_pairs(sel['final_pair'], sel['e2_pair']):
        raise FinalError('Selection record is inconsistent with the rule; stop.', 'INPUT_VERIFICATION_FAILED')
    return rec, sha, sel


def _check_dev(shas, bound):
    """The locked loader reads the dev run itself; its RUN_VALID hash must equal the authorized bundle's."""
    if bound is not None and 'dev_run_valid_sha256' in bound and bound['dev_run_valid_sha256'].sha != \
            shas['dev_run_valid_sha256']:
        raise FinalError('A run record changed after the authorization check; stop.', 'INPUT_VERIFICATION_FAILED')


MAIN_ALIASES = ('EmptyTrainingColumnToZero',)     # the only class pickled under __main__ by the exploration run


@contextmanager
def _main_class_aliases():
    """While one stored assignment-4 model is unpickled, __main__ also exposes the locked p2_model class(es)
    named in MAIN_ALIASES. The previous state of __main__ is restored on exit, also when unpickling fails. A
    different object already bound to such a name in __main__ is a conflict and stops the run."""
    main = sys.modules['__main__']
    missing = object()
    saved = {n: getattr(main, n, missing) for n in MAIN_ALIASES}
    if any(v is not missing and v is not getattr(pm, n) for n, v in saved.items()):
        raise FinalError('__main__ defines a different class under a model class name; stop.', 'INTEGRITY_CHECK_FAILED')
    try:
        for n in MAIN_ALIASES:
            setattr(main, n, getattr(pm, n))
        yield
    finally:
        for n, v in saved.items():
            if v is missing:
                if hasattr(main, n):
                    delattr(main, n)
            else:
                setattr(main, n, v)


def _load_bundle_model(bundle, entry):
    """Replaces the locked load_model (hash, then a second read): the model is loaded from the verified bytes.
    Stored assignment-4 models may refer to __main__ classes; see _main_class_aliases."""
    b = bundle.blobs.get(entry['file'])
    if b is None or hashlib.sha256(b).hexdigest() != entry['sha256']:
        raise FinalError('A stored model differs from its manifest; stop.', 'INPUT_VERIFICATION_FAILED')
    with _main_class_aliases():
        return joblib.load(io.BytesIO(b))


CHAIN_KEYS = ('ingest_run_valid_sha256', 'split_run_valid_sha256', 'dev_run_valid_sha256', 'allowlist_lock_sha256',
              'index_sha256', 'dev_keys_sha256')


# ---------------------------------------------------------------- F5 grouped permutation (no fit)
def run_final_permutation(selection_dir, exploration_dir, dev_dir, split_dir, ingest_dir, lock_path, out_base, ledger,
                          auth_sha, common, expected_n=cfg.EXPECTED_DEV, bound=None):
    sel_rec, sel_sha, sel = load_selection(selection_dir, bound)
    b_expl = _vrun(exploration_dir, pm.MODE, bound, 'exploration_run_valid_sha256')     # models kept as bytes
    expl_rec, expl_sha = b_expl.rec, b_expl.sha
    if sel_rec['inputs'].get('exploration_run_valid_sha256') != expl_sha:
        raise FinalError('Selection run belongs to a different exploration run; stop.', 'INPUT_VERIFICATION_FAILED')
    if expl_rec['inputs'].get('model_files_sha256') != pm.current_model_file_hashes():
        raise FinalError('Model files changed since the exploration run; stop.', 'INTEGRITY_CHECK_FAILED')
    data, cv, _, shas = pm.load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n)
    _check_dev(shas, bound)
    _bind(expl_rec, CHAIN_KEYS, shas, 'Exploration run')
    _bind(sel_rec, CHAIN_KEYS, shas, 'Selection run')
    manifest = b_expl.json(pm.MODEL_MANIFEST)['models']
    entries = {(m['outer_j'], m['pair']): m for m in manifest}
    pairs = sel['explain_pairs']

    def body(run_dir):
        ledger.mark_authorization(auth_sha, PERM_MODE)
        y = np.asarray(data.y)
        results = {}
        for pair in pairs:
            cols = pm.block_columns(pair.split('_')[0])
            groups = xai.permutation_groups(cols)
            folds = []
            with pm.single_thread():
                for j in range(len(cv)):
                    va = cv.outer(j)[1]
                    model = _load_bundle_model(b_expl, entries[(j, pair)])
                    with pm._Watch():
                        _, inc = xai.permute_fold(model, data.X.iloc[va][cols], y[va], groups,
                                                  xai.fold_permutations(j, len(va)))
                    folds.append((len(va), inc))
            results[pair] = {'groups': {lvl: {g: list(c) for g, c in groups[lvl].items()} for lvl in xai.LEVELS},
                             'importance': xai.aggregate(folds)}
        write_json(run_dir, PERM_FILE, {'pairs': results, 'notes': xai.NOTES, 'seed_base': pm.SEED_PERM_BASE,
                                        'n_permutations': pm.N_PERMUTATIONS,
                                        'dummy_note': 'Dummy has zero importance and is not permuted (protocol 6).'})
        inputs = dict(shas, selection_run_valid_sha256=sel_sha, exploration_run_valid_sha256=expl_sha,
                      pairs=list(pairs), **common)
        return [PERM_FILE], inputs, _summary(PERM_MODE)

    return _execute(PERM_MODE, out_base, ledger, body)


# ---------------------------------------------------------------- F2-F4 final split, tuning, refit, freeze
def run_final_fits(X, y, folds, final_pair, e2_pair, ledger, clock=time.perf_counter):
    """Serial loop over fit_plan; every attempt is recorded before its fit call."""
    kinds = pm.column_kinds()
    y = np.asarray(y)
    n = len(y)
    attempts, inner, models, chosen, train_mpd = [], [], {}, {}, {}
    seq = 0

    def attempt(kind, pair, cand, k, n_train):
        nonlocal seq
        seq += 1
        info = {'seq': seq, 'kind': kind, 'pair': pair, 'candidate': cand, 'fold': k, 'n_train': int(n_train)}
        ledger.record_attempt(STAGE, info)
        return info

    def log(info, est, t0, w, X_eval=None):
        info.update(seconds=round(clock() - t0, 4), warnings=w.categories(),
                    params=est.get_params() if isinstance(est, DummyRegressor) else est[-1].get_params(),
                    unknown_category_rows={} if X_eval is None else pm.unknown_category_counts(est, X_eval))
        attempts.append(info)

    for pair in fit_pairs(final_pair, e2_pair):
        if pair == 'Dummy':
            info = attempt('REFIT', pair, 'D0', None, n)
            t0 = clock()
            with pm._Watch() as w:
                est = DummyRegressor(strategy='mean').fit(np.zeros((n, 1)), y)
                mu = pm.validate_predictions(est.predict(np.zeros((n, 1))))
            log(info, est, t0, w)
            models[pair], chosen[pair] = est, 'D0'
            train_mpd[pair] = pm.require_finite(float(pm.individual_deviance(y, mu).mean()), 'training deviance')
            continue
        b, f = pair.split('_')
        cols = pm.block_columns(b)
        Xb = X[cols]
        losses = {}
        for c in pm.candidate_order(f):
            base = pm.build_pipeline(f, c, cols, kinds)
            total = 0.0
            for k, (a, v) in enumerate(folds):
                info = attempt('INNER', pair, c, k, len(a))
                t0 = clock()
                with pm._Watch() as w:
                    est = clone(base).fit(Xb.iloc[a], y[a])
                    mu = est.predict(Xb.iloc[v])
                total += float(pm.individual_deviance(y[v], mu).sum())
                log(info, est, t0, w, Xb.iloc[v])
            losses[c] = pm.require_finite(total / n, 'inner loss')
            inner.append({'pair': pair, 'candidate': c, 'inner_loss': losses[c]})
        ch = pm.select_candidate(losses, pm.candidate_order(f))
        info = attempt('REFIT', pair, ch, None, n)
        t0 = clock()
        with pm._Watch() as w:
            est = clone(pm.build_pipeline(f, ch, cols, kinds)).fit(Xb, y)
            mu = pm.validate_predictions(est.predict(Xb))
        log(info, est, t0, w, Xb)
        models[pair], chosen[pair] = est, ch
        train_mpd[pair] = pm.require_finite(float(pm.individual_deviance(y, mu).mean()), 'training deviance')
    return {'attempts': attempts, 'inner': inner, 'models': models, 'chosen': chosen, 'train_mpd': train_mpd}


def run_final_fit(selection_dir, dev_dir, split_dir, ingest_dir, lock_path, out_base, ledger, auth_sha, common,
                  expected_n=cfg.EXPECTED_DEV, bound=None):
    sel_rec, sel_sha, sel = load_selection(selection_dir, bound)
    data, _, lock_rec, shas = pm.load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n)
    _check_dev(shas, bound)
    _bind(sel_rec, CHAIN_KEYS, shas, 'Selection run')
    final, e2 = sel['final_pair'], sel['e2_pair']

    def body(run_dir):
        y = np.asarray(data.y)
        with pm.single_thread():
            try:                                            # F2 + budget: everything before the first fit
                check_dev_frame(data.X, y, lock_rec['columns'], expected_n)
                folds, index_sha = final_three_fold(y)
                planned = len(fit_plan(final, e2))
                if planned > BUDGET or planned != sel['planned_fit_attempts']:
                    raise FinalError('Planned fit attempts exceed 26 or differ from the selection record; stop.')
            except FinalError as exc:
                if exc.category is None:
                    exc.category = 'PREFIT_CHECK_FAILED'
                raise
            if ledger.remaining(STAGE) < planned:
                raise FinalError('Remaining assignment-5 budget is below the planned attempts; stop (no extension).',
                                 'BUDGET_EXHAUSTED')
            write_json(run_dir, SPLIT_FILE, {'seed': SEED_FINAL, 'n_splits': cfg.INNER_SPLITS,
                                             'strata': 'min(y, 3)', 'index_sha256': index_sha,
                                             'folds': [{'train': a.tolist(), 'val': b.tolist()} for a, b in folds]})
            consumed_before = ledger.consumed(STAGE)
            ledger.mark_authorization(auth_sha, FIT_MODE)
            res = run_final_fits(data.X, y, folds, final, e2, ledger)
        consumed = ledger.consumed(STAGE) - consumed_before
        if consumed != planned or len(res['attempts']) != planned:
            raise FinalError('Recorded fit attempts differ from the plan; stop.')
        (run_dir / MODELS_DIR).mkdir(exist_ok=False)
        models = {}
        for pair, est in res['models'].items():
            rel = f'{MODELS_DIR}/final_{pair}.joblib'
            joblib.dump(est, run_dir / rel)
            models[pair] = {'file': rel, 'sha256': sha256(run_dir / rel), 'candidate': res['chosen'][pair]}
        with (run_dir / ATTEMPTS_FILE).open('x', encoding='utf-8') as fh:
            json.dump(res['attempts'], fh, indent=1, sort_keys=True, default=str)
        write_json(run_dir, INNER_FILE, {'inner_losses': res['inner'], 'training_mpd_private': res['train_mpd'],
                                         'inner_loss': 'sum of the three validation folds individual deviances / N_dev'})
        freeze = {'selection_run_valid_sha256': sel_sha, 'final_pair': final, 'e2_pair': e2,
                  'explain_pairs': sel['explain_pairs'], 'final_split_index_sha256': index_sha,
                  'split_file_sha256': sha256(run_dir / SPLIT_FILE), 'models': models,
                  'design': {'poisson_fixed': pm.POISSON_FIXED, 'poisson_grid': pm.POISSON_GRID,
                             'hgb_fixed': pm.HGB_FIXED, 'hgb_grid': pm.HGB_GRID, 'tie_tolerance': pm.TIE_TOL},
                  'environment': {'python': platform.python_version(),
                                  'freeze_sha256': canonical_hash(pm.installed_freeze())},
                  'note': 'Frozen before the locked test is opened (protocol 8); nothing changes after test results.'}
        write_json(run_dir, FREEZE_FILE, freeze)
        files = [SPLIT_FILE, ATTEMPTS_FILE, INNER_FILE, FREEZE_FILE] + [m['file'] for m in models.values()]
        inputs = dict(shas, selection_run_valid_sha256=sel_sha, final_split_index_sha256=index_sha,
                      planned_fit_attempts=planned, **common)
        return files, inputs, _summary(FIT_MODE, fit_attempts_planned=planned, fit_attempts_this_run=consumed,
                                       fit_attempts_consumed_assignment5=ledger.consumed(STAGE),
                                       budget_assignment5=BUDGET)

    return _execute(FIT_MODE, out_base, ledger, body)


# ---------------------------------------------------------------- F6 / F7 preconditions (before any private row)
def verify_final_chain(fit_dir, perm_dir, bound=None):
    """Both runs valid, produced by the current extension and model files, bound to the SAME selection run;
    the permutation covered exactly the pairs the selection named; frozen model files unchanged."""
    b_fit = _vrun(fit_dir, FIT_MODE, bound, 'final_fit_run_valid_sha256')
    b_perm = _vrun(perm_dir, PERM_MODE, bound, 'final_permutation_run_valid_sha256', keep=())
    fit_rec, perm_rec = b_fit.rec, b_perm.rec
    _same_code(fit_rec, 'final-fit run')
    _same_code(perm_rec, 'permutation run')
    freeze = b_fit.json(FREEZE_FILE)
    sel_sha = fit_rec['inputs'].get('selection_run_valid_sha256')
    if not sel_sha or perm_rec['inputs'].get('selection_run_valid_sha256') != sel_sha or \
            freeze.get('selection_run_valid_sha256') != sel_sha:
        raise FinalError('Final-fit and permutation runs belong to different selection runs; stop.',
                         'PRECONDITION_FAILED')
    if perm_rec['inputs'].get('pairs') != explain_pairs(freeze['final_pair']) or \
            freeze.get('explain_pairs') != explain_pairs(freeze['final_pair']):
        raise FinalError('Permutation run did not cover the pairs named by the selection; stop.', 'PRECONDITION_FAILED')
    for k in CHAIN_KEYS:
        if fit_rec['inputs'].get(k) != perm_rec['inputs'].get(k):
            raise FinalError('Final-fit and permutation runs use different inputs; stop.', 'PRECONDITION_FAILED')
    for pair, m in freeze['models'].items():
        if fit_rec['files'].get(m['file']) != m['sha256']:
            raise FinalError('A frozen model differs from the freeze record; stop.', 'PRECONDITION_FAILED')
    return b_fit, b_perm.sha, freeze


def _load_frozen(b_fit, freeze, pair):
    """From the verified bytes of the final-fit bundle (no second read)."""
    m = freeze['models'][pair]
    b = b_fit.blobs.get(m['file'])
    if b is None or hashlib.sha256(b).hexdigest() != m['sha256']:
        raise FinalError('A frozen model differs from the freeze record; stop.', 'PRECONDITION_FAILED')
    return joblib.load(io.BytesIO(b))


def read_scope_lock(lock_path, ingest_sha):
    """Same checks as the locked al.verify_lock, but the lock file is read once (its hash is the hash of the bytes
    that are parsed). The proposal file is only hashed, never used."""
    bad = 'INPUT_VERIFICATION_FAILED'
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        raise FinalError('No feature-scope lock found; stop.', bad)
    raw = lock_path.read_bytes()
    try:
        rec = json.loads(raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise FinalError('Feature-scope lock is not valid JSON; stop.', bad) from None
    proposal = lock_path.parent / str(rec.get('allowlist_file', ''))
    if rec.get('status') != al.LOCK_STATUS or rec.get('final_d2_acceptance') is not False or \
            not proposal.is_file() or _stream_sha(proposal) != rec.get('allowlist_sha256'):
        raise FinalError('Feature-scope lock invalid or locked file changed; stop.', bad)
    if rec.get('columns') != al.block_inputs('E4', rec.get('include_conditional_sd9')):
        raise FinalError('Locked columns differ from the specification; stop.', bad)
    if rec.get('ingest_run_valid_sha256') != ingest_sha:
        raise FinalError('Feature-scope lock belongs to a different QC run; stop.', bad)
    al.assert_no_leakage(rec['columns'])
    return rec, hashlib.sha256(raw).hexdigest()


def _ingest_and_lock(fit_rec, ingest_dir, lock_path, keep):
    """Ingest run read once (only the files named in `keep` are retained); feature-scope lock read once; both
    must be the ones the final-fit run was built on."""
    b_ing = read_run(ingest_dir, 'INGEST_QC', keep=keep)
    lock_rec, lock_sha = read_scope_lock(lock_path, b_ing.sha)
    _bind(fit_rec, ('ingest_run_valid_sha256', 'allowlist_lock_sha256'),
          {'ingest_run_valid_sha256': b_ing.sha, 'allowlist_lock_sha256': lock_sha}, 'Final-fit run')
    return b_ing, lock_rec, lock_sha


# ---------------------------------------------------------------- row-selective reader (single opening)
def _runs(positions):
    """Contiguous (start, length) runs of sorted row positions."""
    out = []
    for p in positions:
        if out and p == out[-1][0] + out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([int(p), 1])
    return [(a, n) for a, n in out]


def read_sample_rows(archive, sample, expected=EXPECTED, schema=None, reader=None, tmp_root=None):
    """Single-opening rule: F6
    materializes only main-sample rows, F7 only sample-2 rows. QC-00 before and after, metadata-only QC-01 and the locked column set as in the locked minimal reader;
    then the SAMPLE column of every row (the only value read from rows of the other subsample) and, run by run,
    the load columns of the requested subsample's rows only (row_offset / row_limit). Index = source row
    position, as in the locked reader."""
    if reader is None:
        import pyreadstat
        reader = pyreadstat.read_sav
    if schema is None:
        schema = rd.load_expected_schema()
    bad = 'INPUT_VERIFICATION_FAILED'
    verify_archive(archive, expected)
    with rd.private_sav_copy(archive, expected, tmp_root) as sav:
        empty, meta = reader(str(sav), metadataonly=True, user_missing=True, apply_value_formats=False)
        if len(empty) != 0:
            raise FinalError('Metadata-only read returned rows; stop.', bad)
        rd.check_schema(meta, schema, expected)
        allowed = rd.load_columns()
        cols = [n for n in meta.column_names if n in allowed]
        if set(cols) != allowed or 'SAMPLE' not in cols:
            raise FinalError('Required source columns missing from the schema; stop.', bad)
        rd.check_load_set(cols)
        smp, _ = reader(str(sav), usecols=['SAMPLE'], user_missing=True, apply_value_formats=False,
                        disable_datetime_conversion=True)
        if list(smp.columns) != ['SAMPLE'] or len(smp) != expected['rows']:
            raise FinalError('Subsample column read returned an unexpected shape; stop.', bad)
        s = smp['SAMPLE'].to_numpy(dtype=float)
        del smp
        partition_ok = bool(np.isin(s, [cfg.MAIN_SAMPLE, cfg.SAMPLE2]).all())
        parts = []
        for start, length in _runs(np.flatnonzero(s == sample)):
            df, _ = reader(str(sav), usecols=cols, row_offset=start, row_limit=length, user_missing=True,
                           apply_value_formats=False, disable_datetime_conversion=True)
            if list(df.columns) != cols or len(df) != length or not (df['SAMPLE'] == sample).all():
                raise FinalError('Row-selective read returned unexpected rows; stop.', bad)
            df.index = pd.RangeIndex(start, start + length)
            parts.append(df)
    verify_archive(archive, expected)
    out = pd.concat(parts) if parts else pd.DataFrame(columns=cols)
    return out, partition_ok


# ---------------------------------------------------------------- F6 locked test (opened once)
def run_final_test(fit_dir, perm_dir, archive, ingest_dir, split_dir, lock_path, out_base, ledger, auth_sha, common, *,
                   expected=EXPECTED, schema=None, reader=None, tmp_root=None,
                   expected_main=cfg.EXPECTED_MAIN_ELIGIBLE, expected_test=cfg.EXPECTED_TEST, bound=None):
    b_fit, perm_sha, freeze = verify_final_chain(fit_dir, perm_dir, bound)
    fit_rec, fit_sha = b_fit.rec, b_fit.sha
    b_ing, lock_rec, lock_sha = _ingest_and_lock(fit_rec, ingest_dir, lock_path, keep={'cohort_manifest_private.csv'})
    b_split = read_run(split_dir, 'SPLIT', keep={'split_manifest_private.json'})
    if b_split.rec['inputs'].get('ingest_run_valid_sha256') != b_ing.sha:
        raise FinalError('Split run does not belong to the given ingest run; stop.', 'INPUT_VERIFICATION_FAILED')
    _bind(fit_rec, ('split_run_valid_sha256',), {'split_run_valid_sha256': b_split.sha}, 'Final-fit run')
    plan = b_split.json('split_manifest_private.json')
    ingest_manifest = pd.read_csv(io.BytesIO(b_ing.blobs['cohort_manifest_private.csv']))
    verify_archive(archive, expected)                 # a wrong archive is refused before the partition is opened
    pair = freeze['final_pair']
    inputs = dict(final_fit_run_valid_sha256=fit_sha, final_permutation_run_valid_sha256=perm_sha,
                  selection_run_valid_sha256=freeze['selection_run_valid_sha256'],
                  ingest_run_valid_sha256=b_ing.sha, split_run_valid_sha256=b_split.sha,
                  allowlist_lock_sha256=lock_sha, archive_sha256=expected['zip_sha256'], **common)

    def body(run_dir):
        if ledger.partition_opened('TEST'):         # refused before the authorization is consumed
            raise FinalError('This partition was already opened once; it is never opened again; stop.',
                             'PARTITION_ALREADY_OPENED')
        ledger.mark_authorization(auth_sha, TEST_MODE)
        ledger.mark_partition('TEST')                   # written before the first test row is read
        main, ok = read_sample_rows(archive, cfg.MAIN_SAMPLE, expected, schema=schema, reader=reader,
                                    tmp_root=tmp_root)
        if not ok:
            raise FinalError('Subsample partition differs from the ingest record; stop.', 'INPUT_VERIFICATION_FAILED')
        cohort = co.build_main_cohort(main, expected_main)
        del main
        m = co.row_order_record(cohort)
        if iso._manifest_hash(m) != iso._manifest_hash(ingest_manifest):
            raise FinalError('QC-20 failed: cohort no longer reproduces the ingest manifest; stop.',
                             'INPUT_VERIFICATION_FAILED')
        rows = plan['test_source_rows']
        frame = cohort.frame.loc[rows]
        y = cohort.y.loc[rows].to_numpy()
        keys = cohort.keys.loc[rows].to_numpy(dtype=float)
        del cohort
        if [float(k) for k in keys] != plan['test_keys'] or len(y) != expected_test:
            raise FinalError('Test keys or size differ from the split manifest; stop.', 'INPUT_VERIFICATION_FAILED')
        X = st.apply_transforms(frame, cfg.MAIN_SAMPLE)[lock_rec['columns']]
        al.assert_no_leakage(list(X.columns))
        if frame_value_issues(X):
            raise FinalError('Test values violate the column types; stop.', 'INPUT_VERIFICATION_FAILED')
        model = _load_frozen(b_fit, freeze, pair)
        with pm.single_thread():
            mu = predict_pair(model, pair, X)
        metrics, boot = fixed_model_metrics(y, mu, pair, SEED_TEST_BOOT)
        unknown = {} if pair == 'Dummy' else pm.unknown_category_counts(model, X[pm.block_columns(pair.split('_')[0])])
        write_json(run_dir, TEST_METRICS_FILE, {'pair': pair, 'metrics': metrics, 'unknown_nominal_rows': unknown,
                                                'n_test_private': int(len(y)),
                                                'note': 'Single locked-test evaluation; nothing changes after it.'})
        write_json(run_dir, TEST_BOOT_FILE, boot)
        return [TEST_METRICS_FILE, TEST_BOOT_FILE], inputs, _summary(TEST_MODE)

    return _execute(TEST_MODE, out_base, ledger, body)


# ---------------------------------------------------------------- F7 sample 2 (opened once)
def prepare_sample2(s2, partition_ok, ingest_s2_keys, expected_s2):
    """Returns (X_E2, y, qc_record).

    Data stop (Sample2DataStop, a finding; protocol 5) only for checks whose outcome depends on the sample-2 data
    under a verified archive and unchanged code: QC-02S, the target items (QC-18S), the sample-2 quality checks
    (QC-03..QC-14 with severity ERROR) and E2 value types. Everything that can only fail through a code,
    specification or record inconsistency (partition and keys differing from the verified ingest record, SpecError
    or QualityControlError inside the transforms after QC passed, E2 schema) is NOT a data stop: it raises
    FinalError and leaves no stop record."""
    infra = 'INPUT_VERIFICATION_FAILED'
    if not partition_ok:
        raise FinalError('Subsample partition differs from the ingest record; stop.', infra)
    keys = s2[cfg.KEY_CANDIDATE].to_numpy(dtype=float)
    if sorted(keys.tolist()) != sorted(float(k) for k in ingest_s2_keys):
        raise FinalError('Sample-2 keys differ from the ingest isolation record; stop.', infra)
    mask = co.eligibility_mask(s2, cfg.SAMPLE2)
    if int(mask.sum()) != expected_s2:
        raise Sample2DataStop(['QC-02S'])
    elig = s2.loc[mask]
    if not co.qc19_passes(co.key_candidate_checks(elig[cfg.KEY_CANDIDATE], None)):
        raise FinalError('Sample-2 keys not unique although the ingest record says so; stop.', infra)
    try:
        y = co.target(elig).to_numpy()
    except CohortError:
        raise Sample2DataStop(['QC-18S']) from None
    frame = elig.drop(columns=[cfg.KEY_CANDIDATE])
    req = st.required_sources(cfg.SAMPLE2)
    missing = [c for c in req if c not in frame.columns]
    if missing:
        raise FinalError('Required sample-2 source columns missing (code or specification); stop.', infra)
    qc = st.run_qc(frame.loc[:, req], cfg.SAMPLE2)
    record = {'qc': [{'check_id': r['check_id'], 'status': r['status'], 'n': int(r['n'])} for r in qc],
              'qc02s': 'PASS', 'n_eligible_private': int(mask.sum())}
    failed = [r['check_id'] for r in qc if r['status'] == 'FAIL']
    if any(c not in S2_QC_DATA_CHECKS for c in failed):
        raise FinalError('A sample-2 quality check outside QC-03..QC-14 failed (code or specification); stop.',
                         'RUN_FAILED')
    if failed:
        raise Sample2DataStop(failed)
    try:
        X = st.apply_transforms(frame, cfg.SAMPLE2)
    except (st.QualityControlError, st.SpecError):
        raise FinalError('Sample-2 transform failed after QC passed (code or specification); stop.',
                         'RUN_FAILED') from None
    if list(X.columns) != pm.block_columns('E2'):
        raise FinalError('E2 output columns differ from the specification (code); stop.', 'RUN_FAILED')
    al.assert_no_leakage(list(X.columns))
    issues = frame_value_issues(X)
    if issues:
        raise Sample2DataStop(['E2_VALUES'] + issues)
    return X, y, record


def run_final_sample2(fit_dir, perm_dir, archive, ingest_dir, lock_path, out_base, ledger, auth_sha, common, *,
                      expected=EXPECTED, schema=None, reader=None, tmp_root=None,
                      expected_s2=cfg.EXPECTED_SAMPLE2_ELIGIBLE, bound=None):
    b_fit, perm_sha, freeze = verify_final_chain(fit_dir, perm_dir, bound)
    fit_rec, fit_sha = b_fit.rec, b_fit.sha
    # only the sample-2 isolation keys are kept; the cohort manifest (main-sample rows) is hashed, never parsed
    b_ing, _, lock_sha = _ingest_and_lock(fit_rec, ingest_dir, lock_path, keep={'s2_isolation_keys_private.csv'})
    ingest_s2 = pd.read_csv(io.BytesIO(b_ing.blobs['s2_isolation_keys_private.csv']))['key'].to_numpy(dtype=float)
    verify_archive(archive, expected)
    pair = freeze['e2_pair']
    inputs = dict(final_fit_run_valid_sha256=fit_sha, final_permutation_run_valid_sha256=perm_sha,
                  selection_run_valid_sha256=freeze['selection_run_valid_sha256'],
                  ingest_run_valid_sha256=b_ing.sha, allowlist_lock_sha256=lock_sha,
                  archive_sha256=expected['zip_sha256'], **common)

    def body(run_dir):
        if ledger.partition_opened('SAMPLE2'):         # refused before the authorization is consumed
            raise FinalError('This partition was already opened once; it is never opened again; stop.',
                             'PARTITION_ALREADY_OPENED')
        ledger.mark_authorization(auth_sha, S2_MODE)
        ledger.mark_partition('SAMPLE2')
        s2, ok = read_sample_rows(archive, cfg.SAMPLE2, expected, schema=schema, reader=reader, tmp_root=tmp_root)
        try:
            X, y, record = prepare_sample2(s2, ok, ingest_s2, expected_s2)
        except Sample2DataStop as stop:
            if not data_stop_checks_valid(stop.failed):     # not a permitted data stop: no stop record
                raise FinalError('Sample-2 stop names a check that is not a data stop (code); stop.',
                                 'RUN_FAILED') from None
            # Same chain fields as a RUN_VALID of this mode, plus the code hashes (F8 checks them like a VALID run)
            write_json(run_dir, S2_STOP_FILE, {
                'stop_class': 'SAMPLE2_DATA_STOP', 'mode': S2_MODE, 'run_id': run_dir.name,
                'failed_checks': stop.failed, 'inputs': inputs, 'code_sha256': p2_qc.code_hashes(),
                'protocol': 'protocol 5: additional validation stops; the main model is not changed'})
            raise
        del s2
        model = _load_frozen(b_fit, freeze, pair)
        with pm.single_thread():
            mu = predict_pair(model, pair, X)
        metrics, boot = fixed_model_metrics(y, mu, pair, SEED_S2_BOOT)
        unknown = {} if pair == 'Dummy' else pm.unknown_category_counts(model, X[pm.block_columns('E2')])
        write_json(run_dir, S2_QC_FILE, record)
        write_json(run_dir, S2_METRICS_FILE, {'pair': pair, 'metrics': metrics, 'unknown_nominal_rows': unknown,
                                              'note': 'Separate subsample of the same study; E2 shared semantics; '
                                                      'the main model was not changed.'})
        write_json(run_dir, S2_BOOT_FILE, boot)
        return [S2_QC_FILE, S2_METRICS_FILE, S2_BOOT_FILE], inputs, _summary(S2_MODE)

    return _execute(S2_MODE, out_base, ledger, body)


# ---------------------------------------------------------------- F8 report export (share candidates; no fit)
EXPORT_DIR = 'share_candidates'
EXPORT_MANIFEST = 'final_export_manifest_private.json'
DECIMALS = 3
ATTRIBUTION = ('Kaynak veri: Farias & Antunes, "National survey on online gambling activities among young people in '
               'Portugal", OSF, DOI 10.17605/OSF.IO/JEK2T, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). '
               'Veri degistirildi/islendi: degerler, model ciktilarindan turetilmis ozetlerdir.')
STATUS_NOTE = ('share_status: MANUAL_DISCLOSURE_REVIEW_REQUIRED; paylasim onayi degildir; her cikti ayri ifsa '
               'incelemesi ve sahip onayi ister.')
# K5-3: MPD is the primary share candidate; the others become candidates only after their own review.
EXPORT_TABLES = {
    'final_selection': {'columns': ('role', 'pair'), 'tier': 'PRIMARY_CANDIDATE'},
    'final_mpd': {'columns': ('evaluation', 'pair', 'mpd', 'mpd_ci95_low', 'mpd_ci95_high'),
                  'tier': 'PRIMARY_CANDIDATE'},
    'final_secondary_metrics': {'columns': ('evaluation', 'pair', 'mae', 'mae_ci95_low', 'mae_ci95_high', 'spearman'),
                                'tier': 'REVIEW_REQUIRED_BEFORE_CANDIDACY'},
    'final_calibration_difference': {'columns': ('evaluation', 'pair', 'calibration_difference',
                                                 'calibration_difference_ci95_low', 'calibration_difference_ci95_high'),
                                     'tier': 'REVIEW_REQUIRED_BEFORE_CANDIDACY'},
    'final_permutation_importance': {'columns': ('pair', 'level', 'group', 'mpd_increase_weighted_mean',
                                                 'spread_min', 'spread_max'),
                                     'tier': 'REVIEW_REQUIRED_BEFORE_CANDIDACY'},
}
# Never in any candidate (K5-3): D2 family, null values, target summaries, observed/predicted means, above-7
# information, selection frequencies, chosen grid candidates, inner losses, sizes, Dummy metrics.
FORBIDDEN_TOKENS = ('d2', 'null', 'observed', 'predicted_mean', 'above_7', 'exceed', 'candidate', 'inner', 'n_test',
                    'n_eligible', 'frequency', 'target')


def _fmt(v):
    if v is None:
        return 'N/A'
    if isinstance(v, float):
        if not np.isfinite(v):
            raise FinalError('Non-finite value in a share candidate; stop.')
        return f'{v:.{DECIMALS}f}'
    return str(v)


def _ci(summary):
    ci = summary.get('ci95')
    return (None, None) if ci is None else (float(ci[0]), float(ci[1]))


def export_rows(selection, perm, test, s2):
    """Pure builder of every candidate table. `test` and `s2` are {'metrics': ..., 'boot': ...} or None (s2 not
    completed). Dummy branches get no metric row (K5-3); the reason goes to a comment line."""
    rows = {k: [] for k in EXPORT_TABLES}
    notes = {k: [] for k in EXPORT_TABLES}
    rows['final_selection'] = [{'role': 'FINAL', 'pair': selection['final_pair']},
                               {'role': 'E2_SAMPLE2', 'pair': selection['e2_pair']}]
    for ev_name, pair, res in (('TEST', selection['final_pair'], test), ('SAMPLE2', selection['e2_pair'], s2)):
        if res is None:
            for k in ('final_mpd', 'final_secondary_metrics', 'final_calibration_difference'):
                notes[k].append(f'{ev_name}: not completed (data stop); no metrics.')
            continue
        if res['metrics']['pair'] != pair:
            raise FinalError('Metrics belong to a different pair than the selection; stop.', 'INPUT_VERIFICATION_FAILED')
        if pair == 'Dummy':
            for k in ('final_mpd', 'final_secondary_metrics', 'final_calibration_difference'):
                notes[k].append(f'{ev_name}: Dummy selected; metrics private (K5-3).')
            continue
        m, b = res['metrics']['metrics'], res['boot']['pairs'][pair]
        lo, hi = _ci(b['mpd'])
        rows['final_mpd'].append({'evaluation': ev_name, 'pair': pair, 'mpd': float(m['mpd']), 'mpd_ci95_low': lo,
                                  'mpd_ci95_high': hi})
        lo, hi = _ci(b['mae'])
        rows['final_secondary_metrics'].append({'evaluation': ev_name, 'pair': pair, 'mae': float(m['mae']),
                                                'mae_ci95_low': lo, 'mae_ci95_high': hi,
                                                'spearman': None if m['spearman'] is None else float(m['spearman'])})
        lo, hi = _ci(b['calibration_difference'])
        rows['final_calibration_difference'].append({
            'evaluation': ev_name, 'pair': pair,
            'calibration_difference': float(m['calibration']['combined']['difference']),
            'calibration_difference_ci95_low': lo, 'calibration_difference_ci95_high': hi})
    order = explain_pairs(selection['final_pair'])
    # records are written with sorted keys (locked write_json): compare as a set, emit rows in protocol order
    if not isinstance(perm.get('pairs'), dict) or set(perm['pairs']) != set(order) or \
            len(perm['pairs']) != len(order):
        raise FinalError('Permutation pairs differ from the selection; stop.', 'INPUT_VERIFICATION_FAILED')
    for pair in order:
        r = perm['pairs'][pair]
        for key, v in r['importance'].items():
            level, group = key.split(':', 1)
            rows['final_permutation_importance'].append({
                'pair': pair, 'level': level, 'group': group,
                'mpd_increase_weighted_mean': float(v['mpd_increase_weighted_mean']),
                'spread_min': float(v['spread_min']), 'spread_max': float(v['spread_max'])})
    if selection['final_pair'] == 'Dummy':
        notes['final_permutation_importance'].append('Dummy has zero importance and is not permuted.')
    return rows, notes


def csv_text(name, rows, notes):
    spec = EXPORT_TABLES[name]
    buf = io.StringIO()
    for line in [ATTRIBUTION, STATUS_NOTE, f'table: {name}; tier: {spec["tier"]}; {DECIMALS} decimals'] + notes:
        buf.write(f'# {line}\n')
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(spec['columns'])
    for r in rows:
        if set(r) != set(spec['columns']):
            raise FinalError('Candidate row columns differ from the whitelist; stop.')
        w.writerow([_fmt(r[c]) for c in spec['columns']])
    return buf.getvalue()


def check_candidate_text(name, text):
    """The header must equal the whitelist (no private measure can enter by a new column)."""
    body = [ln for ln in text.split('\n') if ln and not ln.startswith('#')]
    if not body or next(csv.reader([body[0]])) != list(EXPORT_TABLES[name]['columns']):
        raise FinalError(f'{name}: header differs from the whitelist; stop.')
    return True


def read_stop(d):
    """One read of a sample-2 data-stop folder: the stop file (hash = binding) and RUN_INVALID (not hash-sealed)."""
    d = Path(d)
    bad = 'INPUT_VERIFICATION_FAILED'
    if (d / 'RUN_VALID.json').exists() or not (d / 'RUN_INVALID.json').is_file() or not (d / S2_STOP_FILE).is_file():
        raise FinalError('Sample-2 folder is not a data-stop record; stop.', bad)
    inv_raw = (d / 'RUN_INVALID.json').read_bytes()
    raw = (d / S2_STOP_FILE).read_bytes()
    try:
        stop = json.loads(raw.decode('utf-8'))
        json.loads(inv_raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise FinalError('Sample-2 stop record is not valid JSON; stop.', bad) from None
    return RunBundle(d, S2_STOP_KIND, stop, hashlib.sha256(raw).hexdigest(), {'RUN_INVALID.json': inv_raw})


def _stop_record(s2_dir, bundles, sel_sha, perm_sha, test_rec):
    """F8 branch: a data-driven sample-2 stop. The stop file is the binding (its hash is in
    the authorization) and carries the same chain fields a RUN_VALID of FINAL_SAMPLE2 would carry; it gets the same
    checks as the completed branch: same code, same selection, permutation and final-fit runs, same ingest and
    feature-scope lock as the test run, run folder name, and a RUN_INVALID of this mode with a data-stop reason.
    One read per file. RUN_INVALID itself is not hash-sealed (locked format); its content only has to agree."""
    d = Path(s2_dir)
    bad = 'INPUT_VERIFICATION_FAILED'
    key = 'sample2_record_sha256'
    if bundles is not None and key in bundles:
        sb = bundles[key]
        if sb.mode != S2_STOP_KIND or Path(sb.path).resolve() != d.resolve():
            raise FinalError('Run record and authorization binding refer to different runs; stop.', bad)
    else:
        sb = read_stop(d)
    stop, sha, inv = sb.rec, sb.sha, sb.json('RUN_INVALID.json')
    if not isinstance(stop, dict) or not isinstance(stop.get('inputs'), dict) or \
            not isinstance(stop.get('failed_checks'), list) or not stop['failed_checks']:
        raise FinalError('Sample-2 stop record has an unexpected format; stop.', bad)
    if not data_stop_checks_valid(stop['failed_checks']):
        raise FinalError('Sample-2 stop record names a check that is not a data stop (K5 r2 addendum); stop.', bad)
    if not isinstance(inv, dict) or inv.get('failed_checks') != stop['failed_checks']:
        raise FinalError('Sample-2 stop record and RUN_INVALID name different checks; stop.', bad)
    if inv.get('mode') != S2_MODE or not str(inv.get('reason', '')).startswith('SAMPLE2_DATA_STOP') or \
            stop.get('stop_class') != 'SAMPLE2_DATA_STOP' or stop.get('mode') != S2_MODE or \
            stop.get('run_id') != d.name:
        raise FinalError('Sample-2 folder is not a data stop of this mode; stop.', bad)
    if stop.get('code_sha256') != p2_qc.code_hashes():
        raise FinalError('Application code changed since the sample-2 run; stop.', 'INTEGRITY_CHECK_FAILED')
    _same_code(stop, 'sample-2 run')
    si, ti = stop['inputs'], test_rec['inputs']
    for k, v in (('selection_run_valid_sha256', sel_sha), ('final_permutation_run_valid_sha256', perm_sha),
                 ('final_fit_run_valid_sha256', ti.get('final_fit_run_valid_sha256')),
                 ('ingest_run_valid_sha256', ti.get('ingest_run_valid_sha256')),
                 ('allowlist_lock_sha256', ti.get('allowlist_lock_sha256')),
                 ('archive_sha256', ti.get('archive_sha256'))):
        if not v or si.get(k) != v:
            raise FinalError('The sample-2 stop record belongs to different final runs; stop.', 'PRECONDITION_FAILED')
    return sha, stop


def run_export(selection_dir, perm_dir, test_dir, s2_dir, s2_status, out_base, ledger, auth_sha, common, bound=None):
    sel_rec, sel_sha, sel = load_selection(selection_dir, bound)
    b_perm = _vrun(perm_dir, PERM_MODE, bound, 'final_permutation_run_valid_sha256')
    b_test = _vrun(test_dir, TEST_MODE, bound, 'final_test_run_valid_sha256')
    perm_rec, perm_sha, test_rec, test_sha = b_perm.rec, b_perm.sha, b_test.rec, b_test.sha
    for rec, what in ((perm_rec, 'permutation run'), (test_rec, 'test run')):
        _same_code(rec, what)
        if rec['inputs'].get('selection_run_valid_sha256') != sel_sha:
            raise FinalError(f'The {what} belongs to a different selection run; stop.', 'PRECONDITION_FAILED')
    if test_rec['inputs'].get('final_permutation_run_valid_sha256') != perm_sha:
        raise FinalError('The test run was bound to a different permutation run; stop.', 'PRECONDITION_FAILED')
    test = {'metrics': b_test.json(TEST_METRICS_FILE), 'boot': b_test.json(TEST_BOOT_FILE)}
    perm = b_perm.json(PERM_FILE)
    if s2_status == S2_COMPLETED:
        b_s2 = _vrun(s2_dir, S2_MODE, bound, 'sample2_record_sha256')
        s2_rec, s2_sha = b_s2.rec, b_s2.sha
        _same_code(s2_rec, 'sample-2 run')
        ti = test_rec['inputs']
        for k, v in (('selection_run_valid_sha256', sel_sha), ('final_permutation_run_valid_sha256', perm_sha),
                     ('final_fit_run_valid_sha256', ti.get('final_fit_run_valid_sha256')),
                     ('ingest_run_valid_sha256', ti.get('ingest_run_valid_sha256')),
                     ('allowlist_lock_sha256', ti.get('allowlist_lock_sha256')),
                     ('archive_sha256', ti.get('archive_sha256'))):
            if not v or s2_rec['inputs'].get(k) != v:
                raise FinalError('The sample-2 run belongs to different final runs; stop.', 'PRECONDITION_FAILED')
        s2 = {'metrics': b_s2.json(S2_METRICS_FILE), 'boot': b_s2.json(S2_BOOT_FILE)}
        stop = None
    elif s2_status == S2_NOT_COMPLETED:
        s2_sha, stop = _stop_record(s2_dir, bound, sel_sha, perm_sha, test_rec)
        s2 = None
    else:
        raise FinalError('Unknown sample-2 status; stop.', 'INPUT_VERIFICATION_FAILED')
    rows, notes = export_rows(sel, perm, test, s2)
    if stop is not None:
        for k in ('final_mpd', 'final_secondary_metrics', 'final_calibration_difference'):
            notes[k] = [n.replace('(data stop)', '(data stop: ' + ','.join(stop['failed_checks']) + ')')
                        if n.startswith('SAMPLE2') else n for n in notes[k]]
    texts = {name: csv_text(name, rows[name], notes[name]) for name in EXPORT_TABLES}
    for name, text in texts.items():
        check_candidate_text(name, text)

    def body(run_dir):
        ledger.mark_authorization(auth_sha, EXPORT_MODE)
        out = run_dir / EXPORT_DIR
        out.mkdir(exist_ok=False)
        files = []
        for name, text in texts.items():
            rel = f'{EXPORT_DIR}/{name}.csv'
            with (run_dir / rel).open('x', encoding='utf-8', newline='\n') as fh:
                fh.write(text)
            if (run_dir / rel).read_text(encoding='utf-8') != text:
                raise FinalError('A written candidate differs from the validated text; stop.')
            files.append(rel)
        write_json(run_dir, EXPORT_MANIFEST, {
            'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED', 'sample2_status': s2_status,
            'tiers': {f'{n}.csv': EXPORT_TABLES[n]['tier'] for n in EXPORT_TABLES},
            'decisions': 'K5-3: MPD primary; MAE, Spearman, calibration difference and permutation importances only '
                         'after their own review; D2 family, null values, target summaries, above-7 information, '
                         'selection frequencies, grid boundaries and Dummy metrics are never exported; no '
                         'calibration plot. Review candidates together with previously approved outputs.'})
        inputs = dict(selection_run_valid_sha256=sel_sha, final_permutation_run_valid_sha256=perm_sha,
                      final_test_run_valid_sha256=test_sha, sample2_record_sha256=s2_sha, sample2_status=s2_status,
                      **common)
        return files + [EXPORT_MANIFEST], inputs, _summary(EXPORT_MODE)

    return _execute(EXPORT_MODE, out_base, ledger, body)


# ---------------------------------------------------------------- console
CONSOLE_INT = {'fit_attempts_planned', 'fit_attempts_this_run', 'fit_attempts_consumed_assignment5',
               'budget_assignment5', 'participant_rows_printed'}
CONSOLE_BOOL = {'integrity_checks_passed', 'environment_check_passed'}
CONSOLE_STAGES = set(FINAL_MODES) | {'FINAL_STATUS'}


def validate_console(payload):
    allowed = CONSOLE_INT | CONSOLE_BOOL | {'stage', 'status', 'share_status', 'reason'}
    if not isinstance(payload, dict) or set(payload) - allowed:
        return False
    for k, v in payload.items():
        if k in CONSOLE_INT and not (type(v) is int and 0 <= v <= BUDGET):
            return False
        if k in CONSOLE_BOOL and type(v) is not bool:
            return False
    if payload.get('stage', 'FINAL_STATUS') not in CONSOLE_STAGES or \
            payload.get('status') not in {'OK', 'VALID', 'FAILED', 'REFUSED'}:
        return False
    if 'share_status' in payload and payload['share_status'] != 'MANUAL_DISCLOSURE_REVIEW_REQUIRED':
        return False
    if 'reason' in payload and payload['reason'] not in REASONS:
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
    final_lock: Path = None
    require_clean_thread_env: bool = True
    expected: dict = field(default_factory=lambda: dict(EXPECTED))
    schema: list = None
    reader: Callable = None
    tmp_root: Path = None
    expected_dev: int = cfg.EXPECTED_DEV
    expected_main: int = cfg.EXPECTED_MAIN_ELIGIBLE
    expected_test: int = cfg.EXPECTED_TEST
    expected_s2: int = cfg.EXPECTED_SAMPLE2_ELIGIBLE
    out: object = None
    protocol_sha256: str = None
    clearance_sha256: str = None
    hashes: dict = None


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # noqa: ARG002
        raise SystemExit(2)


COMMANDS = {
    'select': (SELECT_MODE, ('--evaluate-run', '--exploration-run')),
    'permute': (PERM_MODE, ('--selection-run', '--exploration-run', '--dev-run', '--split-run', '--ingest-run',
                            '--allowlist-lock')),
    'fit': (FIT_MODE, ('--selection-run', '--dev-run', '--split-run', '--ingest-run', '--allowlist-lock')),
    'test': (TEST_MODE, ('--final-fit-run', '--permutation-run', '--archive', '--ingest-run', '--split-run',
                         '--allowlist-lock')),
    'sample2': (S2_MODE, ('--final-fit-run', '--permutation-run', '--archive', '--ingest-run', '--allowlist-lock')),
    'export': (EXPORT_MODE, ('--selection-run', '--permutation-run', '--test-run', '--sample2-run')),
}


def parser():
    p = _Parser(description='Assignment 5: final selection, permutation, final fit, locked test, sample 2.')
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    for name, (_, args) in COMMANDS.items():
        r = sub.add_parser(name)
        r.add_argument('--mode', required=True)
        r.add_argument('--authorization', required=True, type=Path)
        for a in args:
            r.add_argument(a, required=True, type=Path)
    return p


def _run_bindings(mode, args, auth):
    """Phase after the confirmation: one verified read of every given private run (RunBundle). Their marker hashes
    are compared with the authorization and the same bundles are handed to the runner (no second read)."""
    if mode == SELECT_MODE:
        return {'evaluate_run_valid_sha256': read_run(args.evaluate_run, pm.EVAL_MODE, keep={ev.METRICS_FILE}),
                'exploration_run_valid_sha256': read_run(args.exploration_run, pm.MODE, keep=())}
    if mode == PERM_MODE:
        return {'selection_run_valid_sha256': read_run(args.selection_run, SELECT_MODE),
                'exploration_run_valid_sha256': read_run(args.exploration_run, pm.MODE),
                'dev_run_valid_sha256': read_run(args.dev_run, 'DEV_MATERIALIZE', keep=())}
    if mode == FIT_MODE:
        return {'selection_run_valid_sha256': read_run(args.selection_run, SELECT_MODE),
                'dev_run_valid_sha256': read_run(args.dev_run, 'DEV_MATERIALIZE', keep=())}
    if mode == EXPORT_MODE:
        s2 = read_run(args.sample2_run, S2_MODE) if auth['sample2_status'] == S2_COMPLETED else \
            read_stop(args.sample2_run)
        return {'selection_run_valid_sha256': read_run(args.selection_run, SELECT_MODE),
                'final_permutation_run_valid_sha256': read_run(args.permutation_run, PERM_MODE),
                'final_test_run_valid_sha256': read_run(args.test_run, TEST_MODE),
                'sample2_record_sha256': s2}
    return {'final_fit_run_valid_sha256': read_run(args.final_fit_run, FIT_MODE),
            'final_permutation_run_valid_sha256': read_run(args.permutation_run, PERM_MODE, keep=())}


def main(argv=None, ctx=None):
    """Order: integrity and environment -> authorization checks that need no private artefact ->
    interactive confirmation, network block, quiet handlers -> only then private artefacts are read."""
    ctx = ctx or Ctx()
    out = ctx.out or sys.stdout
    try:
        args = parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit:
        _console({'status': 'REFUSED', 'reason': 'INVALID_ARGUMENTS'}, out)
        return 2
    ledger = None
    phase = 'integrity'
    try:
        guard.verify_protected(ctx.root, ctx.hashes)
        base = guard.verify_code_lock(root=ctx.root)
        ml = pm.verify_model_lock(base, ctx.model_lock, ctx.root)
        fl = verify_final_lock(base, ml, ctx.final_lock, ctx.root)
        phase = 'environment'
        g1 = pm.verify_environment(Path(ctx.root) / pm.G1_RECORD, ctx.require_clean_thread_env, ctx.root)
        if args.command == 'status':
            _console({'stage': 'FINAL_STATUS', 'status': 'OK', 'integrity_checks_passed': True,
                      'environment_check_passed': True, 'participant_rows_printed': 0}, out)
            return 0
        phase = 'authorization'
        mode = COMMANDS[args.command][0]
        if args.mode != mode:
            raise guard.GuardError('Processing mode missing or not equal to the command; refused.')
        static = {'code_lock_sha256': base, 'model_lock_sha256': ml, 'final_lock_sha256': fl, 'g1_record_sha256': g1}
        if mode == FIT_MODE:
            static['max_real_fit_attempts'] = BUDGET
        if mode in (TEST_MODE, S2_MODE):
            static['archive_sha256'] = ctx.expected['zip_sha256']
        auth, auth_sha = validate_final_authorization(args.authorization, mode, static, ctx.protocol_sha256,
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
        ledger = FinalLedger(Path(ctx.out_base) / LEDGER_DIR, Path(ctx.out_base) / pm.LEDGER_DIR)
        if ledger.authorization_used(auth_sha):
            err = guard.GuardError('This authorization was already used; a new authorization is needed; refused.')
            err.category = 'AUTHORIZATION_ALREADY_USED'
            raise err
        phase = 'inputs'
        runs = _run_bindings(mode, args, auth)
        phase = 'authorization'
        check_auth_values(auth, {k: b.sha for k, b in runs.items()})
        phase = 'run'
        common = _common_inputs(auth_sha, fl, ml, g1)
        if mode == SELECT_MODE:
            _, summary = run_selection(args.evaluate_run, args.exploration_run, ctx.out_base, ledger, auth_sha, common,
                                       runs)
        elif mode == PERM_MODE:
            _, summary = run_final_permutation(args.selection_run, args.exploration_run, args.dev_run, args.split_run,
                                               args.ingest_run, args.allowlist_lock, ctx.out_base, ledger, auth_sha,
                                               common, ctx.expected_dev, runs)
        elif mode == FIT_MODE:
            _, summary = run_final_fit(args.selection_run, args.dev_run, args.split_run, args.ingest_run,
                                       args.allowlist_lock, ctx.out_base, ledger, auth_sha, common, ctx.expected_dev,
                                       runs)
        elif mode == TEST_MODE:
            _, summary = run_final_test(args.final_fit_run, args.permutation_run, args.archive, args.ingest_run,
                                        args.split_run, args.allowlist_lock, ctx.out_base, ledger, auth_sha, common,
                                        expected=ctx.expected, schema=ctx.schema, reader=ctx.reader,
                                        tmp_root=ctx.tmp_root, expected_main=ctx.expected_main,
                                        expected_test=ctx.expected_test, bound=runs)
        elif mode == EXPORT_MODE:
            _, summary = run_export(args.selection_run, args.permutation_run, args.test_run, args.sample2_run,
                                    auth['sample2_status'], ctx.out_base, ledger, auth_sha, common, runs)
        else:
            _, summary = run_final_sample2(args.final_fit_run, args.permutation_run, args.archive, args.ingest_run,
                                           args.allowlist_lock, ctx.out_base, ledger, auth_sha, common,
                                           expected=ctx.expected, schema=ctx.schema, reader=ctx.reader,
                                           tmp_root=ctx.tmp_root, expected_s2=ctx.expected_s2, bound=runs)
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
            p.update(fit_attempts_consumed_assignment5=ledger.consumed(STAGE), budget_assignment5=BUDGET)
        except Exception:  # noqa: BLE001
            pass
    return p


if __name__ == '__main__':
    raise SystemExit(main())
