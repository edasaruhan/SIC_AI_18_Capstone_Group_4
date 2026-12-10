"""Split and shared CV indices (protocol v1.0 section 2, T01-T03) and QC-21.

- T01: train_test_split(test_size=0.2, shuffle=True, stratify=min(y,3), random_state=20261204) on the
  cohort in source row order; dev and test are then kept in ascending source row order (recorded).
- T03: outer RepeatedStratifiedKFold(5, 2, random_state=20261205) on dev; for outer index j = 0..9 an
  inner StratifiedKFold(3, shuffle=True, random_state=20261300 + j) on that outer training part with its
  own strata. Inner indices are mapped back to dev positions.
- The final three-fold dev split (seed 20261400) is assignment-5 work and disabled here.
- Every E1-E4 block and model family receives the same index objects (SharedCV).
Any infeasibility stops; no alternative seed or fold count is ever searched. sklearn warnings are errors.

Owner decisions (05.12.2026):
- dev and test are kept in ascending source row order; fixed before the real split, never changed later;
- strata adequacy 2 / 5 / 3 (cohort / dev / each outer training part, per stratum) are the project's
  precautionary technical acceptance conditions, not limits that sklearn enforces in every case;
- sample-2 disjointness is checked against all sample-2 keys.
Stage order: P2.1 QC/cohort -> key decision -> P2.2 feature-scope lock -> P2.3 split (this module) -> dev
materialisation.
"""
import platform
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

import p2_config as cfg
from p2_errors import DisabledStageError, SplitError
from p2_qc import canonical_hash

MODEL_FAMILIES = ('Dummy', 'Poisson', 'HGB')
BLOCKS = ('E1', 'E2', 'E3', 'E4')


def _counts(s):
    vals, cnt = np.unique(np.asarray(s, dtype=int), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnt)}


def _require_min(s, minimum, where):
    if min(_counts(s).values()) < minimum:
        raise SplitError(f'Strata not adequate for {where}; stop (no alternative seed or folds).')


def validate_cohort_manifest(m):
    if list(m.columns) != ['source_row', 'key', 'y', 'stratum']:
        raise SplitError('Cohort manifest columns differ; stop.')
    pos = m['source_row'].to_numpy()
    y = m['y'].to_numpy()
    if not np.all(np.diff(pos) > 0) or m['key'].isna().any() or not m['key'].is_unique:
        raise SplitError('Cohort manifest order or keys invalid; stop.')
    if not (np.all((y >= 0) & (y <= 7) & (y % 1 == 0)) and np.array_equal(m['stratum'], np.minimum(y, cfg.STRATA_CAP))):
        raise SplitError('Cohort manifest target or strata invalid; stop.')
    return True


def dev_test_split(m, expected_dev=cfg.EXPECTED_DEV, expected_test=cfg.EXPECTED_TEST):
    validate_cohort_manifest(m)
    s = m['stratum'].to_numpy()
    _require_min(s, 2, 'the dev/test split')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dev, test = train_test_split(np.arange(len(m)), test_size=cfg.SPLIT_TEST_SIZE, shuffle=True,
                                     stratify=s, random_state=cfg.SEED_MAIN)
    dev, test = np.sort(dev), np.sort(test)
    if len(dev) != expected_dev or len(test) != expected_test:
        raise SplitError('QC-21 failed: dev/test sizes differ from the expected values; stop.')
    return dev, test


def outer_inner(dev_strata, dev_y):
    dev_strata = np.asarray(dev_strata, dtype=int)
    dev_y = np.asarray(dev_y)
    n = len(dev_strata)
    _require_min(dev_strata, cfg.OUTER_SPLITS, 'the outer folds')
    if dev_y.sum() <= 0:
        raise SplitError('QC-21 failed: target sum not positive in dev; stop.')
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        outer = RepeatedStratifiedKFold(n_splits=cfg.OUTER_SPLITS, n_repeats=cfg.OUTER_REPEATS,
                                        random_state=cfg.SEED_OUTER)
        for j, (tr, va) in enumerate(outer.split(np.zeros(n), dev_strata)):
            s_tr = dev_strata[tr]
            _require_min(s_tr, cfg.INNER_SPLITS, f'the inner folds of outer split {j}')
            inner = StratifiedKFold(n_splits=cfg.INNER_SPLITS, shuffle=True, random_state=cfg.SEED_INNER_BASE + j)
            inn = [(tr[a], tr[b]) for a, b in inner.split(np.zeros(len(tr)), s_tr)]
            out.append({'j': j, 'repeat': j // cfg.OUTER_SPLITS, 'fold': j % cfg.OUTER_SPLITS,
                        'seed_inner': cfg.SEED_INNER_BASE + j, 'train': tr, 'val': va, 'inner': inn})
    return out


def _plain(outer):
    return [{'j': o['j'], 'repeat': o['repeat'], 'fold': o['fold'], 'seed_inner': o['seed_inner'],
             'train': o['train'].tolist(), 'val': o['val'].tolist(),
             'inner': [{'k': k, 'train': a.tolist(), 'val': b.tolist()} for k, (a, b) in enumerate(o['inner'])]}
            for o in outer]


def build_split_plan(m, s2_keys=(), expected_dev=cfg.EXPECTED_DEV, expected_test=cfg.EXPECTED_TEST):
    """Pure function of (cohort manifest in source order, seeds, environment). Returns the private plan."""
    dev, test = dev_test_split(m, expected_dev, expected_test)
    s = m['stratum'].to_numpy()
    y = m['y'].to_numpy()
    outer = outer_inner(s[dev], y[dev])
    plain = _plain(outer)
    keys = m['key'].to_numpy()
    plan = {
        'protocol': {'test_size': cfg.SPLIT_TEST_SIZE, 'seed_main': cfg.SEED_MAIN, 'seed_outer': cfg.SEED_OUTER,
                     'seed_inner': [cfg.SEED_INNER_BASE + j for j in range(cfg.OUTER_SPLITS * cfg.OUTER_REPEATS)],
                     'outer': [cfg.OUTER_SPLITS, cfg.OUTER_REPEATS], 'inner_splits': cfg.INNER_SPLITS,
                     'strata': 'min(y,3)', 'dev_test_order': 'ascending source row',
                     'final_inner_seed_reserved_assignment5': cfg.SEED_FINAL_INNER},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__,
                        'platform': sys.platform},
        'n_cohort': int(len(m)), 'n_dev': int(len(dev)), 'n_test': int(len(test)),
        'dev_positions': dev.tolist(), 'test_positions': test.tolist(),
        'dev_source_rows': m['source_row'].to_numpy()[dev].tolist(),
        'test_source_rows': m['source_row'].to_numpy()[test].tolist(),
        'dev_keys': [float(k) for k in keys[dev]], 'test_keys': [float(k) for k in keys[test]],
        'outer': plain,
        'strata_counts_private': {'cohort': _counts(s), 'dev': _counts(s[dev]), 'test': _counts(s[test])},
    }
    plan['index_sha256'] = canonical_hash({k: plan[k] for k in ('dev_positions', 'test_positions', 'outer')})
    plan['qc21'] = qc21_checks(plan, y, s2_keys)
    bad = [k for k, v in plan['qc21'].items() if not v]
    if bad:
        raise SplitError('QC-21 failed: ' + ','.join(bad) + '; stop.')
    return plan


def qc21_checks(plan, y, s2_keys=()):
    """Booleans only. y is the cohort target in cohort order."""
    n_dev = plan['n_dev']
    dev, test = set(plan['dev_positions']), set(plan['test_positions'])
    dk, tk, sk = set(plan['dev_keys']), set(plan['test_keys']), {float(k) for k in s2_keys}
    y_dev = np.asarray(y)[plan['dev_positions']]
    c = {
        'dev_test_disjoint': not (dev & test) and not (dk & tk),
        'dev_test_cover_cohort': dev | test == set(range(plan['n_cohort'])),
        's2_disjoint_from_dev_and_test': not (sk & (dk | tk)),
        'outer_count_ten': len(plan['outer']) == cfg.OUTER_SPLITS * cfg.OUTER_REPEATS,
        'each_repeat_evaluates_every_dev_participant_once': True,
        'outer_train_val_disjoint_and_complete': True,
        'inner_indices_within_outer_train': True,
        'inner_val_cover_outer_train_once': True,
        'target_sum_positive_in_every_training_part': True,
    }
    for r in range(cfg.OUTER_REPEATS):
        vals = [v for o in plan['outer'] if o['repeat'] == r for v in o['val']]
        if sorted(vals) != list(range(n_dev)):
            c['each_repeat_evaluates_every_dev_participant_once'] = False
    for o in plan['outer']:
        tr, va = set(o['train']), set(o['val'])
        if tr & va or tr | va != set(range(n_dev)):
            c['outer_train_val_disjoint_and_complete'] = False
        if y_dev[o['train']].sum() <= 0:
            c['target_sum_positive_in_every_training_part'] = False
        ivals = []
        for inn in o['inner']:
            if not (set(inn['train']) | set(inn['val'])) <= tr or set(inn['train']) & set(inn['val']):
                c['inner_indices_within_outer_train'] = False
            if y_dev[inn['train']].sum() <= 0:
                c['target_sum_positive_in_every_training_part'] = False
            ivals += inn['val']
        if sorted(ivals) != sorted(o['train']):
            c['inner_val_cover_outer_train_once'] = False
    return c


def deterministic_rebuild_check(m, plan, s2_keys=(), **kw):
    """Same data order, seeds and environment reproduce the same index hash."""
    again = build_split_plan(m, s2_keys, **kw)
    return again['index_sha256'] == plan['index_sha256']


def final_three_fold(*_a, **_k):
    """Assignment-5 final inner split (seed 20261400). Disabled by configuration."""
    if 'FINAL_INNER_SPLIT' in cfg.DISABLED_MODES:
        raise DisabledStageError('Final three-fold split is assignment-5 work; disabled in P2.0.')
    raise DisabledStageError('Final three-fold split requires an audited revision.')  # pragma: no cover


class SharedCV:
    """Read-only view of the outer/inner indices; the same objects serve every block and family."""

    def __init__(self, plan):
        self._outer = tuple((np.asarray(o['train']), np.asarray(o['val']),
                             tuple((np.asarray(i['train']), np.asarray(i['val'])) for i in o['inner']))
                            for o in plan['outer'])
        for t in self._outer:
            t[0].setflags(write=False)
            t[1].setflags(write=False)
            for a, b in t[2]:
                a.setflags(write=False)
                b.setflags(write=False)
        self.index_sha256 = plan['index_sha256']

    def __len__(self):
        return len(self._outer)

    def outer(self, j):
        return self._outer[j][0], self._outer[j][1]

    def inner(self, j):
        return self._outer[j][2]

    def job_plan(self, blocks=BLOCKS, families=MODEL_FAMILIES):
        """(block, family, j, fingerprint) for every planned outer job; Dummy is shared (block 'ALL')."""
        jobs = []
        for j in range(len(self)):
            fp = canonical_hash({'tr': self._outer[j][0].tolist(), 'va': self._outer[j][1].tolist(),
                                 'in': [[a.tolist(), b.tolist()] for a, b in self._outer[j][2]]})
            if 'Dummy' in families:
                jobs.append(('ALL', 'Dummy', j, fp))
            jobs += [(b, f, j, fp) for b in blocks for f in families if f != 'Dummy']
        return jobs


def partition_table(m, plan):
    """Private (key, source_row, partition) table for the dev/test boundary."""
    part = np.full(len(m), '', dtype=object)
    part[plan['dev_positions']] = 'DEV'
    part[plan['test_positions']] = 'TEST'
    return pd.DataFrame({'key': m['key'].to_numpy(), 'source_row': m['source_row'].to_numpy(), 'partition': part})


def run_split(ingest_dir, out_base, key_decision_path, lock_path, expected_dev=cfg.EXPECTED_DEV,
              expected_test=cfg.EXPECTED_TEST):
    """P2.3 (real mode SPLIT). Requires the key decision and the P2.2 feature-scope lock of the same ingest
    run. Reads only the verified private cohort manifest and sample-2 keys of a valid ingest run (no archive
    access). Writes the private split manifest; returns (run_dir, safe summary)."""
    import json
    from pathlib import Path

    import p2_allowlist as al
    import p2_guard as guard
    from p2_qc import finalize_valid, new_run_dir, verify_valid_run, write_csv, write_json

    _, ingest_sha = verify_valid_run(ingest_dir, 'INGEST_QC')
    key = guard.validate_key_decision(key_decision_path, ingest_sha)
    _, lock_sha = al.verify_lock(lock_path, ingest_sha, key['key_decision_sha256'])
    ingest_dir = Path(ingest_dir)
    m = pd.read_csv(ingest_dir / 'cohort_manifest_private.csv')
    s2 = pd.read_csv(ingest_dir / 's2_isolation_keys_private.csv')['key'].to_numpy(dtype=float)
    plan = build_split_plan(m, s2, expected_dev, expected_test)
    if not deterministic_rebuild_check(m, plan, s2, expected_dev=expected_dev, expected_test=expected_test):
        raise SplitError('QC-21 failed: split not reproducible; stop.')
    plan['qc21']['deterministic_rebuild'] = True
    plan['inputs'] = {'ingest_run_valid_sha256': ingest_sha, 'key_decision_sha256': key['key_decision_sha256'],
                      'allowlist_lock_sha256': lock_sha}
    run_dir = new_run_dir(out_base, 'SPLIT')
    files = ['split_manifest_private.json', 'partition_keys_private.csv', 'safe_summary.json']
    with (run_dir / files[0]).open('x', encoding='utf-8') as f:
        json.dump(plan, f, sort_keys=True)
    write_csv(run_dir, files[1], partition_table(m, plan))
    summary = {'stage': 'SPLIT', 'status': 'VALID', 'checks': [{'check_id': 'QC-21', 'severity': 'ERROR',
                                                                 'check_status': 'PASS'}],
               'dev_count': {'expected': expected_dev, 'match': True},
               'test_count': {'expected': expected_test, 'match': True},
               'split_checks': dict(plan['qc21']), 'outer_splits': len(plan['outer']),
               'inner_splits_per_outer': cfg.INNER_SPLITS, 'manifest_hash_recorded': True,
               'deferred_checks': ['QC-02S'], 'participant_rows_printed': 0, 'real_fit_attempts': 0,
               'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}
    guard.validate_safe_payload(summary)
    write_json(run_dir, files[2], summary)
    finalize_valid(run_dir, 'SPLIT', files, dict(plan['inputs'], index_sha256=plan['index_sha256']))
    return run_dir, summary
