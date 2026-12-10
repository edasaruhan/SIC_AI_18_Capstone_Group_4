"""Data isolation: dev-only materialisation and the dev data access boundary.

- materialize_dev (real mode DEV_MATERIALIZE, needs a valid ingest run, the P2.2 feature-scope lock and a valid
  P2.3 split run built on that lock): re-verifies the archive, rebuilds the cohort (must reproduce the ingest manifest), keeps the dev
  rows only, applies the existing deterministic transforms and writes one private dev file + PARTITION.json.
  Test rows are never transformed or written; sample-2 rows are reduced to keys by the reader.
- DevDataAccess: the only loader for the dev model runner. It takes no archive path. It accepts a file
  only inside its dev run folder, without links, whose hash matches PARTITION.json (partition DEV) and
  whose keys are exactly the split's dev keys: any test or sample-2 key is refused by content, not by name.
- Locked test / sample-2 processing entries are disabled here.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import metadata_inventory as mi
import p2_allowlist as al
import p2_cohort as co
import p2_config as cfg
import semantic_transforms as st
from p2_errors import DisabledStageError, IsolationError
from p2_qc import canonical_hash, finalize_valid, new_run_dir, verify_valid_run, write_csv, write_json
from p2_reader import _Private, read_minimal
from preflight import EXPECTED, sha256

DEV_FILE = 'dev_partition_private.csv'
SIDECAR = 'PARTITION.json'
RESERVED = ['__key', '__source_row', '__y']


def _manifest_hash(m):
    return canonical_hash([[int(r), float(k), int(y)] for r, k, y in zip(m['source_row'], m['key'], m['y'])])


def load_split(split_dir, ingest_sha):
    rec, split_sha = verify_valid_run(split_dir, 'SPLIT')
    if rec['inputs'].get('ingest_run_valid_sha256') != ingest_sha:
        raise IsolationError('Split run does not belong to the given ingest run; stop.')
    plan = json.loads((Path(split_dir) / 'split_manifest_private.json').read_text(encoding='utf-8'))
    return plan, split_sha


def split_inputs(split_dir):
    return json.loads((Path(split_dir) / 'RUN_VALID.json').read_text(encoding='utf-8'))['inputs']


def materialize_dev(archive, out_base, ingest_dir, split_dir, lock_path, *, expected=EXPECTED, schema=None,
                    reader=None, tmp_root=None, expected_n=cfg.EXPECTED_MAIN_ELIGIBLE):
    _, ingest_sha = verify_valid_run(ingest_dir, 'INGEST_QC')
    plan, split_sha = load_split(split_dir, ingest_sha)
    lock_rec, lock_sha = al.verify_lock(lock_path, ingest_sha)
    if split_inputs(split_dir).get('allowlist_lock_sha256') != lock_sha:
        raise IsolationError('Split run was not built on this feature-scope lock; stop.')
    ingest_manifest = pd.read_csv(Path(ingest_dir) / 'cohort_manifest_private.csv')

    raw = read_minimal(archive, expected, schema=schema, reader=reader, tmp_root=tmp_root)
    cohort = co.build_main_cohort(raw.main, expected_n)
    del raw
    m = co.row_order_record(cohort)
    if _manifest_hash(m) != _manifest_hash(ingest_manifest):
        raise IsolationError('QC-20 failed: cohort no longer reproduces the ingest manifest; stop.')
    dev_rows = plan['dev_source_rows']
    frame = cohort.frame.loc[dev_rows]                 # test rows are not selected
    y = cohort.y.loc[dev_rows].to_numpy()
    keys = cohort.keys.loc[dev_rows].to_numpy(dtype=float)
    del cohort
    if [float(k) for k in keys] != plan['dev_keys']:
        raise IsolationError('Dev keys differ from the split manifest; stop.')
    X = st.apply_transforms(frame, cfg.MAIN_SAMPLE)[lock_rec['columns']]
    al.assert_no_leakage(list(X.columns))
    al.assert_no_value_leak(X, y, keys, dev_rows)
    out = pd.concat([pd.DataFrame({'__key': keys, '__source_row': dev_rows, '__y': y}),
                     X.reset_index(drop=True)], axis=1)
    run_dir = new_run_dir(out_base, 'DEV_MATERIALIZE')
    write_csv(run_dir, DEV_FILE, out)
    side = {'partition': 'DEV', 'file': DEV_FILE, 'file_sha256': sha256(run_dir / DEV_FILE), 'n': int(len(out)),
            'keys_sha256': canonical_hash([float(k) for k in keys]), 'columns': lock_rec['columns'],
            'split_run_valid_sha256': split_sha, 'ingest_run_valid_sha256': ingest_sha,
            'allowlist_lock_sha256': lock_sha}
    write_json(run_dir, SIDECAR, side)
    finalize_valid(run_dir, 'DEV_MATERIALIZE', [DEV_FILE, SIDECAR],
                   {'split_run_valid_sha256': split_sha, 'ingest_run_valid_sha256': ingest_sha,
                    'allowlist_lock_sha256': lock_sha})
    return run_dir


@dataclass(repr=False)
class DevData(_Private):
    X: pd.DataFrame
    y: np.ndarray
    keys: np.ndarray


class DevDataAccess:
    """Read boundary for the dev runner. Constructed from verified run folders only."""

    def __init__(self, dev_run_dir, split_dir, ingest_dir):
        _, ingest_sha = verify_valid_run(ingest_dir, 'INGEST_QC')
        plan, split_sha = load_split(split_dir, ingest_sha)
        rec, _ = verify_valid_run(dev_run_dir, 'DEV_MATERIALIZE')
        if rec['inputs'].get('split_run_valid_sha256') != split_sha:
            raise IsolationError('Dev run does not belong to the given split run; stop.')
        self.root = Path(dev_run_dir).resolve()
        self._dev_keys = list(plan['dev_keys'])
        self._forbidden = set(plan['test_keys'])
        s2 = pd.read_csv(Path(ingest_dir) / 's2_isolation_keys_private.csv')
        self._forbidden |= set(s2['key'].astype(float))

    def _inside_root(self, p):
        p = Path(p)
        cur = p
        while True:                                     # no link or junction anywhere below the root
            if cur.exists() and mi._is_link_like(cur):
                raise IsolationError('Links are not accepted as dev inputs; refused.')
            if cur.resolve() == self.root or cur.parent == cur:
                break
            cur = cur.parent
        rp = p.resolve()
        if not rp.is_relative_to(self.root) or rp.parent != self.root:
            raise IsolationError('Path outside the dev run folder; refused.')
        return rp

    def load(self, path=None):
        p = self._inside_root(path or self.root / DEV_FILE)
        side = json.loads((self.root / SIDECAR).read_text(encoding='utf-8'))
        if side.get('partition') != 'DEV' or side.get('file') != p.name or sha256(p) != side.get('file_sha256'):
            raise IsolationError('File is not the verified DEV partition; refused.')
        kinds = {d['column']: d['kind'] for d in st.derived_columns()}
        dtypes = {c: (str if kinds.get(c) == 'nominal' else float) for c in side['columns']}
        df = pd.read_csv(p, dtype=dict(dtypes, __key=float, __source_row=np.int64, __y=np.int64),
                         keep_default_na=False, na_values=[''])
        if list(df.columns) != RESERVED + side['columns']:
            raise IsolationError('Dev file columns differ from the locked allowlist; refused.')
        keys = df['__key'].to_numpy(dtype=float)
        if set(keys) & self._forbidden:
            raise IsolationError('Dev input contains test or sample-2 participants; refused.')
        if keys.tolist() != self._dev_keys:
            raise IsolationError('Dev input keys differ from the split manifest; refused.')
        X = df[side['columns']].copy()
        al.assert_no_leakage(list(X.columns))
        return DevData(X=X, y=df['__y'].to_numpy(), keys=keys)


def open_locked_partition(name):
    """Locked test and sample-2 processing entries are disabled here."""
    raise DisabledStageError(f'{name} processing is assignment-5 work; disabled in P2.0.')
