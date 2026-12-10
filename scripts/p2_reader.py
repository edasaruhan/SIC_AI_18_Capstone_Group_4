"""Safe local reader for the real SAV.

Reuses the P0 mechanisms instead of re-implementing them:
- QC-00: preflight.verify_archive (ZIP SHA-256, SAV member size and SHA-256), before and after reading;
- the private temporary copy: same prefix, marker file, link-safe removal and stale clean-up as
  metadata_inventory (system temp folder, removed in a finally block).

Data minimisation:
- QC-01 is a metadata-only read of the full 181-variable schema (names, order, types, no declared
  missing ranges, header row count) against the bound data dictionary;
- the data read loads only model candidates, target items, eligibility/routing/QC-only fields and the
  local key candidate (81 of 181 columns); TXT_* free text, COUNTY/DISTRICT and every other excluded
  field are never loaded;
- sample-2 rows are reduced to their key values immediately after the read (isolation checks only).

Never prints anything. Errors carry fixed messages only.
"""
import contextlib
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import metadata_inventory as mi
import p2_config as cfg
import semantic_transforms as st
from p2_errors import ReaderError
from preflight import EXPECTED, IntegrityError, sha256, verify_archive

FORBIDDEN_LOAD = (re.compile(r'^TXT_'), re.compile(r'^(COUNTY|DISTRICT)$'))
ALLOWED_LOAD_INCLUSIONS = {'INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE', 'TARGET', 'FILTER', 'ROUTING_QC_ONLY',
                           'AUXILIARY_QC_ONLY'}


def load_columns():
    """Columns the data read may load: feature raw sources (core + conditional), QC-only/filter fields,
    target items and the local key candidate. Order is fixed later by the source schema."""
    cols = set(st.feature_sources(include_conditional=True)) | set(st.QC_ONLY_SOURCES) | set(st.TARGET_ITEMS)
    cols.add(cfg.KEY_CANDIDATE)
    return cols


def check_load_set(cols, extra_allowed=()):
    """extra_allowed: excluded numeric fields a diagnostic may read for QC only; restricted to the fixed
    list cfg.DIAGNOSTIC_NUMERIC_EXTRA (never free text, geography or identifiers, never a model input)."""
    extra_allowed = set(extra_allowed)
    if not extra_allowed <= set(cfg.DIAGNOSTIC_NUMERIC_EXTRA):
        raise ReaderError('Extra load field outside the fixed diagnostic list; stop.')
    for c in cols:
        if any(rx.search(c) for rx in FORBIDDEN_LOAD):
            raise ReaderError('Load set contains free text or detailed geography; stop.')
        if c == cfg.KEY_CANDIDATE or c in extra_allowed:
            continue
        if st.classify(c)['inclusion'] not in ALLOWED_LOAD_INCLUSIONS:
            raise ReaderError('Load set contains an excluded field; stop.')
    return True


def load_expected_schema(dictionary_path=None, expected_sha256=None):
    """[(variable, sav_type)] in SAV order from the bound data dictionary (R1: v0.4; hash-checked, metadata only)."""
    if dictionary_path is None:
        import json
        bound = json.loads(cfg.PROTECTED_HASHES_FILE.read_text(encoding='utf-8'))['binding']['data_dictionary']
        dictionary_path = cfg.ROOT / bound
    dictionary_path = Path(dictionary_path)
    expected_sha256 = expected_sha256 or cfg.binding_hash('data_dictionary')
    if sha256(dictionary_path) != expected_sha256:
        raise ReaderError('Data dictionary hash differs from the P1 closure record; stop.')
    d = pd.read_csv(dictionary_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    return list(zip(d['variable'], d['sav_type']))


@contextlib.contextmanager
def private_sav_copy(archive, expected, tmp_root=None):
    """Same temporary-copy discipline as metadata_inventory.read_metadata (P0), reused constants and
    link-safe removal; the copy is always removed, also on errors."""
    tmp = Path(tempfile.mkdtemp(prefix=mi.TEMP_PREFIX, dir=tmp_root))
    try:
        (tmp / mi.MARKER).write_bytes(b'')
        with zipfile.ZipFile(archive) as z:
            members = [i for i in z.infolist() if Path(i.filename).name == expected['sav_name']]
            if len(members) != 1:
                raise IntegrityError('SAV member missing or duplicated.')
            sav = tmp / 'source.sav'
            with z.open(members[0]) as src, open(sav, 'xb') as dst:
                shutil.copyfileobj(src, dst)
        yield sav
    finally:
        try:
            mi._safe_remove_dir(tmp)
        except (OSError, mi.InventoryError):
            raise mi.InventoryError('Temporary copy could not be removed; it will be removed on the next run '
                                    f'(system temp, prefix {mi.TEMP_PREFIX}).') from None


def check_schema(meta, schema, expected):
    """QC-01: full source schema, metadata only."""
    names = list(meta.column_names)
    if len(names) != expected['columns'] or len(set(names)) != expected['columns']:
        raise ReaderError('QC-01 failed: unexpected number of variables; stop.')
    if names != [n for n, _ in schema]:
        raise ReaderError('QC-01 failed: variable names or order differ from the dictionary; stop.')
    types = getattr(meta, 'readstat_variable_types', {}) or {}
    if any(types.get(n) != t for n, t in schema):
        raise ReaderError('QC-01 failed: variable types differ from the dictionary; stop.')
    if any(getattr(meta, 'missing_ranges', {}) or {}):
        raise ReaderError('QC-01 failed: declared user-missing ranges found; stop.')
    if meta.number_rows is not None and meta.number_rows != expected['rows']:
        raise ReaderError('QC-01 failed: unexpected header row count; stop.')
    return True


class _Private:
    """Never shows content when printed or logged by accident."""

    def __repr__(self):
        return f'<{type(self).__name__}: private content not shown>'

    __str__ = __repr__


@dataclass(repr=False)
class RawLoad(_Private):
    main: pd.DataFrame                 # sample-1 rows, minimal columns, index = 0-based source row position
    s2_keys: np.ndarray                # key values of sample-2 rows only (isolation checks)
    partition_ok: bool                 # SAMPLE in {1, 2} for every row, no blank
    columns_loaded: int
    integrity: dict = field(default_factory=dict)


def read_minimal(archive, expected=EXPECTED, schema=None, reader=None, tmp_root=None):
    """QC-00 (before) -> metadata-only QC-01 -> minimal data read -> QC-00 (after)."""
    if reader is None:
        import pyreadstat
        reader = pyreadstat.read_sav
    if schema is None:
        schema = load_expected_schema()
    before = verify_archive(archive, expected)
    with private_sav_copy(archive, expected, tmp_root) as sav:
        empty, meta = reader(str(sav), metadataonly=True, user_missing=True, apply_value_formats=False)
        if len(empty) != 0:
            raise ReaderError('Metadata-only read returned rows; stop.')
        check_schema(meta, schema, expected)
        allowed = load_columns()
        cols = [n for n in meta.column_names if n in allowed]
        if set(cols) != allowed:
            raise ReaderError('Required source columns missing from the schema; stop.')
        check_load_set(cols)
        df, _ = reader(str(sav), usecols=cols, user_missing=True, apply_value_formats=False,
                       disable_datetime_conversion=True)
        if list(df.columns) != cols or len(df) != expected['rows']:
            raise ReaderError('Data read returned an unexpected shape; stop.')
    after = verify_archive(archive, expected)
    df.index = pd.RangeIndex(len(df))
    sample = df['SAMPLE']
    partition_ok = bool(sample.isin([cfg.MAIN_SAMPLE, cfg.SAMPLE2]).all())
    s2_keys = df.loc[sample == cfg.SAMPLE2, cfg.KEY_CANDIDATE].to_numpy(copy=True)
    main = df.loc[sample == cfg.MAIN_SAMPLE].copy()
    del df, sample                                     # sample-2 non-key values discarded immediately
    return RawLoad(main=main, s2_keys=s2_keys, partition_ok=partition_ok, columns_loaded=len(cols),
                   integrity={'before': before, 'after': after})


def read_selected(archive, columns, expected=EXPECTED, schema=None, reader=None, tmp_root=None, extra_allowed=()):
    """QC_DIAGNOSE reader: QC-00 (before) -> metadata-only QC-01 -> read of the given columns only ->
    QC-00 (after). Returns sample-1 rows only (index = source row position); sample-2 rows are dropped
    entirely right after the read. The local key is not loaded unless listed (the diagnostic does not)."""
    if reader is None:
        import pyreadstat
        reader = pyreadstat.read_sav
    if schema is None:
        schema = load_expected_schema()
    columns = set(columns)
    if 'SAMPLE' not in columns:
        raise ReaderError('Selected columns must include SAMPLE; stop.')
    check_load_set(columns, extra_allowed)
    before = verify_archive(archive, expected)
    with private_sav_copy(archive, expected, tmp_root) as sav:
        empty, meta = reader(str(sav), metadataonly=True, user_missing=True, apply_value_formats=False)
        if len(empty) != 0:
            raise ReaderError('Metadata-only read returned rows; stop.')
        check_schema(meta, schema, expected)
        cols = [n for n in meta.column_names if n in columns]
        if set(cols) != columns:
            raise ReaderError('Selected columns missing from the schema; stop.')
        df, _ = reader(str(sav), usecols=cols, user_missing=True, apply_value_formats=False,
                       disable_datetime_conversion=True)
        if list(df.columns) != cols or len(df) != expected['rows']:
            raise ReaderError('Data read returned an unexpected shape; stop.')
    after = verify_archive(archive, expected)
    df.index = pd.RangeIndex(len(df))
    partition_ok = bool(df['SAMPLE'].isin([cfg.MAIN_SAMPLE, cfg.SAMPLE2]).all())
    main = df.loc[df['SAMPLE'] == cfg.MAIN_SAMPLE].copy()
    del df                                             # sample-2 rows discarded immediately
    return RawLoad(main=main, s2_keys=np.array([]), partition_ok=partition_ok, columns_loaded=len(cols),
                   integrity={'before': before, 'after': after})
