"""Allowlist infrastructure: consistency of the P1 tables (incl. the E2 shared semantic map), model-input
lists per block, leakage guards, and the proposal -> feature-scope approval -> hash lock mechanism.

Single source of truth: data dictionary v0.3 and the v0.2 tables (hash-checked)
together with semantic_transforms.derived_columns(); the existing transforms are reused, not
rewritten. Raw input sources and QC-only dependencies are kept apart (SD_9.9, F2, SAMPLE are never inputs).
Core pre-encoder counts E1-E4 = 17/81/101/111 (semantic revision R1; SD_9 is excluded).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import p2_config as cfg
import p2_guard as guard
import semantic_transforms as st
from p2_errors import AllowlistError, OutputExistsError
from preflight import sha256

TABLES = {'dictionary': 'data_dictionary', 'allowlist': 'allowlist_draft', 'transform_map': 'transform_map',
          'permutation': 'permutation_groups', 'e2_map': 'e2_map', 'qc': 'qc_table'}
FORBIDDEN_INCLUSIONS = {'EXCLUDED_LOCKED', 'EXCLUDED', 'TARGET', 'FILTER', 'ROUTING_QC_ONLY', 'AUXILIARY_QC_ONLY'}
RESERVED_NAMES = {'__key', '__y', '__source_row', '__partition', cfg.KEY_CANDIDATE, 'SAMPLE', 'F2', st.SD9_AUX,
                  *st.TARGET_ITEMS, 'y', 'target', 'stratum', 'key', 'source_row', 'row', 'index', 'partition'}
CORE_COUNTS = {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111}
SD9_EXTRA = 0                                                  # R1-15: SD_9 excluded, no conditional group
DRAFT_STATUS = 'DRAFT_NOT_LOCKED_PENDING_D2'


def load_tables(hashes_file=cfg.PROTECTED_HASHES_FILE):
    """The six P1 closure tables, each verified against its recorded SHA-256 before reading."""
    data = json.loads(Path(hashes_file).read_text(encoding='utf-8'))
    out = {}
    for name, key in TABLES.items():
        rel = data['binding'][key]
        p = cfg.ROOT / rel
        if sha256(p) != data['files'][rel]:
            raise AllowlistError('A P1 closure table differs from its recorded hash; stop.')
        out[name] = pd.read_csv(p, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    return out


def _split(s):
    return tuple(x for x in s.split('|') if x)


def consistency_check(tables):
    """Tables and the semantic specification describe exactly the same 114 derived columns."""
    spec = st.derived_columns()
    cols = [d['column'] for d in spec]
    if cols != st.block_columns('E4'):
        raise AllowlistError('Specification order differs; stop.')
    a, t, p = tables['allowlist'], tables['transform_map'], tables['permutation']
    for df in (a, t, p):
        if df['derived_column'].tolist() != cols:
            raise AllowlistError('A table lists different derived columns; stop.')
    if set(a['status']) != {DRAFT_STATUS}:
        raise AllowlistError('Draft allowlist status unexpected; stop.')
    d = tables['dictionary'].set_index('variable')
    order = list(cfg_blocks())
    for row, sp in zip(a.itertuples(index=False), spec):
        if _split(row.raw_sources) != sp['raw_sources'] or _split(row.qc_dependencies_not_inputs) != sp['qc_dependencies']:
            raise AllowlistError('Raw or QC-only dependencies differ from the specification; stop.')
        if row.kind != sp['kind'] or row.first_block != sp['block']:
            raise AllowlistError('Kind or block differs from the specification; stop.')
        flags = [getattr(row, f'in_{b}') == '1' for b in order]
        if flags != [order.index(b) >= order.index(sp['block']) for b in order]:
            raise AllowlistError('Cumulative block flags inconsistent; stop.')
        if (row.candidate_status == 'CORE') != (sp['candidate'] == 'CORE'):
            raise AllowlistError('Candidate status differs from the specification; stop.')
        for s in sp['raw_sources']:
            if d.loc[s, 'v02_inclusion'] not in ('INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE'):
                raise AllowlistError('A raw input source is not a candidate in the dictionary; stop.')
        for q in sp['qc_dependencies']:
            if d.loc[q, 'v02_inclusion'] != 'AUXILIARY_QC_ONLY':
                raise AllowlistError('A QC-only dependency is not auxiliary in the dictionary; stop.')
    return {'derived_columns': len(cols), 'core': int((a['candidate_status'] == 'CORE').sum()),
            'conditional': int((a['candidate_status'] != 'CORE').sum())}


def cfg_blocks():
    return st.BLOCK_ORDER


def source_dependencies(include_sd9):
    """Raw input sources vs QC-only dependencies (kept separate; never overlapping)."""
    spec = [d for d in st.derived_columns() if include_sd9 or d['candidate'] == 'CORE']
    raw = sorted({s for d in spec for s in d['raw_sources']})
    qc = sorted({q for d in spec for q in d['qc_dependencies']} | set(st.QC_ONLY_SOURCES))
    if set(raw) & set(qc):
        raise AllowlistError('A QC-only field is also a raw input; stop.')
    return {'raw_input_sources': raw, 'qc_only_sources': qc}


def block_inputs(block, include_sd9=False):
    if not isinstance(include_sd9, bool):
        raise AllowlistError('SD_9 decision must be explicit; stop.')
    if include_sd9:
        raise AllowlistError('SD_9 is excluded by R1-15; it cannot be included; stop.')
    return st.block_columns(block, include_conditional=False)


def encoder_upper_bounds():
    """Post-encoder column upper bound per block: numeric/indicator columns plus every possible one-hot level
    (documented tokens, MISSING/NONRESPONSE and, for R1-12 variables, UNDOCUMENTED_CODE)."""
    levels = {}
    for d in st.derived_columns():
        if d['kind'] == 'nominal':
            src = d['primary_source']
            toks = set(st.TOKENS[src].values()) | {st.BLANK_TOKEN[src]}
            if src in st.UNDOC_NOMINAL:
                toks.add(st.UNDOC_TOKEN)
            levels[d['column']] = len(toks)
    return {b: sum(levels.get(c, 1) for c in st.block_columns(b)) for b in st.BLOCK_ORDER}


def expected_counts(include_sd9=False):
    block_inputs('E1', include_sd9)
    return dict(CORE_COUNTS)


def assert_no_leakage(columns):
    """Model-input column list: only specified derived columns; no reserved name; no forbidden raw source."""
    spec = {d['column']: d for d in st.derived_columns()}
    for c in columns:
        if c in RESERVED_NAMES or c not in spec:
            raise AllowlistError('Model input contains a reserved or unspecified column; stop.')
        for s in spec[c]['raw_sources']:
            if st.classify(s)['inclusion'] in FORBIDDEN_INCLUSIONS:
                raise AllowlistError('Model input derives from an excluded, target, identifier or QC-only field; stop.')
    return True


def assert_no_value_leak(X, *vectors):
    """No numeric model input column equals the target, a key or a row-position vector."""
    num = X.select_dtypes(include=[np.number])
    for v in vectors:
        v = np.asarray(v, dtype=float)
        for c in num.columns:
            col = num[c].to_numpy(dtype=float)
            if col.shape == v.shape and np.array_equal(col, v, equal_nan=True):
                raise AllowlistError('A model input column reproduces the target, a key or row order; stop.')
    return True


# ---------------------------------------------------------------- E2 shared semantics
def e2_consistency_check(tables):
    """Metadata check of e2_shared_semantic_map_v0.2 against the running specification (no data):
    it lists exactly the E1/E2 raw sources plus their QC-only dependency, with the same role and block, the
    same derived columns per primary source, one shared transform (no sample-specific branch) and the
    assignment-5-only procedure for sample 2; no E3/E4 field appears."""
    e = tables['e2_map']
    spec = [d for d in st.derived_columns() if d['block'] in ('E1', 'E2')]
    raw = {s for d in spec for s in d['raw_sources']}
    qc = {q for d in spec for q in d['qc_dependencies']}
    names = e['raw_variable'].tolist()
    if len(names) != len(set(names)) or set(names) != raw | qc:
        raise AllowlistError('E2 map does not list exactly the E1/E2 sources and QC-only dependencies; stop.')
    by_primary = {}
    for d in spec:
        by_primary.setdefault(d['primary_source'], []).append(d['column'])
    for r in e.itertuples(index=False):
        v = r.raw_variable
        if r.role != st.classify(v)['role']:
            raise AllowlistError('E2 map role differs from the classification; stop.')
        blocks = {d['block'] for d in spec if v in d['raw_sources']}
        if (v in qc and r.block != 'none') or (v not in qc and {r.block} != blocks):
            raise AllowlistError('E2 map block differs from the specification; stop.')
        if v in qc:
            if not r.derived_columns.startswith('none (QC dependency only'):
                raise AllowlistError('E2 map gives a QC-only field derived columns; stop.')
        elif list(_split(r.derived_columns)) != by_primary.get(v, []):
            raise AllowlistError('E2 map derived columns differ from the specification; stop.')
        if not (r.sample1_available.startswith('yes') and r.sample2_available.startswith('yes')
                and r.same_semantics.startswith('yes')):
            raise AllowlistError('E2 map does not declare shared semantics for both subsamples; stop.')
        if not r.transform_function.startswith('semantic_transforms.apply_transforms') \
                or 'no sample-specific branch' not in r.transform_function:
            raise AllowlistError('E2 map transform differs from the shared deterministic function; stop.')
        if 'assignment 5 only' not in r.sample2_procedure or 'never used for model or feature selection' \
                not in r.sample2_procedure:
            raise AllowlistError('E2 map sample-2 procedure differs from the closure rules; stop.')
    e3e4 = {s for d in st.derived_columns() if d['block'] in ('E3', 'E4') for s in d['raw_sources']}
    if set(names) & e3e4:
        raise AllowlistError('E2 map contains E3/E4 fields not measured in sample 2; stop.')
    return {'e2_map_rows': len(names), 'raw_sources': len(raw), 'qc_only': len(qc)}


# ---------------------------------------------------------------- proposal -> feature-scope approval -> lock
LOCK_STATUS = 'FEATURE_SCOPE_LOCKED'


def propose(out_dir, include_sd9=False, tables=None):
    """Write a proposal file (private) for the owner's feature-scope review; returns (path, sha256)."""
    block_inputs('E1', include_sd9)
    tables = tables if tables is not None else load_tables()
    consistency_check(tables)
    e2_consistency_check(tables)
    cols = block_inputs('E4', include_sd9)
    assert_no_leakage(cols)
    a = tables['allowlist'].set_index('derived_column').loc[cols].reset_index()
    a['status'] = 'PROPOSED_PENDING_SCOPE_APPROVAL'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f'allowlist_proposal_sd9_{"in" if include_sd9 else "out"}.csv'
    try:
        with p.open('x', encoding='utf-8', newline='') as f:
            a.to_csv(f, index=False, lineterminator='\n')
    except FileExistsError:
        raise OutputExistsError('Allowlist proposal already exists; nothing overwritten.') from None
    return p, sha256(p)


def lock(proposal_path, approval_path, ingest_valid_sha256, key_decision_sha256, code_lock_sha256, out_dir):
    """Hash-lock an approved proposal (feature scope only)."""
    proposal_path = Path(proposal_path)
    psha = sha256(proposal_path)
    ok = guard.validate_feature_scope_approval(approval_path, psha, ingest_valid_sha256, key_decision_sha256,
                                               code_lock_sha256)
    a = pd.read_csv(proposal_path, encoding='utf-8', dtype=str, keep_default_na=False)
    cols = a['derived_column'].tolist()
    if cols != block_inputs('E4', ok['include_conditional_sd9']):
        raise AllowlistError('Proposal does not match the approved SD_9 decision; stop.')
    assert_no_leakage(cols)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / 'allowlist_lock_v1.json'
    rec = {'status': LOCK_STATUS, 'stage': 'P2.2', 'final_d2_acceptance': False,
           'allowlist_file': proposal_path.name, 'allowlist_sha256': psha,
           'include_conditional_sd9': ok['include_conditional_sd9'], 'columns': cols,
           'block_counts': {b: len(block_inputs(b, ok['include_conditional_sd9'])) for b in st.BLOCK_ORDER},
           'scope_approval_sha256': ok['scope_approval_sha256'], 'ingest_run_valid_sha256': ingest_valid_sha256,
           'key_decision_sha256': key_decision_sha256, 'code_lock_sha256': code_lock_sha256}
    try:
        with lock_path.open('x', encoding='utf-8') as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    except FileExistsError:
        raise OutputExistsError('Allowlist lock already exists; nothing overwritten.') from None
    return lock_path, sha256(lock_path)


def verify_lock(lock_path, ingest_valid_sha256=None, key_decision_sha256=None):
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        raise AllowlistError('No feature-scope lock found; stage order requires P2.2 first.')
    rec = json.loads(lock_path.read_text(encoding='utf-8'))
    proposal_path = lock_path.parent / rec['allowlist_file']
    if rec.get('status') != LOCK_STATUS or rec.get('final_d2_acceptance') is not False \
            or not proposal_path.is_file() or sha256(proposal_path) != rec['allowlist_sha256']:
        raise AllowlistError('Feature-scope lock invalid or locked file changed; stop.')
    if rec['columns'] != block_inputs('E4', rec['include_conditional_sd9']):
        raise AllowlistError('Locked columns differ from the specification; stop.')
    if ingest_valid_sha256 is not None and rec['ingest_run_valid_sha256'] != ingest_valid_sha256:
        raise AllowlistError('Feature-scope lock belongs to a different QC run; stop.')
    if key_decision_sha256 is not None and rec['key_decision_sha256'] != key_decision_sha256:
        raise AllowlistError('Feature-scope lock belongs to a different key decision; stop.')
    assert_no_leakage(rec['columns'])
    return rec, sha256(lock_path)
