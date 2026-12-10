"""QC_DIAGNOSE: read-only decomposition of the four failed INGEST_QC checks (QC-09, QC-10, QC-12, QC-15).

HISTORICAL: run once by the owner on the pre-R1 rules. From semantic revision R1 on the mode is disabled
(cfg.DISABLED_MODES); the code is kept unchanged for the record and for its synthetic tests.

Scope:
- only the four checks; no target relationship (target items serve eligibility only and appear in no output),
  no EDA, no model, no sample-2 detailed QC; the failed INGEST_QC run is read (RUN_INVALID.json only) and
  never modified; P1 rules are not changed; diagnostic runs are marked DIAGNOSTIC and cannot feed any stage;
- minimal load: eligibility fields + the variables of the four checks + the excluded numeric GM_4a.98_off/on
  (QC-only); no free text, no geography beyond REGION, no local key;
- sub-pattern tables are fixed in advance (no data-driven table design); every table is a partition of a
  stated population with a complementary REST cell;
- disclosure (protocol v1.0 section 6, clearance v1.1 section 4): population n >= 30, cells n >= 10,
  band-aware complementary suppression (no hidden cell can be narrowed below what is already known about it
  by subtracting shown bands), exact values only in the private log, external view as bands, all predefined
  cells always listed (no presence/absence flag that separates 0 from 1-9), code values named only when
  n >= 10 (others merged into OTHER_CODES, which is always shown), a hidden parent cell hides its child table,
  ledger check against earlier releases. Passing these rules is not a guarantee: the summary always requires
  manual disclosure review;
- the diagnostic does not attach a meaning to any undocumented code and failure counts are not root-cause
  evidence on their own; interpretation stays with the owner and must rest on questionnaire/metadata.
"""
import json
from pathlib import Path

import pandas as pd

import p2_cohort as co
import p2_config as cfg
import p2_disclosure as disc
import p2_guard as guard
import semantic_transforms as st
from p2_errors import P2Error
from p2_qc import _now, code_hashes, new_run_dir, write_json
from p2_reader import read_selected
from preflight import EXPECTED, sha256

MODE_LABEL = {'off': 'OFF', 'on': 'ON'}
QC12_VARS = {'SD_3': 4, 'SD_3a_FATHER': 4, 'SD_3b_MOTHER': 4, 'SD_4': 4, 'SD_5': 5, 'REGION': 7}
OTHER = 'OTHER_CODES'


class DiagnoseError(P2Error):
    pass


def diagnostic_columns():
    cols = ['SAMPLE', st.AGE] + list(st.TARGET_ITEMS) + ['GM_1a', 'GM_1b']
    for m in st.MODES:
        cols += [f'GM_3a_{m}', f'GM_3b_{m}'] + [f'GM_4a.{k}_{m}' for k in st.GM4A_ITEMS[m]]
        cols += [f'GM_4a.98_{m}', f'GM_4.1_{m}']
    cols += list(QC12_VARS) + list(st.SD9_ITEMS) + [st.SD9_AUX]
    return cols


# ---------------------------------------------------------------- the four check masks (same rules as run_qc)
def _items(df, m):
    return df[[f'GM_4a.{k}_{m}' for k in st.GM4A_ITEMS[m]]]


def check_masks(df):
    """Failure masks of QC-09, QC-10, QC-12, QC-15 exactly as semantic_transforms.run_qc defines them
    (equivalence is tested on synthetic frames)."""
    out = {c: pd.Series(False, index=df.index) for c in cfg.DIAGNOSED_CHECKS}
    for m in st.MODES:
        never = df[st.GM1[m]] == 2
        r3a, r3b, r41 = df[f'GM_3a_{m}'], df[f'GM_3b_{m}'], df[f'GM_4.1_{m}']
        items = _items(df, m)
        not_routed = never | (r3a == 1) | (r3b == 1)
        invalid = (items.notna() & ~items.isin(st.FREQ_VALID)).any(axis=1)
        out['QC-09'] |= (not_routed & items.notna().any(axis=1)) | (~not_routed & (items.isna().all(axis=1) | invalid))
        out['QC-10'] |= (r41.isna() != never) | (r41.notna() & ~r41.isin([1, 2, 3, 4, 5, 6, 99]))
    for v, hi in QC12_VARS.items():
        out['QC-12'] |= df[v].notna() & ~df[v].isin(range(1, hi + 1))
    aux, items = df[st.SD9_AUX], df[st.SD9_ITEMS]
    pat_a = (aux.isna() | (aux == 2)) & items.isin([1, 2]).all(axis=1)
    pat_b = (aux == 1) & items.isna().all(axis=1)
    out['QC-15'] = ~(pat_a | pat_b)
    return out


# ---------------------------------------------------------------- predefined sub-pattern tables
def _first(conds, index):
    """Exclusive assignment: each row gets the first true label (priority order), else 'REST'."""
    lab = pd.Series('REST', index=index, dtype=object)
    done = pd.Series(False, index=index)
    for name, c in conds:
        c = c.fillna(False).astype(bool) & ~done
        lab[c] = name
        done |= c
    return lab


def _code_label(v):
    if float(v).is_integer():
        n = int(v)
        return f'CODE_{n}' if n >= 0 else f'CODE_M{-n}'
    return 'CODE_' + f'{v:.2f}'.replace('.', '_').replace('-', 'M')


def _code_table(values):
    """Value-count table of out-of-range codes. Only the exact private counts carry all values."""
    vc = pd.Series(values).value_counts()
    return {_code_label(k): int(v) for k, v in vc.items()}


def tables(df):
    """Exact private tables: {table_id: {'population': n, 'cells': {label: n}}}. Fixed design, no data-driven
    choice of cells except code-value labels, which the disclosure step merges unless n >= 10."""
    T = {}

    def add(tid, labels, order):
        cnt = labels.value_counts()
        T[tid] = {'population': int(len(labels)), 'cells': {k: int(cnt.get(k, 0)) for k in order}}

    for m in st.MODES:
        M = MODE_LABEL[m]
        never = df[st.GM1[m]] == 2
        r3a, r3b, r41, a98 = df[f'GM_3a_{m}'], df[f'GM_3b_{m}'], df[f'GM_4.1_{m}'], df[f'GM_4a.98_{m}']
        items = _items(df, m)
        answered = items.notna().any(axis=1)
        all_blank = items.isna().all(axis=1)
        not_routed = never | (r3a == 1) | (r3b == 1)
        invalid = (items.notna() & ~items.isin(st.FREQ_VALID)).any(axis=1)
        # QC-09 status per mode (population: eligible cohort)
        lab = _first([('NOT_ROUTED_GM1_NO_ANSWERED', never & answered),
                      ('NOT_ROUTED_GM3A_1_ANSWERED', (r3a == 1) & answered),
                      ('NOT_ROUTED_GM3B_1_ANSWERED', (r3b == 1) & answered),
                      ('ROUTED_ALL_NAMED_BLANK', ~not_routed & all_blank),
                      ('ROUTED_INVALID_CODE', ~not_routed & invalid)], df.index)
        order09 = ['NOT_ROUTED_GM1_NO_ANSWERED', 'NOT_ROUTED_GM3A_1_ANSWERED', 'NOT_ROUTED_GM3B_1_ANSWERED',
                   'ROUTED_ALL_NAMED_BLANK', 'ROUTED_INVALID_CODE', 'REST']
        add(f'T09A_{M}', lab, order09)
        # Among not-routed answered rows, are all answered values 1 (never)?
        nr = lab.str.startswith('NOT_ROUTED')
        only1 = items.where(items.notna(), 1).eq(1).all(axis=1)
        add(f'T09B_{M}', _first([('ALL_ANSWERED_VALUES_1', only1)], df.index)[nr], ['ALL_ANSWERED_VALUES_1', 'REST'])
        # Routed but all named items blank, by GM_4a.98 answered and by GM_3a/GM_3b = 99
        rb = lab == 'ROUTED_ALL_NAMED_BLANK'
        dk = (r3a == 99) | (r3b == 99)
        sub = _first([('A98_ANSWERED_DK99', a98.notna() & dk), ('A98_ANSWERED_NO_DK99', a98.notna() & ~dk),
                      ('A98_BLANK_DK99', a98.isna() & dk)], df.index)[rb]
        add(f'T09C_{M}', sub.replace('REST', 'A98_BLANK_NO_DK99'),
            ['A98_ANSWERED_DK99', 'A98_ANSWERED_NO_DK99', 'A98_BLANK_DK99', 'A98_BLANK_NO_DK99'])
        # Routed rows with at least one answer: is code 1 (never) used at all?
        ra = ~not_routed & answered
        any1 = items.eq(1).any(axis=1)
        add(f'T09D_{M}', _first([('ANY_NAMED_ITEM_CODE_1', any1)], df.index)[ra], ['ANY_NAMED_ITEM_CODE_1', 'REST'])
        # Routed rows with invalid codes, by code class (priority order)
        ri = ~not_routed & invalid
        vals = items.where(items.notna() & ~items.isin(st.FREQ_VALID))
        cls = _first([('CODE_99', vals.eq(99).any(axis=1)), ('CODE_0', vals.eq(0).any(axis=1)),
                      ('CODE_8_TO_98', ((vals >= 8) & (vals <= 98) & (vals % 1 == 0)).any(axis=1)),
                      ('NON_INTEGER', ((vals % 1 != 0) & vals.notna()).any(axis=1))], df.index)[ri]
        add(f'T09E_{M}', cls.replace('REST', 'OTHER_CLASS'),
            ['CODE_99', 'CODE_0', 'CODE_8_TO_98', 'NON_INTEGER', 'OTHER_CLASS'])
        # QC-10 status per mode
        valid41 = r41.isin([1, 2, 3, 4, 5, 6, 99])
        lab10 = _first([('GM1_NO_ANSWERED', never & r41.notna()),
                        ('GM1_YES_BLANK_GM3A_1', ~never & r41.isna() & (r3a == 1)),
                        ('GM1_YES_BLANK_GM3A_2_TO_7', ~never & r41.isna() & r3a.isin(cfg.GM3A_VALID)),
                        ('GM1_YES_BLANK_GM3A_99', ~never & r41.isna() & (r3a == 99)),
                        ('GM1_YES_BLANK_GM3A_OTHER', ~never & r41.isna()),
                        ('INVALID_CODE', ~never & r41.notna() & ~valid41)], df.index)
        add(f'T10A_{M}', lab10, ['GM1_NO_ANSWERED', 'GM1_YES_BLANK_GM3A_1', 'GM1_YES_BLANK_GM3A_2_TO_7',
                                 'GM1_YES_BLANK_GM3A_99', 'GM1_YES_BLANK_GM3A_OTHER', 'INVALID_CODE', 'REST'])
        # Invalid code values
        T[f'T10B_{M}'] = {'population': int((lab10 == 'INVALID_CODE').sum()),
                          'cells': _code_table(r41[lab10 == 'INVALID_CODE']), 'code_values': True}
    # QC-12: out-of-range per variable, and code values
    for v, hi in QC12_VARS.items():
        oor = df[v].notna() & ~df[v].isin(range(1, hi + 1))
        add(f'T12A_{v.upper()}', _first([('OUT_OF_RANGE', oor)], df.index), ['OUT_OF_RANGE', 'REST'])
        T[f'T12B_{v.upper()}'] = {'population': int(oor.sum()), 'cells': _code_table(df.loc[oor, v]),
                                 'code_values': True}
    # QC-15: SD_9 pattern partition and use of code 2
    aux, items = df[st.SD9_AUX], df[st.SD9_ITEMS]
    decl, not_decl = aux == 1, aux.isna() | (aux == 2)
    inv = (aux.notna() & ~aux.isin([1, 2])) | (items.notna() & ~items.isin([1, 2])).any(axis=1)
    blank_any, blank_all = items.isna().any(axis=1), items.isna().all(axis=1)
    has2 = items.eq(2).any(axis=1)
    lab15 = _first([('INVALID_CODE', inv),
                    ('PATTERN_A', not_decl & ~blank_any),
                    ('PATTERN_B', decl & blank_all),
                    ('NOT_DECLINED_ALL_BLANK', not_decl & blank_all),
                    ('NOT_DECLINED_PARTIAL_ONLY_CODE_1', not_decl & blank_any & ~has2),
                    ('NOT_DECLINED_PARTIAL_WITH_CODE_2', not_decl & blank_any & has2),
                    ('DECLINED_WITH_ANSWERS', decl & ~blank_all)], df.index)
    add('T15A_SD9', lab15, ['PATTERN_A', 'PATTERN_B', 'INVALID_CODE', 'NOT_DECLINED_ALL_BLANK',
                            'NOT_DECLINED_PARTIAL_ONLY_CODE_1', 'NOT_DECLINED_PARTIAL_WITH_CODE_2',
                            'DECLINED_WITH_ANSWERS', 'REST'])
    add('T15B_SD9', _first([('ANY_ITEM_CODE_2', has2)], df.index), ['ANY_ITEM_CODE_2', 'REST'])
    add('T15C_SD9', _first([('SD9_9_CODE_2', aux == 2)], df.index), ['SD9_9_CODE_2', 'REST'])
    return T


# ---------------------------------------------------------------- disclosure
# child table -> parent cells whose sum is the child population; a hidden parent hides the child entirely
PARENTS = {}
for _M in MODE_LABEL.values():
    PARENTS[f'T09B_{_M}'] = (f'T09A_{_M}', ('NOT_ROUTED_GM1_NO_ANSWERED', 'NOT_ROUTED_GM3A_1_ANSWERED',
                                           'NOT_ROUTED_GM3B_1_ANSWERED'))
    PARENTS[f'T09C_{_M}'] = (f'T09A_{_M}', ('ROUTED_ALL_NAMED_BLANK',))
    PARENTS[f'T09E_{_M}'] = (f'T09A_{_M}', ('ROUTED_INVALID_CODE',))
    PARENTS[f'T10B_{_M}'] = (f'T10A_{_M}', ('INVALID_CODE',))
for _v in QC12_VARS:
    PARENTS[f'T12B_{_v.upper()}'] = (f'T12A_{_v.upper()}', ('OUT_OF_RANGE',))


def _suppressed(tid, labels):
    if tid.startswith(('T10B_', 'T12B_')):            # code tables: never reveal which codes exist
        labels = [OTHER]
    return {'table': tid, 'population': disc.SUPPRESSED, 'cells': [{'cell': k, 'range': disc.SUPPRESSED}
                                                                 for k in labels]}


def safe_table(tid, t, expected_n=cfg.EXPECTED_MAIN_ELIGIBLE):
    """External view of one table (bands only). The population is shown exactly only when it is the published
    design constant (eligible cohort); code values are named only with n >= 10 (OTHER_CODES always shown)."""
    cells = dict(t['cells'])
    if t.get('code_values'):
        named = {k: v for k, v in cells.items() if v >= cfg.MIN_CELL}
        cells = dict(named, **{OTHER: sum(v for k, v in cells.items() if k not in named)})
    known = t['population'] == expected_n and not t.get('code_values')
    pop, shown = disc.banded_table(cells, total=t['population'], total_known=known)
    if pop == disc.SUPPRESSED:
        return _suppressed(tid, cells)
    if known:
        pop = disc.band(expected_n)[0] if disc.band(expected_n) else disc.SUPPRESSED
    return {'table': tid, 'population': pop, 'cells': [{'cell': k, 'range': r} for k, r in shown.items()]}


def safe_tables(T, ledger=None, expected_n=cfg.EXPECTED_MAIN_ELIGIBLE):
    out = {tid: safe_table(tid, t, expected_n) for tid, t in T.items()}
    for child, (parent, parent_cells) in PARENTS.items():
        rng = {c['cell']: c['range'] for c in out[parent]['cells']}
        if any(rng.get(pc) == disc.SUPPRESSED for pc in parent_cells):
            out[child] = _suppressed(child, [c['cell'] for c in out[child]['cells']])
    if ledger is not None:                              # cross-output check against earlier releases
        for tid, view in out.items():
            entries = [{'population': tid, 'measure': c['cell'], 'value': T[tid]['cells'].get(c['cell'],
                        sum(v for k, v in T[tid]['cells'].items() if c['cell'] == OTHER and v < cfg.MIN_CELL))}
                       for c in view['cells'] if c['range'] != disc.SUPPRESSED]
            if entries and ledger.record(entries):
                out[tid] = _suppressed(tid, [c['cell'] for c in view['cells']])
    return list(out.values())


# ---------------------------------------------------------------- run
def check_failed_run(failed_run):
    """The INGEST_QC run under diagnosis: INVALID, never finalized, failed only on the four checks."""
    d = Path(failed_run)
    inv = d / 'RUN_INVALID.json'
    if (d / 'RUN_VALID.json').exists() or not inv.is_file():
        raise DiagnoseError('Given run is not an invalid INGEST_QC run; stop.')
    rec = json.loads(inv.read_text(encoding='utf-8'))
    failed = rec.get('failed_checks') or []
    if rec.get('mode') != 'INGEST_QC' or not failed or not set(failed) <= set(cfg.DIAGNOSED_CHECKS):
        raise DiagnoseError('Failed run is outside the approved diagnostic scope; stop.')
    return sorted(failed), sha256(inv)


def run_diagnose(archive, out_base, failed_run, *, expected=EXPECTED, schema=None, reader=None, tmp_root=None,
                 expected_n=cfg.EXPECTED_MAIN_ELIGIBLE, ledger=None):
    failed, inv_sha = check_failed_run(failed_run)
    raw = read_selected(archive, diagnostic_columns(), expected, schema=schema, reader=reader, tmp_root=tmp_root,
                        extra_allowed=cfg.DIAGNOSTIC_NUMERIC_EXTRA)
    if not raw.partition_ok:
        raise DiagnoseError('ISO-PARTITION not reproduced; stop.')
    mask = co.eligibility_mask(raw.main, cfg.MAIN_SAMPLE)
    if int(mask.sum()) != expected_n:
        raise DiagnoseError('QC-02 not reproduced: eligible count differs; stop.')
    df = raw.main.loc[mask, [c for c in raw.main.columns if c not in st.TARGET_ITEMS]]
    columns_loaded = raw.columns_loaded
    del raw, mask                                      # target items dropped before any diagnostic step
    masks = check_masks(df)
    reproduced = {c.lower().replace('-', '_'): bool(masks[c].any()) == (c in failed) for c in cfg.DIAGNOSED_CHECKS}
    T = tables(df)
    del df
    run_dir = new_run_dir(out_base, 'QC_DIAGNOSE')
    write_json(run_dir, 'diagnose_private.json', {
        'failed_run_invalid_sha256': inv_sha, 'failed_checks_of_run': failed,
        'check_failure_counts': {c: int(m.sum()) for c, m in masks.items()}, 'tables': T})
    summary = {'stage': 'QC_DIAGNOSE', 'status': 'DIAGNOSTIC', 'failed_checks': failed,
               'reproduced': reproduced, 'eligible_count': {'expected': expected_n, 'match': True},
               'columns_loaded': columns_loaded,
               'diagnostics': safe_tables(T, ledger, expected_n),
               'participant_rows_printed': 0, 'real_fit_attempts': 0,
               'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED',
               'output_policy': 'ranges only; n>=30 population, n>=10 cells, complementary suppression'}
    guard.validate_safe_payload(summary)
    write_json(run_dir, 'safe_summary.json', summary)
    write_json(run_dir, 'RUN_DIAGNOSTIC.json', {
        'status': 'DIAGNOSTIC', 'mode': 'QC_DIAGNOSE', 'feeds_later_stages': False,
        'failed_run_invalid_sha256': inv_sha, 'code_sha256': code_hashes(), 'created_utc': _now(),
        'files': {f: sha256(run_dir / f) for f in ('diagnose_private.json', 'safe_summary.json')}})
    return run_dir, summary
