"""DEV_EDA: descriptive EDA on the verified DEV partition only.

Code-lock transition: this module is an EXTENSION. No file under the base code lock
(config/p2_code_lock.json) is modified, so every existing RUN_VALID record, the key decision, the
feature-scope lock and the dev run stay valid without re-running anything and without relaxing any
verifier. The extension has its own lock (config/p2_eda_lock.json) that names the exact base-lock hash it
extends; it is refused if the base lock or any extension file differs.

Isolation: the only analytic source is p2_isolation.DevDataAccess (verified DEV partition, content-checked
keys). DevDataAccess reads the private key manifests for technical isolation only and keeps no test or
sample-2 values; this module never opens split/partition/sample-2 files itself, takes no archive path and
never calls the raw reader. No learned preprocessing, feature selection, model or fit (0/956).

Semantics: R1 transforms are used unchanged. Every table is a fixed partition of the 397 dev participants
with explicit, separate cells for structural non-applicability, structural zero, NOT_ASKED, nonresponse,
BLANK and UNDOCUMENTED_CODE. Bands and merges are fixed in code before any data is seen. Ordinal means and
standard deviations are descriptive summaries of coded responses. EDA never changes the feature list or rules.

Disclosure: cells n >= 10, complementary suppression, equivalent cells across tables share suppression,
declared cross-table differences must be 0 or >= 10, cells that could reconstruct a cohort-level release in
the local ledger (QC summaries, QC_DIAGNOSE) are suppressed (dev vs cohort differencing would expose the test
part), families with possible unverified earlier cohort-level releases are suppressed (register), statistics
are released only when their table has no hidden cell. Exact values stay in the private file. The safe
summary is never shareable before the owner's manual review.
"""
import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p2_allowlist as al  # noqa: E402
import p2_config as cfg  # noqa: E402
import p2_disclosure as disc  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_isolation as iso  # noqa: E402
import semantic_transforms as st  # noqa: E402
from p2_errors import P2Error, SAFE_MESSAGE_TYPES  # noqa: E402
from p2_qc import _now, code_hashes, new_run_dir, verify_valid_run, write_json  # noqa: E402
from preflight import sha256  # noqa: E402

MODE = 'DEV_EDA'
EDA_LOCK_FILE = cfg.CONFIG / 'p2_eda_lock.json'
EDA_LOCK_FILES = ('scripts/p2_eda.py', 'config/p2_prior_cohort_releases.json')
REGISTER_FILE = cfg.CONFIG / 'p2_prior_cohort_releases.json'
EDA_AUTH_TEMPLATE = cfg.CONFIG / 'dev_eda_authorization.TEMPLATE.json'
EDA_AUTH_TYPE = 'YOUTHSHIELD_DEV_EDA_AUTHORIZATION'
EDA_AUTH_KEYS = {'authorization_type', 'version', 'status', 'authorized_by', 'date', 'mode', 'protocol_sha256',
                 'clearance_sha256', 'code_lock_sha256', 'eda_lock_sha256', 'dev_run_valid_sha256', 'statement'}
EDA_AUTH_STATEMENT = ('I, the project owner, explicitly authorize descriptive EDA on the verified DEV partition only, '
                      'without test or sample-2 data, preprocessing fits, feature selection or model training.')
DEV_N = cfg.EXPECTED_DEV
OUT_OF_RANGE = 'OTHER'

# ---------------------------------------------------------------- fixed bands (defined before any data is seen)
AGE_BANDS = ((19, 22, 'AGE_19_22'), (23, 26, 'AGE_23_26'), (27, 30, 'AGE_27_30'), (31, 34, 'AGE_31_34'))
HOUSEHOLD_BANDS = ((1, 1, 'HH_1'), (2, 2, 'HH_2'), (3, 3, 'HH_3'), (4, 4, 'HH_4'), (5, 97, 'HH_5PLUS'))
FREQ_BANDS = ((0, 0, 'F0_NO_OCCASIONS'), (1, 1, 'F1_1_4'), (2, 2, 'F2_5_14'), (3, 6, 'F3PLUS_15_PLUS'))
SPEND_BANDS = ((1, 1, 'BR1_LE20'), (2, 2, 'BR2_21_40'), (3, 4, 'BR3_4_41_80'), (5, 6, 'BR5_6_GT80'))
GB_A1_BINS = ((1, 2, 'B1_2'), (3, 5, 'B3_5'), (6, 7, 'B6_7'))
GB_A2_BINS = ((1, 1, 'B1'), (2, 3, 'B2_3'), (4, 5, 'B4_5'))
TARGET_CELLS = ('Y0', 'Y1', 'Y2', 'Y3', 'Y4PLUS')      # protocol 8: 4+ merged
ORDINAL_NOTE = 'descriptive summary of coded ordinal responses (codes treated as numbers)'

# cohort-level releases in the local ledger that EDA cells could help reconstruct (static, by meaning)
L_W1 = (r'^main_cohort$', r'^QC-W1_n$')
L_W4_T09 = [(r'^main_cohort$', r'^QC-W4_n$'), (r'^T09[A-E]_(OFF|ON)$', r'.*')]
L_W5_T10 = [(r'^main_cohort$', r'^QC-W5_n$'), (r'^T10A_(OFF|ON)$', r'^GM1_YES_BLANK')]
L_W6_T12 = [(r'^main_cohort$', r'^QC-W6_n$'), (r'^T12[AB]_', r'.*')]
L_DK99 = [(r'^T09C_(OFF|ON)$', r'DK99')]


class EdaError(P2Error):
    pass


# ---------------------------------------------------------------- locks and authorization
def verify_eda_lock(base_lock_sha256=None, lock_path=None, root=None):
    """Base lock unchanged and equal to the one this extension names; extension files unchanged."""
    root = Path(root or cfg.ROOT)
    lock_path = Path(lock_path or EDA_LOCK_FILE)
    base = base_lock_sha256 or guard.verify_code_lock(root=root)
    if not lock_path.is_file():
        raise EdaError('EDA extension lock missing; stop.')
    rec = json.loads(lock_path.read_text(encoding='utf-8'))
    if rec.get('extends_base_code_lock_sha256') != base:
        raise EdaError('EDA extension was built on a different base code lock; stop.')
    files = rec.get('files', {})
    if set(files) != set(EDA_LOCK_FILES):
        raise EdaError('EDA extension lock lists unexpected files; stop.')
    if any(not (root / f).is_file() or sha256(root / f) != h for f, h in files.items()):
        raise EdaError('An EDA extension file differs from its lock; stop.')
    return sha256(lock_path)


def validate_eda_authorization(path, dev_valid_sha256, base_lock_sha256, eda_lock_sha256,
                               protocol_sha256=None, clearance_sha256=None):
    if Path(path).resolve() == EDA_AUTH_TEMPLATE.resolve():
        raise guard.GuardError('The template is not an authorization; refused.')
    a = guard._read_json(path, 'EDA authorization')
    if not isinstance(a, dict) or set(a) != EDA_AUTH_KEYS:
        raise guard.GuardError('EDA authorization fields differ from the required schema; refused.')
    if a['authorization_type'] != EDA_AUTH_TYPE or a['version'] != 1 or a['mode'] != MODE:
        raise guard.GuardError('EDA authorization type, version or mode not recognised; refused.')
    if a['status'] != 'AUTHORIZED' or a['authorized_by'] != 'project_owner' or a['statement'] != EDA_AUTH_STATEMENT:
        raise guard.GuardError('EDA authorization is not a valid project-owner authorization; refused.')
    guard._check_date(a['date'], 'EDA authorization')
    h = guard._h
    if h(a['protocol_sha256']) != (protocol_sha256 or cfg.binding_hash('protocol')) or \
            h(a['clearance_sha256']) != (clearance_sha256 or cfg.binding_hash('clearance')):
        raise guard.GuardError('EDA authorization is bound to a different protocol/clearance version; refused.')
    if h(a['code_lock_sha256']) != base_lock_sha256 or h(a['eda_lock_sha256']) != eda_lock_sha256:
        raise guard.GuardError('EDA authorization is bound to a different code version; refused.')
    if h(a['dev_run_valid_sha256']) != dev_valid_sha256:
        raise guard.GuardError('EDA authorization refers to a different dev run; refused.')
    return {'authorization_sha256': sha256(path)}


def load_register(path=None):
    rec = json.loads(Path(path or REGISTER_FILE).read_text(encoding='utf-8'))
    return set(rec['unverified_cohort_level_families'])


# ---------------------------------------------------------------- tables
def _band(v, bands):
    lab = pd.Series(OUT_OF_RANGE, index=v.index, dtype=object)
    for lo, hi, name in bands:
        lab[(v >= lo) & (v <= hi)] = name
    return lab


def _first(conds, index, rest=OUT_OF_RANGE):
    lab = pd.Series(rest, index=index, dtype=object)
    done = pd.Series(False, index=index)
    for name, c in conds:
        c = c.fillna(False).astype(bool) & ~done
        lab[c] = name
        done |= c
    return lab


def _table(lab, order, family='DESCRIPTIVE', links=None, stats=None):
    cnt = lab.value_counts()
    if int(cnt.get(OUT_OF_RANGE, 0)) or set(cnt.index) - set(order) - {OUT_OF_RANGE}:
        raise EdaError('A value falls outside the fixed EDA categories; stop (no data-driven category).')
    cells = {k: int(cnt.get(k, 0)) for k in order}             # complete partition by construction
    return {'population': int(len(lab)), 'family': family, 'cells': cells, 'links': links or {}, 'stats': stats}


def _stats(v):
    v = v.dropna().astype(float)
    return {'n_valid': int(len(v)), 'mean': float(v.mean()) if len(v) else None,
            'sd': float(v.std(ddof=1)) if len(v) > 1 else None}


def build_tables(X, y):
    """Exact private tables. Each table is a partition of all dev participants (fixed denominator)."""
    idx = X.index
    T = {}
    yv = pd.Series(np.asarray(y), index=idx)
    T['T1_TARGET'] = _table(_first([(c, yv == i) for i, c in enumerate(TARGET_CELLS[:-1])] + [('Y4PLUS', yv >= 4)], idx),
                            TARGET_CELLS, family='TARGET_DISTRIBUTION', stats=_stats(yv))
    T['T2_AGE'] = _table(_band(X['SD_2_NUM'], AGE_BANDS), [b[2] for b in AGE_BANDS], stats=_stats(X['SD_2_NUM']))
    for col, tid in (('SD_1_cat', 'T2_SEX'), ('REGION_cat', 'T2_REGION'), ('SD_4_cat', 'T2_MARITAL'),
                     ('SD_5_cat', 'T2_EMPLOY'), ('SD_8_cat', 'T2_INCOME')):
        src = col[:-4]
        toks = list(dict.fromkeys(list(st.TOKENS[src].values()) + [st.BLANK_TOKEN[src]] +
                                  ([st.UNDOC_TOKEN] if src in st.UNDOC_NOMINAL else [])))
        lab = X[col].where(X[col].isin(toks), OUT_OF_RANGE).astype(object)
        links = {st.UNDOC_TOKEN: L_W6_T12} if src in st.UNDOC_NOMINAL else {}
        T[tid] = _table(lab, toks, links=links)
    for v, tid in (('SD_3', 'T2_EDU_SELF'), ('SD_3a_FATHER', 'T2_EDU_FATHER'), ('SD_3b_MOTHER', 'T2_EDU_MOTHER')):
        lab = _first([('UNDOCUMENTED_CODE', X[f'{v}_UNDOC'] == 1), ('NONRESPONSE', X[f'{v}_NR'] == 1)] +
                     [(f'EDU_{k}', X[v] == k) for k in (1, 2, 3, 4)], idx)
        T[tid] = _table(lab, ['EDU_1', 'EDU_2', 'EDU_3', 'EDU_4', 'NONRESPONSE', 'UNDOCUMENTED_CODE'],
                        links={'UNDOCUMENTED_CODE': L_W6_T12})
    lab = _first([('NONRESPONSE', X['SD_7_NR'] == 1)], idx)
    lab = lab.where(lab != OUT_OF_RANGE, _band(X['SD_7'], HOUSEHOLD_BANDS))
    T['T2_HOUSEHOLD'] = _table(lab, [b[2] for b in HOUSEHOLD_BANDS] + ['NONRESPONSE'])
    # T3: indicator columns (1 / 0 over all dev participants)
    for c in [c for c in X.columns if c.endswith(('_NR', '_UNDOC', '_BLANK', '_NOT_ASKED'))]:
        lab = _first([('IND_1', X[c] == 1), ('IND_0', X[c] == 0)], idx)
        link = (L_W6_T12 if c.endswith('_UNDOC') else L_W5_T10 if c.endswith('_BLANK') else
                L_W4_T09 if c.startswith('GM_4a') else L_DK99 if c.startswith(('GM_3a', 'GM_3b')) else [])
        T[f'T3_{c}'] = _table(lab, ['IND_1', 'IND_0'], links={'IND_1': link, 'IND_0': link} if link else {})
    # T4: behaviour by mode
    for g1col, M in (('GM_1a', 'off'), ('GM_1b', 'on')):
        MU = M.upper()
        g1 = X[g1col]
        T[f'T4_{g1col.upper()}'] = _table(_first([('YES', g1 == 1), ('NO', g1 == 0)], idx), ['YES', 'NO'])
        for stem in ('GM_2', 'GM_3a', 'GM_3b'):
            v, nr = X[f'{stem}_{M}'], X[f'{stem}_{M}_NR']
            conds = [('NOT_IN_MODE', g1 == 0)]
            if stem == 'GM_3b':
                conds.append(('NONE_IN_12M', (g1 == 1) & (X[f'GM_3a_{M}'] == 0)))
            conds.append(('NONRESPONSE', (g1 == 1) & (nr == 1)))
            lab = _first(conds, idx)
            lab = lab.where(lab != OUT_OF_RANGE, _band(v, FREQ_BANDS))
            order = ['NOT_IN_MODE'] + (['NONE_IN_12M'] if stem == 'GM_3b' else []) + ['NONRESPONSE'] + \
                [b[2] for b in FREQ_BANDS]
            links = {'NONRESPONSE': L_DK99} if stem != 'GM_2' else {}
            if stem == 'GM_2':
                links['F0_NO_OCCASIONS'] = [L_W1]
            if stem == 'GM_3b':
                links['F0_NO_OCCASIONS'] = L_W4_T09
            T[f'T4_{stem.upper()}_{MU}'] = _table(lab, order, links=links)
        none12 = (g1 == 1) & (X[f'GM_3a_{M}'] == 0)
        na = X[f'GM_4a_{M}_NOT_ASKED'] == 1
        for k in st.GM4A_ITEMS[M]:
            v, nr = X[f'GM_4a.{k}_{M}'], X[f'GM_4a.{k}_{M}_NR']
            lab = _first([('NOT_IN_MODE', g1 == 0), ('NONE_IN_12M', none12), ('NOT_ASKED', na),
                          ('NONRESPONSE', v.isna() & (nr == 1)), ('PLAYED_12M', v >= 1), ('NEVER_12M', v == 0)], idx)
            T[f'T4_GM4A_{k}_{MU}'] = _table(lab, ['NOT_IN_MODE', 'NONE_IN_12M', 'NOT_ASKED', 'NONRESPONSE',
                                                   'PLAYED_12M', 'NEVER_12M'],
                                            links={'NOT_ASKED': L_W4_T09, 'NONRESPONSE': L_W4_T09})
        lab = _first([('NOT_IN_MODE', g1 == 0), ('BLANK', X[f'GM_4.1_{M}_BLANK'] == 1),
                      ('NONRESPONSE_99', X[f'GM_4.1_{M}_NR'] == 1)], idx)
        lab = lab.where(lab != OUT_OF_RANGE, _band(X[f'GM_4.1_{M}'], SPEND_BANDS))
        T[f'T4_GM41_{MU}'] = _table(lab, ['NOT_IN_MODE', 'BLANK', 'NONRESPONSE_99'] + [b[2] for b in SPEND_BANDS],
                                    links={'BLANK': L_W5_T10})
    # T5: E3/E4 items with fixed bins and descriptive statistics
    for k in st.GB_A1_INCLUDED:
        v = X[f'GB_A1.{k}']
        T[f'T5_GB_A1_{k}'] = _table(_band(v, GB_A1_BINS), [b[2] for b in GB_A1_BINS], stats=_stats(v))
    for k in st.GB_A2_ITEMS:
        v = X[f'GB_A2.{k}']
        T[f'T5_GB_A2_{k}'] = _table(_band(v, GB_A2_BINS), [b[2] for b in GB_A2_BINS], stats=_stats(v))
    return T


def equivalences(T):
    """Cells that state the same quantity in different tables (must share suppression)."""
    groups = []
    for v, tid in (('SD_3', 'T2_EDU_SELF'), ('SD_3a_FATHER', 'T2_EDU_FATHER'), ('SD_3b_MOTHER', 'T2_EDU_MOTHER')):
        groups.append([(tid, 'NONRESPONSE'), (f'T3_{v}_NR', 'IND_1')])
        groups.append([(tid, 'UNDOCUMENTED_CODE'), (f'T3_{v}_UNDOC', 'IND_1')])
    groups.append([('T2_HOUSEHOLD', 'NONRESPONSE'), ('T3_SD_7_NR', 'IND_1')])
    for g1col, M in (('GM_1a', 'off'), ('GM_1b', 'on')):
        MU = M.upper()
        not_in = [(f'T4_{g1col.upper()}', 'NO')] + [(t, 'NOT_IN_MODE') for t in T
                                                       if t.endswith(f'_{MU}') and t.startswith('T4_GM')]
        groups.append(not_in)
        groups.append([(f'T4_GM_3A_{MU}', 'F0_NO_OCCASIONS'), (f'T4_GM_3B_{MU}', 'NONE_IN_12M')] +
                      [(f'T4_GM4A_{k}_{MU}', 'NONE_IN_12M') for k in st.GM4A_ITEMS[M]])
        groups.append([(f'T3_GM_4a_{M}_NOT_ASKED', 'IND_1')] +
                      [(f'T4_GM4A_{k}_{MU}', 'NOT_ASKED') for k in st.GM4A_ITEMS[M]])
        for stem in ('GM_2', 'GM_3a', 'GM_3b'):
            groups.append([(f'T4_{stem.upper()}_{MU}', 'NONRESPONSE'), (f'T3_{stem}_{M}_NR', 'IND_1')])
        groups.append([(f'T4_GM41_{MU}', 'BLANK'), (f'T3_GM_4.1_{M}_BLANK', 'IND_1')])
        groups.append([(f'T4_GM41_{MU}', 'NONRESPONSE_99'), (f'T3_GM_4.1_{M}_NR', 'IND_1')])
    return [[c for c in g if c[0] in T] for g in groups]


def difference_pairs():
    """(A, B) with A containing B: a visible difference A - B must be 0 or >= 10 (cross-table recomputation)."""
    pairs = []
    for M in ('off', 'on'):
        MU = M.upper()
        for k in st.GM4A_ITEMS[M]:   # all item blanks with _NR vs routed nonresponse -> B01 blanks (W4 family)
            pairs.append(((f'T3_GM_4a.{k}_{M}_NR', 'IND_1'), (f'T4_GM4A_{k}_{MU}', 'NONRESPONSE')))
        # GM_3b 'no occasions in 3 months' vs NOT_ASKED -> GM_3b = 1 rows that answered GM_4a (T09A family)
        pairs.append(((f'T4_GM_3B_{MU}', 'F0_NO_OCCASIONS'), (f'T4_GM4A_1_{MU}', 'NOT_ASKED')))
    return pairs


# ---------------------------------------------------------------- disclosure
def _complementary(cells, forced, min_cell=cfg.MIN_CELL):
    hidden = {k for k, v in cells.items() if v < min_cell} | set(forced)
    while hidden and (len(hidden) == 1 or sum(cells[k] for k in hidden) < min_cell):
        rest = sorted((v, k) for k, v in cells.items() if k not in hidden)
        if not rest:
            break
        hidden.add(rest[0][1])
    if hidden and sum(cells[k] for k in hidden) < min_cell:
        hidden = set(cells)
    return hidden


def _linked(spec, ledger_entries):
    return any(re.search(pp, e['population']) and re.search(mp, e['measure'])
               for pp, mp in spec for e in ledger_entries)


def disclose(T, ledger=None, register=frozenset(), dev_n=DEV_N):
    """Return (safe tables, release entries). Iterates suppression to a fixed point."""
    prior = list(ledger.entries) if ledger is not None else []
    cohort_prior = [e for e in prior if e['population'] != 'dev']
    forced = {tid: set() for tid in T}
    for tid, t in T.items():
        if t['family'] in register or t['population'] != dev_n:
            forced[tid] = set(t['cells'])
        for cell, spec in t['links'].items():
            if _linked(spec, cohort_prior):
                forced[tid].add(cell)
    eq, pairs = equivalences(T), difference_pairs()
    for _ in range(100):
        hidden = {tid: _complementary(t['cells'], forced[tid]) for tid, t in T.items()}
        changed = False
        for g in eq:
            if any(c in hidden[tid] for tid, c in g):
                for tid, c in g:
                    if c not in forced[tid]:
                        forced[tid].add(c)
                        changed = True
        for (ta, ca), (tb, cb) in pairs:
            if ta in T and tb in T and ca not in hidden[ta] and cb not in hidden[tb]:
                d = T[ta]['cells'][ca] - T[tb]['cells'][cb]
                if 0 < d < cfg.MIN_CELL and ca not in forced[ta]:
                    forced[ta].add(ca)
                    changed = True
        if ledger is not None and not changed:       # consistency with earlier dev releases
            entries = [{'population': 'dev', 'measure': f'EDA:{tid}:{c}', 'value': v}
                       for tid, t in T.items() for c, v in t['cells'].items() if c not in hidden[tid]]
            bad = {m for _, _, m in ledger.violations(entries)}
            for tid, t in T.items():
                if any(f'EDA:{tid}:{c}' in bad for c in t['cells']) and forced[tid] != set(t['cells']):
                    forced[tid] = set(t['cells'])
                    changed = True
        if not changed:
            break
    else:
        raise EdaError('Disclosure suppression did not converge; nothing released.')
    safe, entries = [], []
    for tid, t in T.items():
        h = hidden[tid]
        all_hidden = h == set(t['cells'])
        view = {'table': tid, 'denominator': 'DEV_PARTICIPANTS', 'population': 'SUPPRESSED' if all_hidden else t['population'],
                'cells': [{'cell': c, 'count': 'SUPPRESSED' if c in h else v,
                           'percent': 'SUPPRESSED' if c in h else f'{100.0 * v / t["population"]:.1f}'}
                          for c, v in t['cells'].items()]}
        s = t['stats']
        if s is not None:
            ok = not h and s['n_valid'] >= cfg.MIN_SUBGROUP and s['mean'] is not None and s['sd'] is not None
            view['stats'] = {'n_valid': s['n_valid'] if ok else 'SUPPRESSED',
                             'mean': f'{s["mean"]:.1f}' if ok else 'SUPPRESSED',
                             'sd': f'{s["sd"]:.1f}' if ok else 'SUPPRESSED',
                             'interpretation': ORDINAL_NOTE if tid.startswith('T5_') else 'descriptive summary'}
        safe.append(view)
        entries += [{'population': 'dev', 'measure': f'EDA:{tid}:{c}', 'value': v}
                    for c, v in t['cells'].items() if c not in h]
    return safe, entries


_TID = re.compile(r'^T[1-5]_[A-Za-z0-9_.]{2,40}$')
_CELL = re.compile(r'^[A-Z][A-Z0-9_]{0,40}$')
_PCT = re.compile(r'^\d{1,3}\.\d$')
_STAT = re.compile(r'^\d{1,3}\.\d$')
SAFE_KEYS = {'stage', 'status', 'tables', 'share_status', 'participant_rows_printed', 'real_fit_attempts',
             'lock_unchanged', 'block_counts', 'input_columns', 'tables_total', 'tables_fully_suppressed',
             'output_policy'}


def validate_safe_summary(s, dev_n=DEV_N):
    def bad():
        raise guard.GuardError('EDA summary failed the safe-output schema; nothing written.')
    if not isinstance(s, dict) or set(s) - SAFE_KEYS:
        bad()
    if s.get('share_status') != 'MANUAL_DISCLOSURE_REVIEW_REQUIRED' or s.get('real_fit_attempts') != 0:
        bad()
    for t in s.get('tables', []):
        if set(t) - {'table', 'denominator', 'population', 'cells', 'stats'} or not _TID.match(t['table']):
            bad()
        if t['population'] not in ('SUPPRESSED', dev_n):
            bad()
        for c in t['cells']:
            if set(c) != {'cell', 'count', 'percent'} or not _CELL.match(c['cell']):
                bad()
            if c['count'] != 'SUPPRESSED' and not (isinstance(c['count'], int) and cfg.MIN_CELL <= c['count'] <= dev_n):
                bad()
            if c['percent'] != 'SUPPRESSED' and not (isinstance(c['percent'], str) and _PCT.match(c['percent'])):
                bad()
        if 'stats' in t:
            st_ = t['stats']
            if st_['n_valid'] != 'SUPPRESSED' and not (isinstance(st_['n_valid'], int) and st_['n_valid'] >= cfg.MIN_SUBGROUP):
                bad()
            for k in ('mean', 'sd'):
                if st_[k] != 'SUPPRESSED' and not (isinstance(st_[k], str) and _STAT.match(st_[k])):
                    bad()
    return True


# ---------------------------------------------------------------- run
def run_eda(dev_dir, split_dir, ingest_dir, lock_path, out_base, *, ledger=None, register=None, dev_n=DEV_N,
            expected_counts=None):
    _, ingest_sha = verify_valid_run(ingest_dir, 'INGEST_QC')
    dev_rec, _ = verify_valid_run(dev_dir, 'DEV_MATERIALIZE')
    lock_before = sha256(lock_path)
    lock_rec, lock_sha = al.verify_lock(lock_path, ingest_sha)
    if dev_rec['inputs'].get('allowlist_lock_sha256') != lock_sha:
        raise EdaError('Dev run was not built on this feature-scope lock; stop.')
    counts = {b: len(al.block_inputs(b, False)) for b in st.BLOCK_ORDER}
    if counts != (expected_counts or al.CORE_COUNTS) or lock_rec['block_counts'] != counts:
        raise EdaError('Feature scope differs from the locked 17/81/101/111; stop.')
    data = iso.DevDataAccess(dev_dir, split_dir, ingest_dir).load()      # only analytic source
    if data.X.shape != (dev_n, len(lock_rec['columns'])) or list(data.X.columns) != lock_rec['columns']:
        raise EdaError('Dev partition shape or columns differ from the lock; stop.')
    T = build_tables(data.X, data.y)
    del data
    register = load_register() if register is None else register
    safe, entries = disclose(T, ledger, register, dev_n)
    if sha256(lock_path) != lock_before:
        raise EdaError('Feature-scope lock changed during EDA; stop.')
    summary = {'stage': MODE, 'status': 'DESCRIPTIVE', 'tables': safe, 'tables_total': len(safe),
               'tables_fully_suppressed': sum(1 for t in safe if t['population'] == 'SUPPRESSED'),
               'block_counts': counts, 'input_columns': len(lock_rec['columns']), 'lock_unchanged': True,
               'participant_rows_printed': 0, 'real_fit_attempts': 0,
               'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED',
               'output_policy': 'n>=10 cells, complementary suppression, cross-table and dev-cohort differencing checks'}
    validate_safe_summary(summary, dev_n)
    if ledger is not None and entries and ledger.record(entries):
        raise EdaError('Release ledger rejected the EDA entries; nothing released.')
    run_dir = new_run_dir(out_base, MODE)
    write_json(run_dir, 'eda_private.json', {'tables': T, 'note': 'exact values; local only'})
    write_json(run_dir, 'safe_summary.json', summary)
    write_json(run_dir, 'RUN_DESCRIPTIVE.json', {
        'status': 'DESCRIPTIVE', 'mode': MODE, 'feeds_later_stages': False, 'created_utc': _now(),
        'inputs': {'dev_run': dev_rec['files'], 'allowlist_lock_sha256': lock_sha,
                   'ingest_run_valid_sha256': ingest_sha},
        'base_code_sha256': code_hashes(), 'eda_lock_sha256': sha256(EDA_LOCK_FILE) if EDA_LOCK_FILE.exists() else None,
        'files': {f: sha256(run_dir / f) for f in ('eda_private.json', 'safe_summary.json')}})
    return run_dir, summary


# ---------------------------------------------------------------- command line
@dataclass
class Ctx:
    root: Path = cfg.ROOT
    out_base: Path = cfg.P2_PRIVATE
    confirm: Callable = guard.interactive_confirm
    block_network: bool = True
    quiet_handlers: bool = True
    eda_lock: Path = None
    register: set = None
    dev_n: int = DEV_N
    out: object = None
    protocol_sha256: str = None
    clearance_sha256: str = None
    hashes: dict = field(default=None)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # noqa: ARG002
        raise SystemExit(2)


def parser():
    p = _Parser(description='DEV_EDA descriptive EDA (dev partition only).')
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    r = sub.add_parser('run')
    for a in ('--mode',):
        r.add_argument(a, required=True)
    for a in ('--authorization', '--dev-run', '--split-run', '--ingest-run', '--allowlist-lock'):
        r.add_argument(a, required=True, type=Path)
    return p


def _console(payload, out):
    keys = ('stage', 'status', 'tables_total', 'tables_fully_suppressed', 'lock_unchanged', 'block_counts',
            'input_columns', 'participant_rows_printed', 'real_fit_attempts', 'share_status', 'reason')
    line = {k: payload[k] for k in keys if k in payload}
    if 'reason' in line and not (isinstance(line['reason'], str) and guard._FIXED_TEXT.match(line['reason'])
                                 and not re.search(r'\d{4,}', line['reason'])):
        line['reason'] = 'FAILED'
    out.write(json.dumps(line, ensure_ascii=True, sort_keys=True) + '\n')
    out.flush()


def main(argv=None, ctx=None):
    ctx = ctx or Ctx()
    out = ctx.out or sys.stdout
    try:
        args = parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit:
        _console({'status': 'REFUSED', 'reason': 'Invalid or missing arguments; refused.'}, out)
        return 2
    try:
        guard.verify_protected(ctx.root, ctx.hashes)
        base = guard.verify_code_lock(root=ctx.root)
        eda = verify_eda_lock(base, ctx.eda_lock, ctx.root)
        if args.command == 'status':
            _console({'status': 'OK', 'stage': MODE, 'participant_rows_printed': 0, 'real_fit_attempts': 0}, out)
            return 0
        if args.mode != MODE:
            raise guard.GuardError('Processing mode missing or not equal to the command; refused.')
        _, dev_sha = verify_valid_run(args.dev_run, 'DEV_MATERIALIZE')
        validate_eda_authorization(args.authorization, dev_sha, base, eda, ctx.protocol_sha256, ctx.clearance_sha256)
        guard.check_not_synced(ctx.root, ctx.out_base)
        ctx.confirm(MODE)
        if ctx.block_network:
            guard.block_network()
        if ctx.quiet_handlers:
            guard.install_quiet_handlers()
        Path(ctx.out_base).mkdir(parents=True, exist_ok=True)
        ledger = disc.ReleaseLedger(Path(ctx.out_base) / 'disclosure_ledger_private.json')
        _, summary = run_eda(args.dev_run, args.split_run, args.ingest_run, args.allowlist_lock, ctx.out_base,
                             ledger=ledger, register=ctx.register, dev_n=ctx.dev_n)
    except guard.GuardError as exc:
        _console({'status': 'REFUSED', 'reason': guard.safe_reason(exc)}, out)
        return 2
    except SAFE_MESSAGE_TYPES as exc:
        _console({'status': 'FAILED', 'reason': guard.safe_reason(exc)}, out)
        return 1
    except Exception as exc:  # noqa: BLE001
        _console({'status': 'FAILED', 'reason': type(exc).__name__}, out)
        return 1
    _console(summary, out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
