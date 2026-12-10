"""DEV_REPORT_EXPORT: private share-candidate tables and figures from one valid DEV_MODEL_EVALUATE run.

Extension (same pattern as p2_eda / p2_model): no file under the base code lock, model lock v2 or the evaluate
code is modified, so every existing RUN_VALID record and lock stays valid. This module has its own lock
(config/p2_report_lock.json) that names the base code lock and model lock v2 it extends; it is refused if either
differs or if a report file differs from its lock. Its tests live outside tests/ (tests_report/), so the 304-test
evaluate suite is unchanged; the test file is part of the report lock.

Owner decisions K-R1..K-R6 (06.12.2026, recorded before evaluate):
- K-R1 MPD scale only: no D2, delta D2, null, Dummy or invalid-D2 counts in any candidate.
- K-R2 no calibration plot; calibration difference table is a candidate only after its own disclosure review;
  no relative bin view.
- K-R3 no dev target distribution output.
- K-R4 / K-R5 selection frequencies, grid-boundary counts and above_7 are private.
- K-R6 HGB training and OOF deviance shown separately as an optional table; every output is a private
  candidate that needs a separate disclosure review and owner approval.

Controls: cell provenance, one validated path for tables/CSV/figures, strict schema, exact files, atomic
completion and per-output attribution. G2-D10: no candidate source path reads
calibration_plot_bins (asserted at import), the suppression gate is fail-closed and recorded, and every writer
re-validates the candidate object against the sources before writing. The evaluate run and the
authorization are each read once as bytes; the hash used for the binding / single-use record and the parsed content
come from the same bytes, and candidates are built only from that verified in-memory copy.

Single use: this mode keeps its own private export ledger and run lock. It never writes to the model budget
ledger, whose record validator knows only the three model modes (a foreign record would block assignment-5 fits).
Console: process facts only. No dev data access: the only inputs are the evaluate run's private JSON outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p2_model as pm  # noqa: E402  (first: sets the single-thread environment before numeric imports, G1)
import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable  # noqa: E402

import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_model_eval as pe  # noqa: E402
from p2_errors import P2Error  # noqa: E402
from p2_qc import _now, code_hashes, finalize_valid, mark_invalid, new_run_dir  # noqa: E402
from preflight import sha256  # noqa: E402

MODE = 'DEV_REPORT_EXPORT'
REPORT_LOCK_FILE = cfg.CONFIG / 'p2_report_lock.json'
REPORT_LOCK_FILES = ('scripts/p2_report.py', 'tests_report/test_p2_report.py')
AUTH_TEMPLATE = cfg.CONFIG / 'dev_report_export_authorization.TEMPLATE.json'
AUTH_TYPE = 'YOUTHSHIELD_DEV_REPORT_EXPORT_AUTHORIZATION'
STATIC_AUTH_KEYS = ('code_lock_sha256', 'model_lock_sha256', 'report_lock_sha256', 'g1_record_sha256')
RUN_BINDING_KEY = 'evaluate_run_valid_sha256'
AUTH_KEYS = {'authorization_type', 'version', 'status', 'authorized_by', 'date', 'mode', 'protocol_sha256',
             'clearance_sha256', 'statement', RUN_BINDING_KEY} | set(STATIC_AUTH_KEYS)
AUTH_STATEMENT = ('I, the project owner, explicitly authorize one export of private share candidates from the given '
                  'valid evaluation run under the recorded reporting decisions K-R1 to K-R6, without any fit, test '
                  'or sample-2 data. Outputs stay private candidates; each needs a separate disclosure review and '
                  'approval. This authorization is single use.')
DECISIONS = 'K-R1..K-R6 (2026-12-06, before evaluate)'
EXPORT_LEDGER_DIR = 'report_export'
EXPORT_LEDGER_NAME = 'export_authorizations_private.jsonl'
EXPORT_LOCK_NAME = 'REPORT_RUN_LOCK.json'
OUT_SUBDIR = 'share_candidates'
PARTIAL_SUBDIR = 'share_candidates.partial'
MANIFEST_FILE = 'share_candidate_manifest.json'
FIGURES = ('delta_mpd_forest.png', 'mpd_by_block.png')

SHARE_STATUS = 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'
SCALE = 'MPD'
DECIMALS = 3
R = cfg.OUTER_REPEATS
LEARNERS = tuple(pm.PAIRS)
HGB_PAIRS = tuple(p for p in LEARNERS if p.endswith('_HGB'))
CONTRAST_NAMES = tuple(f'{n}_vs_{o}' for n, o, _ in pe.CONTRASTS)
ATTRIBUTION = ('Kaynak veri: Farias & Antunes, "National survey on online gambling activities among young people in '
               'Portugal", OSF, DOI 10.17605/OSF.IO/JEK2T, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). '
               'Veri degistirildi/islendi: degerler, gelistirme (dev) bolumunun dis kat (OOF) tahminlerinden '
               'turetilmis ozetlerdir.')
STATUS_NOTE = f'share_status: {SHARE_STATUS}; paylasim onayi degildir; her cikti ayri ifsa incelemesi ve sahip onayi ister.'


class ReportError(P2Error):
    """Stop. `code` names the control that refused (tests); `category` is the console category."""

    def __init__(self, message, code, category=None):
        super().__init__(message)
        self.code = code
        self.category = category


# ---------------------------------------------------------------- candidate tables (cell provenance)
def _bf(m):
    return tuple(m.split('_', 1))


def _M(*p):
    return ('metrics',) + tuple(str(x) for x in p)


def _B(*p):
    return ('bootstrap',) + tuple(str(x) for x in p)


# Every value cell names its source leaf. Kinds: num (rounded, None -> 'N/A'), int, bool. Label cells come from
# the row key only. Rows are fixed by the design (never by data).
TABLE_SPECS = {
    'learner_mpd': (LEARNERS, (
        ('block', 'label', lambda m: _bf(m)[0]), ('family', 'label', lambda m: _bf(m)[1]),
        ('mpd', 'num', lambda m: _M('pairs', m, 'mpd')),
        ('mpd_ci_low', 'num', lambda m: _B('pairs', m, 'mpd', 'ci95', 0)),
        ('mpd_ci_high', 'num', lambda m: _B('pairs', m, 'mpd', 'ci95', 1)),
        ('mpd_repeat_1', 'num', lambda m: _M('pairs', m, 'mpd_per_repeat', 0)),
        ('mpd_repeat_2', 'num', lambda m: _M('pairs', m, 'mpd_per_repeat', 1)),
        ('mae', 'num', lambda m: _M('pairs', m, 'mae')),
        ('mae_ci_low', 'num', lambda m: _B('pairs', m, 'mae', 'ci95', 0)),
        ('mae_ci_high', 'num', lambda m: _B('pairs', m, 'mae', 'ci95', 1)))),
    'contrast_delta_mpd': (CONTRAST_NAMES, (
        ('contrast', 'label', lambda c: c),
        ('main', 'bool', lambda c: _M('contrasts', c, 'main')),
        ('delta_mpd', 'num', lambda c: _M('contrasts', c, 'delta_mpd')),
        ('delta_mpd_ci_low', 'num', lambda c: _B('contrasts', c, 'delta_mpd', 'ci95', 0)),
        ('delta_mpd_ci_high', 'num', lambda c: _B('contrasts', c, 'delta_mpd', 'ci95', 1)),
        ('delta_mpd_repeat_1', 'num', lambda c: _M('contrasts', c, 'delta_mpd_per_repeat', 0)),
        ('delta_mpd_repeat_2', 'num', lambda c: _M('contrasts', c, 'delta_mpd_per_repeat', 1)))),
    'spearman': (LEARNERS, (
        ('block', 'label', lambda m: _bf(m)[0]), ('family', 'label', lambda m: _bf(m)[1]),
        ('spearman', 'num', lambda m: _M('pairs', m, 'spearman')),
        ('spearman_repeat_1', 'num', lambda m: _M('pairs', m, 'spearman_per_repeat', 0)),
        ('spearman_repeat_2', 'num', lambda m: _M('pairs', m, 'spearman_per_repeat', 1)),
        ('defined_repeats', 'int', lambda m: _M('pairs', m, 'spearman_defined_repeats')))),
    'calibration_difference': (LEARNERS, (
        ('block', 'label', lambda m: _bf(m)[0]), ('family', 'label', lambda m: _bf(m)[1]),
        ('difference', 'num', lambda m: _M('pairs', m, 'calibration', 'combined', 'difference')),
        ('difference_ci_low', 'num', lambda m: _B('pairs', m, 'calibration_difference', 'ci95', 0)),
        ('difference_ci_high', 'num', lambda m: _B('pairs', m, 'calibration_difference', 'ci95', 1)),
        ('difference_repeat_1', 'num', lambda m: _M('pairs', m, 'calibration', 'per_repeat', 0, 'difference')),
        ('difference_repeat_2', 'num', lambda m: _M('pairs', m, 'calibration', 'per_repeat', 1, 'difference')))),
    'hgb_train_vs_oof': (HGB_PAIRS, (
        ('block', 'label', lambda m: _bf(m)[0]),
        ('train_mpd_mean_over_outer', 'num', lambda m: _M('training_vs_oof_deviance', m, 'train_mpd_mean_over_outer')),
        ('oof_mpd', 'num', lambda m: _M('training_vs_oof_deviance', m, 'oof_mpd')))),
}
TABLE_COLUMNS = {name: tuple(c for c, _, _ in cols) for name, (_, cols) in TABLE_SPECS.items()}
REVIEW_FOCUS = {
    'learner_mpd': 'MPD olcegi; D2, null veya Dummy ile ayni pakette verilmez (K-R1).',
    'contrast_delta_mpd': 'dMPD; dD2 veya iki D2 ile birlikte verilmez (K-R1).',
    'spearman': 'Hedef duzeyi tasimaz.',
    'calibration_difference': 'Yalnizca kendi ifsa incelemesinden gecerse aday; mutlak tahmin duzeyiyle birlikte '
                              'incelenir (K-R2).',
    'hgb_train_vs_oof': 'Istege bagli dis tablo; yerel tani zorunlu, dis paylasim ifsa incelemesine bagli (K-R6).',
}


def candidate_paths():
    """Every source leaf a candidate may read (with ci95 index leaves)."""
    out = set()
    for _, (rows, cols) in TABLE_SPECS.items():
        for key in rows:
            for _, kind, fn in cols:
                if kind != 'label':
                    out.add(fn(key))
    return out


# Structural G2-D10 / K-R guarantee: no candidate reads a private family. Checked at import (stops the module).
_FORBIDDEN_SEGMENTS = ('Dummy', 'd2', 'delta_d2', 'null_mpd', 'd2_per_repeat', 'observed_mean', 'predicted_mean',
                       'calibration_plot_bins', 'bins', 'above_7', 'selection_frequency', 'invalid_d2_draws')
for _p in candidate_paths():
    if any(seg in _FORBIDDEN_SEGMENTS for seg in _p) or (_p[1] == 'training_vs_oof_deviance' and _p[2] not in HGB_PAIRS):
        raise ImportError('Report candidate specification reads a private family; module refused.')


# ---------------------------------------------------------------- strict schema
def _num(v, none_ok=False):
    if v is None:
        return none_ok
    return type(v) in (int, float) and math.isfinite(v)


def _exact_keys(obj, keys, where):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ReportError(f'Schema: unexpected, missing or empty fields at {where}; refused.', 'SCHEMA')


def _list(obj, n, where, check):
    if not isinstance(obj, list) or len(obj) != n:
        raise ReportError(f'Schema: list length differs at {where}; refused.', 'SCHEMA')
    for i, v in enumerate(obj):
        if not check(v):
            raise ReportError(f'Schema: value type differs at {where}.{i}; refused.', 'SCHEMA')


def _leaf(ok, where):
    if not ok:
        raise ReportError(f'Schema: value type differs at {where}; refused.', 'SCHEMA')


def _ci_summary(s, where):
    _exact_keys(s, ('valid_draws', 'ci95'), where)
    _leaf(type(s['valid_draws']) is int and s['valid_draws'] >= 0, f'{where}.valid_draws')
    if s['ci95'] is not None:
        _list(s['ci95'], 2, f'{where}.ci95', _num)


def validate_schema(metrics, boot, expected_n=None):
    """The evaluate output schema of p2_model_eval, exactly: no unknown or missing field at any
    depth, no empty container, fixed list lengths, finite numbers; N/A (None) only where the protocol allows it."""
    _exact_keys(metrics, ('pairs', 'contrasts', 'calibration_plot_bins', 'training_vs_oof_deviance',
                          'selection_frequency', 'limitations', 'note'), 'metrics')
    _exact_keys(metrics['pairs'], pm.PRED_COLUMNS, 'metrics.pairs')
    for m in pm.PRED_COLUMNS:
        w = f'metrics.pairs.{m}'
        p = metrics['pairs'][m]
        _exact_keys(p, ('mpd', 'mpd_per_repeat', 'mae', 'mae_per_repeat', 'null_mpd', 'd2', 'd2_per_repeat',
                        'spearman_per_repeat', 'spearman_defined_repeats', 'spearman', 'calibration', 'above_7'), w)
        for k in ('mpd', 'mae', 'null_mpd'):
            _leaf(_num(p[k]), f'{w}.{k}')
        _leaf(_num(p['d2'], True), f'{w}.d2')
        _leaf(_num(p['spearman'], True), f'{w}.spearman')
        _list(p['mpd_per_repeat'], R, f'{w}.mpd_per_repeat', _num)
        _list(p['mae_per_repeat'], R, f'{w}.mae_per_repeat', _num)
        _list(p['d2_per_repeat'], R, f'{w}.d2_per_repeat', lambda v: _num(v, True))
        _list(p['spearman_per_repeat'], R, f'{w}.spearman_per_repeat', lambda v: _num(v, True))
        _leaf(type(p['spearman_defined_repeats']) is int and 0 <= p['spearman_defined_repeats'] <= R,
              f'{w}.spearman_defined_repeats')
        c = p['calibration']
        _exact_keys(c, ('per_repeat', 'combined'), f'{w}.calibration')
        cal_ok = lambda e: isinstance(e, dict) and set(e) == {'observed_mean', 'predicted_mean', 'difference'} \
            and all(_num(v) for v in e.values())  # noqa: E731
        _list(c['per_repeat'], R, f'{w}.calibration.per_repeat', cal_ok)
        _leaf(cal_ok(c['combined']), f'{w}.calibration.combined')
        a = p['above_7']
        _exact_keys(a, ('count', 'mean_exceedance', 'max_exceedance'), f'{w}.above_7')
        _leaf(type(a['count']) is int and a['count'] >= 0 and _num(a['mean_exceedance'], True)
              and _num(a['max_exceedance'], True), f'{w}.above_7')
    _exact_keys(metrics['contrasts'], CONTRAST_NAMES, 'metrics.contrasts')
    for n, o, main in pe.CONTRASTS:
        w = f'metrics.contrasts.{n}_vs_{o}'
        c = metrics['contrasts'][f'{n}_vs_{o}']
        _exact_keys(c, ('main', 'delta_mpd', 'delta_mpd_per_repeat', 'delta_d2'), w)
        _leaf(c['main'] is main, f'{w}.main')
        _leaf(_num(c['delta_mpd']) and _num(c['delta_d2'], True), w)
        _list(c['delta_mpd_per_repeat'], R, f'{w}.delta_mpd_per_repeat', _num)
    _exact_keys(metrics['calibration_plot_bins'], pm.PRED_COLUMNS, 'metrics.calibration_plot_bins')
    for m in pm.PRED_COLUMNS:
        w = f'metrics.calibration_plot_bins.{m}'
        cal = metrics['calibration_plot_bins'][m]
        _exact_keys(cal, ('bins', 'suppressed'), w)
        _leaf(type(cal['suppressed']) is bool, f'{w}.suppressed')
        bins = cal['bins']
        if not isinstance(bins, list) or not 1 <= len(bins) <= 4:
            raise ReportError(f'Schema: calibration bins missing, empty or too many at {w}; refused.', 'SCHEMA')
        for i, b in enumerate(bins):
            _exact_keys(b, ('n', 'observed_mean', 'predicted_mean', 'predicted_min', 'predicted_max'), f'{w}.bins.{i}')
            _leaf(type(b['n']) is int and b['n'] >= 1 and all(_num(b[k]) for k in b if k != 'n'), f'{w}.bins.{i}')
        if expected_n is not None and sum(b['n'] for b in bins) != expected_n:
            raise ReportError(f'Calibration bins do not cover all {expected_n} participants at {w}; refused.',
                              'COVERAGE')
    _exact_keys(metrics['training_vs_oof_deviance'], pm.PRED_COLUMNS, 'metrics.training_vs_oof_deviance')
    for m in pm.PRED_COLUMNS:
        t = metrics['training_vs_oof_deviance'][m]
        _exact_keys(t, ('train_mpd_mean_over_outer', 'oof_mpd'), f'metrics.training_vs_oof_deviance.{m}')
        _leaf(all(_num(v) for v in t.values()), f'metrics.training_vs_oof_deviance.{m}')
    sel_keys = tuple(f'{b}_{f}' for b in pm.BLOCKS for f in pm.FAMILIES)
    _exact_keys(metrics['selection_frequency'], sel_keys, 'metrics.selection_frequency')
    for b in pm.BLOCKS:
        for f in pm.FAMILIES:
            w = f'metrics.selection_frequency.{b}_{f}'
            s = metrics['selection_frequency'][f'{b}_{f}']
            _exact_keys(s, ('counts', 'grid_boundary_selections'), w)
            _exact_keys(s['counts'], pm.candidate_order(f), f'{w}.counts')
            _leaf(all(type(v) is int and v >= 0 for v in s['counts'].values()), f'{w}.counts')
            g = s['grid_boundary_selections']
            _leaf((type(g) is int and g >= 0) if f == 'Poisson' else g is None, f'{w}.grid_boundary_selections')
    _leaf(metrics['limitations'] == pe.LIMITATIONS and isinstance(metrics['note'], str), 'metrics.limitations/note')

    _exact_keys(boot, ('n_boot', 'seed', 'method', 'invalid_d2_draws', 'pairs', 'contrasts', 'limitations'), 'bootstrap')
    _leaf(type(boot['n_boot']) is int and boot['n_boot'] > 0 and type(boot['seed']) is int
          and isinstance(boot['method'], str) and type(boot['invalid_d2_draws']) is int
          and boot['limitations'] == pe.LIMITATIONS, 'bootstrap')
    _exact_keys(boot['pairs'], pm.PRED_COLUMNS, 'bootstrap.pairs')
    for m in pm.PRED_COLUMNS:
        bp = boot['pairs'][m]
        _exact_keys(bp, ('mpd', 'd2', 'mae', 'calibration_difference'), f'bootstrap.pairs.{m}')
        for k, s in bp.items():
            _ci_summary(s, f'bootstrap.pairs.{m}.{k}')
    _exact_keys(boot['contrasts'], CONTRAST_NAMES, 'bootstrap.contrasts')
    for n, o, main in pe.CONTRASTS:
        w = f'bootstrap.contrasts.{n}_vs_{o}'
        c = boot['contrasts'][f'{n}_vs_{o}']
        _exact_keys(c, ('main', 'delta_mpd', 'delta_d2'), w)
        _leaf(c['main'] is main, f'{w}.main')
        _ci_summary(c['delta_mpd'], f'{w}.delta_mpd')
        _ci_summary(c['delta_d2'], f'{w}.delta_d2')
    return True


def leaves(obj, prefix=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, prefix + (str(k),))
    elif isinstance(obj, list) and obj:
        for i, v in enumerate(obj):
            yield from leaves(v, prefix + (str(i),))
    else:
        yield prefix, obj


def classify_all(metrics, boot):
    """Class of every source leaf: CANDIDATE only for explicit candidate paths; the suppression flag is INTERNAL;
    everything else is PRIVATE (fail-closed)."""
    cand = candidate_paths()
    out = {}
    for name, obj in (('metrics', metrics), ('bootstrap', boot)):
        for path, _ in leaves(obj):
            full = (name,) + path
            out[full] = ('CANDIDATE' if full in cand else
                         'INTERNAL' if full[1] == 'calibration_plot_bins' and full[-1] == 'suppressed' else 'PRIVATE')
    return out


# ---------------------------------------------------------------- G2-D10 gate
def calibration_bins_shareable(cal):
    """Fail-closed: only an explicit boolean False flag with non-empty bins that all have n >= MIN_CELL passes.
    No bin value is a candidate in this version (K-R2); the gate result is recorded for the reviewer."""
    if not isinstance(cal, dict) or cal.get('suppressed') is not False:
        return False
    bins = cal.get('bins')
    return isinstance(bins, list) and bool(bins) and all(
        isinstance(b, dict) and type(b.get('n')) is int and b['n'] >= cfg.MIN_CELL for b in bins)


# ---------------------------------------------------------------- build and validate
def _get(sources, path):
    obj = sources[path[0]]
    for p in path[1:]:
        if obj is None:                    # ci95 None (fewer than 95 % valid draws) -> N/A
            return None
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj


def _cell(kind, v):
    if kind == 'bool':
        if type(v) is not bool:
            raise ReportError('Boolean source expected; refused.', 'SCHEMA')
        return v
    if kind == 'int':
        if type(v) is not int:
            raise ReportError('Integer source expected; refused.', 'SCHEMA')
        return v
    if v is None:
        return 'N/A'
    return round(float(v), DECIMALS)


def build_share_candidates(metrics, boot, expected_n=None):
    """Deterministic: schema check, then every cell from its declared source. The returned object is a private
    candidate, never a sharing approval."""
    validate_schema(metrics, boot, expected_n)
    src = {'metrics': metrics, 'bootstrap': boot}
    tables = {}
    for name, (rows, cols) in TABLE_SPECS.items():
        tables[name] = [{c: (fn(key) if kind == 'label' else _cell(kind, _get(src, fn(key)))) for c, kind, fn in cols}
                        for key in rows]
    gate = [m for m in LEARNERS if not calibration_bins_shareable(metrics['calibration_plot_bins'][m])]
    return {'scale': SCALE, 'share_status': SHARE_STATUS, 'decimals': DECIMALS, 'decisions': DECISIONS,
            'attribution': ATTRIBUTION, 'calibration_suppressed_models': gate, 'review_focus': dict(REVIEW_FOCUS),
            'tables': tables}


def _same(a, b):
    return type(a) is type(b) and a == b


def validate_share_candidates(share, metrics, boot, expected_n=None):
    """Every cell must equal the value recomputed from its own source leaf (row, column, source, transform);
    labels and row order must equal the design; metadata must equal the expected metadata. A moved or relabelled
    value is refused; a coincidental rounding equality from the correct source is accepted."""
    exp = build_share_candidates(metrics, boot, expected_n)
    if not isinstance(share, dict) or list(share) != list(exp):
        raise ReportError('Candidate metadata fields differ; refused.', 'META')
    if share['calibration_suppressed_models'] != exp['calibration_suppressed_models']:
        raise ReportError('D10: suppressed-model list differs from the calibration gate; refused.', 'D10_GATE')
    for k in exp:
        if k not in ('tables', 'calibration_suppressed_models') and share[k] != exp[k]:
            raise ReportError('Candidate metadata differs; refused.', 'META')
    t, et = share['tables'], exp['tables']
    if not isinstance(t, dict) or list(t) != list(et):
        raise ReportError('Candidate tables differ from the design; refused.', 'TABLE')
    for name, (rows, cols) in TABLE_SPECS.items():
        if not isinstance(t[name], list) or len(t[name]) != len(rows):
            raise ReportError(f'{name}: row count differs from the design; refused.', 'TABLE')
        for got, want in zip(t[name], et[name]):
            if not isinstance(got, dict) or list(got) != list(TABLE_COLUMNS[name]):
                raise ReportError(f'{name}: columns differ from the whitelist or order; refused.', 'COLUMN')
            for c, kind, _ in cols:
                if not _same(got[c], want[c]):
                    raise ReportError(f'{name}.{c}: cell does not match its declared source; refused.',
                                      'LABEL' if kind == 'label' else 'PROVENANCE')
    return True


def provenance_manifest():
    """Column -> source path template (private manifest; lets the reviewer trace every cell)."""
    out = {}
    for name, (rows, cols) in TABLE_SPECS.items():
        key = rows[0]
        out[name] = {c: ('row key' if kind == 'label' else '.'.join(fn(key)).replace(key, '<row>'))
                     for c, kind, fn in cols}
    return out


# ---------------------------------------------------------------- files
def _fmt(v):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, float):
        return f'{v:.{DECIMALS}f}'
    return str(v)


def comment_lines(name):
    return [f'# {ATTRIBUTION}', f'# {STATUS_NOTE}',
            f'# tablo: {name}; olcek: {SCALE}; {DECIMALS} ondalik (sunum kurali); karar: {DECISIONS}',
            f'# inceleme odagi: {REVIEW_FOCUS[name]}']


def csv_text(name, rows):
    """Exact text of one candidate CSV: attribution and status comment lines, header in whitelist order, rows."""
    buf = io.StringIO()
    for line in comment_lines(name):
        buf.write(line + '\n')
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(TABLE_COLUMNS[name])
    for r in rows:
        w.writerow([_fmt(r[c]) for c in TABLE_COLUMNS[name]])
    return buf.getvalue()


def verify_csv(path, name, rows):
    text = Path(path).read_text(encoding='utf-8')
    body = [ln for ln in text.split('\n') if ln and not ln.startswith('#')]
    header = next(csv.reader([body[0]])) if body else None
    if header != list(TABLE_COLUMNS[name]):
        raise ReportError(f'{name}.csv: header or column order differs; refused.', 'FILE')
    if text != csv_text(name, rows):
        raise ReportError(f'{name}.csv: content differs from the validated candidate; refused.', 'FILE')
    return True


def manifest(share):
    return {'stage': MODE, 'scale': share['scale'], 'share_status': share['share_status'],
            'decisions': share['decisions'], 'attribution': share['attribution'], 'status_note': STATUS_NOTE,
            'calibration_suppressed_models': share['calibration_suppressed_models'],
            'calibration_bins_exported': False, 'review_focus': share['review_focus'],
            'tables': {n: f'{n}.csv' for n in share['tables']}, 'figures': list(FIGURES),
            'provenance': provenance_manifest(), 'decimals': share['decimals']}


def expected_files(share):
    return sorted([f'{n}.csv' for n in share['tables']] + [MANIFEST_FILE] + list(FIGURES))


def verify_candidate_dir(d, share):
    d = Path(d)
    if not d.is_dir() or sorted(p.name for p in d.iterdir()) != expected_files(share):
        raise ReportError('Candidate folder does not hold exactly the expected files; refused.', 'FILE')
    for name, rows in share['tables'].items():
        verify_csv(d / f'{name}.csv', name, rows)
    if json.loads((d / MANIFEST_FILE).read_text(encoding='utf-8')) != manifest(share):
        raise ReportError('Candidate manifest differs; refused.', 'FILE')
    for f in FIGURES:
        data = (d / f).read_bytes()
        if not data.startswith(b'\x89PNG') or b'Farias & Antunes' not in data:
            raise ReportError('Figure file is not a PNG carrying the attribution; refused.', 'FILE')
    return True


# ---------------------------------------------------------------- figures (only from the validated object)
def figure_specs(share, metrics, boot, expected_n=None):
    """Series plotted in each figure, taken only from a candidate object re-validated against the sources."""
    validate_share_candidates(share, metrics, boot, expected_n)
    t = share['tables']
    return {'delta_mpd_forest': [(r['contrast'], r['main'], r['delta_mpd'], r['delta_mpd_ci_low'],
                                  r['delta_mpd_ci_high']) for r in t['contrast_delta_mpd']],
            'mpd_by_block': [(r['block'], r['family'], r['mpd'], r['mpd_ci_low'], r['mpd_ci_high'])
                             for r in t['learner_mpd']]}


def render_figures(share, metrics, boot, out_dir, expected_n=None):
    spec = figure_specs(share, metrics, boot, expected_n)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta = {'Description': ATTRIBUTION.encode('ascii', 'replace').decode('ascii'),
            'Software': None, 'Copyright': 'CC BY 4.0 data (Farias & Antunes); derived summary'}
    footer = 'Farias & Antunes, OSF DOI 10.17605/OSF.IO/JEK2T, CC BY 4.0; veri islendi. ' + \
             'MANUAL_DISCLOSURE_REVIEW_REQUIRED - paylasim onayi degildir.'

    def interval(draw, lo, hi, color):
        if 'N/A' not in (lo, hi):            # a percentile interval need not contain the point estimate
            draw([lo, hi], color=color, linewidth=1.2)

    rows = spec['delta_mpd_forest']
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (name, main, v, lo, hi) in enumerate(rows):
        col = 'black' if main else 'grey'
        interval(lambda xs, **kw: ax.plot(xs, [i, i], **kw), lo, hi, col)
        ax.plot([v], [i], 'o', color=col)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n.replace('_vs_', ' vs ') + (' (ana)' if m else '') for n, m, *_ in rows], fontsize=7)
    ax.axvline(0.0, color='grey', linewidth=0.8)
    ax.set_xlabel('dMPD (onceki blok - yeni blok); pozitif = iyilesme')
    ax.set_title('Dev dis OOF dMPD, %95 kosullu bootstrap araligi', fontsize=9)
    fig.text(0.01, 0.01, footer, fontsize=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(out_dir) / FIGURES[0], format='png', dpi=150, metadata=meta)
    plt.close(fig)

    rows = spec['mpd_by_block']
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, fam in enumerate(pm.FAMILIES):
        sub = [r for r in rows if r[1] == fam]
        for x, (b, _, v, lo, hi) in enumerate(sub):
            xx, col = x + (k - 0.5) * 0.15, 'black' if k == 0 else 'grey'
            interval(lambda ys, **kw: ax.plot([xx, xx], ys, **kw), lo, hi, col)
            ax.plot([xx], [v], 'o' if k == 0 else 's', color=col, label=fam if x == 0 else None)
    ax.set_xticks(range(len(pm.BLOCKS)))
    ax.set_xticklabels(pm.BLOCKS)
    ax.set_ylabel('MPD (dev dis OOF)')
    ax.set_title('E1-E4 MPD, %95 kosullu bootstrap araligi', fontsize=9)
    ax.legend(fontsize=7)
    fig.text(0.01, 0.01, footer, fontsize=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(out_dir) / FIGURES[1], format='png', dpi=150, metadata=meta)
    plt.close(fig)
    return spec


def write_share_candidates(share, metrics, boot, run_dir, expected_n=None):
    """One path for every shareable artefact: validate -> write CSVs, manifest and figures into a partial folder ->
    verify the folder -> atomic rename to the final folder -> verify again. A partial folder is never complete."""
    validate_share_candidates(share, metrics, boot, expected_n)
    run_dir = Path(run_dir)
    final, partial = run_dir / OUT_SUBDIR, run_dir / PARTIAL_SUBDIR
    if final.exists() or partial.exists():
        raise ReportError('Candidate folder already exists; nothing overwritten.', 'FILE')
    partial.mkdir(parents=True)
    for name, rows in share['tables'].items():
        with (partial / f'{name}.csv').open('x', encoding='utf-8', newline='') as fh:
            fh.write(csv_text(name, rows))
    with (partial / MANIFEST_FILE).open('x', encoding='utf-8') as fh:
        json.dump(manifest(share), fh, indent=1, ensure_ascii=False)
    render_figures(share, metrics, boot, partial, expected_n)
    verify_candidate_dir(partial, share)
    os.replace(partial, final)
    verify_candidate_dir(final, share)
    return [f'{OUT_SUBDIR}/{f}' for f in expected_files(share)]


# ---------------------------------------------------------------- single-use export ledger (own; never the model ledger)
class ExportLedger:
    _HEX64 = re.compile(r'^[0-9a-f]{64}$')

    def __init__(self, folder):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / EXPORT_LEDGER_NAME
        self.lock = self.dir / EXPORT_LOCK_NAME
        self._run = None

    def _valid(self, e):
        return (isinstance(e, dict) and set(e) == {'type', 'mode', 'authorization_sha256', 'run_id', 'utc'}
                and e['type'] == 'AUTHORIZATION_USED' and e['mode'] == MODE
                and isinstance(e['authorization_sha256'], str) and bool(self._HEX64.match(e['authorization_sha256']))
                and isinstance(e['run_id'], str) and isinstance(e['utc'], str))

    def entries(self):
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding='utf-8')
        if text and not text.endswith('\n'):
            raise ReportError('Export ledger ends with an incomplete record; owner review needed; stop.', 'LEDGER',
                              'EXPORT_LEDGER_REVIEW_REQUIRED')
        out = []
        for line in text.split('\n')[:-1]:
            try:
                e = json.loads(line)
            except ValueError:
                e = None
            if not self._valid(e):
                raise ReportError('Export ledger is damaged; owner review needed; stop.', 'LEDGER',
                                  'EXPORT_LEDGER_REVIEW_REQUIRED')
            out.append(e)
        return out

    def authorization_used(self, auth_sha):
        return any(e['authorization_sha256'] == guard._h(auth_sha) for e in self.entries())

    def acquire(self, run_id):
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ReportError('Another export holds the run lock, or a stale lock remains; the owner must verify '
                              'that no export is active; stop.', 'LOCK', 'RUN_LOCK_HELD') from None
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'run_id': run_id, 'created_utc': _now()}))
            fh.flush()
            os.fsync(fh.fileno())
        self._run = run_id

    def owns(self):
        try:
            return self._run is not None and json.loads(self.lock.read_text(encoding='utf-8')).get('run_id') == self._run
        except (OSError, ValueError):
            return False

    def release(self):
        if self.owns():
            self.lock.unlink()
        self._run = None

    def mark_authorization(self, auth_sha):
        if not self.owns():
            raise ReportError('Export run lock is not held by this run; stop.', 'LOCK', 'RUN_LOCK_LOST')
        if self.authorization_used(auth_sha):
            err = guard.GuardError('This authorization was already used; a new authorization is needed; refused.')
            err.category = 'AUTHORIZATION_ALREADY_USED'
            raise err
        rec = {'type': 'AUTHORIZATION_USED', 'mode': MODE, 'authorization_sha256': guard._h(auth_sha),
               'run_id': self._run, 'utc': _now()}
        with open(self.path, 'a', encoding='utf-8', newline='\n') as fh:
            fh.write(json.dumps(rec, sort_keys=True) + '\n')
            fh.flush()
            os.fsync(fh.fileno())


# ---------------------------------------------------------------- locks and authorization
def verify_report_lock(base_lock_sha256, model_lock_sha256, lock_path=None, root=None):
    root = Path(root or cfg.ROOT)
    lock_path = Path(lock_path or REPORT_LOCK_FILE)
    bad = 'INTEGRITY_CHECK_FAILED'
    if not lock_path.is_file():
        raise ReportError('Report extension lock missing; stop.', 'LOCK', bad)
    rec = json.loads(lock_path.read_text(encoding='utf-8'))
    if rec.get('extends_base_code_lock_sha256') != base_lock_sha256 or \
            rec.get('extends_model_lock_sha256') != model_lock_sha256:
        raise ReportError('Report extension was built on a different base or model lock; stop.', 'LOCK', bad)
    files = rec.get('files', {})
    if set(files) != set(REPORT_LOCK_FILES):
        raise ReportError('Report extension lock lists unexpected files; stop.', 'LOCK', bad)
    if any(not (root / f).is_file() or sha256(root / f) != h for f, h in files.items()):
        raise ReportError('A report extension file differs from its lock; stop.', 'LOCK', bad)
    return sha256(lock_path)


def validate_report_authorization(path, static, protocol_sha256=None, clearance_sha256=None):
    """Phase 1 (before the confirmation): schema, owner statement, date, protocol/clearance and code locks. The run
    binding is checked for form only; its value is compared after the confirmation (no private read before it)."""
    if Path(path).resolve() == AUTH_TEMPLATE.resolve():
        raise guard.GuardError('The template is not an authorization; refused.')
    p = Path(path)
    if not p.is_file():
        raise guard.GuardError('Report export authorization file not found; refused.')
    data = p.read_bytes()                              # one read; hash and content from the same bytes
    auth_sha = hashlib.sha256(data).hexdigest()
    try:
        a = json.loads(data.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise guard.GuardError('Report export authorization is not valid JSON; refused.') from None
    if not isinstance(a, dict) or set(a) != AUTH_KEYS:
        raise guard.GuardError('Report export authorization fields differ from the required schema; refused.')
    if a['authorization_type'] != AUTH_TYPE or a['version'] != 1 or a['mode'] != MODE:
        raise guard.GuardError('Report export authorization type, version or mode not recognised; refused.')
    if a['status'] != 'AUTHORIZED' or a['authorized_by'] != 'project_owner' or a['statement'] != AUTH_STATEMENT:
        raise guard.GuardError('Report export authorization is not a valid project-owner authorization; refused.')
    guard._check_date(a['date'], 'Report export authorization')
    h = guard._h
    if h(a['protocol_sha256']) != (protocol_sha256 or cfg.binding_hash('protocol')) or \
            h(a['clearance_sha256']) != (clearance_sha256 or cfg.binding_hash('clearance')):
        raise guard.GuardError('Report export authorization is bound to a different protocol/clearance; refused.')
    if set(static) != set(STATIC_AUTH_KEYS) or any(h(a[k]) != h(v) for k, v in static.items()):
        raise guard.GuardError('Report export authorization is bound to a different code version; refused.')
    if not (isinstance(a[RUN_BINDING_KEY], str) and re.match(r'^[0-9a-fA-F]{64}$', a[RUN_BINDING_KEY])):
        raise guard.GuardError('Report export authorization run binding is not a SHA-256 value; refused.')
    return a, auth_sha


# ---------------------------------------------------------------- run (owner terminal only)
@dataclass(frozen=True)
class EvaluateBundle:
    run_valid_sha256: str
    record: dict
    metrics: dict
    boot: dict


def _input_error(message, code):
    return ReportError(message, code, 'INPUT_VERIFICATION_FAILED')


def read_evaluate_bundle(evaluate_dir, expected_n_boot=pm.N_BOOTSTRAP):
    """One verified read of the evaluate run. RUN_VALID.json is read once: the hash compared with the
    authorization binding and the parsed record come from the same bytes. Each output file is read once: its hash is
    compared with the record and its JSON is parsed from those same bytes. Candidates are built only from the
    returned in-memory copy; the evaluate folder is not read again. Same checks as p2_qc.verify_valid_run (no
    RUN_INVALID, status, mode, listed output hashes, same application code) plus the model-code and bootstrap checks."""
    d = Path(evaluate_dir)
    marker = d / 'RUN_VALID.json'
    if (d / 'RUN_INVALID.json').exists() or not marker.is_file():
        raise _input_error('No valid evaluate run at the given location; stop.', 'INPUT_RUN')
    data = marker.read_bytes()
    run_sha = hashlib.sha256(data).hexdigest()
    try:
        rec = json.loads(data.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise _input_error('Evaluate RUN_VALID is not valid JSON; stop.', 'INPUT_RUN') from None
    if not isinstance(rec, dict) or rec.get('status') != 'VALID' or rec.get('mode') != pm.EVAL_MODE or \
            not isinstance(rec.get('files'), dict) or set(rec['files']) != {pe.METRICS_FILE, pe.BOOT_FILE} or \
            not isinstance(rec.get('inputs'), dict):
        raise _input_error('Not a valid evaluate run with exactly its two outputs; stop.', 'INPUT_RUN')
    if rec.get('code_sha256') != code_hashes() or \
            rec['inputs'].get('model_files_sha256') != pm.current_model_file_hashes() or \
            rec['inputs'].get('model_lock_sha256') != sha256(pm.MODEL_LOCK_FILE):
        raise _input_error('Evaluate run was produced by different application or model code; stop.', 'INPUT_CODE')
    out = {}
    for f in (pe.METRICS_FILE, pe.BOOT_FILE):
        try:
            b = (d / f).read_bytes()
        except OSError:
            raise _input_error('An evaluate output is missing; stop.', 'INPUT_HASH') from None
        if hashlib.sha256(b).hexdigest() != rec['files'][f]:
            raise _input_error('An evaluate output differs from its RUN_VALID hash; stop.', 'INPUT_HASH')
        try:
            out[f] = json.loads(b.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            raise _input_error('An evaluate output is not valid JSON; stop.', 'INPUT_HASH') from None
    boot = out[pe.BOOT_FILE]
    if not isinstance(boot, dict) or boot.get('n_boot') != expected_n_boot or boot.get('seed') != pm.SEED_BOOTSTRAP_DEV:
        raise _input_error('Evaluate bootstrap design differs from the protocol; stop.', 'INPUT_BOOT')
    return EvaluateBundle(run_sha, rec, out[pe.METRICS_FILE], boot)


def run_export(bundle, auth_binding, out_base, ledger, auth_sha, report_lock_sha, model_lock_sha, *,
               expected_n=cfg.EXPECTED_DEV):
    """Builds and writes candidates only from the verified bundle whose RUN_VALID hash equals the authorization
    binding. Order: binding -> build in memory -> run lock -> mark authorization -> write -> finalize."""
    if guard._h(auth_binding) != bundle.run_valid_sha256:
        err = guard.GuardError('Report export authorization refers to a different evaluate run; refused.')
        err.category = 'AUTHORIZATION_REFUSED'
        raise err
    metrics, boot, eval_sha = bundle.metrics, bundle.boot, bundle.run_valid_sha256
    try:
        share = build_share_candidates(metrics, boot, expected_n)        # in memory; authorization not yet used
    except ReportError as exc:
        exc.category = 'INPUT_VERIFICATION_FAILED'
        raise
    run_dir = new_run_dir(out_base, MODE)
    try:
        ledger.acquire(run_dir.name)
    except ReportError as exc:
        mark_invalid(run_dir, MODE, f'{exc.category}: {exc.code}')
        raise
    try:
        ledger.mark_authorization(auth_sha)
        files = write_share_candidates(share, metrics, boot, run_dir, expected_n)
        finalize_valid(run_dir, MODE, files, {
            'evaluate_run_valid_sha256': eval_sha, 'report_lock_sha256': report_lock_sha,
            'model_lock_sha256': model_lock_sha, 'authorization_sha256': auth_sha, 'decisions': DECISIONS,
            'calibration_suppressed_models': share['calibration_suppressed_models']})
    except BaseException as exc:
        if not (run_dir / 'RUN_VALID.json').exists() and not (run_dir / 'RUN_INVALID.json').exists():
            mark_invalid(run_dir, MODE, f'{getattr(exc, "category", None)}: {getattr(exc, "code", type(exc).__name__)}')
        raise
    finally:
        ledger.release()
    return run_dir, {'stage': MODE, 'status': 'VALID', 'integrity_checks_passed': True,
                     'environment_check_passed': True, 'participant_rows_printed': 0, 'share_status': SHARE_STATUS}


# ---------------------------------------------------------------- command line
REASONS = frozenset({'INVALID_ARGUMENTS', 'INTEGRITY_CHECK_FAILED', 'ENVIRONMENT_CHECK_FAILED',
                     'AUTHORIZATION_REFUSED', 'AUTHORIZATION_ALREADY_USED', 'CONFIRMATION_REFUSED',
                     'INPUT_VERIFICATION_FAILED', 'RUN_LOCK_HELD', 'RUN_LOCK_LOST', 'EXPORT_LEDGER_REVIEW_REQUIRED',
                     'RUN_FAILED', 'INTERNAL_ERROR'})
PHASE_REASON = {'integrity': 'INTEGRITY_CHECK_FAILED', 'environment': 'ENVIRONMENT_CHECK_FAILED',
                'authorization': 'AUTHORIZATION_REFUSED', 'confirmation': 'CONFIRMATION_REFUSED',
                'inputs': 'INPUT_VERIFICATION_FAILED', 'run': 'RUN_FAILED'}
CONSOLE_KEYS = {'stage', 'status', 'share_status', 'participant_rows_printed', 'integrity_checks_passed',
                'environment_check_passed', 'reason'}


def _reason(exc, phase):
    cat = getattr(exc, 'category', None)
    return cat if cat in REASONS else PHASE_REASON.get(phase, 'INTERNAL_ERROR')


def validate_console(p):
    if not isinstance(p, dict) or set(p) - CONSOLE_KEYS:
        return False
    if p.get('status') not in ('OK', 'VALID', 'FAILED', 'REFUSED') or p.get('stage', MODE) not in (MODE, 'REPORT_STATUS'):
        return False
    if 'participant_rows_printed' in p and p['participant_rows_printed'] != 0:
        return False
    if any(k in p and type(p[k]) is not bool for k in ('integrity_checks_passed', 'environment_check_passed')):
        return False
    if 'share_status' in p and p['share_status'] != SHARE_STATUS:
        return False
    return 'reason' not in p or p['reason'] in REASONS


def _console(payload, out):
    if not validate_console(payload):
        payload = {'status': 'FAILED', 'reason': 'INTERNAL_ERROR'}
    out.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + '\n')
    out.flush()


@dataclass
class Ctx:
    root: Path = cfg.ROOT
    out_base: Path = cfg.P2_PRIVATE
    confirm: Callable = guard.interactive_confirm
    block_network: bool = True
    quiet_handlers: bool = True
    model_lock: Path = None
    report_lock: Path = None
    require_clean_thread_env: bool = True
    expected_n: int = cfg.EXPECTED_DEV
    expected_n_boot: int = pm.N_BOOTSTRAP
    out: object = None
    protocol_sha256: str = None
    clearance_sha256: str = None
    hashes: dict = field(default=None)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # noqa: ARG002
        raise SystemExit(2)


def parser():
    p = _Parser(description='DEV_REPORT_EXPORT private share candidates (owner terminal only).')
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    r = sub.add_parser('export')
    r.add_argument('--mode', required=True)
    r.add_argument('--authorization', required=True, type=Path)
    r.add_argument('--evaluate-run', required=True, type=Path)
    return p


def main(argv=None, ctx=None):
    """Order: integrity (protected files, base lock, model lock v2, report lock) -> environment -> authorization
    phase 1 -> interactive confirmation, network block -> only then the export ledger and the evaluate run are
    read; the run binding is compared; the candidates are built, written, verified and finalized."""
    ctx = ctx or Ctx()
    out = ctx.out or sys.stdout
    try:
        args = parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit:
        _console({'status': 'REFUSED', 'reason': 'INVALID_ARGUMENTS'}, out)
        return 2
    phase = 'integrity'
    try:
        guard.verify_protected(ctx.root, ctx.hashes)
        base = guard.verify_code_lock(root=ctx.root)
        ml = pm.verify_model_lock(base, ctx.model_lock, ctx.root)
        rl = verify_report_lock(base, ml, ctx.report_lock, ctx.root)
        phase = 'environment'
        g1 = pm.verify_environment(Path(ctx.root) / pm.G1_RECORD, ctx.require_clean_thread_env, ctx.root)
        if args.command == 'status':
            _console({'stage': 'REPORT_STATUS', 'status': 'OK', 'integrity_checks_passed': True,
                      'environment_check_passed': True, 'participant_rows_printed': 0}, out)
            return 0
        phase = 'authorization'
        if args.mode != MODE:
            raise guard.GuardError('Processing mode missing or not equal to the command; refused.')
        auth, auth_sha = validate_report_authorization(
            args.authorization, {'code_lock_sha256': base, 'model_lock_sha256': ml, 'report_lock_sha256': rl,
                                 'g1_record_sha256': g1}, ctx.protocol_sha256, ctx.clearance_sha256)
        guard.check_not_synced(ctx.root, ctx.out_base)
        phase = 'confirmation'
        ctx.confirm(MODE)
        if ctx.block_network:
            guard.block_network()
        if ctx.quiet_handlers:
            guard.install_quiet_handlers()
        # ---------------- private artefacts may be read from here on
        phase = 'authorization'
        ledger = ExportLedger(Path(ctx.out_base) / EXPORT_LEDGER_DIR)
        if ledger.authorization_used(auth_sha):
            err = guard.GuardError('This authorization was already used; a new authorization is needed; refused.')
            err.category = 'AUTHORIZATION_ALREADY_USED'
            raise err
        phase = 'inputs'
        bundle = read_evaluate_bundle(args.evaluate_run, ctx.expected_n_boot)      # the only read of the run
        phase = 'authorization'
        if guard._h(auth[RUN_BINDING_KEY]) != bundle.run_valid_sha256:
            raise guard.GuardError('Report export authorization refers to a different evaluate run; refused.')
        phase = 'run'
        _, summary = run_export(bundle, auth[RUN_BINDING_KEY], ctx.out_base, ledger, auth_sha, rl, ml,
                                expected_n=ctx.expected_n)
    except guard.GuardError as exc:
        _console({'status': 'REFUSED', 'reason': _reason(exc, phase)}, out)
        return 2
    except Exception as exc:  # noqa: BLE001
        _console({'status': 'FAILED', 'reason': _reason(exc, phase)}, out)
        return 1
    _console(summary, out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
