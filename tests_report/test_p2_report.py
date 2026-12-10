"""DEV_REPORT_EXPORT tests - synthetic data only (separate from the 304-test evaluate suite in tests/).

Run from the project root:
    .venv\\Scripts\\python.exe -B -m unittest discover -s tests_report -v

Every refusal is asserted by its control code (ReportError.code) or console category, so a test cannot pass
because a different control happened to refuse.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import p2_report as rep  # noqa: E402  (imports p2_model first: single-thread environment, G1)
import copy  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p2_guard as guard  # noqa: E402
import p2_qc  # noqa: E402
from p2_report import cfg, pe, pm  # noqa: E402
from preflight import sha256  # noqa: E402

N_BOOT = 200


def synthetic_eval(n=120, seed=7):
    """The real compute_metrics / bootstrap / calibration_bins on synthetic targets and predictions, round-tripped
    through JSON exactly as run_evaluate writes them (write_json, sort_keys)."""
    rng = np.random.default_rng(seed)
    y = rng.poisson(1.3, n).clip(0, 7)
    oof = {}
    for k, m in enumerate(pm.PRED_COLUMNS):
        base = np.full(n, y.mean() + 0.01) if m == 'Dummy' else 0.4 + 0.15 * k / 9 * y + rng.uniform(0.2, 1.5, n)
        oof[m] = np.vstack([base * rng.uniform(0.9, 1.1, n), base * rng.uniform(0.9, 1.1, n)])
    train = pd.DataFrame([{'outer_j': j, 'pair': p, 'n_train': 100, 'train_mpd': float(rng.uniform(0.8, 1.6))}
                          for j in range(10) for p in pm.PRED_COLUMNS])
    sel = pd.DataFrame([{'outer_j': j, 'block': b, 'family': f,
                         'selected': pm.candidate_order(f)[j % len(pm.candidate_order(f))], 'grid_boundary': j % 3 == 0}
                        for j in range(10) for b in pm.BLOCKS for f in pm.FAMILIES])
    metrics = pe.compute_metrics(y, oof, train, sel)
    boot = pe.bootstrap(y, oof, n_boot=N_BOOT, seed=pm.SEED_BOOTSTRAP_DEV)
    rt = lambda o: json.loads(json.dumps(o, sort_keys=True))  # noqa: E731
    return y, rt(metrics), rt(boot)


def suppress(metrics, model, n=6):
    metrics['calibration_plot_bins'][model] = {
        'bins': [{'n': n, 'observed_mean': 0.4321, 'predicted_mean': 9.8765, 'predicted_min': 7.7777,
                  'predicted_max': 8.8888}], 'suppressed': True}


def csv_cells(path):
    rows = [r for r in csv.reader(ln for ln in Path(path).read_text(encoding='utf-8').split('\n')
                                  if ln and not ln.startswith('#'))]
    return rows[0], rows[1:]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = 120
        cls.y, cls.M, cls.B = synthetic_eval(cls.n)

    def setUp(self):
        self.m = copy.deepcopy(self.M)
        self.b = copy.deepcopy(self.B)
        self._t = tempfile.TemporaryDirectory()
        self.t = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def assertCode(self, code, fn, *a, **k):
        with self.assertRaises(rep.ReportError) as cm:
            fn(*a, **k)
        self.assertEqual(cm.exception.code, code, str(cm.exception))
        return cm.exception


# ---------------------------------------------------------------- strict schema
class TestSchema(Base):
    def test_real_schema_accepted(self):
        self.assertTrue(rep.validate_schema(self.m, self.b, self.n))

    def test_unknown_nested_field_rejected_at_every_depth(self):
        for mut in (lambda m, b: m.__setitem__('extra', 1),
                    lambda m, b: m['pairs']['E1_Poisson'].__setitem__('new_metric', 1.0),
                    lambda m, b: m['pairs']['E1_Poisson']['calibration']['combined'].__setitem__('x', 1.0),
                    lambda m, b: m['pairs']['E1_Poisson']['mpd_per_repeat'].append(1.0),
                    lambda m, b: m['calibration_plot_bins']['E2_HGB']['bins'][0].__setitem__('note', 'x'),
                    lambda m, b: m['selection_frequency']['E1_Poisson']['counts'].__setitem__('P_NEW', 1),
                    lambda m, b: b['pairs']['E3_HGB']['mpd'].__setitem__('se', 0.1),
                    lambda m, b: b['contrasts']['E3_HGB_vs_E2_HGB'].__setitem__('delta_mae', {})):
            m, b = copy.deepcopy(self.M), copy.deepcopy(self.B)
            mut(m, b)
            self.assertCode('SCHEMA', rep.validate_schema, m, b)

    def test_empty_container_rejected(self):
        for mut in (lambda m, b: m['calibration_plot_bins']['E1_HGB'].__setitem__('bins', []),
                    lambda m, b: m.__setitem__('selection_frequency', {}),
                    lambda m, b: m.__setitem__('contrasts', {}),
                    lambda m, b: m['pairs']['E1_HGB'].__setitem__('calibration', {}),
                    lambda m, b: b['pairs']['E4_HGB']['mae'].__setitem__('ci95', [])):
            m, b = copy.deepcopy(self.M), copy.deepcopy(self.B)
            mut(m, b)
            self.assertCode('SCHEMA', rep.validate_schema, m, b)

    def test_missing_required_field_rejected(self):
        for mut in (lambda m, b: m['pairs']['E2_HGB'].pop('mae'),
                    lambda m, b: m['pairs'].pop('Dummy'),
                    lambda m, b: m['calibration_plot_bins']['E1_Poisson'].pop('suppressed'),
                    lambda m, b: b['contrasts'].pop('E4_Poisson_vs_E3_Poisson'),
                    lambda m, b: b.pop('invalid_d2_draws')):
            m, b = copy.deepcopy(self.M), copy.deepcopy(self.B)
            mut(m, b)
            self.assertCode('SCHEMA', rep.validate_schema, m, b)

    def test_types_and_finiteness(self):
        for mut in (lambda m, b: m['pairs']['E1_Poisson'].__setitem__('mpd', '0.5'),
                    lambda m, b: m['pairs']['E1_Poisson'].__setitem__('mae', float('nan')),
                    lambda m, b: m['pairs']['E1_Poisson'].__setitem__('mpd', True),
                    lambda m, b: m['pairs']['E1_Poisson'].__setitem__('spearman_defined_repeats', 2.0),
                    lambda m, b: m['calibration_plot_bins']['E1_Poisson'].__setitem__('suppressed', 'False'),
                    lambda m, b: m['contrasts']['E3_Poisson_vs_E2_Poisson'].__setitem__('main', False)):
            m, b = copy.deepcopy(self.M), copy.deepcopy(self.B)
            mut(m, b)
            self.assertCode('SCHEMA', rep.validate_schema, m, b)

    def test_coverage_condition_b04(self):
        self.assertCode('COVERAGE', rep.validate_schema, self.m, self.b, self.n + 1)

    def test_candidate_classes_explicit_and_private_families(self):
        cl = rep.classify_all(self.m, self.b)
        cand = {p for p, c in cl.items() if c == 'CANDIDATE'}
        none_ci = {p for p in rep.candidate_paths() if p not in cl}       # ci95 index leaves under ci95 = None
        self.assertEqual(cand | none_ci, rep.candidate_paths())
        for p, c in cl.items():
            if p[1] == 'calibration_plot_bins' and p[-1] == 'suppressed':
                self.assertEqual(c, 'INTERNAL', p)                        # D10 gate flag only
                continue
            if any(s in p for s in ('Dummy', 'd2', 'delta_d2', 'null_mpd', 'd2_per_repeat', 'observed_mean',
                                    'predicted_mean', 'above_7', 'selection_frequency', 'invalid_d2_draws')):
                self.assertEqual(c, 'PRIVATE', p)
            if p[1] == 'calibration_plot_bins':
                self.assertEqual(c, 'INTERNAL' if p[-1] == 'suppressed' else 'PRIVATE', p)
            if p[1] == 'training_vs_oof_deviance' and not p[2].endswith('_HGB'):
                self.assertEqual(c, 'PRIVATE', p)

    def test_import_assertion_guards_spec(self):
        bad = dict(rep.TABLE_SPECS)
        bad['x'] = (('E1_Poisson',), (('v', 'num', lambda m: rep._M('calibration_plot_bins', m, 'bins', 0,
                                                                       'observed_mean')),))
        with mock.patch.object(rep, 'TABLE_SPECS', bad):
            self.assertTrue(any('calibration_plot_bins' in p for p in rep.candidate_paths()))
        src = Path(rep.__file__).read_text(encoding='utf-8')
        self.assertIn("raise ImportError('Report candidate specification reads a private family", src)


# ---------------------------------------------------------------- cell provenance
class TestProvenance(Base):
    def test_every_cell_equals_its_declared_source(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        src = {'metrics': self.m, 'bootstrap': self.b}
        for name, (rows, cols) in rep.TABLE_SPECS.items():
            for key, row in zip(rows, s['tables'][name]):
                for c, kind, fn in cols:
                    if kind == 'label':
                        continue
                    v = rep._get(src, fn(key))
                    want = v if kind in ('int', 'bool') else ('N/A' if v is None else round(v, 3))
                    self.assertEqual(row[c], want, (name, key, c))

    def test_moved_permitted_value_rejected(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        t = s['tables']['learner_mpd']
        self.assertNotEqual(t[0]['mpd'], t[7]['mpd'])
        t[0]['mpd'], t[7]['mpd'] = t[7]['mpd'], t[0]['mpd']                 # both values are permitted candidates
        self.assertCode('PROVENANCE', rep.validate_share_candidates, s, self.m, self.b, self.n)
        s = rep.build_share_candidates(self.m, self.b, self.n)
        s['tables']['spearman'][2]['spearman'] = s['tables']['learner_mpd'][2]['mae']   # moved across tables
        self.assertCode('PROVENANCE', rep.validate_share_candidates, s, self.m, self.b, self.n)

    def test_relabelled_or_reordered_row_rejected(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        s['tables']['learner_mpd'][0]['block'] = 'E4'
        self.assertCode('LABEL', rep.validate_share_candidates, s, self.m, self.b, self.n)
        s = rep.build_share_candidates(self.m, self.b, self.n)
        t = s['tables']['contrast_delta_mpd']
        t[0], t[1] = t[1], t[0]
        self.assertCode('LABEL', rep.validate_share_candidates, s, self.m, self.b, self.n)

    def test_coincidental_rounding_equality_from_correct_source_accepted(self):
        """Deterministic: a candidate source equals a private value; it is accepted because its source is right."""
        obs = self.m['pairs']['E1_Poisson']['calibration']['combined']['observed_mean']
        self.m['pairs']['E1_Poisson']['mae'] = obs
        self.m['pairs']['E2_HGB']['mpd'] = self.m['pairs']['E2_HGB']['null_mpd']
        s = rep.build_share_candidates(self.m, self.b, self.n)
        self.assertTrue(rep.validate_share_candidates(s, self.m, self.b, self.n))
        self.assertEqual(s['tables']['learner_mpd'][0]['mae'], round(obs, 3))

    def test_type_strict_cells(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        s['tables']['spearman'][0]['defined_repeats'] = float(s['tables']['spearman'][0]['defined_repeats'])
        self.assertCode('PROVENANCE', rep.validate_share_candidates, s, self.m, self.b, self.n)

    def test_structure_and_metadata_tamper(self):
        base = rep.build_share_candidates(self.m, self.b, self.n)
        cases = ((lambda s: s['tables'].__setitem__('calibration_bins', []), 'TABLE'),
                 (lambda s: s['tables']['learner_mpd'].pop(), 'TABLE'),
                 (lambda s: s['tables']['learner_mpd'][0].__setitem__('d2', 0.5), 'COLUMN'),
                 (lambda s: s.__setitem__('attribution', 'x'), 'META'),
                 (lambda s: s.__setitem__('share_status', 'APPROVED'), 'META'),
                 (lambda s: s.__setitem__('null_mpd', 1.0), 'META'))
        for mut, code in cases:
            s = copy.deepcopy(base)
            mut(s)
            self.assertCode(code, rep.validate_share_candidates, s, self.m, self.b, self.n)

    def test_na_cells(self):
        self.b['pairs']['E1_HGB']['mpd']['ci95'] = None
        self.m['pairs']['E1_HGB']['spearman'] = None
        s = rep.build_share_candidates(self.m, self.b, self.n)
        row = s['tables']['learner_mpd'][1]
        self.assertEqual((row['mpd_ci_low'], row['mpd_ci_high']), ('N/A', 'N/A'))
        self.assertEqual(s['tables']['spearman'][1]['spearman'], 'N/A')


# ---------------------------------------------------------------- G2-D10 on the output paths used
class TestD10(Base):
    """G2-D10: no calibration bin marked suppressed (and, under K-R2, no bin at all) reaches any shareable table,
    figure or CSV. Each control is tested on its own."""

    def test_control_1_no_candidate_source_reads_calibration_bins(self):
        self.assertFalse([p for p in rep.candidate_paths() if 'calibration_plot_bins' in p or 'bins' in p])

    def test_control_2_gate_fail_closed(self):
        good = self.m['calibration_plot_bins']['E1_Poisson']
        self.assertTrue(rep.calibration_bins_shareable(good))
        for v in ({**good, 'suppressed': True}, {**good, 'suppressed': None}, {**good, 'suppressed': 0},
                  {**good, 'suppressed': 'False'}, {k: x for k, x in good.items() if k != 'suppressed'},
                  {**good, 'bins': []}, {**good, 'bins': None}, None,
                  {**good, 'bins': [{**good['bins'][0], 'n': 9}] + good['bins'][1:]},
                  {**good, 'bins': [{**good['bins'][0], 'n': 10.0}] + good['bins'][1:]}):
            self.assertFalse(rep.calibration_bins_shareable(v), v)

    def test_control_3_gate_list_recorded_and_tamper_rejected(self):
        suppress(self.m, 'E4_HGB')
        s = rep.build_share_candidates(self.m, self.b)
        self.assertEqual(s['calibration_suppressed_models'], ['E4_HGB'])
        s['calibration_suppressed_models'] = []                          # only this differs
        self.assertCode('D10_GATE', rep.validate_share_candidates, s, self.m, self.b)

    def test_control_4_suppressed_values_absent_from_every_written_file(self):
        suppress(self.m, 'E4_HGB')
        s = rep.build_share_candidates(self.m, self.b)
        files = rep.write_share_candidates(s, self.m, self.b, self.t)
        blocked = {f'{v:.3f}' for v in (0.4321, 9.8765, 7.7777, 8.8888, 9.8765 - 0.4321)}
        for f in files:
            p = self.t / f
            if p.suffix == '.csv':
                _, rows = csv_cells(p)
                self.assertFalse({c for r in rows for c in r} & blocked, f)
            else:
                self.assertFalse(any(b.encode() in p.read_bytes() for b in blocked), f)
        man = json.loads((self.t / rep.OUT_SUBDIR / rep.MANIFEST_FILE).read_text(encoding='utf-8'))
        self.assertEqual(man['calibration_suppressed_models'], ['E4_HGB'])
        self.assertIs(man['calibration_bins_exported'], False)

    def test_control_5_every_written_number_traces_to_a_candidate_source(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        src = {'metrics': self.m, 'bootstrap': self.b}
        for name, (rows, cols) in rep.TABLE_SPECS.items():
            header, body = csv_cells(self.t / rep.OUT_SUBDIR / f'{name}.csv')
            self.assertEqual(header, list(rep.TABLE_COLUMNS[name]))
            for key, r in zip(rows, body):
                for (c, kind, fn), cell in zip(cols, r):
                    if kind == 'num':
                        v = rep._get(src, fn(key))
                        self.assertEqual(cell, 'N/A' if v is None else f'{round(v, 3):.3f}', (name, key, c))
                        self.assertNotIn('calibration_plot_bins', fn(key))

    def test_control_6_tampered_candidate_refused_on_csv_path_before_any_file(self):
        suppress(self.m, 'E4_HGB')
        s = rep.build_share_candidates(self.m, self.b)
        s['tables']['calibration_difference'][7]['difference'] = round(9.8765 - 0.4321, 3)
        self.assertCode('PROVENANCE', rep.write_share_candidates, s, self.m, self.b, self.t)
        self.assertFalse((self.t / rep.OUT_SUBDIR).exists() or (self.t / rep.PARTIAL_SUBDIR).exists())

    def test_control_7_tampered_candidate_refused_on_figure_path(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        s['tables']['learner_mpd'][3]['mpd'] = 0.4321
        self.assertCode('PROVENANCE', rep.figure_specs, s, self.m, self.b, self.n)
        self.assertCode('PROVENANCE', rep.render_figures, s, self.m, self.b, self.t, self.n)
        self.assertFalse(list(self.t.iterdir()))

    def test_figure_series_equal_validated_rows(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        spec = rep.figure_specs(s, self.m, self.b, self.n)
        self.assertEqual([r[2] for r in spec['mpd_by_block']], [r['mpd'] for r in s['tables']['learner_mpd']])
        self.assertEqual([r[2] for r in spec['delta_mpd_forest']],
                         [r['delta_mpd'] for r in s['tables']['contrast_delta_mpd']])
        self.assertEqual(set(spec), {'delta_mpd_forest', 'mpd_by_block'})       # K-R2: no calibration figure

    def test_end_to_end_real_calibration_bins_all_suppressed(self):
        """Real chain at n = 8: calibration_bins merges to one bin < 10 -> suppressed for every model."""
        n = 8
        _, m, b = synthetic_eval(n, seed=3)
        self.assertTrue(all(m['calibration_plot_bins'][k]['suppressed'] for k in pm.PRED_COLUMNS))
        s = rep.build_share_candidates(m, b, n)
        self.assertEqual(s['calibration_suppressed_models'], list(rep.LEARNERS))
        files = rep.write_share_candidates(s, m, b, self.t, n)
        bin_vals = {f'{x[k]:.3f}' for cal in m['calibration_plot_bins'].values() for x in cal['bins']
                    for k in ('observed_mean', 'predicted_mean', 'predicted_min', 'predicted_max')}
        cand = {f'{rep._get({"metrics": m, "bootstrap": b}, p):.3f}' for p in rep.candidate_paths()
                if isinstance(rep._get({'metrics': m, 'bootstrap': b}, p), float)}
        for f in files:
            if f.endswith('.csv'):
                _, rows = csv_cells(self.t / f)
                self.assertFalse(({c for r in rows for c in r} & bin_vals) - cand, f)


# ---------------------------------------------------------------- files
class TestFiles(Base):
    def test_csv_exact_text_attribution_header_order(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        for name in rep.TABLE_COLUMNS:
            text = (self.t / rep.OUT_SUBDIR / f'{name}.csv').read_text(encoding='utf-8')
            lines = text.split('\n')
            self.assertTrue(lines[0].startswith('# Kaynak veri: Farias & Antunes'))
            self.assertIn('MANUAL_DISCLOSURE_REVIEW_REQUIRED', lines[1])
            self.assertEqual(lines[4], ','.join(rep.TABLE_COLUMNS[name]))
            self.assertEqual(text, rep.csv_text(name, s['tables'][name]))

    def test_header_order_tamper_rejected_including_empty_table(self):
        p = self.t / 'x.csv'
        cols = rep.TABLE_COLUMNS['learner_mpd']
        good = rep.csv_text('learner_mpd', [])
        p.write_text(good, encoding='utf-8')
        self.assertTrue(rep.verify_csv(p, 'learner_mpd', []))
        swapped = good.replace(','.join(cols), ','.join((cols[1], cols[0]) + cols[2:]))
        p.write_text(swapped, encoding='utf-8')
        self.assertCode('FILE', rep.verify_csv, p, 'learner_mpd', [])
        p.write_text('\n'.join(rep.comment_lines('learner_mpd')) + '\n', encoding='utf-8')     # header missing
        self.assertCode('FILE', rep.verify_csv, p, 'learner_mpd', [])

    def test_cell_and_comment_tamper_rejected(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        d = self.t / rep.OUT_SUBDIR
        p = d / 'spearman.csv'
        orig = p.read_text(encoding='utf-8')
        p.write_text(orig.replace('E1,Poisson', 'E9,Poisson', 1), encoding='utf-8')
        self.assertCode('FILE', rep.verify_candidate_dir, d, s)
        p.write_text(orig.replace('# Kaynak veri', '# Source', 1), encoding='utf-8')
        self.assertCode('FILE', rep.verify_candidate_dir, d, s)

    def test_extra_or_missing_file_rejected(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        d = self.t / rep.OUT_SUBDIR
        (d / 'extra.csv').write_text('x', encoding='utf-8')
        self.assertCode('FILE', rep.verify_candidate_dir, d, s)
        (d / 'extra.csv').unlink()
        (d / rep.FIGURES[0]).unlink()
        self.assertCode('FILE', rep.verify_candidate_dir, d, s)

    def test_partial_write_never_complete_and_never_overwritten(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        with mock.patch.object(rep, 'render_figures', side_effect=RuntimeError('disk')):
            with self.assertRaises(RuntimeError):
                rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        self.assertTrue((self.t / rep.PARTIAL_SUBDIR).exists())
        self.assertFalse((self.t / rep.OUT_SUBDIR).exists())
        self.assertCode('FILE', rep.write_share_candidates, s, self.m, self.b, self.t, self.n)   # no overwrite

    def test_png_carries_attribution_and_status(self):
        s = rep.build_share_candidates(self.m, self.b, self.n)
        rep.write_share_candidates(s, self.m, self.b, self.t, self.n)
        for f in rep.FIGURES:
            data = (self.t / rep.OUT_SUBDIR / f).read_bytes()
            self.assertTrue(data.startswith(b'\x89PNG'))
            self.assertIn(b'Farias & Antunes', data)
            self.assertIn(b'10.17605/OSF.IO/JEK2T', data)


# ---------------------------------------------------------------- command line (synthetic evaluate run)
class CLIBase(Base):
    def make_eval_run(self, metrics=None, boot=None, inputs=None):
        d = p2_qc.new_run_dir(self.t / 'p2', pm.EVAL_MODE)
        p2_qc.write_json(d, pe.METRICS_FILE, metrics or self.m)
        p2_qc.write_json(d, pe.BOOT_FILE, boot or self.b)
        p2_qc.finalize_valid(d, pm.EVAL_MODE, [pe.METRICS_FILE, pe.BOOT_FILE], inputs or {
            'model_files_sha256': pm.current_model_file_hashes(), 'model_lock_sha256': sha256(pm.MODEL_LOCK_FILE),
            'eval_revision_sha256': None})
        return d, sha256(d / 'RUN_VALID.json')

    def make_auth(self, eval_sha, name='auth.json', **over):
        a = json.loads(rep.AUTH_TEMPLATE.read_text(encoding='utf-8'))
        a.update(dict({'status': 'AUTHORIZED', 'date': dt.date.today().isoformat(),
                       'evaluate_run_valid_sha256': eval_sha}, **over))
        p = self.t / name
        p.write_text(json.dumps(a), encoding='utf-8')
        return p

    def run_cli(self, args, confirm=None):
        out = io.StringIO()
        ctx = rep.Ctx(out_base=self.t / 'p2', confirm=confirm or (lambda m: True), quiet_handlers=False,
                      require_clean_thread_env=False, expected_n=self.n, expected_n_boot=N_BOOT, out=out)
        try:
            rc = rep.main(args, ctx)
        finally:
            guard.restore_network()
        line = out.getvalue()
        self.assertEqual(line.count('\n'), 1)
        return rc, json.loads(line)

    def export_args(self, auth, run):
        return ['export', '--mode', rep.MODE, '--authorization', str(auth), '--evaluate-run', str(run)]


class TestCLI(CLIBase):
    def test_status(self):
        rc, c = self.run_cli(['status'])
        self.assertEqual((rc, c['status'], c['stage']), (0, 'OK', 'REPORT_STATUS'))

    def test_template_matches_current_locks(self):
        a = json.loads(rep.AUTH_TEMPLATE.read_text(encoding='utf-8'))
        self.assertEqual(set(a), rep.AUTH_KEYS)
        self.assertEqual(a['status'], 'TEMPLATE_NOT_AUTHORIZED')
        self.assertEqual(a['statement'], rep.AUTH_STATEMENT)
        base = guard.verify_code_lock()
        ml = pm.verify_model_lock(base)
        self.assertEqual((a['code_lock_sha256'], a['model_lock_sha256'], a['report_lock_sha256'], a['g1_record_sha256']),
                         (base, ml, rep.verify_report_lock(base, ml), sha256(cfg.ROOT / pm.G1_RECORD)))
        lock = json.loads(rep.REPORT_LOCK_FILE.read_text(encoding='utf-8'))
        self.assertEqual(set(lock['files']), set(rep.REPORT_LOCK_FILES))

    def test_valid_export_single_use_and_model_ledger_untouched(self):
        run, sha = self.make_eval_run()
        auth = self.make_auth(sha)
        rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual(rc, 0, c)
        self.assertEqual(c, {'environment_check_passed': True, 'integrity_checks_passed': True,
                             'participant_rows_printed': 0, 'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED',
                             'stage': rep.MODE, 'status': 'VALID'})
        out_run = next((self.t / 'p2' / 'runs').glob(f'{rep.MODE}_*'))
        rec, _ = p2_qc.verify_valid_run(out_run, rep.MODE)
        self.assertEqual(rec['inputs']['evaluate_run_valid_sha256'], sha)
        self.assertEqual(sorted(rec['files']), [f'{rep.OUT_SUBDIR}/{f}' for f in rep.expected_files(
            rep.build_share_candidates(self.m, self.b, self.n))])
        self.assertFalse((out_run / rep.PARTIAL_SUBDIR).exists())
        self.assertFalse((self.t / 'p2' / pm.LEDGER_DIR).exists())                 # model budget ledger untouched
        led = rep.ExportLedger(self.t / 'p2' / rep.EXPORT_LEDGER_DIR)
        self.assertTrue(led.authorization_used(sha256(auth)))
        self.assertFalse(led.lock.exists())
        rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['reason']), (2, 'AUTHORIZATION_ALREADY_USED'))

    def test_refusals_before_confirmation_read_nothing_private(self):
        run, sha = self.make_eval_run()
        seen = []
        cases = ((rep.AUTH_TEMPLATE, 'AUTHORIZATION_REFUSED'),
                 (self.make_auth(sha, 'a1.json', statement='I authorize.'), 'AUTHORIZATION_REFUSED'),
                 (self.make_auth(sha, 'a2.json', report_lock_sha256='0' * 64), 'AUTHORIZATION_REFUSED'),
                 (self.make_auth('xyz', 'a3.json'), 'AUTHORIZATION_REFUSED'),
                 (self.make_auth(sha, 'a4.json', date='2999-01-01'), 'AUTHORIZATION_REFUSED'))
        with mock.patch.object(rep, 'read_evaluate_bundle', side_effect=lambda *a, **k: seen.append(a)):
            for auth, reason in cases:
                rc, c = self.run_cli(self.export_args(auth, run))
                self.assertEqual((rc, c['reason']), (2, reason))
            rc, c = self.run_cli(self.export_args(self.make_auth(sha, 'a5.json'), run),
                                 confirm=mock.Mock(side_effect=guard.GuardError('no')))
            self.assertEqual((rc, c['reason']), (2, 'CONFIRMATION_REFUSED'))
        self.assertEqual(seen, [])
        self.assertFalse((self.t / 'p2' / rep.EXPORT_LEDGER_DIR).exists())

    def test_wrong_evaluate_binding_refused_without_consuming(self):
        run, sha = self.make_eval_run()
        other, other_sha = self.make_eval_run(metrics=dict(self.m, note='a different valid evaluate run'))
        self.assertNotEqual(sha, other_sha)
        auth = self.make_auth(other_sha)
        rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['reason']), (2, 'AUTHORIZATION_REFUSED'))
        self.assertFalse(rep.ExportLedger(self.t / 'p2' / rep.EXPORT_LEDGER_DIR).authorization_used(sha256(auth)))

    def test_input_failures_do_not_consume_authorization(self):
        bad_inputs = {'model_files_sha256': {}, 'model_lock_sha256': 'x', 'eval_revision_sha256': None}
        for kw in ({'inputs': bad_inputs}, {'boot': dict(self.b, n_boot=N_BOOT + 1)},
                   {'metrics': dict(self.m, extra=1)}):
            run, sha = self.make_eval_run(**kw)
            auth = self.make_auth(sha, f'auth_{len(kw)}_{list(kw)[0]}.json')
            rc, c = self.run_cli(self.export_args(auth, run))
            self.assertEqual((rc, c['reason']), (1, 'INPUT_VERIFICATION_FAILED'), kw)
            self.assertFalse(rep.ExportLedger(self.t / 'p2' / rep.EXPORT_LEDGER_DIR).authorization_used(sha256(auth)))
        self.assertFalse(list((self.t / 'p2' / 'runs').glob(f'{rep.MODE}_*')))

    def test_failure_after_marking_leaves_invalid_run_and_consumed_authorization(self):
        run, sha = self.make_eval_run()
        auth = self.make_auth(sha)
        with mock.patch.object(rep, 'render_figures', side_effect=RuntimeError('disk')):
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['reason']), (1, 'RUN_FAILED'))
        out_run = next((self.t / 'p2' / 'runs').glob(f'{rep.MODE}_*'))
        self.assertTrue((out_run / 'RUN_INVALID.json').exists())
        self.assertFalse((out_run / 'RUN_VALID.json').exists() or (out_run / rep.OUT_SUBDIR).exists())
        self.assertTrue(rep.ExportLedger(self.t / 'p2' / rep.EXPORT_LEDGER_DIR).authorization_used(sha256(auth)))

    def test_lock_held_and_damaged_ledger(self):
        run, sha = self.make_eval_run()
        led_dir = self.t / 'p2' / rep.EXPORT_LEDGER_DIR
        led_dir.mkdir(parents=True)
        (led_dir / rep.EXPORT_LOCK_NAME).write_text('{}', encoding='utf-8')
        rc, c = self.run_cli(self.export_args(self.make_auth(sha), run))
        self.assertEqual((rc, c['reason']), (1, 'RUN_LOCK_HELD'))
        (led_dir / rep.EXPORT_LOCK_NAME).unlink()
        (led_dir / rep.EXPORT_LEDGER_NAME).write_text('{"type": "AUTHORIZATION_USED"', encoding='utf-8')
        rc, c = self.run_cli(self.export_args(self.make_auth(sha, 'b.json'), run))
        self.assertEqual((rc, c['reason']), (1, 'EXPORT_LEDGER_REVIEW_REQUIRED'))

    def test_console_validator(self):
        self.assertFalse(rep.validate_console({'status': 'VALID', 'mpd': 0.5}))
        self.assertFalse(rep.validate_console({'status': 'FAILED', 'reason': 'free text 123'}))
        self.assertFalse(rep.validate_console({'status': 'VALID', 'participant_rows_printed': 1}))
        self.assertTrue(rep.validate_console({'status': 'FAILED', 'reason': 'RUN_FAILED'}))

    def test_invalid_arguments(self):
        rc, c = self.run_cli(['export', '--mode', rep.MODE])
        self.assertEqual((rc, c), (2, {'reason': 'INVALID_ARGUMENTS', 'status': 'REFUSED'}))


# ---------------------------------------------------------------- authorization-input binding
class TestInputBinding(CLIBase):
    """The evaluate record and metrics used for the candidates come from one verified read bound to the
    authorization; the single-use hash is computed from the validated authorization bytes. On any input
    inconsistency nothing is built and the authorization is not consumed; the refusal reason is asserted."""

    def ledger(self):
        return rep.ExportLedger(self.t / 'p2' / rep.EXPORT_LEDGER_DIR)

    def no_export_runs(self):
        return not list((self.t / 'p2' / 'runs').glob(f'{rep.MODE}_*'))

    def test_bundle_hash_and_content_from_same_bytes(self):
        run, sha = self.make_eval_run()
        b = rep.read_evaluate_bundle(run, N_BOOT)
        self.assertEqual(b.run_valid_sha256, sha)
        self.assertEqual(b.metrics, json.loads((run / pe.METRICS_FILE).read_text(encoding='utf-8')))
        self.assertEqual(b.boot, self.b)

    def test_each_input_read_exactly_once_during_export(self):
        run, sha = self.make_eval_run()
        auth = self.make_auth(sha)
        reads = []
        real_bytes, real_text, real_sha = Path.read_bytes, Path.read_text, rep.sha256

        def rb(path, *a, **k):
            reads.append(('bytes', Path(path).resolve()))
            return real_bytes(path, *a, **k)

        def rt(path, *a, **k):
            reads.append(('text', Path(path).resolve()))
            return real_text(path, *a, **k)

        def hs(path, *a, **k):
            reads.append(('sha256', Path(path).resolve()))
            return real_sha(path, *a, **k)

        with mock.patch.object(Path, 'read_bytes', rb), mock.patch.object(Path, 'read_text', rt), \
                mock.patch.object(rep, 'sha256', hs):
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual(rc, 0, c)
        watched = {run.resolve() / f for f in ('RUN_VALID.json', pe.METRICS_FILE, pe.BOOT_FILE)} | {auth.resolve()}
        got = sorted((k, p.name) for k, p in reads if p in watched)
        self.assertEqual(got, sorted([('bytes', 'RUN_VALID.json'), ('bytes', pe.METRICS_FILE),
                                      ('bytes', pe.BOOT_FILE), ('bytes', auth.name)]))

    def test_disk_change_after_verified_read_cannot_change_candidates(self):
        """After the bound read, the run folder is replaced in place by a different fully valid run (consistent new
        hashes). The export still uses only the verified copy bound to the authorization."""
        run, sha = self.make_eval_run()
        auth = self.make_auth(sha)
        changed = copy.deepcopy(self.m)
        changed['pairs']['E1_Poisson']['mpd'] += 0.5
        real = rep.read_evaluate_bundle

        def read_then_swap(*a, **k):
            b = real(*a, **k)
            (run / pe.METRICS_FILE).write_text(json.dumps(changed, indent=1, sort_keys=True), encoding='utf-8')
            rv = json.loads((run / 'RUN_VALID.json').read_text(encoding='utf-8'))
            rv['files'][pe.METRICS_FILE] = sha256(run / pe.METRICS_FILE)
            (run / 'RUN_VALID.json').write_text(json.dumps(rv, indent=1, sort_keys=True), encoding='utf-8')
            return b

        with mock.patch.object(rep, 'read_evaluate_bundle', side_effect=read_then_swap):
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual(rc, 0, c)
        self.assertNotEqual(sha256(run / 'RUN_VALID.json'), sha)              # the folder really changed
        out_run = next((self.t / 'p2' / 'runs').glob(f'{rep.MODE}_*'))
        rec, _ = p2_qc.verify_valid_run(out_run, rep.MODE)
        self.assertEqual(rec['inputs']['evaluate_run_valid_sha256'], sha)
        s = rep.build_share_candidates(self.m, self.b, self.n)
        self.assertEqual((out_run / rep.OUT_SUBDIR / 'learner_mpd.csv').read_text(encoding='utf-8'),
                         rep.csv_text('learner_mpd', s['tables']['learner_mpd']))

    def test_output_changed_after_finalize_refused_before_build_not_consumed(self):
        run, sha = self.make_eval_run()
        p = run / pe.METRICS_FILE
        p.write_text(p.read_text(encoding='utf-8') + ' ', encoding='utf-8')
        self.assertCode('INPUT_HASH', rep.read_evaluate_bundle, run, N_BOOT)
        auth = self.make_auth(sha)
        with mock.patch.object(rep, 'build_share_candidates', wraps=rep.build_share_candidates) as spy:
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['status'], c['reason']), (1, 'FAILED', 'INPUT_VERIFICATION_FAILED'))
        self.assertEqual(spy.call_count, 0)
        self.assertFalse(self.ledger().authorization_used(sha256(auth)))
        self.assertTrue(self.no_export_runs())

    def test_unbound_run_refused_before_build_not_consumed(self):
        run, sha = self.make_eval_run()
        other, other_sha = self.make_eval_run(metrics=dict(self.m, note='another valid evaluate run'))
        auth = self.make_auth(other_sha)                                  # bound to a different valid run
        with mock.patch.object(rep, 'build_share_candidates', wraps=rep.build_share_candidates) as spy:
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['status'], c['reason']), (2, 'REFUSED', 'AUTHORIZATION_REFUSED'))
        self.assertEqual(spy.call_count, 0)
        self.assertFalse(self.ledger().authorization_used(sha256(auth)))
        self.assertTrue(self.no_export_runs())
        bundle = rep.read_evaluate_bundle(run, N_BOOT)                     # run_export guards the binding itself
        led = self.ledger()
        with self.assertRaises(guard.GuardError) as cm:
            rep.run_export(bundle, other_sha, self.t / 'p2', led, sha256(auth), 'r', 'm', expected_n=self.n)
        self.assertEqual(cm.exception.category, 'AUTHORIZATION_REFUSED')
        self.assertTrue(self.no_export_runs())

    def test_input_reason_codes(self):
        run, sha = self.make_eval_run()
        (run / 'RUN_INVALID.json').write_text('{}', encoding='utf-8')
        self.assertCode('INPUT_RUN', rep.read_evaluate_bundle, run, N_BOOT)
        run2, _ = self.make_eval_run(inputs={'model_files_sha256': {}, 'model_lock_sha256': 'x',
                                             'eval_revision_sha256': None})
        self.assertCode('INPUT_CODE', rep.read_evaluate_bundle, run2, N_BOOT)
        run3, _ = self.make_eval_run(boot=dict(self.b, seed=1))
        self.assertCode('INPUT_BOOT', rep.read_evaluate_bundle, run3, N_BOOT)
        run4, _ = self.make_eval_run(metrics=dict(self.m, note='x'))
        (run4 / pe.BOOT_FILE).unlink()
        self.assertCode('INPUT_HASH', rep.read_evaluate_bundle, run4, N_BOOT)

    def test_single_use_hash_is_of_the_validated_bytes(self):
        run, sha = self.make_eval_run()
        auth = self.make_auth(sha)
        original = auth.read_bytes()
        real = rep.validate_report_authorization
        seen = {}

        def validate_then_rewrite(path, *a, **k):
            a_, h = real(path, *a, **k)
            seen['h'] = h
            Path(path).write_text(json.dumps(dict(a_, date='2020-01-01')), encoding='utf-8')
            return a_, h

        with mock.patch.object(rep, 'validate_report_authorization', side_effect=validate_then_rewrite):
            rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual(rc, 0, c)
        self.assertEqual(seen['h'], hashlib.sha256(original).hexdigest())
        self.assertNotEqual(sha256(auth), seen['h'])                       # file changed after validation
        self.assertTrue(self.ledger().authorization_used(seen['h']))
        self.assertFalse(self.ledger().authorization_used(sha256(auth)))
        auth.write_bytes(original)                                         # the validated bytes again
        rc, c = self.run_cli(self.export_args(auth, run))
        self.assertEqual((rc, c['reason']), (2, 'AUTHORIZATION_ALREADY_USED'))


# ---------------------------------------------------------------- isolation and derivation evidence
class TestIsolationAndEvidence(Base):
    def test_no_dev_data_or_model_ledger_access_in_source(self):
        src = Path(rep.__file__).read_text(encoding='utf-8')
        for s in ('DevDataAccess', 'p2_isolation', 'BudgetLedger(', 'pm.LEDGER_DIR', 'read_csv'):
            self.assertFalse(s in src, s)

    def test_b02_mpd_with_d2_reveals_null(self):
        p = self.m['pairs']['E3_Poisson']
        self.assertAlmostEqual(p['mpd'] / (1 - p['d2']), p['null_mpd'], places=9)
        c = self.m['contrasts']['E3_Poisson_vs_E2_Poisson']
        self.assertAlmostEqual(c['delta_mpd'] / c['delta_d2'], p['null_mpd'], places=9)

    def test_b01_bins_give_target_mean(self):
        ybar = float(np.mean(self.y))
        checked = 0
        for m in rep.LEARNERS:
            bins = self.m['calibration_plot_bins'][m]['bins']
            self.assertAlmostEqual(sum(b['n'] * b['observed_mean'] for b in bins) / self.n, ybar, places=9)
            if len(bins) == 4 and max(b['n'] for b in bins) - min(b['n'] for b in bins) <= 2:
                self.assertLess(abs(np.mean([b['observed_mean'] for b in bins]) - ybar), 0.1)
                checked += 1
        self.assertGreater(checked, 0)                                   # the approximate case was exercised


if __name__ == '__main__':
    unittest.main()
