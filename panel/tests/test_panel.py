"""Panel tests (synthetic only). Run from the panel folder with the panel environment:
    python -m unittest discover -s tests
"""
import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PANEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL))

import make_synthetic_release as msr  # noqa: E402
import release as rl  # noqa: E402

REPORT_SOURCE = PANEL.parent / 'scripts' / 'p2_report.py'


def rewrite(folder, name, transform):
    """Change one file and keep the release list consistent (so only the targeted check can fail)."""
    p = Path(folder) / name
    p.write_bytes(transform(p.read_bytes()))
    m = json.loads((Path(folder) / rl.RELEASE_FILE).read_text(encoding='utf-8'))
    m['files'][name] = rl.sha256_bytes(p.read_bytes())
    (Path(folder) / rl.RELEASE_FILE).write_text(json.dumps(m), encoding='utf-8')


def edit_manifest(folder, **changes):
    p = Path(folder) / rl.RELEASE_FILE
    m = json.loads(p.read_text(encoding='utf-8'))
    m.update(changes)
    p.write_text(json.dumps(m), encoding='utf-8')
    return m


def make_real(folder):
    """Turn the fixture into a 'real-shaped' release: marker removed, approval fields set."""
    for t in rl.TABLES:
        rewrite(folder, f'{t}.csv', lambda b: b.replace(rl.SYNTHETIC_MARKER.encode(), b'MANUAL_REVIEW_APPROVED'))
    edit_manifest(folder, synthetic=False, approved_by='owner', date='2026-12-31')


class ReleaseValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = msr.write_release(Path(self.tmp.name) / 'rel')

    def tearDown(self):
        self.tmp.cleanup()

    def assertRefused(self, code):
        with self.assertRaises(rl.ReleaseError) as cm:
            rl.load_release(self.dir)
        self.assertEqual(cm.exception.code, code)

    def test_synthetic_fixture_loads(self):
        rel = rl.load_release(self.dir)
        self.assertTrue(rel.synthetic)
        self.assertEqual(set(rel.tables), set(rl.TABLES))
        self.assertEqual(set(rel.figures), set(rl.FIGURES))
        self.assertIn('10.17605/OSF.IO/JEK2T', rel.attribution)

    def test_cells_are_kept_as_exported_strings(self):
        rel = rl.load_release(self.dir)
        text = (self.dir / 'learner_mpd.csv').read_text(encoding='utf-8').splitlines()
        first_row = text[len(rel.tables['learner_mpd'].comments) + 1].split(',')
        self.assertEqual(list(rel.tables['learner_mpd'].rows[0]), first_row)
        self.assertEqual(rel.tables['learner_mpd'].rows[0][3], 'N/A')

    def test_missing_folder_and_release_list(self):
        self.dir = self.dir / 'nope'
        self.assertRefused('FOLDER_MISSING')

    def test_release_list_missing(self):
        (self.dir / rl.RELEASE_FILE).unlink()
        self.assertRefused('RELEASE_MISSING')

    def test_release_list_extra_field(self):
        p = self.dir / rl.RELEASE_FILE
        m = json.loads(p.read_text(encoding='utf-8'))
        m['note'] = 'x'
        p.write_text(json.dumps(m), encoding='utf-8')
        self.assertRefused('RELEASE_INVALID')

    def test_hash_mismatch(self):
        p = self.dir / 'spearman.csv'
        p.write_bytes(p.read_bytes() + b'\n')
        self.assertRefused('HASH_MISMATCH')

    def test_unlisted_file_present(self):
        (self.dir / 'extra.csv').write_text('a\n', encoding='utf-8')
        self.assertRefused('FOLDER_MISMATCH')

    def test_listed_file_missing(self):
        (self.dir / 'spearman.csv').unlink()
        self.assertRefused('FOLDER_MISMATCH')

    def test_file_outside_contract(self):
        p = self.dir / 'share_candidate_manifest.json'
        p.write_text('{}', encoding='utf-8')
        m = json.loads((self.dir / rl.RELEASE_FILE).read_text(encoding='utf-8'))
        m['files'][p.name] = rl.sha256_bytes(p.read_bytes())
        (self.dir / rl.RELEASE_FILE).write_text(json.dumps(m), encoding='utf-8')
        self.assertRefused('FILE_NOT_ALLOWED')

    def test_subset_release_is_allowed(self):
        for name in ('calibration_difference.csv', 'hgb_train_vs_oof.csv'):
            (self.dir / name).unlink()
            m = json.loads((self.dir / rl.RELEASE_FILE).read_text(encoding='utf-8'))
            del m['files'][name]
            (self.dir / rl.RELEASE_FILE).write_text(json.dumps(m), encoding='utf-8')
        rel = rl.load_release(self.dir)
        self.assertNotIn('calibration_difference', rel.tables)

    def test_attribution_required(self):
        rewrite(self.dir, 'learner_mpd.csv', lambda b: b.replace(b'10.17605/OSF.IO/JEK2T', b'removed'))
        self.assertRefused('CSV_ATTRIBUTION')

    def test_header_must_match_schema(self):
        rewrite(self.dir, 'learner_mpd.csv', lambda b: b.replace(b',mae,', b',mae_extra,'))
        self.assertRefused('CSV_HEADER')

    def test_new_column_refused(self):
        rewrite(self.dir, 'hgb_train_vs_oof.csv',
                lambda b: b.replace(b'oof_mpd\n', b'oof_mpd,null_mpd\n'))
        self.assertRefused('CSV_HEADER')

    def test_row_order_fixed(self):
        def swap(b):
            lines = b.decode().split('\n')
            i = next(k for k, l in enumerate(lines) if l.startswith('E1,Poisson'))
            lines[i], lines[i + 1] = lines[i + 1], lines[i]
            return '\n'.join(lines).encode()
        rewrite(self.dir, 'learner_mpd.csv', swap)
        self.assertRefused('CSV_ROWS')

    def test_extra_row_refused(self):
        rewrite(self.dir, 'spearman.csv', lambda b: b + b'E5,Poisson,0.100,0.100,0.100,2\n')
        self.assertRefused('CSV_ROWS')

    def test_cell_format(self):
        def bad(b):
            lines = b.decode().split('\n')
            i = next(k for k, l in enumerate(lines) if l.startswith('E2,HGB'))
            cells = lines[i].split(',')
            cells[2] = '0.1e3'
            lines[i] = ','.join(cells)
            return '\n'.join(lines).encode()
        rewrite(self.dir, 'learner_mpd.csv', bad)
        self.assertRefused('CSV_CELL')

    def test_main_contrast_flags_fixed(self):
        rewrite(self.dir, 'contrast_delta_mpd.csv',
                lambda b: b.replace(b'E2_Poisson_vs_E1_Poisson,false', b'E2_Poisson_vs_E1_Poisson,true'))
        self.assertRefused('CSV_CELL')

    def test_figure_must_be_png(self):
        rewrite(self.dir, 'mpd_by_block.png', lambda b: b'GIF89a' + b[6:])
        self.assertRefused('FIGURE_INVALID')

    def test_synthetic_marker_must_match_flag(self):
        edit_manifest(self.dir, synthetic=False, approved_by='owner', date='2026-12-31')
        self.assertRefused('SYNTHETIC_MARKER')

    def test_real_release_needs_approval_fields(self):
        make_real(self.dir)
        rl.load_release(self.dir)
        edit_manifest(self.dir, approved_by='')
        self.assertRefused('RELEASE_NOT_APPROVED')
        edit_manifest(self.dir, approved_by='owner', date='31.12.2026')
        self.assertRefused('RELEASE_NOT_APPROVED')

    def test_real_release_without_marker_loads(self):
        make_real(self.dir)
        rel = rl.load_release(self.dir)
        self.assertFalse(rel.synthetic)
        self.assertEqual(rel.approved_by, 'owner')


class FixtureGenerator(unittest.TestCase):
    def test_refuses_non_fixture_folder(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'something.csv').write_text('keep me\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                msr.write_release(d)
            self.assertEqual((Path(d) / 'something.csv').read_text(encoding='utf-8'), 'keep me\n')

    def test_refuses_real_release_folder(self):
        with tempfile.TemporaryDirectory() as d:
            target = msr.write_release(Path(d) / 'rel')
            make_real(target)
            before = {p.name: p.read_bytes() for p in target.iterdir()}
            with self.assertRaises(SystemExit):
                msr.write_release(target)
            self.assertEqual(before, {p.name: p.read_bytes() for p in target.iterdir()})

    def test_rewrites_own_fixture_deterministically(self):
        with tempfile.TemporaryDirectory() as d:
            target = msr.write_release(Path(d) / 'rel')
            first = (target / rl.RELEASE_FILE).read_bytes()
            msr.write_release(target)
            self.assertEqual(first, (target / rl.RELEASE_FILE).read_bytes())


class SchemaMatchesExport(unittest.TestCase):
    """Column lists, figures and attribution tokens must match scripts/p2_report.py (read as text, not imported)."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(REPORT_SOURCE.read_text(encoding='utf-8'))

    def _assigned(self, name):
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return node.value
        self.fail(f'{name} not found in p2_report.py')

    def test_table_columns_and_kinds(self):
        specs = self._assigned('TABLE_SPECS')
        found = {}
        for k, v in zip(specs.keys, specs.values):
            cols = v.elts[1].elts
            found[k.value] = (tuple(c.elts[0].value for c in cols), tuple(c.elts[1].value for c in cols))
        self.assertEqual(set(found), set(rl.TABLES))
        for name, (cols, kinds) in found.items():
            self.assertEqual(cols, rl.TABLES[name][0], name)
            self.assertEqual(kinds, rl.TABLES[name][1], name)

    def test_figures(self):
        figs = self._assigned('FIGURES')
        self.assertEqual({e.value for e in figs.elts}, set(rl.FIGURES))

    def test_attribution_tokens(self):
        attribution = self._assigned('ATTRIBUTION').value
        for tok in rl.ATTRIBUTION_TOKENS:
            self.assertIn(tok, attribution)


class AppSmoke(unittest.TestCase):
    """Headless run of app.py with Streamlit's test harness (no server, no browser, no network)."""

    def _run(self, folder):
        from streamlit.testing.v1 import AppTest
        old = os.environ.get('YOUTHSHIELD_PANEL_RELEASE')
        os.environ['YOUTHSHIELD_PANEL_RELEASE'] = str(folder)
        try:
            at = AppTest.from_file(str(PANEL / 'app.py'), default_timeout=60)
            at.run()
        finally:
            if old is None:
                os.environ.pop('YOUTHSHIELD_PANEL_RELEASE', None)
            else:
                os.environ['YOUTHSHIELD_PANEL_RELEASE'] = old
        return at

    def test_synthetic_release_renders(self):
        with tempfile.TemporaryDirectory() as d:
            self.release_dir = msr.write_release(Path(d) / 'rel')
            for t in rl.TABLES:                                          # mark the CSV line to show it is not displayed
                rewrite(self.release_dir, f'{t}.csv', lambda b: b.replace(b'# Source data:', b'# CSV attribution line:', 1))
            at = self._run(self.release_dir)
            self._check_synthetic(at)

    def _check_synthetic(self, at):
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)
        text = ' '.join(m.value for m in at.markdown)
        header = next(m.value for m in at.markdown if 'class="ys-head"' in m.value)
        self.assertIn('SYNTHETIC DATA', header)                          # notice is part of the compact header
        # the three tables the reports share (contrasts, Spearman, MAE columns of learner_mpd), written as static HTML
        # tables; the E1-E4 design is a strip, and the synthetic demo leaves out absolute MPD, calibration difference
        # and HGB train vs out-of-fold
        self.assertEqual(len(at.table), 0)
        tables = [m.value for m in at.markdown if 'class="ys-table"' in m.value]
        self.assertEqual(len(tables), 3)
        rel = rl.load_release(self.release_dir)
        for row in rel.tables['contrast_delta_mpd'].rows:               # every cell shown as exported text
            self.assertIn('<td class="ys-l">' + row[0] + '</td>' + ''.join(f'<td>{c}</td>' for c in row[1:]),
                          tables[0])
        self.assertEqual(tables[0].count('class=ys-main'), 2)               # accent mark on the two main rows
        self.assertIn('Research question', text)
        self.assertIn('E4 vs E3 · Poisson (main)', text)                 # reading example on a plotted row
        self.assertIn('separate test set', text)
        for hidden in ('Calibration', 'HGB training versus', 'Content to be written', 'Prevention'):
            self.assertNotIn(hidden, text)
        captions = ' '.join(c.value for c in at.caption)
        self.assertIn('Source data: Farias & Antunes', captions)        # English attribution on the page
        self.assertNotIn('CSV attribution line', text + captions)      # the CSV's own line is validated, not shown
        self.assertEqual(len(at.tabs), 4)
        self.assertEqual(len(at.text_input) + len(at.number_input) + len(at.selectbox) + len(at.multiselect)
                         + len(at.slider) + len(at.radio) + len(at.checkbox), 0)   # no filters or inputs

    def test_broken_release_shows_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            target = msr.write_release(Path(d) / 'rel')
            p = target / 'spearman.csv'
            p.write_bytes(p.read_bytes() + b'\n')
            at = self._run(target)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 1)
        self.assertIn('HASH_MISMATCH', at.error[0].value)
        self.assertEqual(len(at.table), 0)
        self.assertEqual(len(at.tabs), 0)


if __name__ == '__main__':
    unittest.main()
