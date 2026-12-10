"""Safety tests. Synthetic bytes and fake metadata only; no project data."""
import contextlib
import csv
import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import preflight
from preflight import IntegrityError, sha256, verify_archive
import metadata_inventory as mi

SAV_NAME = 'test.sav'
PAYLOAD = b'synthetic bytes, not participant data'


def make_zip(path, members):
    with zipfile.ZipFile(path, 'w') as z:
        for name, data in members:
            z.writestr(name, data)
    return path


def expected_for(zip_path, payload=PAYLOAD, columns=3, rows=10):
    return dict(zip_sha256=sha256(zip_path), sav_sha256=hashlib.sha256(payload).hexdigest(),
                sav_name=SAV_NAME, sav_bytes=len(payload), columns=columns, rows=rows)


def fake_meta(columns=3, rows=10):
    names = [f'v{i}' for i in range(columns)]
    return SimpleNamespace(column_names=names, number_rows=rows,
                           column_names_to_labels={n: f'label {n}' for n in names})


class FakeReader:
    """Stands in for pyreadstat.read_sav; records the call and checks the temp copy exists."""
    def __init__(self, n_rows=0, meta=None, fail=False):
        self.n_rows, self.meta, self.fail, self.calls = n_rows, meta or fake_meta(), fail, []

    def __call__(self, path, **kwargs):
        self.calls.append((path, kwargs))
        assert Path(path).is_file()
        if self.fail:
            raise OSError(f'reader failed on {path}')
        return [object()] * self.n_rows, self.meta


def temp_leftovers(root):
    return list(Path(root).glob(mi.TEMP_PREFIX + '*'))


class TestVerifyArchive(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_member(self):
        p = make_zip(self.tmp / 'a.zip', [('other.sav', PAYLOAD)])
        with self.assertRaises(IntegrityError):
            verify_archive(p, expected_for(p))

    def test_duplicate_member(self):
        p = make_zip(self.tmp / 'a.zip', [('a/' + SAV_NAME, PAYLOAD), ('b/' + SAV_NAME, PAYLOAD)])
        with self.assertRaises(IntegrityError):
            verify_archive(p, expected_for(p))

    def test_bad_zip(self):
        p = self.tmp / 'not_a_zip.zip'
        p.write_bytes(b'this is not a zip archive')
        with self.assertRaises(zipfile.BadZipFile):
            verify_archive(p, {**expected_for(make_zip(self.tmp / 'ok.zip', [(SAV_NAME, PAYLOAD)])),
                               'zip_sha256': sha256(p)})

    def test_integrity_error_is_value_error(self):
        self.assertTrue(issubclass(IntegrityError, ValueError))


class TestNoPathLeak(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def capture(self, fn, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = fn(argv)
        return code, out.getvalue()

    def assert_no_path(self, text):
        for fragment in (str(self.tmp), self.tmp.name, str(Path.home())):
            self.assertNotIn(fragment, text)

    def test_preflight_missing_archive(self):
        code, text = self.capture(preflight.main, ['--archive', str(self.tmp / 'missing.zip')])
        self.assertEqual(code, 1)
        self.assertIn('FileNotFoundError', text)
        self.assert_no_path(text)

    def test_preflight_hash_mismatch(self):
        p = make_zip(self.tmp / 'a.zip', [(SAV_NAME, PAYLOAD)])
        code, text = self.capture(preflight.main, ['--archive', str(p)])
        self.assertEqual(code, 1)
        self.assertIn('ZIP SHA-256 mismatch', text)
        self.assert_no_path(text)

    def test_preflight_bad_zip_reason(self):
        self.assertEqual(preflight.safe_reason(zipfile.BadZipFile(str(self.tmp))), 'BadZipFile')

    def test_inventory_main_missing_archive(self):
        code, text = self.capture(mi.main, ['--archive', str(self.tmp / 'missing.zip'), '--confirm-metadata-only'])
        self.assertEqual(code, 1)
        self.assertIn('FAILED', text)
        self.assert_no_path(text)


class TestMetadataInventory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.tmp_root = self.tmp / 'tmproot'
        self.tmp_root.mkdir()
        self.out = self.tmp / 'private'
        self.zip = make_zip(self.tmp / 'a.zip', [(SAV_NAME, PAYLOAD)])
        self.exp = expected_for(self.zip)

    def tearDown(self):
        self._tmp.cleanup()

    def run_inv(self, reader):
        return mi.run(self.zip, self.out, self.exp, reader=reader, tmp_root=self.tmp_root)

    def test_success_metadata_only_and_cleanup(self):
        reader = FakeReader()
        report = self.run_inv(reader)
        self.assertEqual(report['metadata_variables'], 3)
        self.assertEqual(report['participant_rows_parsed'], 0)
        self.assertEqual(len(reader.calls), 1)
        kwargs = reader.calls[0][1]
        self.assertIs(kwargs['metadataonly'], True)
        self.assertEqual(temp_leftovers(self.tmp_root), [])
        with (self.out / mi.OUTPUT_NAME).open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)  # one row per variable, none per participant
        self.assertEqual([r['variable'] for r in rows], ['v0', 'v1', 'v2'])
        self.assertTrue(all(r['status'] == 'PENDING_REVIEW' for r in rows))

    def test_reader_returning_rows_aborts_without_output(self):
        with self.assertRaises(mi.InventoryError):
            self.run_inv(FakeReader(n_rows=5))
        self.assertFalse((self.out / mi.OUTPUT_NAME).exists())
        self.assertEqual(temp_leftovers(self.tmp_root), [])

    def test_reader_error_cleans_temp(self):
        with self.assertRaises(OSError):
            self.run_inv(FakeReader(fail=True))
        self.assertFalse((self.out / mi.OUTPUT_NAME).exists())
        self.assertEqual(temp_leftovers(self.tmp_root), [])

    def test_existing_output_not_overwritten(self):
        self.out.mkdir()
        target = self.out / mi.OUTPUT_NAME
        target.write_text('reviewed work', encoding='utf-8')
        reader = FakeReader()
        with self.assertRaises(mi.InventoryError):
            self.run_inv(reader)
        self.assertEqual(target.read_text(encoding='utf-8'), 'reviewed work')
        self.assertEqual(reader.calls, [])  # stopped before touching the archive

    def test_wrong_hash_stops_before_reading(self):
        reader = FakeReader()
        with self.assertRaises(IntegrityError):
            mi.run(self.zip, self.out, {**self.exp, 'sav_sha256': 'bad'}, reader=reader, tmp_root=self.tmp_root)
        self.assertEqual(reader.calls, [])
        self.assertEqual(temp_leftovers(self.tmp_root), [])

    def test_schema_mismatch_no_output(self):
        with self.assertRaises(IntegrityError):
            self.run_inv(FakeReader(meta=fake_meta(columns=2)))
        self.assertFalse((self.out / mi.OUTPUT_NAME).exists())

    def test_stale_policy_removes_only_marked_dirs(self):
        marked = self.tmp_root / (mi.TEMP_PREFIX + 'old')
        marked.mkdir()
        (marked / mi.MARKER).write_bytes(b'')
        (marked / 'source.sav').write_bytes(b'synthetic leftover')
        old = 1_000_000_000  # well beyond the 24 h threshold
        import os
        os.utime(marked / mi.MARKER, (old, old))
        unmarked = self.tmp_root / (mi.TEMP_PREFIX + 'foreign')
        unmarked.mkdir()
        self.assertEqual(mi.remove_stale_temp(self.tmp_root)['removed'], 1)
        self.assertFalse(marked.exists())
        self.assertTrue(unmarked.exists())


if __name__ == '__main__':
    unittest.main()
