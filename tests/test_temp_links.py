"""Hardening: stale-temp cleanup must never follow links/junctions or touch active runs.
Synthetic files only."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import metadata_inventory as mi

OLD = 1_000_000_000  # epoch seconds, far older than the 24 h threshold


def make_temp_dir(root, name, old=True, extra=None):
    d = root / (mi.TEMP_PREFIX + name)
    d.mkdir()
    (d / mi.MARKER).write_bytes(b'')
    (d / 'source.sav').write_bytes(b'synthetic leftover')
    if old:
        os.utime(d / mi.MARKER, (OLD, OLD))
    for fname, data in (extra or {}).items():
        (d / fname).write_bytes(data)
    return d


def create_junction(link, target):
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, AttributeError, OSError):
        return False


def create_symlink(link, target, is_dir=True):
    try:
        os.symlink(target, link, target_is_directory=is_dir)
        return True
    except (OSError, NotImplementedError):
        return False


class TestTempLinkSafety(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / 'tmproot'
        self.root.mkdir()
        self.precious = base / 'precious'
        self.precious.mkdir()
        (self.precious / mi.MARKER).write_bytes(b'')
        (self.precious / 'keep.txt').write_bytes(b'must survive')
        os.utime(self.precious / mi.MARKER, (OLD, OLD))

    def tearDown(self):
        # remove links first so cleanup never descends through them
        for p in list(self.root.iterdir()) + [q for d in self.root.iterdir() if d.is_dir() and not mi._is_link_like(d)
                                                for q in d.iterdir()]:
            try:
                if mi._is_link_like(p):
                    os.rmdir(p) if p.is_dir() else os.unlink(p)
            except OSError:
                pass
        self._tmp.cleanup()

    def assert_precious_intact(self):
        self.assertTrue((self.precious / 'keep.txt').is_file())
        self.assertEqual((self.precious / 'keep.txt').read_bytes(), b'must survive')

    def test_junction_with_prefix_stops(self):
        link = self.root / (mi.TEMP_PREFIX + 'junction')
        if not create_junction(link, self.precious):
            self.skipTest('junction creation not available')
        self.assertTrue(mi._is_link_like(link))
        with self.assertRaises(mi.InventoryError):
            mi.remove_stale_temp(self.root)
        self.assert_precious_intact()

    def test_junction_inside_temp_dir_stops(self):
        d = make_temp_dir(self.root, 'withjunction')
        if not create_junction(d / 'inner', self.precious):
            self.skipTest('junction creation not available')
        with self.assertRaises(mi.InventoryError):
            mi.remove_stale_temp(self.root)
        self.assert_precious_intact()
        self.assertTrue(d.exists())  # nothing deleted

    def test_symlink_with_prefix_stops(self):
        link = self.root / (mi.TEMP_PREFIX + 'symlink')
        if not create_symlink(link, self.precious):
            self.skipTest('symlink creation not permitted on this system')
        with self.assertRaises(mi.InventoryError):
            mi.remove_stale_temp(self.root)
        self.assert_precious_intact()

    def test_symlinked_marker_is_ignored(self):
        d = self.root / (mi.TEMP_PREFIX + 'linkedmarker')
        d.mkdir()
        if not create_symlink(d / mi.MARKER, self.precious / mi.MARKER, is_dir=False):
            self.skipTest('symlink creation not permitted on this system')
        self.assertEqual(mi.remove_stale_temp(self.root), {'removed': 0, 'skipped_recent': 0})
        self.assertTrue(d.exists())
        self.assert_precious_intact()

    def test_recent_dir_of_active_run_is_skipped(self):
        d = make_temp_dir(self.root, 'active', old=False)
        self.assertEqual(mi.remove_stale_temp(self.root), {'removed': 0, 'skipped_recent': 1})
        self.assertTrue((d / 'source.sav').exists())

    def test_unexpected_file_stops_without_deleting(self):
        d = make_temp_dir(self.root, 'odd', extra={'other.txt': b'x'})
        with self.assertRaises(mi.InventoryError):
            mi.remove_stale_temp(self.root)
        self.assertTrue((d / 'source.sav').exists())
        self.assertTrue((d / 'other.txt').exists())

    def test_subdirectory_stops_without_deleting(self):
        d = make_temp_dir(self.root, 'subdir')
        (d / 'nested').mkdir()
        with self.assertRaises(mi.InventoryError):
            mi.remove_stale_temp(self.root)
        self.assertTrue(d.exists())

    def test_old_clean_dir_is_removed(self):
        d = make_temp_dir(self.root, 'old')
        self.assertEqual(mi.remove_stale_temp(self.root), {'removed': 1, 'skipped_recent': 0})
        self.assertFalse(d.exists())

    def test_regular_file_with_prefix_is_ignored(self):
        f = self.root / (mi.TEMP_PREFIX + 'file')
        f.write_bytes(b'not a dir')
        self.assertEqual(mi.remove_stale_temp(self.root), {'removed': 0, 'skipped_recent': 0})
        self.assertTrue(f.exists())


if __name__ == '__main__':
    unittest.main()
