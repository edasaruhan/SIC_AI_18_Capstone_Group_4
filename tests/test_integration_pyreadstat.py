"""Integration test with the real pyreadstat reader on a fully synthetic SAV file.
No project data: the SAV is generated here from invented values."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
import pyreadstat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from preflight import sha256
import metadata_inventory as mi

SAV_NAME = 'synthetic_survey.sav'


class TestPyreadstatIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        df = pd.DataFrame({
            'ID_SYN': [1.0, 2.0, 3.0, 4.0, 5.0],
            'Q_FREQ': [1.0, 2.0, 7.0, 99.0, 3.0],
            'Q_AMOUNT': [0.0, 12.5, 9999.99, 40.0, 5.0],
            'Q_TEXT': ['a', 'b', 'c', 'd', 'e'],
        })
        sav = self.tmp / SAV_NAME
        pyreadstat.write_sav(
            df, str(sav),
            column_labels=['Synthetic id', 'Synthetic frequency', 'Synthetic amount', 'Synthetic text'],
            variable_value_labels={'Q_FREQ': {1.0: 'Never', 7.0: 'Daily', 99.0: 'No answer'}},
            missing_ranges={'Q_FREQ': [99.0]},
        )
        payload = sav.read_bytes()
        self.zip = self.tmp / 'synthetic.zip'
        with zipfile.ZipFile(self.zip, 'w') as z:
            z.writestr('folder/' + SAV_NAME, payload)
        sav.unlink()  # only the ZIP remains, like the real archive
        self.expected = dict(zip_sha256=sha256(self.zip), sav_sha256=hashlib.sha256(payload).hexdigest(),
                             sav_name=SAV_NAME, sav_bytes=len(payload), columns=4, rows=5)
        self.tmp_root = self.tmp / 'tmproot'
        self.tmp_root.mkdir()
        self.out = self.tmp / 'private'

    def tearDown(self):
        self._tmp.cleanup()

    def test_metadata_only_inventory_with_real_reader(self):
        zip_before = sha256(self.zip)
        report = mi.run(self.zip, self.out, self.expected, reader=None, tmp_root=self.tmp_root)
        self.assertEqual(report, {'metadata_variables': 4, 'participant_rows_parsed': 0,
                                  'status': 'LOCAL_REVIEW_REQUIRED'})
        self.assertEqual(sha256(self.zip), zip_before)
        self.assertEqual(list(self.tmp_root.iterdir()), [])  # temp copy removed
        with (self.out / mi.OUTPUT_NAME).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, mi.FIELDS)
            rows = list(reader)
        self.assertEqual([r['variable'] for r in rows], ['ID_SYN', 'Q_FREQ', 'Q_AMOUNT', 'Q_TEXT'])
        by = {r['variable']: r for r in rows}
        self.assertEqual(by['Q_FREQ']['sav_label'], 'Synthetic frequency')
        self.assertEqual(by['Q_TEXT']['sav_type'], 'string')
        labels = json.loads(by['Q_FREQ']['sav_value_labels'])
        self.assertEqual(labels.get('99.0') or labels.get('99'), 'No answer')
        self.assertNotEqual(json.loads(by['Q_FREQ']['sav_missing_ranges']), [])
        # no data values leak into the inventory: synthetic cell values must not appear
        text = (self.out / mi.OUTPUT_NAME).read_text(encoding='utf-8-sig')
        for value in ('12.5', '40.0', ',b,', ',e,'):
            self.assertNotIn(value, text)

    def test_reader_really_returns_no_rows(self):
        with zipfile.ZipFile(self.zip) as z, tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.sav'
            p.write_bytes(z.read('folder/' + SAV_NAME))
            df, meta = pyreadstat.read_sav(str(p), metadataonly=True, user_missing=True, apply_value_formats=False)
        self.assertEqual(len(df), 0)
        self.assertEqual(meta.number_rows, 5)
        self.assertEqual(len(meta.column_names), 4)

    def test_header_row_mismatch_rejected(self):
        with self.assertRaises(mi.IntegrityError):
            mi.run(self.zip, self.out, {**self.expected, 'rows': 6}, tmp_root=self.tmp_root)
        self.assertFalse((self.out / mi.OUTPUT_NAME).exists())
        self.assertEqual(list(self.tmp_root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
