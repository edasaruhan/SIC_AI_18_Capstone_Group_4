import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from preflight import verify_archive, sha256, environment
from metadata_inventory import build_rows

class TestP0(unittest.TestCase):
    def test_environment(self):
        self.assertIn('python', environment())
    def test_archive_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'synthetic.zip'
            b = b'synthetic bytes, not participant data'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('test.sav',b)
            e = dict(zip_sha256=sha256(p),sav_sha256=hashlib.sha256(b).hexdigest(),sav_name='test.sav',sav_bytes=len(b))
            self.assertTrue(verify_archive(p,e)['archive_unchanged'])
            with self.assertRaises(ValueError):
                verify_archive(p,{**e,'zip_sha256':'bad'})
            with self.assertRaises(ValueError):
                verify_archive(p,{**e,'sav_sha256':'bad'})
            with self.assertRaises(ValueError):
                verify_archive(p,{**e,'sav_bytes':1})
    def test_metadata_schema(self):
        names=[f'v{i}' for i in range(181)]
        meta=SimpleNamespace(column_names=names,number_rows=1993,column_names_to_labels={'v0':'synthetic'})
        rows=list(build_rows(meta))
        self.assertEqual(len(rows),181)
        self.assertEqual(rows[0]['sav_label'],'synthetic')
        self.assertTrue(all(r['status']=='PENDING_REVIEW' for r in rows))
        with self.assertRaises(ValueError):
            list(build_rows(SimpleNamespace(column_names=names[:-1],number_rows=1993)))
        with self.assertRaises(ValueError):
            list(build_rows(SimpleNamespace(column_names=names,number_rows=1)))

if __name__ == '__main__':
    unittest.main()
