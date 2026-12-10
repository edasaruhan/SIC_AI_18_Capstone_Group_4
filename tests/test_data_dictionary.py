"""Data dictionary builder tests. Synthetic metadata only; no project data, no SAV."""
import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_data_dictionary as bd
from metadata_inventory import FIELDS

SECRET = 'SYNTHETIC-LABEL-SECRET'
GB = {str(float(i)): f'{SECRET} scale point {i}' for i in range(1, 8)}
GB['1.0'], GB['7.0'] = 'Does not apply to me at all', 'Applies totally to me'

VARS = [
    ('SAMPLE', {'1.0': 'Sample 1', '2.0': 'Sample 2'}),
    ('REGION', {str(float(i)): n for i, n in enumerate(['North', 'Center', 'Lisbon', 'Alentejo', 'Algarve', 'Azores', 'Madeira'], 1)}),
    ('GM_3a_off', {'1.0': 'No occasion', '2.0': '1 - 4 occasions'}),
    ('GM_4a.1_off', {'1.0': 'Never'}),
    ('TXT_GM_4a.98_off', {}),
    ('SD_8', {'1.0': 'More than enough', '2.0': 'Just enough', '3.0': 'Less than enough',
              '4.0': 'Much less than enough', '7.0': 'Refuses to answer', '9.0': 'Does not know'}),
    ('SD_5a', {'1.0': f'{SECRET} a', '2.0': f'{SECRET} b'}),
    ('SD_5b', {'1.0': 'Far below average', '3.0': 'Average'}),
    ('XYZ_UNKNOWN', {}),
    ('OG_5.1A', {'1.0': 'Never', '2.0': 'One or two times', '3.0': 'Occasionally', '4.0': 'Frequently'}),
    ('GB_A1.2', GB),
    ('GB_A1.3', GB),
    ('SD_2_NÚM', {}),
]
DRAFT = [
    ('SAMPLE', '', 'FILTER_ONLY'), ('REGION; NUTS II', 'E1', 'CANDIDATE'), ('GM_3a_off', 'E2', 'CANDIDATE'),
    ('GM_4a.*_off', 'E2', 'CANDIDATE'), ('TXT_*', 'none', 'EXCLUDE_LOCKED'), ('SD_8', 'E1', 'CANDIDATE'),
    ('SD_5a', 'E1', 'CANDIDATE'), ('SD_5b', 'E1', 'CANDIDATE'), ('OG_5.1A', 'target', 'TARGET_ONLY'),
    ('GB_A1.2', 'none', 'EXCLUDE_LOCKED'), ('GB_A1.3', 'E3', 'CANDIDATE'), ('SD_2_NÚM', 'E1', 'CANDIDATE'),
    ('GM_4b', 'none', 'PENDING'),
]
Q = [
    ('SUBSAMPLE_DESIGN', '', ''), ('QUOTA_REGION', '1|2|3|4|5|6|7', '1=North|2=Center|3=Lisbon|4=Alentejo|5=Algarve|6=Azores|7=Madeira'),
    ('NUTS_II', '1|2|3|4|5', '1=North|2=Center|3=Lisbon Metropolitan Area|4=Alentejo|5=Algarve'),
    ('GM_3a', '1|2', '1=No occasions|2=1 to 4 occasions'), ('GM_4a.1', '1', '1=Never'), ('GM_4a.98_TXT', '', ''),
    ('SD_8', '1|2|3|4|5', '1=Much less than enough|2=Less than enough|3=Just enough|4=More than enough|5=Much more than enough'),
    ('SD_5a', '', ''), ('SD_5b', '1|2|3|4|5', '1=Well below average|2=Below average|3=Average|4=Above average|5=Well above average'),
    ('OG_5.1A', '1|2|3|4', '1=Never|2=One or two times|3=Occasionally|4=Frequently'),
    ('GB_A1.2', '1|2|3|4|5|6|7', '1=Does not apply to me at all|7=Applies totally to me'),
    ('GB_A1.3', '1|2|3|4|5|6|7', '1=Does not apply to me at all|7=Applies totally to me'),
    ('SD_2', '', ''),
]


def write_inputs(d, vars_=VARS, draft=DRAFT, q=Q):
    d = Path(d)
    with open(d / 'inv.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for name, vl in vars_:
            w.writerow({'variable': name, 'sav_label': f'{SECRET} label for {name}', 'sav_type': 'double',
                        'sav_format': 'F9.0', 'sav_value_labels': json.dumps(vl), 'sav_missing_ranges': '[]',
                        'status': 'PENDING_REVIEW'})
    with open(d / 'draft.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['question_or_variable_pattern', 'questionnaire_page', 'meaning', 'valid_codes_draft',
                    'special_codes_draft', 'routing_draft', 'candidate_block', 'decision_status', 'review_note'])
        for pat, block, dec in draft:
            w.writerow([pat, '', '', '', '', '', block, dec, 'note'])
    with open(d / 'q.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['q_item_id', 'page', 'section', 'q_text', 'q_codes', 'q_option_texts', 'q_special_codes', 'q_routing', 'q_note'])
        for qid, codes, opts in q:
            w.writerow([qid, '1', 's', f'question text {qid}', codes, opts, '', 'all', ''])
    return d


def read_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = write_inputs(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_build(self, **kw):
        args = dict(inventory_path=self.d / 'inv.csv', draft_path=self.d / 'draft.csv', qsource_path=self.d / 'q.csv',
                    expected_sha=sha(self.d / 'inv.csv'), expected_vars=len(VARS),
                    out_dict=self.d / 'dict.csv', out_issues=self.d / 'issues.csv')
        args.update(kw)
        return bd.build(**args)

    def rows(self):
        return {r['variable']: r for r in read_rows(self.d / 'dict.csv')}

    def test_every_variable_exactly_once_and_inventory_unchanged(self):
        before = sha(self.d / 'inv.csv')
        rep = self.run_build()
        names = [r['variable'] for r in read_rows(self.d / 'dict.csv')]
        self.assertEqual(sorted(names), sorted(n for n, _ in VARS))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(rep['variables'], len(VARS))
        self.assertEqual(sha(self.d / 'inv.csv'), before)
        self.assertEqual(rep['participant_rows_read'], 0)

    def test_first_19_fields_preserved_and_sav_values_identical(self):
        self.run_build()
        with open(self.d / 'dict.csv', encoding='utf-8-sig') as f:
            header = next(csv.reader(f))
        self.assertEqual(header[:19], FIELDS)
        inv = {r['variable']: r for r in read_rows(self.d / 'inv.csv')}
        for name, row in self.rows().items():
            for k in FIELDS:
                if k.startswith('sav_'):
                    self.assertEqual(row[k], inv[name][k])
        self.assertIn('SD_2_NÚM', self.rows())  # Unicode name preserved

    def test_unknown_variable_is_unmatched_not_guessed(self):
        self.run_build()
        r = self.rows()['XYZ_UNKNOWN']
        self.assertEqual((r['mapping_status'], r['q_item_id'], r['status']), ('UNMATCHED', '', 'UNMATCHED_REVIEW'))

    def test_alias_resolved_only_by_full_label_match(self):
        self.run_build()
        self.assertEqual(self.rows()['REGION']['q_item_id'], 'QUOTA_REGION')
        self.tmp.cleanup()
        self.tmp = tempfile.TemporaryDirectory()
        vars_ = [(n, ({'1.0': 'Somewhere'} if n == 'REGION' else vl)) for n, vl in VARS]
        self.d = write_inputs(self.tmp.name, vars_=vars_)
        self.run_build()
        r = self.rows()['REGION']
        self.assertEqual((r['mapping_status'], r['q_item_id']), ('AMBIGUOUS', ''))

    def test_reversed_codes_reported_and_fuzzy_label_not_guessed(self):
        self.run_build()
        rows = self.rows()
        self.assertTrue(rows['SD_8']['label_option_check'].startswith('MISMATCH'))
        self.assertIn('recoded=1->4,2->3,3->2,4->1', rows['SD_8']['label_option_check'])
        self.assertIn('not_printed=7,9', rows['SD_8']['label_option_check'])
        self.assertIn('unresolved=1', rows['SD_5b']['label_option_check'])  # "Far below" vs "Well below"/"Below"

    def test_endpoint_only_scale_not_reported_as_recoded(self):
        self.run_build()
        lo = self.rows()['GB_A1.3']['label_option_check']
        self.assertTrue(lo.startswith('ALL_MATCH'), lo)
        self.assertIn('code_only=2,3,4,5,6', lo)

    def test_mode_suffix_txt_and_family_expansion(self):
        self.run_build()
        rows = self.rows()
        self.assertEqual(rows['GM_4a.1_off']['q_item_id'], 'GM_4a.1')
        self.assertEqual(rows['GM_4a.1_off']['draft_pattern'], 'GM_4a.*_off')
        self.assertEqual(rows['TXT_GM_4a.98_off']['q_item_id'], 'GM_4a.98_TXT')
        self.assertEqual(rows['GM_3a_off']['mapping_rule'], 'MODE_SUFFIX')

    def test_audit_ambiguity_and_locked_roles(self):
        rep = self.run_build()
        rows = self.rows()
        self.assertEqual(rows['SD_5a']['mapping_status'], 'AMBIGUOUS')
        self.assertEqual(rows['GB_A1.2']['locked_role'], 'EXCLUDE_LOCKED')
        self.assertEqual(rows['GB_A1.2']['status'], 'LOCKED_PROTOCOL')
        self.assertEqual(rows['OG_5.1A']['locked_role'], 'TARGET_ONLY')
        self.assertEqual(rows['SAMPLE']['locked_role'], 'FILTER_ONLY')
        self.assertEqual(rows['GB_A1.3']['locked_role'], '')
        self.assertIn('GM_4b', rep['draft_tokens_without_sav_variable'])

    def test_draft_conflicting_with_locked_role_stops(self):
        self.tmp.cleanup()
        self.tmp = tempfile.TemporaryDirectory()
        draft = [(p, b, ('CANDIDATE' if p == 'GB_A1.2' else d)) for p, b, d in DRAFT]
        self.d = write_inputs(self.tmp.name, draft=draft)
        with self.assertRaises(bd.DictionaryError):
            self.run_build()
        self.assertFalse((self.d / 'dict.csv').exists())

    def test_no_allowlist_or_inclusion_decision(self):
        self.run_build()
        for r in self.rows().values():
            self.assertEqual(r['allowlist_status'], 'NOT_CREATED')
            self.assertNotIn(r['decision'], ('INCLUDE', 'INCLUDED', 'APPROVED', 'FINAL'))

    def test_hash_mismatch_stops_before_writing(self):
        with self.assertRaises(bd.DictionaryError):
            self.run_build(expected_sha='0' * 64)
        self.assertFalse((self.d / 'dict.csv').exists())

    def test_existing_output_not_overwritten(self):
        (self.d / 'dict.csv').write_text('keep', encoding='utf-8')
        with self.assertRaises(bd.DictionaryError):
            self.run_build()
        self.assertEqual((self.d / 'dict.csv').read_text(encoding='utf-8'), 'keep')

    def test_wrong_variable_count_or_duplicate_stops(self):
        with self.assertRaises(bd.DictionaryError):
            self.run_build(expected_vars=len(VARS) + 1)
        self.tmp.cleanup()
        self.tmp = tempfile.TemporaryDirectory()
        self.d = write_inputs(self.tmp.name, vars_=VARS[:-1] + [VARS[0]])
        with self.assertRaises(bd.DictionaryError):
            self.run_build()

    def test_summary_output_contains_no_label_text(self):
        rep = self.run_build()
        self.assertNotIn(SECRET, json.dumps(rep))

    def test_main_prints_fixed_failure_without_labels(self):
        buf = io.StringIO()
        orig = bd.build
        bd.build = lambda: (_ for _ in ()).throw(bd.DictionaryError('Metadata inventory hash mismatch; stop.'))
        try:
            with contextlib.redirect_stdout(buf):
                code = bd.main(['--confirm-metadata-only'])
        finally:
            bd.build = orig
        self.assertEqual(code, 1)
        self.assertIn('FAILED', buf.getvalue())
        self.assertNotIn(SECRET, buf.getvalue())


if __name__ == '__main__':
    unittest.main()
