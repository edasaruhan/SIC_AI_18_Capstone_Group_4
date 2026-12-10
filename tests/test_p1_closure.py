"""P1 closure tests for the changed rules only. Synthetic data only."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_transforms as st
import build_p12_artifacts as bp
from test_semantic_layer import NAN, base_row, frame, sha, synthetic_v01

OFF_ITEMS = [f'GM_4a.{k}_off' for k in st.GM4A_ITEMS['off']]


def statuses(row, sample=1):
    return {r['check_id']: r['status'] for r in st.run_qc(frame([row]), sample)}


class N10SeverityTests(unittest.TestCase):
    def critical_cases(self):
        c = {}
        r = base_row(); r.update({'GM_1a': 2}); c['GM_1x=2 with GM_2/GM_3a answered'] = (r, 'QC-07')
        r = base_row(); r.update({'GM_3a_off': 1, 'GM_3b_off': 4}); c['GM_3a=1 with GM_3b answered'] = (r, 'QC-08')
        r = base_row(); r.update({'GM_3b_off': NAN}); c['GM_3b missing although routed'] = (r, 'QC-08')
        # R1-09: GM_3a=1 / GM_3b=1 with GM_4a answered and routed-all-blank are no longer stops
        r = base_row(); r.update({'GM_1b': 2, 'GM_2_on': NAN, 'GM_3a_on': NAN, 'GM_3b_on': NAN, 'GM_4.1_on': NAN,
                                  'GM_4a.3_on': 2}); c['GM_1x=2 with GM_4a answered'] = (r, 'QC-09')
        r = base_row(); r['GM_4a.5_off'] = 0; c['GM_4a invalid code'] = (r, 'QC-09')
        r = base_row(); r.update({'GM_1b': 2, 'GM_4.1_on': 3}); c['GM_4.1 answered though never in mode'] = (r, 'QC-10')
        r = base_row(); r['F2'] = 2; c['F2 not 1'] = (r, 'QC-04')
        r = base_row(); r[st.AGE] = 18; c['age 18 (youth form)'] = (r, 'QC-05')
        return c

    def test_critical_contradictions_fail_not_warn(self):
        for label, (row, cid) in self.critical_cases().items():
            with self.subTest(label):
                sts = statuses(row)
                self.assertEqual(sts[cid], 'FAIL')
                self.assertEqual(st.QC_SEVERITY[cid], 'ERROR')
                with self.assertRaises(st.QualityControlError):
                    st.apply_transforms(frame([row]), 1)

    def test_warning_cases_do_not_touch_decisions(self):
        cases = {
            'QC-W1': {'GM_2_off': 1},
            'QC-W2': {'GM_2_off': 1, 'GM_3a_off': 3},
            'QC-W3': {'GM_3a_off': 2, 'GM_3b_off': 5},
        }
        ref = st.apply_transforms(frame([base_row()]), 1)
        for cid, upd in cases.items():
            with self.subTest(cid):
                r = base_row(); r.update(upd)
                sts = statuses(r)
                self.assertEqual(sts[cid], 'WARN')
                self.assertNotIn('FAIL', sts.values())
                out = st.apply_transforms(frame([r]), 1)
                # routing-dependent outputs are unchanged: no NOT_ASKED, no structural zero, items as answered
                self.assertEqual(out['GM_4a_off_NOT_ASKED'][0], 0)
                self.assertEqual(list(out[OFF_ITEMS].iloc[0]), list(ref[OFF_ITEMS].iloc[0]))
                for k, v in upd.items():
                    self.assertEqual(out[k][0], v - 1)          # value kept as answered (only the 1-7 -> 0-6 shift)

    def test_severity_table_complete(self):
        ids = [c[0] for c in st.QC_CHECKS]
        self.assertEqual(len(ids), len(set(ids)))
        for cid in ids:
            self.assertEqual(st.QC_SEVERITY[cid], 'WARNING' if cid.startswith('QC-W')
                             else 'RETIRED' if cid == 'QC-15' else 'ERROR')      # R1-15
        for cid in ('QC-W1', 'QC-W2', 'QC-W3', 'QC-W4', 'QC-W5', 'QC-W6', 'critical'):
            self.assertTrue(st.QC_RATIONALE[cid])


class N7SD9Tests(unittest.TestCase):
    def test_qc15_retired(self):
        # R1-15: QC-15 is retired; former reject patterns neither run nor stop the transform
        for upd in ({st.SD9_AUX: 1}, {'SD_9.4': NAN}, {st.SD9_AUX: 3}, {'SD_9.2': 3}):
            with self.subTest(upd):
                r = base_row(); r.update(upd)
                self.assertNotIn('QC-15', statuses(r))
                st.apply_transforms(frame([r]), 1)
        self.assertEqual(st.QC_SEVERITY['QC-15'], 'RETIRED')

    def test_sd9_no_longer_specified_or_required(self):
        # R1-15: no SD_9 column, no QC-only SD_9.9 dependency, no SD_9 field required
        self.assertFalse([d for d in st.derived_columns() if d['routing_family'] == 'FAM_SD_9'])
        self.assertTrue(all(d['qc_dependencies'] == () for d in st.derived_columns()))
        for s in (1, 2):
            self.assertFalse(set(st.required_sources(s)) & set(st.SD9_ITEMS + [st.SD9_AUX]))
        self.assertIn('RETIRED', st.QC_FAIL_ACTION['QC-15'])


class N8HouseholdTests(unittest.TestCase):
    def test_fail_closed_range(self):
        for value in (0, 98, 99, 2.5, 150):
            with self.subTest(value):
                r = base_row(); r['SD_7'] = value
                self.assertEqual(statuses(r)['QC-13'], 'FAIL')
        for value in (1, 97):
            r = base_row(); r['SD_7'] = value
            self.assertEqual(statuses(r)['QC-13'], 'PASS')
        r = base_row(); r['SD_7'] = NAN
        out = st.apply_transforms(frame([r]), 1)
        self.assertTrue(np.isnan(out['SD_7'][0]) and out['SD_7_NR'][0] == 1)

    def test_wording_is_not_a_validity_claim(self):
        rule = next(c[2] for c in st.QC_CHECKS if c[0] == 'QC-13')
        self.assertIn('precautionary technical control range', rule)
        self.assertIn('not a validated plausibility limit', st.E1_DETAIL['SD_7'][1])


class ArtifactClosureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        synthetic_v01(self.d / 'v01.csv')
        bp.build(dict_v01=self.d / 'v01.csv', expected_sha=sha(self.d / 'v01.csv'), out_dir=self.d / 'out')

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, key):
        with open(self.d / 'out' / bp.OUTPUTS[key], encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def test_new_versions_do_not_reuse_p12_names(self):
        self.assertFalse(set(bp.OUTPUTS.values()) & set(bp.P12_OUTPUTS))

    def test_privacy_policy_matches_protocol(self):
        for r in self.read('qc'):
            self.assertIn('n >= 30', r['output_policy'])
            self.assertIn('n >= 10', r['output_policy'])
            self.assertIn('complementary suppression', r['output_policy'])
        for key in bp.OUTPUTS:
            text = (self.d / 'out' / bp.OUTPUTS[key]).read_text(encoding='utf-8-sig')
            self.assertNotIn('below 5', text)

    def test_qc_stage_and_scope_records(self):
        qc = {r['check_id']: r for r in self.read('qc')}
        for cid in ('QC-00', 'QC-19', 'QC-20', 'QC-21', 'QC-02', 'QC-02S'):
            self.assertIn(cid, qc)
        self.assertTrue(qc['QC-02S']['stage'].startswith('5'))
        self.assertTrue(qc['QC-02']['stage'].startswith('2'))
        self.assertTrue(qc['QC-21']['stage'].startswith('3'))
        self.assertEqual(qc['QC-W2']['severity'], 'WARNING')
        self.assertEqual(qc['QC-09']['severity'], 'ERROR')
        self.assertIn('never a feature', qc['QC-19']['rule'])
        for r in self.read('e2_map'):
            self.assertIn('never used for model or feature selection', r['sample2_procedure'])

    def test_dependency_records_for_sd9(self):
        # R1-15: SD_9 rows are EXCLUDED records without derived columns or QC links
        dic = {r['variable']: r for r in self.read('dictionary')}
        for v in st.SD9_ITEMS + [st.SD9_AUX]:
            self.assertEqual((dic[v]['v02_inclusion'], dic[v]['derived_columns'], dic[v]['qc_dependency_of']),
                             ('EXCLUDED', '', ''))
        allow = {r['derived_column'] for r in self.read('allowlist')}
        self.assertFalse(allow & (set(st.SD9_ITEMS) | {'SD_9_NR'}))

    def test_permutation_notes(self):
        rows = self.read('permutation')
        self.assertTrue(all(r['additivity_note'] == bp.ADDITIVITY_NOTE for r in rows))
        by = {r['derived_column']: r for r in rows}
        self.assertEqual(by['GM_4a.6_off']['interpretation_note'], bp.CROSS_SOURCE_NOTE)
        self.assertEqual(by['GM_4a_off_NOT_ASKED']['interpretation_note'], bp.CROSS_SOURCE_NOTE)
        self.assertEqual(by['SD_8_cat']['interpretation_note'], '')


P12_PROTECTED = {
    'private/data_dictionary_v0.2.csv': 'c8ec764c296814dad4bd23fae319d5b61d26db88e8c45ac7c782284133df5d3a',
    'private/feature_allowlist_draft_v0.1.csv': 'c74d143732382ed58062276dab8d4c67203464709ba763598682d4d944525e81',
    'private/transform_map_v0.1.csv': 'e4339df9b3a44cb7a3d45bb76d147710cb78586e1e76869e961cd39a755ea8dc',
    'private/e2_shared_semantic_map_v0.1.csv': '5409be262a0a81607a9cb7eb8a84899181f05729dd9b701d55c38b3147432e78',
    'private/permutation_groups_v0.1.csv': '2ad040cdfebaa1ee39344a4cac8a034e0fa69519790b8a60c25dbfef772bc441',
    'private/post_clearance_qc_v0.1.csv': '54ed0ac3af6a1917f4a7504c869729c14c66df087bb35d14e7f8813681c938dd',
    '../../audits/P1_Semantic_Review_Report.md': '88a2e762e35c8e427fc97ca724453e0946ef8c9c762d66ae3cc40e544049f296',
    '../../audits/P1_Questionnaire_Mapping_Report.md': '5d739fd413a4c396e27598672a886f519d74f8e5b80e331baec2cad3d9f65f5f',
}


class HistoricalRecordTests(unittest.TestCase):
    def test_p11_p12_records_unchanged(self):
        checked = 0
        for rel, expected in P12_PROTECTED.items():
            p = (ROOT / rel).resolve()
            if not p.exists():
                continue
            self.assertEqual(sha(p), expected, rel)
            checked += 1
        if (ROOT / 'private').exists():
            self.assertGreaterEqual(checked, 6)


if __name__ == '__main__':
    unittest.main()
