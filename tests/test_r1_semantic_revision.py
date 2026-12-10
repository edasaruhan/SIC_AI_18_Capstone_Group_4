"""Semantic revision R1 tests. Synthetic rows only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_allowlist as al
import semantic_transforms as st
from test_semantic_layer import NAN, base_row, frame

OFF = [f'GM_4a.{k}_off' for k in st.GM4A_ITEMS['off']]


def run(r):
    df = frame([r])
    return st.apply_transforms(df, 1).iloc[0], {x['check_id']: x['status'] for x in st.run_qc(df, 1)}


def none12(**upd):
    """Offline GM_3a_off = 1 (no occasions in 12 months): GM_3b_off skipped by routing."""
    r = base_row()
    r.update({'GM_3a_off': 1, 'GM_3b_off': NAN})
    r.update({k: NAN for k in OFF})
    r.update({'GM_1b': 1, 'GM_2_on': 3, 'GM_3a_on': 3, 'GM_3b_on': 2, 'GM_4.1_on': 2})   # eligible via online
    r.update({f'GM_4a.{k}_on': 3 for k in st.GM4A_ITEMS['on']})
    r.update(upd)
    return r


class GM4aR1(unittest.TestCase):
    def test_b01_contradiction_gives_no_structural_zero(self):
        o, qc = run(none12(**{'GM_4a.6_off': 4}))
        self.assertEqual(o['GM_4a.6_off'], 3.0)                               # recorded answer kept (4 -> 3)
        self.assertEqual(o['GM_3a_off'], 0.0)                                 # GM_3a answer kept as recorded
        for k in OFF:
            if k != 'GM_4a.6_off':
                self.assertTrue(np.isnan(o[k]), k)                            # never a structural 0
                self.assertEqual(o[f'{k}_NR'], 1)
        self.assertEqual(o['GM_4a_off_NOT_ASKED'], 0)
        self.assertEqual(qc['QC-W4'], 'WARN')
        self.assertNotIn('FAIL', qc.values())

    def test_no_contradiction_keeps_structural_zero(self):
        o, qc = run(none12())
        self.assertTrue(all(o[k] == 0.0 and o[f'{k}_NR'] == 0 for k in OFF))
        o, qc = run(none12(**{'GM_4a.2_off': 1}))                             # "never" is no contradiction
        self.assertTrue(all(o[k] == 0.0 and o[f'{k}_NR'] == 0 for k in OFF))
        self.assertEqual(qc['QC-W4'], 'PASS')

    def test_gm3b_skip_not_asked_or_partial(self):
        r = base_row(); r['GM_3b_off'] = 1; r.update({k: NAN for k in OFF})
        o, _ = run(r)
        self.assertEqual(o['GM_4a_off_NOT_ASKED'], 1)
        self.assertTrue(all(np.isnan(o[k]) and o[f'{k}_NR'] == 0 for k in OFF))   # skip is not 0, not nonresponse
        r = base_row(); r['GM_3b_off'] = 1; r.update({k: NAN for k in OFF}); r['GM_4a.6_off'] = 5
        o, qc = run(r)                                                        # K3: answered beyond the printed skip
        self.assertEqual((o['GM_4a.6_off'], o['GM_4a_off_NOT_ASKED']), (4.0, 0))
        self.assertTrue(np.isnan(o['GM_4a.1_off']) and o['GM_4a.1_off_NR'] == 1)
        self.assertNotIn('FAIL', qc.values())

    def test_routed_all_blank_is_item_nonresponse(self):
        r = base_row(); r.update({k: NAN for k in OFF})                       # K4
        o, qc = run(r)
        self.assertTrue(all(np.isnan(o[k]) and o[f'{k}_NR'] == 1 for k in OFF))
        self.assertEqual(o['GM_4a_off_NOT_ASKED'], 0)
        self.assertNotIn('FAIL', qc.values())

    def test_errors_kept(self):
        r = base_row(); r['GM_4a.2_off'] = 8
        with self.assertRaises(st.QualityControlError) as cm:
            run(r)
        self.assertIn('QC-09', str(cm.exception))
        r = base_row(); r.update({'GM_1b': 2, 'GM_2_on': NAN, 'GM_3a_on': NAN, 'GM_3b_on': NAN, 'GM_4.1_on': NAN,
                                  'GM_4a.1_on': 1})
        with self.assertRaises(st.QualityControlError) as cm:
            run(r)
        self.assertIn('QC-09', str(cm.exception))

    def test_nr_text_claims_no_cause(self):
        spec = {d['column']: d for d in st.derived_columns()}
        rule = spec['GM_4a.1_off_NR']['rule']
        self.assertIn('no claim', rule)
        self.assertIn('B01', st.QC_RATIONALE['QC-W4'])
        self.assertIn('exception to N10/K04', st.QC_RATIONALE['QC-W4'])


class GM41R1(unittest.TestCase):
    def test_three_states_kept_apart(self):
        r = base_row(); r['GM_4.1_off'] = NAN
        o, qc = run(r)
        self.assertEqual((o['GM_4.1_off_BLANK'], o['GM_4.1_off_NR']), (1, 0))
        self.assertEqual(qc['QC-W5'], 'WARN')                                 # GM_3a_off in 2-7
        r = base_row(); r['GM_4.1_off'] = 99
        o, _ = run(r)
        self.assertEqual((o['GM_4.1_off_BLANK'], o['GM_4.1_off_NR']), (0, 1))
        o, _ = run(base_row())                                                # GM_1b = 2: structural, both 0
        self.assertEqual((o['GM_4.1_on_BLANK'], o['GM_4.1_on_NR']), (0, 0))
        self.assertTrue(np.isnan(o['GM_4.1_on']))
        o, qc = run(none12(**{'GM_4.1_off': NAN}))                            # GM_3a = 1: blank, no W5
        self.assertEqual(o['GM_4.1_off_BLANK'], 1)
        self.assertEqual(qc['QC-W5'], 'PASS')

    def test_errors_kept(self):
        for upd in ({'GM_4.1_on': 3}, {'GM_4.1_off': 7}):
            r = base_row(); r.update(upd)
            with self.assertRaises(st.QualityControlError) as cm:
                run(r)
            self.assertIn('QC-10', str(cm.exception))

    def test_w5_text_claims_no_administration_knowledge(self):
        self.assertIn('does not establish how the item was administered', st.QC_RATIONALE['QC-W5'])


class UndocumentedCodesR1(unittest.TestCase):
    def test_undocumented_codes_get_no_meaning(self):
        r = base_row(); r.update({'SD_3a_FATHER': 5, 'SD_3b_MOTHER': 7, 'SD_5': 6, 'SD_4': 0})
        o, qc = run(r)
        for v in ('SD_3a_FATHER', 'SD_3b_MOTHER'):
            self.assertTrue(np.isnan(o[v]))                                   # never an ordinal value
            self.assertEqual((o[f'{v}_UNDOC'], o[f'{v}_NR']), (1, 0))         # not nonresponse
        self.assertEqual((o['SD_5_cat'], o['SD_4_cat']), (st.UNDOC_TOKEN, st.UNDOC_TOKEN))
        self.assertNotIn(st.UNDOC_TOKEN, (st.BLANK_TOKEN['SD_5'], 'MISSING', 'NONRESPONSE'))
        self.assertEqual(qc['QC-W6'], 'WARN')
        self.assertEqual(qc['QC-12'], 'PASS')
        o, _ = run(base_row())                                                # documented codes unchanged
        self.assertEqual((o['SD_3a_FATHER'], o['SD_3a_FATHER_UNDOC'], o['SD_5_cat']), (2.0, 0, 'EMPLOYEE'))
        r = base_row(); r['SD_5'] = NAN
        o, _ = run(r)
        self.assertEqual(o['SD_5_cat'], 'MISSING')

    def test_non_integer_stops(self):
        r = base_row(); r['SD_3'] = 2.5
        with self.assertRaises(st.QualityControlError) as cm:
            run(r)
        self.assertIn('QC-12', str(cm.exception))


class CountsAndScopeR1(unittest.TestCase):
    def test_counts_and_encoder_bounds(self):
        self.assertEqual({b: len(st.block_columns(b)) for b in st.BLOCK_ORDER},
                         {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111})
        self.assertEqual(al.encoder_upper_bounds(), {'E1': 44, 'E2': 108, 'E3': 128, 'E4': 138})
        self.assertEqual(len(st.QC_CHECKS), 29)

    def test_new_columns_carry_no_forbidden_source(self):
        new = [c for c in st.block_columns('E4') if c.endswith(('_UNDOC', '_BLANK'))]
        self.assertEqual(len(new), 5)
        al.assert_no_leakage(st.block_columns('E4'))

    def test_eligibility_and_target_untouched(self):
        import p2_cohort as co
        r = base_row(); r.update({'GM_3a_off': 1, 'GM_3b_off': NAN})     # no valid GM_3a in either mode
        r.update({k: NAN for k in OFF})
        self.assertFalse(bool(co.eligibility_mask(frame([r]), 1).iloc[0]))
        self.assertEqual(co.target(frame([base_row()])).iloc[0], 7)


if __name__ == '__main__':
    unittest.main()
