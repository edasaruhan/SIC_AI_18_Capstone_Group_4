"""Semantic layer and artifact tests. Synthetic frames and synthetic metadata only.
The only real-file access is SHA-256 hashing of protected files and a structural check of the
local v0.2 dictionary when present (no values printed)."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import semantic_transforms as st
import build_p12_artifacts as bp

NAN = np.nan
SECRET = 'SYNTHETIC-LABEL-SECRET'


def all_names():
    n = ['QUESTIONNAIRE', 'SAMPLE', 'DISTRICT', 'COUNTY', 'REGION', 'F2', 'GM_1a', 'GM_1b']
    n += [f'GM_{q}_{m}' for q in ('2', '3a', '3b') for m in st.MODES]
    n += [f'GM_4a.{k}_off' for k in list(range(1, 11)) + [98]] + ['TXT_GM_4a.98_off']
    n += [f'GM_4a.{k}_on' for k in list(range(1, 12)) + [98]]
    n += [f'GM_4.{k}_{m}' for k in (1, 2) for m in st.MODES]
    n += ['OG_1'] + [f'OG_2.{k}' for k in (1, 2, 3, 4, 5, 98)] + ['TXT_OG_2.98']
    n += [f'OG_3.1.{k}' for k in (1, 2, 3, 4, 98)] + ['TXT_OG_3.1.1', 'TXT_OG_3.1.98', 'OG_3.2']
    n += [f'OG_4.{k}' for k in range(1, 12)]
    n += [f'OG_5.{k}J' for k in range(1, 8)] + [f'OG_5.8J.{k}' for k in (1, 2, 3)] + ['OG_5.9J', 'OG_5.10J']
    n += st.TARGET_ITEMS + [f'GB_A1.{k}' for k in range(1, 26)] + [f'GB_A2.{k}' for k in range(1, 11)]
    n += [f'GB_C1.{k}' for k in range(1, 13)] + [f'GB_C2.{k}' for k in range(1, 26)]
    n += ['SD_1', st.AGE, 'SD_3', 'SD_3a_FATHER', 'SD_3b_MOTHER', 'SD_4', 'SD_5', 'SD_5a', 'SD_5b', 'SD_6', 'SD_7',
          'SD_8', 'SD_8a'] + st.SD9_ITEMS + [st.SD9_AUX]
    return n


NAMES = all_names()
EXCLUDED_NAMES = [n for n in NAMES if st.classify(n)['inclusion'] not in ('INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE')]


def base_row(sample=1):
    """A synthetic eligible respondent: offline gambler, never online."""
    r = {n: NAN for n in NAMES}
    r.update({'SAMPLE': sample, 'F2': 1, st.AGE: 25, 'REGION': 1, 'SD_1': 2, 'SD_3': 3, 'SD_3a_FATHER': 2,
              'SD_3b_MOTHER': 2, 'SD_4': 1, 'SD_5': 2, 'SD_7': 3, 'SD_8': 2, 'GM_1a': 1, 'GM_1b': 2,
              'GM_2_off': 4, 'GM_3a_off': 3, 'GM_3b_off': 2, 'GM_4.1_off': 2,
              'QUESTIONNAIRE': 101, 'COUNTY': 5, 'DISTRICT': 2, 'SD_6': 9999.99, 'SD_8a': 3, 'SD_5a': 1, 'SD_5b': 3,
              'OG_1': 12, 'GM_4.2_off': 99, 'GM_4a.98_off': 1})
    r.update({v: 1 for v in st.SD9_ITEMS})
    r.update({f'GM_4a.{k}_off': 2 for k in st.GM4A_ITEMS['off']})
    r.update({t: 2 for t in st.TARGET_ITEMS})
    if sample == 1:
        r.update({f'GB_A1.{k}': 4 for k in range(1, 26)})
        r.update({f'GB_A2.{k}': 3 for k in st.GB_A2_ITEMS})
    else:
        r.update({f'GB_C1.{k}': 2 for k in range(1, 13)})
    return r


def frame(rows):
    return pd.DataFrame(rows).astype(float)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class SpecTests(unittest.TestCase):
    def test_all_181_names_classified_once(self):
        self.assertEqual(len(NAMES), 181)
        self.assertEqual(len(set(NAMES)), 181)
        counts = {}
        for n in NAMES:
            k = st.classify(n)['inclusion']
            counts[k] = counts.get(k, 0) + 1
        # R1-15: SD_9.1-9.7 and SD_9.9 moved to EXCLUDED (was CONDITIONAL 7 / AUXILIARY 1 / EXCLUDED 9)
        self.assertEqual(counts, {'EXCLUDED_LOCKED': 84, 'TARGET': 7, 'FILTER': 1, 'ROUTING_QC_ONLY': 1,
                                  'EXCLUDED': 17, 'INCLUDED_CANDIDATE': 71})
        with self.assertRaises(st.SpecError):
            st.classify('UNKNOWN_VAR')

    def test_locked_target_sample_never_feed_any_derived_column(self):
        forbidden = set(EXCLUDED_NAMES)
        self.assertTrue({'SAMPLE', 'F2', st.SD9_AUX, *st.TARGET_ITEMS} <= forbidden)
        for d in st.derived_columns():
            self.assertFalse(set(d['raw_sources']) & forbidden, d['column'])
        for s in (1, 2):
            self.assertEqual(set(st.required_sources(s)) & forbidden, set(st.QC_ONLY_SOURCES))

    def test_cumulative_blocks(self):
        prev = []
        for b in st.BLOCK_ORDER:
            cur = st.block_columns(b)
            self.assertEqual(cur[:len(prev)], prev)          # E1 <= E2 <= E3 <= E4, order kept
            prev = cur
        core = {b: len(st.block_columns(b, include_conditional=False)) for b in st.BLOCK_ORDER}
        self.assertEqual(core, {'E1': 17, 'E2': 81, 'E3': 101, 'E4': 111})   # R1
        self.assertEqual(len(st.block_columns('E4')), 111)

    def test_gm3a_gm3b_roles_and_routing_dependencies(self):
        self.assertEqual(st.classify('GM_3a_off')['role'], 'FILTER_AND_CANDIDATE')
        self.assertEqual(st.classify('GM_3b_off')['role'], 'CANDIDATE')
        spec = {d['column']: d for d in st.derived_columns()}
        self.assertEqual(spec['GM_4a_off_NOT_ASKED']['primary_source'], 'GM_3b_off')
        self.assertIn('GM_3b_off', spec['GM_4a.6_off']['raw_sources'])
        self.assertNotIn('GM_3b_off', spec['GM_3a_off']['raw_sources'])

    def test_excluded_decisions_and_gb_a1_set(self):
        for v, did in (('SD_6', 'P1-01'), ('SD_5a', 'P1-02'), ('SD_5b', 'P1-03'), ('OG_1', 'P1-08'),
                       ('GM_4a.98_off', 'P1-10'), ('GM_4.2_on', 'P1-12'), ('GB_A1.14', 'P1-16')):
            self.assertEqual((st.classify(v)['inclusion'], st.classify(v)['decision_ids']), ('EXCLUDED', did))
        e3 = [d['column'] for d in st.derived_columns() if d['block'] == 'E3']
        self.assertEqual(len(e3), 20)
        self.assertTrue({'GB_A1.13', 'GB_A1.21', 'GB_A1.22', 'GB_A1.23'} <= set(e3))
        self.assertEqual(len([d for d in st.derived_columns() if d['block'] == 'E4']), 10)

    def test_dependencies_and_permutation_groups_complete(self):
        cols = st.derived_columns()
        sources = set(st.feature_sources())
        fam_of_source = {}
        for d in cols:
            self.assertTrue(d['raw_sources'])
            self.assertTrue(set(d['raw_sources']) <= sources)
            for s in d['raw_sources']:
                fam_of_source.setdefault(s, set()).add(d['routing_family'])
        # each raw source belongs to exactly one routing family -> no double counting at family level
        self.assertTrue(all(len(f) == 1 for f in fam_of_source.values()))
        # each included raw variable has at least one column in its own source group
        groups = {d['source_group'] for d in cols}
        for s in sources:
            self.assertTrue(s in groups or any(s in d['raw_sources'] for d in cols))
        self.assertFalse([d for d in cols if d['routing_family'] == 'FAM_SD_9'])   # R1-15
        self.assertEqual(len({d['column'] for d in cols}), len(cols))


class TransformTests(unittest.TestCase):
    def out(self, rows, sample=1):
        return st.apply_transforms(frame(rows), sample)

    def test_valid_frames_produce_specified_columns(self):
        o1 = self.out([base_row(1)], 1)
        self.assertEqual(list(o1.columns), st.block_columns('E4'))
        r2 = base_row(2)
        df2 = frame([r2]).drop(columns=[c for c in NAMES if c.startswith(('GB_A1', 'GB_A2'))])
        o2 = st.apply_transforms(df2, 2)
        self.assertEqual(list(o2.columns), st.block_columns('E2'))

    def test_outputs_do_not_change_when_excluded_columns_change(self):
        a = self.out([base_row()])
        r = base_row()
        for n in EXCLUDED_NAMES:
            if n in ('SAMPLE', 'F2', st.SD9_AUX):
                continue           # QC-only sources with fixed valid values
            r[n] = 7 if not np.isnan(r[n]) else 3
        b = self.out([r])
        pd.testing.assert_frame_equal(a, b)

    def test_structural_zero_not_asked_and_nonresponse_are_distinct(self):
        never = base_row(); never.update({'GM_1a': 2, 'GM_1b': 1, 'GM_2_off': NAN, 'GM_3a_off': NAN, 'GM_3b_off': NAN,
                                          'GM_4.1_off': NAN, 'GM_2_on': 3, 'GM_3a_on': 3, 'GM_3b_on': 2, 'GM_4.1_on': 1})
        never.update({f'GM_4a.{k}_off': NAN for k in st.GM4A_ITEMS['off']})
        never.update({f'GM_4a.{k}_on': 1 for k in st.GM4A_ITEMS['on']})
        none12 = base_row(); none12.update({'GM_3a_off': 1, 'GM_3b_off': NAN})
        none12.update({f'GM_4a.{k}_off': NAN for k in st.GM4A_ITEMS['off']})
        skip = base_row(); skip.update({'GM_3b_off': 1})
        skip.update({f'GM_4a.{k}_off': NAN for k in st.GM4A_ITEMS['off']})
        unknown = base_row(); unknown.update({'GM_3a_off': 99, 'GM_3b_off': 1})
        unknown.update({f'GM_4a.{k}_off': NAN for k in st.GM4A_ITEMS['off']})
        item_nr = base_row(); item_nr['GM_4a.6_off'] = NAN
        o = self.out([never, none12, skip, unknown, item_nr])
        v, nr, na = o['GM_4a.6_off'], o['GM_4a.6_off_NR'], o['GM_4a_off_NOT_ASKED']
        self.assertEqual((v[0], nr[0], na[0]), (0.0, 0, 0))     # never in mode: structural zero
        self.assertEqual((v[1], nr[1], na[1]), (0.0, 0, 0))     # no past-12-month participation: zero
        self.assertEqual(o['GM_3b_off'][1], 0.0)
        self.assertTrue(np.isnan(v[2]) and nr[2] == 0 and na[2] == 1)   # GM_3b=1 skip: not zero
        self.assertTrue(np.isnan(v[3]) and na[3] == 1)                   # 99 then skip: unknown, not zero
        self.assertTrue(np.isnan(o['GM_3a_off'][3]) and o['GM_3a_off_NR'][3] == 1)
        self.assertTrue(np.isnan(v[4]) and nr[4] == 1 and na[4] == 0)   # asked, item blank: nonresponse
        self.assertEqual(o['GM_4a.1_off'][4], 1.0)                       # code 2 -> 1
        self.assertTrue(np.isnan(o['GM_4.1_off'][0]) and o['GM_4.1_off_NR'][0] == 0)  # not applicable
        self.assertEqual(o['GM_4a.11_on'][0], 0.0)                        # code 1 never -> 0

    def test_no_generic_99_replacement(self):
        r = base_row(); r.update({'GM_2_off': 99, 'GM_4.1_off': 99})
        o = self.out([r])
        self.assertTrue(np.isnan(o['GM_2_off'][0]) and o['GM_2_off_NR'][0] == 1)
        self.assertTrue(np.isnan(o['GM_4.1_off'][0]) and o['GM_4.1_off_NR'][0] == 1)
        for var in ('SD_7', 'GM_4a.3_off', 'SD_8', 'SD_1'):
            bad = base_row(); bad[var] = 99
            with self.assertRaises(st.QualityControlError, msg=var):
                self.out([bad])
        # R1-12: an undocumented 99 in REGION/SD_3 gets no meaning: not a value, not MISSING/NONRESPONSE
        r = base_row(); r.update({'REGION': 99, 'SD_3': 99})
        o = self.out([r])
        self.assertEqual(o['REGION_cat'][0], st.UNDOC_TOKEN)
        self.assertTrue(np.isnan(o['SD_3'][0]) and o['SD_3_UNDOC'][0] == 1 and o['SD_3_NR'][0] == 0)

    def test_sd8_reversed_codes_and_nonresponse(self):
        rows = []
        for code in (1, 2, 3, 4, 7, 9, NAN):
            r = base_row(); r['SD_8'] = code; rows.append(r)
        o = self.out(rows)
        self.assertEqual(list(o['SD_8_cat']), ['MORE_THAN_ENOUGH', 'JUST_ENOUGH', 'LESS_THAN_ENOUGH',
                                               'MUCH_LESS_THAN_ENOUGH', 'NONRESPONSE', 'NONRESPONSE', 'NONRESPONSE'])
        r = base_row(); r['SD_8'] = 5
        with self.assertRaises(st.QualityControlError):
            self.out([r])

    def test_sd1_codes(self):
        rows = []
        for code in (1, 2, 3, 4, NAN):
            r = base_row(); r['SD_1'] = code; rows.append(r)
        self.assertEqual(list(self.out(rows)['SD_1_cat']), ['MALE', 'FEMALE', 'NONBINARY_OTHER', 'NONRESPONSE', 'MISSING'])

    def test_sd9_excluded_r1_15(self):
        # R1-15: SD_9 excluded; its values never enter outputs and are not required at all
        a, b = base_row(), base_row()
        b.update({st.SD9_AUX: 1, 'SD_9.3': NAN, 'SD_9.2': 3})
        pd.testing.assert_frame_equal(self.out([a]), self.out([b]))
        df = frame([base_row()]).drop(columns=st.SD9_ITEMS + [st.SD9_AUX])
        self.assertEqual(st.apply_transforms(df, 1).shape[1], 111)
        for v in st.SD9_ITEMS + [st.SD9_AUX]:
            self.assertEqual((st.classify(v)['inclusion'], st.classify(v)['decision_ids']), ('EXCLUDED', 'R1-15'))

    def test_routing_conflicts_stop_without_correction(self):
        c1 = base_row(); c1['GM_1b'] = 2; c1['GM_2_on'] = 3                     # answered though never online
        c2 = base_row(); c2['GM_1a'] = 2; c2.update({'GM_2_off': NAN, 'GM_3a_off': NAN, 'GM_3b_off': NAN,
                                                     'GM_4.1_off': NAN, 'GM_1b': 1, 'GM_2_on': 3, 'GM_3a_on': 3,
                                                     'GM_3b_on': 2, 'GM_4.1_on': 2})   # GM_4a off answered, never off
        c3 = base_row(); c3['GM_4a.2_off'] = 9                                   # invalid recorded code
        c4 = base_row(); c4['GM_3b_off'] = NAN                                   # GM_3b missing though routed
        c5 = base_row(); c5['F2'] = 2
        # R1-09: "skip but answered" and "asked, all blank" no longer stop; see TransformTests R1 cases
        for r, qc in ((c1, 'QC-07'), (c2, 'QC-09'), (c3, 'QC-09'), (c4, 'QC-08'), (c5, 'QC-04')):
            with self.assertRaises(st.QualityControlError) as cm:
                self.out([r])
            self.assertIn(qc, str(cm.exception))

    def test_warnings_do_not_stop_or_change_values(self):
        r = base_row(); r['GM_2_off'] = 1     # ever played offline but "no occasions": warn only
        o = self.out([r])
        self.assertEqual(o['GM_2_off'][0], 0.0)
        qc = {x['check_id']: x for x in st.run_qc(frame([r]), 1)}
        self.assertEqual(qc['QC-W1']['status'], 'WARN')
        self.assertTrue(all(set(x) == {'check_id', 'status', 'n'} for x in qc.values()))

    def test_e1_e2_transform_identical_across_subsamples(self):
        r1, r2 = base_row(1), base_row(1)
        r2['SAMPLE'] = 2
        o1 = st.apply_transforms(frame([r1]), 1)
        o2 = st.apply_transforms(frame([r2]).drop(columns=[c for c in NAMES if c.startswith(('GB_A1', 'GB_A2'))]), 2)
        pd.testing.assert_frame_equal(o1[st.block_columns('E2')], o2)
        with self.assertRaises(st.QualityControlError):
            st.apply_transforms(frame([r1]), 2)                 # SAMPLE mismatch (QC-03)

    def test_missing_required_column_stops(self):
        df = frame([base_row()]).drop(columns=['GM_3b_off'])
        with self.assertRaises(st.SpecError):
            st.apply_transforms(df, 1)


def synthetic_v01(path):
    fields = ['variable', 'sav_label', 'questionnaire_page', 'question', 'evidence', 'issue_ids', 'block',
              'decision', 'transformation', 'reason', 'status', 'allowlist_status']
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n in NAMES:
            w.writerow({'variable': n, 'sav_label': f'{SECRET} {n}', 'questionnaire_page': '1',
                        'question': f'question {n}', 'evidence': 'SAV metadata', 'issue_ids': '',
                        'status': 'PENDING_REVIEW', 'allowlist_status': 'NOT_CREATED'})


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        synthetic_v01(self.d / 'v01.csv')

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, **kw):
        args = dict(dict_v01=self.d / 'v01.csv', expected_sha=sha(self.d / 'v01.csv'), out_dir=self.d / 'out')
        args.update(kw)
        return bp.build(**args)

    def read(self, key):
        with open(self.d / 'out' / bp.OUTPUTS[key], encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def test_build_outputs_consistent(self):
        before = sha(self.d / 'v01.csv')
        rep = self.build()
        self.assertEqual(sha(self.d / 'v01.csv'), before)
        dic = self.read('dictionary')
        self.assertEqual(sorted(r['variable'] for r in dic), sorted(NAMES))
        self.assertEqual(rep['blocks_cumulative']['E4']['raw_core'], 71)
        for r in dic:
            has = bool(r['derived_columns'])
            self.assertEqual(has, r['v02_inclusion'] in ('INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE'))
            self.assertTrue(r['post_clearance_qc'].startswith('QC-01'))
            self.assertEqual(r['sav_label'], f"{SECRET} {r['variable']}")   # SAV field copied unchanged
        allow = self.read('allowlist')
        self.assertTrue(all(r['status'] == 'DRAFT_NOT_LOCKED_PENDING_D2' for r in allow))
        for r in allow:
            flags = [int(r[f'in_{b}']) for b in st.BLOCK_ORDER]
            self.assertEqual(flags, sorted(flags))                           # once in, stays in
        perm = self.read('permutation')
        self.assertEqual(len(perm), len(allow))
        self.assertTrue(all(r['group_source'] and r['group_routing_family'] for r in perm))
        qc = self.read('qc')
        self.assertEqual({r['check_id'] for r in qc}, {c[0] for c in st.QC_CHECKS})
        e2 = self.read('e2_map')
        self.assertTrue(all(r['block'] in ('E1', 'E2', 'none') for r in e2))
        self.assertNotIn(SECRET, json.dumps(rep))

    def test_hash_mismatch_and_no_overwrite(self):
        with self.assertRaises(bp.ArtifactError):
            self.build(expected_sha='0' * 64)
        self.assertFalse((self.d / 'out').exists())
        self.build()
        with self.assertRaises(bp.ArtifactError):
            self.build()

    def test_qc_implementation_coverage(self):
        implemented = {c[0] for c in st.QC_CHECKS if c[3] == 'run_qc'}
        r = base_row()
        produced = {x['check_id'] for x in st.run_qc(frame([r]), 1)}
        self.assertEqual(implemented, produced)


PROTECTED = {
    'docs/experiment_protocol_v1.0.md': 'cd7519f5d943759318bfb9b009b8e3e81e739da3b5e583efd2657440b12ed170',
    'docs/clearance_v1.0.md': '6bf803aa943ac9cdfcfe9502bee8fdc2b4809271a766717957ff8f426d3c977e',
    'docs/questionnaire_draft.csv': '1f72a3cd41736544138335b1581a0375dfb8582feb6d2c9a7091eeba15218028',
    'docs/questionnaire_source_v0.1.csv': '341d6a43d2c86d92a8f8856661dba9b4ce6f6e2840784d80dbaa9ca40908d004',
    'scripts/preflight.py': '23e0a79715b9af03a9fd42cba284b50123ac321e0aad229ecca2c1f2291bf18b',
    'scripts/metadata_inventory.py': '8a322aa5570253116e15c79b1420e2388fb722eed7c4d4577c1d20489cafaf8f',
    'scripts/build_data_dictionary.py': 'a47fdd8aae8afab21dfdfd0bb9c0bb13ac7a768dba04da675c8f25b0f45d027c',
    'private/metadata_inventory.csv': 'df4129b45b175434c2182c065b24052d4607e15da9ad2988a7eb4553c3a28343',
    'private/data_dictionary_v0.1.csv': '049dac576c156f6505c6151a2452d6deb28cf24a2cbd2c42fe9e471d7aa6bffc',
    'private/data_dictionary_v0.1_issues.csv': '61e01c864670b91bf2ee06ade914da3b8812dfd294ea5a7e2a257788c98be791',
}


class ProtectedFileTests(unittest.TestCase):
    def test_protected_hashes(self):
        checked = 0
        for rel, expected in PROTECTED.items():
            p = ROOT / rel
            if not p.exists():          # private files are absent in shared packages
                continue
            self.assertEqual(sha(p), expected, rel)
            checked += 1
        self.assertGreaterEqual(checked, 7)

    @unittest.skipUnless((ROOT / 'private' / 'data_dictionary_v0.2.csv').exists(), 'local v0.2 not present')
    def test_local_v02_structure(self):
        # R1: the current dictionary is v0.4; v0.2 stays a historical record (hash-checked elsewhere)
        with open(ROOT / 'private' / 'data_dictionary_v0.4.csv', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        names = [r['variable'] for r in rows]
        self.assertEqual((len(names), len(set(names))), (181, 181))
        for r in rows:
            cls = st.classify(r['variable'])
            self.assertEqual(r['v02_inclusion'], cls['inclusion'])
            if cls['inclusion'] not in ('INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE'):
                self.assertEqual(r['derived_columns'], '')


if __name__ == '__main__':
    unittest.main()
