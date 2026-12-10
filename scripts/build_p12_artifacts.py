"""P1 artifact builder, semantic revision R1 (05.12.2026): data dictionary v0.4 and draft technical tables v0.3.
Earlier outputs (dictionary v0.2/v0.3, tables v0.1/v0.2) are kept unchanged as historical records.

Inputs : private/data_dictionary_v0.1.csv (SHA-256 checked, read-only) and scripts/semantic_transforms.py.
Outputs: written once into private/ (never overwritten): the six files named in OUTPUTS.
No SAV file, archive or participant row is read. Console output: aggregate JSON only.
The allowlist is a draft; nothing here locks the feature set.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_transforms as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / 'private'
DICT_V01 = PRIVATE / 'data_dictionary_v0.1.csv'
EXPECTED_V01_SHA256 = '049dac576c156f6505c6151a2452d6deb28cf24a2cbd2c42fe9e471d7aa6bffc'
EXPECTED_VARIABLES = 181
OUTPUTS = {
    'dictionary': 'data_dictionary_v0.4.csv',
    'allowlist': 'feature_allowlist_draft_v0.3.csv',
    'transform_map': 'transform_map_v0.3.csv',
    'e2_map': 'e2_shared_semantic_map_v0.3.csv',
    'permutation': 'permutation_groups_v0.3.csv',
    'qc': 'post_clearance_qc_v0.3.csv',
}
P13_OUTPUTS = ('data_dictionary_v0.3.csv', 'feature_allowlist_draft_v0.2.csv', 'transform_map_v0.2.csv',
               'e2_shared_semantic_map_v0.2.csv', 'permutation_groups_v0.2.csv', 'post_clearance_qc_v0.2.csv')
P12_OUTPUTS = ('data_dictionary_v0.2.csv', 'feature_allowlist_draft_v0.1.csv', 'transform_map_v0.1.csv',
               'e2_shared_semantic_map_v0.1.csv', 'permutation_groups_v0.1.csv', 'post_clearance_qc_v0.1.csv')
ADDITIVITY_NOTE = ('one group per column at each level does not make importances additive; group scores must not be summed')
CROSS_SOURCE_NOTE = ('source-level permutation keeps routing sources fixed and can create combinations that the questionnaire '
                     'routing makes impossible; routing-sensitive conclusions only at routing-family level')
V02_FIELDS = ['v02_role', 'v02_inclusion', 'v02_block', 'decision_ids', 'decision_rationale', 'measurement_type',
              'valid_codes_v02', 'special_codes_v02', 'routing_rule_v02', 'reference_period', 'unit',
              'structural_rule', 'nonresponse_rule', 'deterministic_transform', 'no_transform_reason',
              'raw_dependencies', 'qc_dependencies', 'qc_dependency_of', 'derived_columns', 'used_as_dependency_in',
              'permutation_group_source',
              'permutation_group_family', 'post_clearance_qc', 'evidence_v02', 'd2_status']
LOCKED_ROLES = {'EXCLUDED_LOCKED', 'TARGET_ONLY', 'FILTER_ONLY'}


class ArtifactError(RuntimeError):
    """Fixed message, safe to print."""


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with open(path, 'x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def gm_mode(name):
    return 'off' if name.endswith('_off') or name == 'GM_1a' else 'on'


def details(name, cls):
    """Measurement and routing details (questionnaire/metadata based; no data)."""
    blank = dict(measurement_type='', valid_codes_v02='', special_codes_v02='', routing_rule_v02='',
                 reference_period='', unit='', structural_rule='', nonresponse_rule='')
    role = cls['role']
    if name in st.E1_DETAIL:
        mt, codes, special, period, unit, struct, nr, _ = st.E1_DETAIL[name]
        return dict(measurement_type=mt, valid_codes_v02=codes, special_codes_v02=special,
                    routing_rule_v02='asked to all', reference_period=period, unit=unit,
                    structural_rule=struct, nonresponse_rule=nr)
    if name in st.SD9_ITEMS:
        return dict(measurement_type='binary', valid_codes_v02='1 yes, 2 no', special_codes_v02='none',
                    routing_rule_v02='asked to all (excluded by R1-15)',
                    reference_period='current', unit='none', structural_rule='none',
                    nonresponse_rule='not modelled: excluded by R1-15 (owner decision 15A); QC-15 retired')
    if name in ('GM_1a', 'GM_1b'):
        return dict(measurement_type='binary', valid_codes_v02='1 yes, 2 no', special_codes_v02='none',
                    routing_rule_v02='asked if F2 = 1', reference_period='lifetime', unit='none',
                    structural_rule='none within cohort (F2 = 1)', nonresponse_rule='blank -> QC-06 stop')
    for stem, period in (('GM_2_', 'lifetime'), ('GM_3a_', 'past 12 months'), ('GM_3b_', 'past 3 months')):
        if name.startswith(stem):
            m = gm_mode(name)
            g1 = st.GM1[m]
            route = f'asked if {g1} = 1' + (f' and GM_3a_{m} != 1' if stem == 'GM_3b_' else '')
            struct = f'{g1} = 2' + (f' or GM_3a_{m} = 1' if stem == 'GM_3b_' else '') + ' -> structural 0'
            return dict(measurement_type='ordinal', valid_codes_v02='1-7 occasion bands -> 0-6',
                        special_codes_v02='99 = do not know/no response (questionnaire; unlabelled in SAV)',
                        routing_rule_v02=route, reference_period=period, unit='occasions (band)',
                        structural_rule=struct, nonresponse_rule='99 -> NaN + _NR indicator')
    if name.startswith('GM_4a.') and cls['inclusion'] == 'INCLUDED_CANDIDATE':
        m = gm_mode(name)
        g1 = st.GM1[m]
        return dict(measurement_type='ordinal', valid_codes_v02='1-7 frequency (never .. several times a day) -> 0-6',
                    special_codes_v02='none documented',
                    routing_rule_v02=(f'printed: asked if {g1} = 1, GM_3a_{m} != 1 and GM_3b_{m} != 1; R1-09: recorded '
                                      f'answers exist beyond the printed skip and are used whatever the routing')
                                     + ('; loot boxes online only' if name.startswith('GM_4a.11') else ''),
                    reference_period='past 12 months (item wording)',
                    unit='frequency category',
                    structural_rule=(f'blank with {g1} = 2 -> structural 0; blank with GM_3a_{m} = 1 -> structural 0 only '
                                     f'if no item of the mode reports 2-7 (else NaN; B01, QC-W4); GM_3b_{m} = 1 and no item '
                                     f'recorded -> NaN + GM_4a_{m}_NOT_ASKED (not 0)'),
                    nonresponse_rule='other blanks -> NaN + _NR (no response recorded; no claim about asking or refusal)')
    if name.startswith('GM_4.1_'):
        m = gm_mode(name)
        return dict(measurement_type='ordinal', valid_codes_v02='SAV 1-6: <=20, 21-40, 41-60, 61-80, 81-100, >=101',
                    special_codes_v02='99 = do not know/no response (questionnaire; unlabelled in SAV)',
                    routing_rule_v02=f'printed: asked if {st.GM1[m]} = 1 (also when GM_3a/GM_3b = 1); blanks recorded (R1-10)',
                    reference_period='calendar year 2022 per SAV label; questionnaire says "last year" (difference recorded, I-01)',
                    unit='EUR per typical month (bracket)',
                    structural_rule=f'{st.GM1[m]} = 2 -> NaN (not applicable; state carried by {st.GM1[m]}); no zero from GM_3a',
                    nonresponse_rule='99 -> NaN + _NR; blank with GM_1x = 1 -> NaN + _BLANK (no claim about why); QC-W5')
    if name.startswith('GB_A1.') and cls['inclusion'] == 'INCLUDED_CANDIDATE':
        return dict(measurement_type='ordinal', valid_codes_v02='1-7 (does not apply at all .. applies totally)',
                    special_codes_v02='none', routing_rule_v02='sample 1 and F2 = 1',
                    reference_period='unspecified (stem "feel/felt")', unit='agreement',
                    structural_rule='none within cohort', nonresponse_rule='none expected; QC-16 stop')
    if name.startswith('GB_A2.'):
        return dict(measurement_type='ordinal', valid_codes_v02='1-5 (never .. always)', special_codes_v02='none',
                    routing_rule_v02='sample 1, all', reference_period='past 30 days', unit='self-reported exposure',
                    structural_rule='none within cohort', nonresponse_rule='none expected; QC-17 stop')
    if role == 'TARGET_ONLY':
        return dict(blank, measurement_type='ordinal (target item)', valid_codes_v02='1-4',
                    routing_rule_v02='F2 = 1 and age > 18', reference_period='past year',
                    nonresponse_rule='no imputation; invalid -> QC-18 stop')
    special = {
        'SD_6': ('9999 (questionnaire) vs 9999.99 in file without label; meaning unresolved', 'EUR per week (questionnaire)'),
        'GM_4.2_off': ('9999.99 labelled "Not specified"; 9999 unlabelled; 99 is a real amount', 'not verified'),
        'QUESTIONNAIRE': ('identifier; candidate private local key for manifests (QC-19); never a feature or export', 'none'),
        'GM_4.2_on': ('9999.99 labelled "Not specified"; 9999 unlabelled; 99 is a real amount', 'not verified'),
        'OG_1': ('99 = no response (questionnaire); SAV labels only 2 and 3', 'years'),
        'SD_5a': ('99 unlabelled; SAV coding differs from the open question', 'none'),
        st.SD9_AUX: ('only code 1 labelled; excluded with the SD_9 group (R1-15)', 'none'),
    }
    if name in special:
        return dict(blank, measurement_type='not modelled', special_codes_v02=special[name][0], unit=special[name][1])
    return dict(blank, measurement_type='not modelled')


QC_BY_VAR = [
    (lambda n: n == st.AGE, 'QC-05'), (lambda n: n == 'SD_1', 'QC-11'),
    (lambda n: n in ('REGION', 'SD_3', 'SD_3a_FATHER', 'SD_3b_MOTHER', 'SD_4', 'SD_5'), 'QC-12; QC-W6'),
    (lambda n: n == 'SD_7', 'QC-13'), (lambda n: n == 'SD_8', 'QC-14'),
    (lambda n: n in ('GM_1a', 'GM_1b'), 'QC-06'),
    (lambda n: n.startswith(('GM_2_', 'GM_3a_')), 'QC-07; QC-W1/W2'), (lambda n: n.startswith('GM_3b_'), 'QC-08; QC-W3'),
    (lambda n: n.startswith('GM_4.1_'), 'QC-10; QC-W5'), (lambda n: n == 'SAMPLE', 'QC-03'), (lambda n: n == 'F2', 'QC-04'),
    (lambda n: n in st.TARGET_ITEMS, 'QC-18'), (lambda n: n == 'QUESTIONNAIRE', 'QC-19 (key candidate)'),
]


def qc_for(name, cls):
    out = ['QC-01']   # QC-00 is archive-level (file integrity), not per variable
    if name.startswith('GM_4a.') and cls['inclusion'] == 'INCLUDED_CANDIDATE':
        out.append('QC-09; QC-W4')
    if name.startswith('GB_A1.') and cls['inclusion'] == 'INCLUDED_CANDIDATE':
        out.append('QC-16')
    if name.startswith('GB_A2.'):
        out.append('QC-17')
    for pred, q in QC_BY_VAR:
        if pred(name):
            out.append(q)
    return '; '.join(out)


def build(dict_v01=DICT_V01, expected_sha=EXPECTED_V01_SHA256, expected_vars=EXPECTED_VARIABLES, out_dir=PRIVATE):
    out_dir = Path(out_dir)
    paths = {k: out_dir / v for k, v in OUTPUTS.items()}
    if any(p.exists() for p in paths.values()):
        raise ArtifactError('An output already exists; not overwritten.')
    before = sha256(dict_v01)
    if before != expected_sha:
        raise ArtifactError('Data dictionary v0.1 hash mismatch; stop.')
    v01 = read_csv(dict_v01)
    names = [r['variable'] for r in v01]
    if len(names) != expected_vars or len(set(names)) != expected_vars:
        raise ArtifactError('Dictionary v0.1 does not hold the expected unique variables; stop.')
    v01_fields = list(v01[0].keys())

    cols = st.derived_columns()
    by_primary, by_dep = {}, {}
    for d in cols:
        by_primary.setdefault(d['primary_source'], []).append(d['column'])
        for s in d['raw_sources'][1:]:
            by_dep.setdefault(s, []).append(d['column'])
    sources = set(st.feature_sources())
    missing_sources = sources - set(names)
    if missing_sources:
        raise ArtifactError(f'{len(missing_sources)} feature source(s) absent from the dictionary; stop.')

    dict_rows = []
    for r in v01:
        name = r['variable']
        cls = st.classify(name)
        det = details(name, cls)
        derived = by_primary.get(name, [])
        qc_deps = sorted({q for d in cols if d['primary_source'] == name for q in d['qc_dependencies']})
        qc_of = [d['column'] for d in cols if name in d['qc_dependencies']]
        fams = sorted({d['routing_family'] for d in cols if name in d['raw_sources']})
        deps = sorted({s for d in cols if d['primary_source'] == name for s in d['raw_sources']})
        in_allow = cls['inclusion'] in ('INCLUDED_CANDIDATE', 'CONDITIONAL_CANDIDATE')
        if in_allow and not derived:
            raise ArtifactError('Included variable without derived column; stop.')
        if not in_allow and derived:
            raise ArtifactError('Excluded variable has a derived column; stop.')
        transform = '; '.join(d['column'] + ': ' + d['rule'] for d in cols if d['primary_source'] == name)
        row = dict(r)
        row.update({
            'block': cls['block'],
            'decision': cls['inclusion'],
            'transformation': transform or 'NONE',
            'reason': cls['rationale'],
            'evidence': '; '.join(filter(None, [r.get('evidence', ''), cls['decision_ids']])),
            'status': 'LOCKED_PROTOCOL' if cls['role'] in LOCKED_ROLES else 'DRAFT_R1_PENDING_D2',
            'allowlist_status': ('CONDITIONAL_IN_DRAFT_ALLOWLIST' if cls['inclusion'] == 'CONDITIONAL_CANDIDATE'
                                 else 'IN_DRAFT_ALLOWLIST' if in_allow else 'NOT_IN_ALLOWLIST'),
            'v02_role': cls['role'],
            'v02_inclusion': cls['inclusion'],
            'v02_block': cls['block'],
            'decision_ids': cls['decision_ids'],
            'decision_rationale': cls['rationale'],
            **det,
            'deterministic_transform': transform or 'NONE',
            'no_transform_reason': '' if transform else cls['rationale'],
            'raw_dependencies': '|'.join(deps),
            'qc_dependencies': '|'.join(qc_deps),
            'qc_dependency_of': '|'.join(qc_of),
            'derived_columns': '|'.join(derived),
            'used_as_dependency_in': '|'.join(by_dep.get(name, [])),
            'permutation_group_source': '|'.join(sorted({d['source_group'] for d in cols if d['primary_source'] == name})),
            'permutation_group_family': '|'.join(fams),
            'post_clearance_qc': qc_for(name, cls),
            'evidence_v02': f"{cls['decision_ids']}; questionnaire p.{r.get('questionnaire_page', '')}; SAV metadata; issue {r.get('issue_ids', '') or 'none'}",
            'd2_status': 'PENDING_D2' if cls['role'] not in LOCKED_ROLES else 'LOCKED_BY_PROTOCOL',
        })
        dict_rows.append(row)

    allow_rows, tmap_rows, perm_rows = [], [], []
    for d in cols:
        first = st.BLOCK_ORDER.index(d['block'])
        allow_rows.append({
            'derived_column': d['column'], 'first_block': d['block'],
            **{f'in_{b}': int(i >= first) for i, b in enumerate(st.BLOCK_ORDER)},
            'candidate_status': 'CORE' if d['candidate'] == 'CORE' else 'CONDITIONAL',
            'kind': d['kind'], 'raw_sources': '|'.join(d['raw_sources']),
            'qc_dependencies_not_inputs': '|'.join(d['qc_dependencies']), 'decision_ids': d['decision_ids'],
            'status': 'DRAFT_NOT_LOCKED_PENDING_D2'})
        tmap_rows.append({
            'derived_column': d['column'], 'layer': 'deterministic (shared by Poisson and HGB; applied before any split-dependent step)',
            'raw_sources': '|'.join(d['raw_sources']), 'qc_dependencies_not_inputs': '|'.join(d['qc_dependencies']),
            'deterministic_rule': d['rule'], 'kind': d['kind'],
            'poisson_learned_ops': d['poisson_ops'], 'hgb_learned_ops': d['hgb_ops'],
            'learned_ops_note': 'fitted inside each training fold only (protocol 5); fresh clone per fit',
            'decision_ids': d['decision_ids']})
        perm_rows.append({
            'derived_column': d['column'], 'block': d['block'], 'candidate_status': d['candidate'],
            'group_source': d['source_group'],
            'secondary_sources': '|'.join(x for x in d['raw_sources'] if x != d['source_group'] and d['source_group'] != 'SD_9_SET'),
            'group_routing_family': d['routing_family'], 'group_block_increment': d['block'],
            'additivity_note': ADDITIVITY_NOTE,
            'interpretation_note': CROSS_SOURCE_NOTE
                                   if any(x != d['source_group'] for x in d['raw_sources']) and d['source_group'] != 'SD_9_SET' else ''})

    q_by = {r['variable']: r for r in v01}
    e2_rows = []
    for name in sorted(st.feature_sources()):
        cls = st.classify(name)
        if cls['block'] not in ('E1', 'E2'):
            continue
        det = details(name, cls)
        e2_rows.append({
            'raw_variable': name, 'block': cls['block'], 'role': cls['role'],
            'question_meaning': q_by[name].get('question', ''),
            'time_window': det['reference_period'], 'universe_routing': det['routing_rule_v02'],
            'mode': gm_mode(name) if name.startswith('GM_') else 'not mode-specific',
            'codes': det['valid_codes_v02'], 'special_codes': det['special_codes_v02'], 'unit': det['unit'],
            'sample1_available': 'yes', 'sample2_available': 'yes (questionnaire section not sample-restricted)',
            'same_semantics': 'yes: one SAV column and one value-label set for both subsamples; same questionnaire item',
            'transform_function': 'semantic_transforms.apply_transforms (no sample-specific branch for E1/E2)',
            'derived_columns': '|'.join(by_primary.get(name, [])) or 'none (QC dependency only, not a model input)',
            'evidence': 'questionnaire + SAV metadata; 03.1 routing checks hold on the whole file (no sample split); no sample-2 distribution used',
            'sample2_procedure': ('assignment 5 only, after final selection: QC-02S and QC-03..QC-14 (QC-15 retired, R1-15) and '
                                  'QC-W1..W6 on eligible sample 2, then '
                                  'transform/predict with the main-sample pipeline; never used for model or feature selection; '
                                  'FAIL stops E2 validation only')})

    qc_rows = [{'check_id': cid, 'severity': st.QC_SEVERITY[cid],
                'stage': st.QC_STAGE.get(cid, '2 main cohort (before split); sample 2 again at stage 5' if scope == 'both'
                                         else '2 main cohort (before split)'),
                'scope': scope, 'rule': rule, 'implemented_in': impl,
                'severity_rationale': st.QC_RATIONALE.get(cid, 'can affect eligibility, target, routing or structural zeros, '
                                                              'or the integrity of later steps'),
                'fail_action': (st.QC_FAIL_ACTION['warn'] if cid.startswith('QC-W')
                                else st.QC_FAIL_ACTION.get(cid, st.QC_FAIL_ACTION['default'])),
                'revision': 'R1' if cid in ('QC-09', 'QC-10', 'QC-12', 'QC-15', 'QC-W4', 'QC-W5', 'QC-W6') else 'P1.3',
                'sample2_action': st.QC_FAIL_ACTION['sample2'] if scope == 'both' else 'not applicable',
                'output_policy': st.OUTPUT_POLICY,
                'when': 'only after clearance; no model or feature decision from these counts'}
               for cid, scope, rule, impl in st.QC_CHECKS]

    out_dir.mkdir(exist_ok=True)
    write_csv(paths['dictionary'], v01_fields + V02_FIELDS, dict_rows)
    write_csv(paths['allowlist'], list(allow_rows[0].keys()), allow_rows)
    write_csv(paths['transform_map'], list(tmap_rows[0].keys()), tmap_rows)
    write_csv(paths['e2_map'], list(e2_rows[0].keys()), e2_rows)
    write_csv(paths['permutation'], list(perm_rows[0].keys()), perm_rows)
    write_csv(paths['qc'], list(qc_rows[0].keys()), qc_rows)
    if sha256(dict_v01) != before:
        raise ArtifactError('Dictionary v0.1 changed during run; stop.')

    def count(key):
        out = {}
        for r in dict_rows:
            out[r[key]] = out.get(r[key], 0) + 1
        return dict(sorted(out.items()))

    blocks = {}
    for b in st.BLOCK_ORDER:
        core = [d for d in cols if st.BLOCK_ORDER.index(d['block']) <= st.BLOCK_ORDER.index(b)]
        blocks[b] = {
            'raw_core': len({x for d in core if d['candidate'] == 'CORE' for x in d['raw_sources']}),
            'raw_conditional': len({s for d in core if d['candidate'] != 'CORE' for s in d['raw_sources']}),
            'derived_core': sum(1 for d in core if d['candidate'] == 'CORE'),
            'derived_conditional': sum(1 for d in core if d['candidate'] != 'CORE')}
    return {'variables': len(dict_rows), 'unique_variables': len(set(names)), 'v02_inclusion': count('v02_inclusion'),
            'v02_role': count('v02_role'), 'blocks_cumulative': blocks, 'derived_columns_total': len(cols),
            'qc_checks': len(qc_rows), 'e2_map_rows': len(e2_rows), 'allowlist_locked': False,
            'dictionary_v01_unchanged': True, 'participant_rows_read': 0, 'revision': 'R1'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-no-participant-data', required=True, action='store_true')
    p.parse_args(argv)
    try:
        report = build()
    except Exception as exc:
        msg = str(exc) if isinstance(exc, (ArtifactError, st.SpecError)) else type(exc).__name__
        print(json.dumps({'status': 'FAILED', 'reason': msg}, ensure_ascii=True))
        return 1
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
