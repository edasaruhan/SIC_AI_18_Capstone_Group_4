"""Deterministic semantic layer: variable classification, derived-column specification,
deterministic transforms and post-clearance quality checks (QC).

Status: P1 closure version plus semantic revision R1 (05.12.2026, owner-approved after the P2.1 INGEST_QC stop
and QC_DIAGNOSE): R1-09 GM_4a (with B01), R1-10 GM_4.1, R1-12 undocumented E1 codes, R1-15 SD_9 excluded and
QC-15 retired. Real-data use requires the owner's authorization (scripts/p2_cli.py).

Design rules (protocol v1.0 section 5, decisions P1-01..P1-21):
- variable-specific special codes only; there is no generic 99 replacement;
- true non-participation (structural zero), structural non-applicability and nonresponse are kept
  apart; non-applicability / nonresponse become NaN with fixed 0/1 indicator columns;
- any routing conflict stops the run (QualityControlError); nothing is silently corrected;
- the same E1/E2 transform is applied to both subsamples (no sample-specific branch);
- learned operations (imputation, scaling, one-hot) are NOT done here; they belong to the
  family-specific pipelines fitted on training folds only.
"""
import re

import numpy as np
import pandas as pd

AGE = 'SD_2_NÚM'
MODES = ('off', 'on')
GM1 = {'off': 'GM_1a', 'on': 'GM_1b'}
GM4A_ITEMS = {'off': list(range(1, 11)), 'on': list(range(1, 12))}     # .98 excluded (P1-10); .11 online only
GB_A1_INCLUDED = [i for i in range(1, 26) if i not in (2, 4, 9, 14, 25)]  # locked .2/.4/.9/.25; P1-16 .14
GB_A2_ITEMS = list(range(1, 11))
SD9_ITEMS = [f'SD_9.{i}' for i in range(1, 8)]
SD9_AUX = 'SD_9.9'
TARGET_ITEMS = [f'OG_5.{i}A' for i in range(1, 8)]
FREQ_VALID = [1, 2, 3, 4, 5, 6, 7]

TOKENS = {
    'REGION': {1: 'NORTH', 2: 'CENTER', 3: 'LISBON', 4: 'ALENTEJO', 5: 'ALGARVE', 6: 'AZORES', 7: 'MADEIRA'},
    'SD_1': {1: 'MALE', 2: 'FEMALE', 3: 'NONBINARY_OTHER', 4: 'NONRESPONSE'},   # 4: questionnaire only
    'SD_4': {1: 'SINGLE', 2: 'MARRIED_PARTNER', 3: 'DIVORCED', 4: 'WIDOWED'},
    'SD_5': {1: 'SELF_EMPLOYED', 2: 'EMPLOYEE', 3: 'UNEMPLOYED', 4: 'DOMESTIC', 5: 'STUDENT'},
    # SAV order is reversed relative to the questionnaire (issue I-10); meanings follow SAV labels
    'SD_8': {1: 'MORE_THAN_ENOUGH', 2: 'JUST_ENOUGH', 3: 'LESS_THAN_ENOUGH', 4: 'MUCH_LESS_THAN_ENOUGH',
             7: 'NONRESPONSE', 9: 'NONRESPONSE'},
}
BLANK_TOKEN = {'REGION': 'MISSING', 'SD_1': 'MISSING', 'SD_4': 'MISSING', 'SD_5': 'MISSING',
               'SD_8': 'NONRESPONSE'}   # K04: refusal, don't know and unanswered form one category
ORDINAL_E1 = {'SD_3': [1, 2, 3, 4], 'SD_3a_FATHER': [1, 2, 3, 4], 'SD_3b_MOTHER': [1, 2, 3, 4]}
UNDOC_TOKEN = 'UNDOCUMENTED_CODE'   # R1-12: documented meaning unknown; distinct from MISSING / NONRESPONSE
UNDOC_NOMINAL = ('REGION', 'SD_4', 'SD_5')
HOUSEHOLD_RANGE = (1, 97)   # precautionary technical control range (two-digit field; 98/99 may be codes); not a validated limit

POISSON_OPS = {
    'continuous': "SimpleImputer(strategy='median', keep_empty_features=True) -> StandardScaler",
    'count': "SimpleImputer(strategy='median', keep_empty_features=True) -> StandardScaler",
    'ordinal': "SimpleImputer(strategy='median', keep_empty_features=True) -> StandardScaler",
    'binary_nan': "SimpleImputer(strategy='median', keep_empty_features=True); no scaling",
    'binary': 'passthrough 0/1; no scaling',
    'indicator': 'passthrough 0/1; no scaling',
    'nominal': "OneHotEncoder(handle_unknown='ignore', drop=None, dense) fitted on training fold",
}
HGB_OPS = {
    'continuous': 'passthrough; native NaN; no scaling',
    'count': 'passthrough; native NaN; no scaling',
    'ordinal': 'passthrough; native NaN; no scaling',
    'binary_nan': 'passthrough; native NaN',
    'binary': 'passthrough 0/1',
    'indicator': 'passthrough 0/1',
    'nominal': "same dense OneHotEncoder(handle_unknown='ignore', drop=None) fitted on training fold; categorical_features=None",
}


class QualityControlError(RuntimeError):
    """Stop: a predefined quality check failed. Message lists check ids only (no rows, no values)."""


class SpecError(RuntimeError):
    """Specification or schema problem (fixed message)."""


# ---------------------------------------------------------------- derived-column specification
def _col(column, block, kind, sources, family, rule, decisions, candidate='CORE', group=None, qc_deps=()):
    # source_group: permutation unit at source level; shared nonresponse mechanisms form one group
    # qc_dependencies: fields read only by quality checks for this column; never model inputs
    return dict(column=column, block=block, kind=kind, raw_sources=tuple(sources), primary_source=sources[0],
                source_group=group or sources[0], qc_dependencies=tuple(qc_deps),
                routing_family=family, rule=rule, decision_ids=decisions, candidate=candidate,
                poisson_ops=POISSON_OPS[kind], hgb_ops=HGB_OPS[kind])


def derived_columns():
    """Ordered list of deterministic-layer output columns (pre-encoder)."""
    c = []
    c.append(_col('SD_2_NUM', 'E1', 'continuous', [AGE], 'FAM_AGE',
                  'integer age in years, unchanged (cohort 19-34)', 'IMP-E1-AGE; protocol 1'))
    c.append(_col('REGION_cat', 'E1', 'nominal', ['REGION'], 'FAM_REGION',
                  'codes 1-7 -> region tokens; blank -> MISSING; other integer code -> UNDOCUMENTED_CODE '
                  '(meaning unknown, R1-12); non-integer -> QC stop', 'IMP-E1-REGION; K04; R1-12'))
    c.append(_col('SD_1_cat', 'E1', 'nominal', ['SD_1'], 'FAM_SD_1',
                  '1 MALE, 2 FEMALE, 3 NONBINARY_OTHER, 4 NONRESPONSE (questionnaire code; not claimed observed); '
                  'blank -> MISSING; other codes -> QC stop', 'P1-05'))
    for v in ('SD_3', 'SD_3a_FATHER', 'SD_3b_MOTHER'):
        c.append(_col(v, 'E1', 'ordinal', [v], f'FAM_{v}',
                      'codes 1-4 unchanged; blank -> NaN; other integer code -> NaN (never used as an ordinal value, '
                      'R1-12); non-integer -> QC stop', 'IMP-E1-EDU; R1-12'))
        c.append(_col(f'{v}_NR', 'E1', 'indicator', [v], f'FAM_{v}', '1 if blank (no response recorded), else 0', 'IMP-E1-EDU'))
        c.append(_col(f'{v}_UNDOC', 'E1', 'indicator', [v], f'FAM_{v}',
                      '1 if an undocumented integer code (meaning unknown; not nonresponse, not missing), else 0', 'R1-12'))
    c.append(_col('SD_4_cat', 'E1', 'nominal', ['SD_4'], 'FAM_SD_4', 'codes 1-4 -> tokens; blank -> MISSING; other integer '
                  'code -> UNDOCUMENTED_CODE (R1-12); non-integer -> QC stop', 'IMP-E1-MARITAL; R1-12'))
    c.append(_col('SD_5_cat', 'E1', 'nominal', ['SD_5'], 'FAM_SD_5', 'codes 1-5 -> tokens; blank -> MISSING; other integer '
                  'code -> UNDOCUMENTED_CODE (R1-12); non-integer -> QC stop', 'IMP-E1-EMPLOY; R1-12'))
    c.append(_col('SD_7', 'E1', 'count', ['SD_7'], 'FAM_SD_7',
                  'integer persons unchanged within the precautionary technical control range 1-97; blank -> NaN; '
                  '0, 98, 99, non-integer or other -> QC stop (98/99 never treated as missing)', 'IMP-E1-HOUSEHOLD'))
    c.append(_col('SD_7_NR', 'E1', 'indicator', ['SD_7'], 'FAM_SD_7', '1 if blank (nonresponse), else 0', 'IMP-E1-HOUSEHOLD'))
    c.append(_col('SD_8_cat', 'E1', 'nominal', ['SD_8'], 'FAM_SD_8',
                  'SAV 1 MORE_THAN_ENOUGH, 2 JUST_ENOUGH, 3 LESS_THAN_ENOUGH, 4 MUCH_LESS_THAN_ENOUGH; '
                  '7, 9 and blank -> NONRESPONSE; unlabelled 5 or other -> QC stop', 'P1-04; K04'))
    c.append(_col('GM_1a', 'E2', 'binary', ['GM_1a'], 'FAM_GM_off', '1 yes -> 1, 2 no -> 0', 'P1-14'))
    c.append(_col('GM_1b', 'E2', 'binary', ['GM_1b'], 'FAM_GM_on', '1 yes -> 1, 2 no -> 0', 'P1-14'))
    for m in MODES:
        g1, fam = GM1[m], f'FAM_GM_{m}'
        c.append(_col(f'GM_2_{m}', 'E2', 'ordinal', [f'GM_2_{m}', g1], fam,
                      f'codes 1-7 -> 0-6; {g1}=2 -> structural 0 (no lifetime participation in mode); 99 -> NaN', 'P1-14'))
        c.append(_col(f'GM_2_{m}_NR', 'E2', 'indicator', [f'GM_2_{m}'], fam, '1 if code 99', 'P1-14'))
        c.append(_col(f'GM_3a_{m}', 'E2', 'ordinal', [f'GM_3a_{m}', g1], fam,
                      f'codes 1-7 -> 0-6; {g1}=2 -> structural 0; 99 -> NaN (99 is not participation)', 'P1-14; protocol 1 filter'))
        c.append(_col(f'GM_3a_{m}_NR', 'E2', 'indicator', [f'GM_3a_{m}'], fam, '1 if code 99', 'P1-14'))
        c.append(_col(f'GM_3b_{m}', 'E2', 'ordinal', [f'GM_3b_{m}', g1, f'GM_3a_{m}'], fam,
                      f'codes 1-7 -> 0-6; {g1}=2 or GM_3a_{m}=1 -> structural 0 (no participation in a longer period); 99 -> NaN', 'P1-14'))
        c.append(_col(f'GM_3b_{m}_NR', 'E2', 'indicator', [f'GM_3b_{m}'], fam, '1 if code 99', 'P1-14'))
        route = [g1, f'GM_3a_{m}', f'GM_3b_{m}']
        for k in GM4A_ITEMS[m]:
            item = f'GM_4a.{k}_{m}'
            c.append(_col(item, 'E2', 'ordinal', [item] + route, fam,
                          f'any recorded code 1-7 -> 0-6 whatever the routing (R1-09); blank: {g1}=2 -> structural 0; '
                          f'GM_3a_{m}=1 -> structural 0 only if no item of the mode reports 2-7 (else NaN, B01); '
                          f'GM_3b_{m}=1 or routed -> NaN, never 0', 'P1-09; R1-09; B01'))
            c.append(_col(f'{item}_NR', 'E2', 'indicator', [item] + route, fam,
                          '1 if no response is recorded for the item and no structural zero applies and the mode is not '
                          'NOT_ASKED; it states only that a response is absent (no claim that the item was asked, refused '
                          'or why it is blank)', 'P1-09; R1-09; K3; K4'))
        c.append(_col(f'GM_4a_{m}_NOT_ASKED', 'E2', 'indicator', [f'GM_3b_{m}', f'GM_3a_{m}', g1] + list(
                      f'GM_4a.{k}_{m}' for k in GM4A_ITEMS[m]), fam,
                      f'1 if GM_3a_{m} in 2-7/99, GM_3b_{m}=1 and no GM_4a item of the mode is recorded '
                      '(printed skip; recorded answers are used when present)', 'P1-09; R1-09'))
        c.append(_col(f'GM_4.1_{m}', 'E2', 'ordinal', [f'GM_4.1_{m}', g1], fam,
                      f'SAV codes 1-6 unchanged (EUR brackets, calendar 2022); 99 -> NaN; {g1}=2 -> NaN '
                      f'(not applicable; state carried by {g1}); no zero from GM_3a; no conversion to amounts', 'P1-11'))
        c.append(_col(f'GM_4.1_{m}_NR', 'E2', 'indicator', [f'GM_4.1_{m}'], fam, '1 if code 99 (do not know/no response)', 'P1-11'))
        c.append(_col(f'GM_4.1_{m}_BLANK', 'E2', 'indicator', [f'GM_4.1_{m}', g1], fam,
                      f'1 if {g1}=1 and no response is recorded (blank); does not state whether the item was skipped in '
                      f'administration or left unanswered; {g1}=2 -> 0 (structural, state carried by {g1})', 'R1-10'))
    for k in GB_A1_INCLUDED:
        v = f'GB_A1.{k}'
        dec = {13: 'P1-15', 21: 'P1-17', 22: 'P1-18', 23: 'P1-19'}.get(k, 'P1-E3-SET')
        c.append(_col(v, 'E3', 'ordinal', [v], f'FAM_{v}', 'codes 1-7 unchanged; no reverse coding; no scale score', dec))
    for k in GB_A2_ITEMS:
        v = f'GB_A2.{k}'
        c.append(_col(v, 'E4', 'ordinal', [v], f'FAM_{v}', 'codes 1-5 unchanged; no composite', 'P1-20'))
    return c


BLOCK_ORDER = ('E1', 'E2', 'E3', 'E4')


def block_columns(block, include_conditional=True):
    """Cumulative column list for E1..E4."""
    upto = BLOCK_ORDER[:BLOCK_ORDER.index(block) + 1]
    return [d['column'] for d in derived_columns()
            if d['block'] in upto and (include_conditional or d['candidate'] == 'CORE')]


def feature_sources(include_conditional=True):
    return sorted({s for d in derived_columns() if include_conditional or d['candidate'] == 'CORE'
                   for s in d['raw_sources']})


QC_ONLY_SOURCES = ('SAMPLE', 'F2')   # R1-15: SD_9.9 no longer needed


def required_sources(sample):
    blocks = ('E1', 'E2') if sample == 2 else BLOCK_ORDER
    src = {s for d in derived_columns() if d['block'] in blocks for s in d['raw_sources']}
    return sorted(src | set(QC_ONLY_SOURCES))


# ---------------------------------------------------------------- variable classification (181)
LOCKED_EXCLUSIONS = [
    (r'^QUESTIONNAIRE$', 'K04 identifier'),
    (r'^(COUNTY|DISTRICT)$', 'K04 detailed geography'),
    (r'^TXT_', 'Protocol 5: unnecessary free text'),
    (r'^OG_[234]\.', 'K03 online-only OG_2-OG_4'),
    (r'^OG_5\.\d+J', 'Protocol 5: all OG_5 inputs (youth counterpart)'),
    (r'^GB_A1\.(2|4|9|25)$', 'Scope lock 3.1: conceptual overlap / ambiguous'),
    (r'^GB_C[12]\.', 'Protocol 5: sample-2 health/consequence'),
    (r'^SD_8a$', 'K04 household income'),
]
DECISION_EXCLUSIONS = {
    'SD_6': ('P1-01', 'Meaning of 9999/9999.99 cannot be resolved (protocol 1.5); prevalence is not the reason'),
    'SD_5a': ('P1-02', 'Questionnaire and SAV carry different measurement meanings'),
    'SD_5b': ('P1-03', 'Application universe undocumented; not needed for core demographics'),
    'OG_1': ('P1-08', 'Scope and measurement ambiguity'),
    'GM_4a.98_off': ('P1-10', 'Heterogeneous "other" product category'),
    'GM_4a.98_on': ('P1-10', 'Heterogeneous "other" product category'),
    'GM_4.2_off': ('P1-12', 'Unit not verified; 9999.99 = labelled "Not specified"; a real 99 is an amount, not a code'),
    'GM_4.2_on': ('P1-12', 'Unit not verified; 9999.99 = labelled "Not specified"; a real 99 is an amount, not a code'),
    **{v: ('R1-15', 'SD_9 household items: checkbox-like recording conflicts with the yes/no form; blank is not '
                    '"no"; conditional group excluded by owner decision 15A (QC-15 retired)') for v in SD9_ITEMS},
    SD9_AUX: ('R1-15', 'Prefer-not-to-answer row of the excluded SD_9 group; QC dependency no longer needed'),
    'GB_A1.14': ('P1-16', 'Data minimisation and ethical/interpretive sensitivity (religious practice and gambling ritual in one item); no leakage or legal-necessity claim'),
}

E1_DETAIL = {
    AGE: ('continuous', 'integer years', 'none (filter guarantees 19-34)', 'current', 'years',
          'not applicable within cohort', 'none expected; QC-05 stop if outside 19-34', 'IMP-E1-AGE; protocol 1 (filter + candidate)'),
    'REGION': ('nominal', '1-7 quota regions (NORTH..MADEIRA)', 'undocumented integer codes -> UNDOCUMENTED_CODE (R1-12)',
               'current residence', 'none', 'none', 'blank -> MISSING token', 'IMP-E1-REGION; K04 region only; R1-12'),
    'SD_1': ('nominal', 'SAV 1-3 labelled; questionnaire 4 = prefer not to say', '4 = nonresponse (questionnaire only)', 'current', 'none',
             'none', '4 -> NONRESPONSE token; blank -> MISSING; other -> QC stop', 'P1-05'),
    'SD_3': ('ordinal', '1-4 years-of-education bands', 'undocumented integer codes -> NaN + _UNDOC (R1-12)',
             'completed education', 'band', 'none', 'blank -> NaN + SD_3_NR', 'IMP-E1-EDU; R1-12'),
    'SD_3a_FATHER': ('ordinal', '1-4 years-of-education bands', 'undocumented integer codes -> NaN + _UNDOC (R1-12)',
                     'completed education', 'band', 'none', 'blank -> NaN + indicator', 'IMP-E1-EDU; R1-12'),
    'SD_3b_MOTHER': ('ordinal', '1-4 years-of-education bands', 'undocumented integer codes -> NaN + _UNDOC (R1-12)',
                     'completed education', 'band', 'none', 'blank -> NaN + indicator', 'IMP-E1-EDU; R1-12'),
    'SD_4': ('nominal', '1-4 marital status', 'undocumented integer codes -> UNDOCUMENTED_CODE (R1-12)', 'current', 'none',
             'none', 'blank -> MISSING token', 'IMP-E1-MARITAL; R1-12'),
    'SD_5': ('nominal', '1-5 employment status', 'undocumented integer codes -> UNDOCUMENTED_CODE (R1-12)',
             'current (main job)', 'none', 'none', 'blank -> MISSING token', 'IMP-E1-EMPLOY; R1-12'),
    'SD_7': ('count', 'integer persons; precautionary technical control range 1-97 (not a validated plausibility limit)',
             'none documented; 98/99 possibly codes, so 0/98/99/non-integer are not interpreted (fail closed)', 'current', 'persons',
             'none', 'blank -> NaN + SD_7_NR', 'IMP-E1-HOUSEHOLD'),
    'SD_8': ('nominal', 'SAV 1-4 (reversed vs questionnaire: 1 more than enough .. 4 much less than enough)',
             '7 refuses, 9 does not know; questionnaire 5 has no SAV label', 'current', 'none',
             'none', '7, 9, blank -> NONRESPONSE (K04)', 'P1-04; K04'),
}


def classify(name):
    """Return the v0.2 classification of one original SAV variable; unknown names raise SpecError."""
    for rx, basis in LOCKED_EXCLUSIONS:
        if re.search(rx, name):
            return dict(role='EXCLUDED_LOCKED', inclusion='EXCLUDED_LOCKED', block='none', decision_ids=basis,
                        rationale=basis)
    if re.fullmatch(r'OG_5\.[1-7]A', name):
        return dict(role='TARGET_ONLY', inclusion='TARGET', block='target', decision_ids='Protocol 1; P1-21',
                    rationale='Target item; 1->0, 2-4->1 summed by the cohort/target builder; never a feature. '
                              'OG_5.3A/5.4A meanings differ between questionnaire and SAV labels (I-17); no item-level results.')
    if name == 'SAMPLE':
        return dict(role='FILTER_ONLY', inclusion='FILTER', block='none', decision_ids='Protocol 1',
                    rationale='Subsample indicator; selects the analysis sample; never a feature')
    if name == 'F2':
        return dict(role='ROUTING_QC_ONLY', inclusion='ROUTING_QC_ONLY', block='none', decision_ids='P1-13',
                    rationale='Routing/consistency checks only; no new filter added to the locked cohort')
    if name in DECISION_EXCLUSIONS:
        did, why = DECISION_EXCLUSIONS[name]
        return dict(role='EXCLUDED', inclusion='EXCLUDED', block='none', decision_ids=did, rationale=why)
    if name in E1_DETAIL:
        return dict(role='FILTER_AND_CANDIDATE' if name == AGE else 'CANDIDATE', inclusion='INCLUDED_CANDIDATE',
                    block='E1', decision_ids=E1_DETAIL[name][7], rationale='Core demographic with resolved codes')
    m = re.fullmatch(r'GM_(1a|1b)', name)
    if m:
        return dict(role='CANDIDATE', inclusion='INCLUDED_CANDIDATE', block='E2', decision_ids='P1-14',
                    rationale='Lifetime participation by mode')
    m = re.fullmatch(r'GM_(2|3a|3b)_(off|on)', name)
    if m:
        role = 'FILTER_AND_CANDIDATE' if m.group(1) == '3a' else 'CANDIDATE'
        return dict(role=role, inclusion='INCLUDED_CANDIDATE', block='E2',
                    decision_ids='P1-14' + ('; protocol 1 filter' if m.group(1) == '3a' else ''),
                    rationale='Participation frequency by mode; 99 = variable-specific nonresponse')
    m = re.fullmatch(r'GM_4a\.(\d+)_(off|on)', name)
    if m and int(m.group(1)) in GM4A_ITEMS[m.group(2)]:
        return dict(role='CANDIDATE', inclusion='INCLUDED_CANDIDATE', block='E2', decision_ids='P1-09',
                    rationale='Named product frequency; GM_3b=1 skip is not zero')
    if re.fullmatch(r'GM_4\.1_(off|on)', name):
        return dict(role='CANDIDATE', inclusion='INCLUDED_CANDIDATE', block='E2', decision_ids='P1-11',
                    rationale='Ordinal monthly expenditure bracket (SAV codes, calendar 2022)')
    m = re.fullmatch(r'GB_A1\.(\d+)', name)
    if m and int(m.group(1)) in GB_A1_INCLUDED:
        k = int(m.group(1))
        return dict(role='CANDIDATE', inclusion='INCLUDED_CANDIDATE', block='E3',
                    decision_ids={13: 'P1-15', 21: 'P1-17', 22: 'P1-18', 23: 'P1-19'}.get(k, 'P1-E3-SET'),
                    rationale='Motive/belief item, separate ordinal 1-7; no direct target overlap identified')
    m = re.fullmatch(r'GB_A2\.(\d+)', name)
    if m and int(m.group(1)) in GB_A2_ITEMS:
        return dict(role='CANDIDATE', inclusion='INCLUDED_CANDIDATE', block='E4', decision_ids='P1-20',
                    rationale='Self-reported promotion exposure, past 30 days, ordinal 1-5')
    raise SpecError('Unclassified variable; stop.')


# ---------------------------------------------------------------- post-clearance quality checks
QC_CHECKS = [
    ('QC-00', 'both', 'File integrity: ZIP and SAV SHA-256 and sizes equal config/source.json before and after reading', 'preflight.verify_archive (ingest stage)'),
    ('QC-01', 'both', 'Schema: 181 variables, names and types equal the current data dictionary', 'external (reader stage)'),
    ('QC-02', 'sample1', 'Main-sample eligibility count reproduces 497 (locked filter, protocol 1)', 'external (cohort builder, before split)'),
    ('QC-02S', 'sample2', 'Sample-2 eligibility count reproduces 505 (same locked filter)', 'external (assignment 5, E2 validation stage only)'),
    ('QC-19', 'both', 'Local participant key: non-missing and unique within each subsample; duplicates stop the run. Key choice fixed at the cohort builder (candidate: QUESTIONNAIRE, private manifests only, never a feature or export)', 'external (cohort builder)'),
    ('QC-20', 'both', 'Row order and key list fixed and hashed in a private manifest; row number is never a model input', 'external (cohort builder)'),
    ('QC-21', 'sample1', 'Split manifest: dev/test disjoint, sample 2 disjoint from both, strata min(y,3) feasible, manifest hashed (protocol 2 T01-T03)', 'external (split stage)'),
    ('QC-03', 'both', 'SAMPLE equals the requested subsample for every row', 'run_qc'),
    ('QC-04', 'both', 'F2 = 1 for every eligible row', 'run_qc'),
    ('QC-05', 'both', 'Age integer within 19-34', 'run_qc'),
    ('QC-06', 'both', 'GM_1a and GM_1b in {1,2}, no blank', 'run_qc'),
    ('QC-07', 'both', 'GM_2_m and GM_3a_m blank exactly when GM_1x = 2; non-blank in {1..7, 99}', 'run_qc'),
    ('QC-08', 'both', 'GM_3b_m blank exactly when GM_1x = 2 or GM_3a_m = 1; non-blank in {1..7, 99}', 'run_qc'),
    ('QC-09', 'both', 'R1-09: no GM_4a_m item recorded when GM_1x = 2; every recorded GM_4a_m code in {1..7}', 'run_qc'),
    ('QC-10', 'both', 'R1-10: GM_4.1_m not recorded when GM_1x = 2; every recorded code in {1..6, 99}', 'run_qc'),
    ('QC-11', 'both', 'SD_1 in {1,2,3,4} or blank', 'run_qc'),
    ('QC-12', 'both', 'R1-12: SD_3/SD_3a/SD_3b/SD_4/SD_5/REGION values are integers or blank (documented codes used; '
                      'undocumented integer codes handled by R1-12 and counted by QC-W6)', 'run_qc'),
    ('QC-13', 'both', 'SD_7 integer within the precautionary technical control range 1-97, or blank; 0/98/99/non-integer stop (not treated as missing)', 'run_qc'),
    ('QC-14', 'both', 'SD_8 in {1,2,3,4,7,9} or blank (unlabelled 5 is not interpreted)', 'run_qc'),
    ('QC-15', 'both', 'RETIRED by R1-15 (SD_9 excluded, owner decision 15A); historical definition: SD_9 pattern A or B', 'not run'),
    ('QC-16', 'sample1', 'Included GB_A1 items in {1..7}, no blank', 'run_qc'),
    ('QC-17', 'sample1', 'GB_A2 items in {1..5}, no blank', 'run_qc'),
    ('QC-18', 'both', 'Target items OG_5.1A-7A in {1..4} for every eligible row', 'external (cohort builder)'),
    ('QC-W1', 'both', 'WARN: GM_1x = 1 and GM_2_m = 1 (ever played in mode, no occasions)', 'run_qc'),
    ('QC-W2', 'both', 'WARN: GM_2_m = 1 and GM_3a_m in 2-7 (no lifetime occasion, past-year occasions)', 'run_qc'),
    ('QC-W3', 'both', 'WARN: GM_3a_m and GM_3b_m in 2-7 and GM_3b_m > GM_3a_m (more occasions in 3 months than 12)', 'run_qc'),
    ('QC-W4', 'both', 'WARN (R1-09/B01): GM_3a_m = 1 and a GM_4a_m item in 2-7 (no occasions in 12 months vs product frequency)', 'run_qc'),
    ('QC-W5', 'both', 'WARN (R1-10): GM_1x = 1, GM_3a_m in 2-7/99 and GM_4.1_m not recorded', 'run_qc'),
    ('QC-W6', 'both', 'WARN (R1-12): undocumented integer code in SD_3/SD_3a/SD_3b/SD_4/SD_5/REGION', 'run_qc'),
]
# N10: severity per check. ERROR = stop. WARNING only where the contradiction cannot change
# eligibility, the target, a routing decision or the validity of a structural zero.
QC_SEVERITY = {cid: ('WARNING' if cid.startswith('QC-W') else 'RETIRED' if cid == 'QC-15' else 'ERROR')
               for cid, *_ in QC_CHECKS}
QC_STAGE = {
    'QC-00': '1 ingest', 'QC-01': '1 ingest', 'QC-02': '2 main cohort (before split)', 'QC-19': '2 main cohort (before split)',
    'QC-20': '2 main cohort (before split)', 'QC-21': '3 split manifest', 'QC-02S': '5 assignment 5 (sample 2)',
}
QC_RATIONALE = {
    'QC-W1': ('GM_2 does not route any question and is not used for eligibility, the target or any structural zero '
              '(structural zeros come from GM_1x = 2 or GM_3a = 1); only the GM_2 answer itself is in doubt.'),
    'QC-W2': ('Eligibility (GM_3a 2-7) and all routing use GM_3a, which is answered consistently with GM_1x; the locked '
              'eligibility rule does not involve GM_2. The contradiction questions GM_2 only.'),
    'QC-W3': ('Both answers are in 2-7, so GM_4a is asked either way (GM_3b = 1 is the only routing value) and no '
              'structural zero is involved; eligibility uses GM_3a only.'),
    'QC-W4': ('Audited exception to N10/K04 (B01): the general 12-month answer and a product answer contradict. Both '
              'answers are kept as recorded; no structural zero is imposed on the blank GM_4a items of that mode (NaN '
              'with the missingness indicator instead); eligibility, target and participants are unchanged (eligibility '
              'rests on the reported GM_3a answers; inconsistencies outside the cohort are not examined by R1).'),
    'QC-W5': ('A blank GM_4.1 does not change eligibility, target, routing or a structural zero; it is carried by '
              'GM_4.1_m_BLANK. The count describes recorded blanks only; it does not establish how the item was administered.'),
    'QC-W6': ('Undocumented codes get no meaning: never an ordinal value, no merge with MISSING/NONRESPONSE; they are kept '
              'apart (_UNDOC / UNDOCUMENTED_CODE). Documented codes keep their verified meanings.'),
    'critical': ('Contradictions that do change eligibility, routing or structural zeros are already ERROR checks: '
                 'GM_1x = 2 with GM_2/GM_3a answered (QC-07); GM_3a = 1 with GM_3b answered or GM_3b missing when routed '
                 '(QC-08); GM_4a answered when not routed or all blank when routed (QC-09); GM_1x = 2 with GM_4.1 answered '
                 '(QC-10); F2 != 1 (QC-04); age outside 19-34 (QC-05); target items invalid (QC-18).'),
}
QC_FAIL_ACTION = {
    'default': 'STOP; no correction, no automatic zero, no participant removal, no cause guessing; audited revision and user decision required',
    'QC-15': 'RETIRED (R1-15): not run; SD_9 excluded by owner decision 15A',
    'sample2': 'On sample 2 (assignment 5) any FAIL stops E2 additional validation only; the main model is not changed',
    'warn': 'WARNING only: count recorded locally, values kept as answered, no correction, no participant removal, no new feature',
}
# Disclosure policy for anything leaving the local private area (protocol v1.0 section 6)
OUTPUT_POLICY = ('local private QC logs may hold exact counts; any external report or share follows protocol 6: '
                 'subgroups n >= 30, every displayed cell n >= 10, complementary suppression and cross-output '
                 'disclosure check; otherwise report "<10" or nothing')


def _blank(s):
    return s.isna()


def run_qc(df, sample):
    """Return list of {check_id, status, n}. Aggregate counts only; never row identifiers or values."""
    res = []

    def add(cid, bad, warn=False):
        n = int(np.asarray(bad).sum())
        res.append({'check_id': cid, 'status': ('WARN' if warn else 'FAIL') if n else 'PASS', 'n': n})

    add('QC-03', df['SAMPLE'] != sample)
    add('QC-04', df['F2'] != 1)
    age = df[AGE]
    add('QC-05', age.isna() | (age % 1 != 0) | (age < 19) | (age > 34))
    add('QC-06', ~df['GM_1a'].isin([1, 2]) | ~df['GM_1b'].isin([1, 2]))
    b7, b8, b9, b10 = (pd.Series(False, index=df.index) for _ in range(4))
    w1, w2, w3, w4, w5, w6 = (pd.Series(False, index=df.index) for _ in range(6))
    for m in MODES:
        never = df[GM1[m]] == 2
        r2, r3a, r3b, r41 = df[f'GM_2_{m}'], df[f'GM_3a_{m}'], df[f'GM_3b_{m}'], df[f'GM_4.1_{m}']
        for r in (r2, r3a):
            b7 |= (_blank(r) != never) | (r.notna() & ~r.isin(FREQ_VALID + [99]))
        skip3b = never | (r3a == 1)
        b8 |= (_blank(r3b) != skip3b) | (r3b.notna() & ~r3b.isin(FREQ_VALID + [99]))
        items = df[[f'GM_4a.{k}_{m}' for k in GM4A_ITEMS[m]]]
        invalid = (items.notna() & ~items.isin(FREQ_VALID)).any(axis=1)
        b9 |= (never & items.notna().any(axis=1)) | invalid                       # R1-09
        b10 |= (never & r41.notna()) | (r41.notna() & ~r41.isin([1, 2, 3, 4, 5, 6, 99]))   # R1-10
        w4 |= (r3a == 1) & items.isin(range(2, 8)).any(axis=1)
        w5 |= ~never & (r3a.isin(range(2, 8)) | (r3a == 99)) & r41.isna()
        w1 |= (df[GM1[m]] == 1) & (r2 == 1)
        w2 |= (r2 == 1) & r3a.isin(range(2, 8))
        w3 |= r3a.isin(range(2, 8)) & r3b.isin(range(2, 8)) & (r3b > r3a)
    add('QC-07', b7)
    add('QC-08', b8)
    add('QC-09', b9)
    add('QC-10', b10)
    add('QC-11', df['SD_1'].notna() & ~df['SD_1'].isin([1, 2, 3, 4]))
    bad12 = pd.Series(False, index=df.index)
    for v, valid in (('SD_3', 4), ('SD_3a_FATHER', 4), ('SD_3b_MOTHER', 4), ('SD_4', 4), ('SD_5', 5), ('REGION', 7)):
        integer = df[v].notna() & (df[v] % 1 == 0)
        bad12 |= df[v].notna() & ~integer                                          # R1-12: non-integer stops
        w6 |= integer & ~df[v].isin(range(1, valid + 1))
    add('QC-12', bad12)
    s7 = df['SD_7']
    lo, hi = HOUSEHOLD_RANGE
    add('QC-13', s7.notna() & ((s7 % 1 != 0) | (s7 < lo) | (s7 > hi)))
    add('QC-14', df['SD_8'].notna() & ~df['SD_8'].isin([1, 2, 3, 4, 7, 9]))
    # QC-15 retired by R1-15 (SD_9 excluded); not run.
    if sample == 1:
        a1 = df[[f'GB_A1.{k}' for k in GB_A1_INCLUDED]]
        add('QC-16', ~a1.isin(range(1, 8)).all(axis=1))
        a2 = df[[f'GB_A2.{k}' for k in GB_A2_ITEMS]]
        add('QC-17', ~a2.isin(range(1, 6)).all(axis=1))
    add('QC-W1', w1, warn=True)
    add('QC-W2', w2, warn=True)
    add('QC-W3', w3, warn=True)
    add('QC-W4', w4, warn=True)
    add('QC-W5', w5, warn=True)
    add('QC-W6', w6, warn=True)
    return res


# ---------------------------------------------------------------- deterministic transforms
def _freq(r):
    return (r - 1).where(r.isin(FREQ_VALID))


def _tokens(s, name):
    out = s.map(TOKENS[name]).where(s.notna(), BLANK_TOKEN[name])
    if name in UNDOC_NOMINAL:                       # R1-12: undocumented integer code, meaning unknown
        out = out.where(~(s.notna() & ~s.isin(list(TOKENS[name]))), UNDOC_TOKEN)
    return out.astype(object)


def apply_transforms(df, sample):
    """Deterministic semantic layer for an already eligible cohort frame of one subsample.

    Reads only the required source columns. Stops on any failed QC check (no silent correction).
    Sample 2 returns E1+E2 columns only (E3/E4 not measured there)."""
    if sample not in (1, 2):
        raise SpecError('Sample must be 1 or 2.')
    req = required_sources(sample)
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise SpecError(f'{len(missing)} required source column(s) missing; stop.')
    d = df.loc[:, req].copy()
    qc = run_qc(d, sample)
    failed = [r['check_id'] for r in qc if r['status'] == 'FAIL']
    if failed:
        raise QualityControlError('Quality checks failed: ' + ','.join(failed))

    out = {}   # insertion-ordered; converted once at the end
    out['SD_2_NUM'] = d[AGE].astype(float)
    out['REGION_cat'] = _tokens(d['REGION'], 'REGION')
    out['SD_1_cat'] = _tokens(d['SD_1'], 'SD_1')
    for v, valid in ORDINAL_E1.items():
        out[v] = d[v].where(d[v].isin(valid)).astype(float)
        out[f'{v}_NR'] = d[v].isna().astype(int)
        out[f'{v}_UNDOC'] = (d[v].notna() & ~d[v].isin(valid)).astype(int)
    out['SD_4_cat'] = _tokens(d['SD_4'], 'SD_4')
    out['SD_5_cat'] = _tokens(d['SD_5'], 'SD_5')
    out['SD_7'] = d['SD_7'].astype(float)
    out['SD_7_NR'] = d['SD_7'].isna().astype(int)
    out['SD_8_cat'] = _tokens(d['SD_8'], 'SD_8')
    out['GM_1a'] = (d['GM_1a'] == 1).astype(int)
    out['GM_1b'] = (d['GM_1b'] == 1).astype(int)
    for m in MODES:
        never = d[GM1[m]] == 2
        r2, r3a, r3b, r41 = d[f'GM_2_{m}'], d[f'GM_3a_{m}'], d[f'GM_3b_{m}'], d[f'GM_4.1_{m}']
        out[f'GM_2_{m}'] = _freq(r2).mask(never, 0.0)
        out[f'GM_2_{m}_NR'] = (r2 == 99).astype(int)
        out[f'GM_3a_{m}'] = _freq(r3a).mask(never, 0.0)
        out[f'GM_3a_{m}_NR'] = (r3a == 99).astype(int)
        out[f'GM_3b_{m}'] = _freq(r3b).mask(never | (r3a == 1), 0.0)
        out[f'GM_3b_{m}_NR'] = (r3b == 99).astype(int)
        # R1-09 / B01 / K3 / K4: recorded GM_4a codes are used whatever the routing; blanks get their meaning
        # from the routing state; a structural zero needs non-participation evidence and no contradiction.
        items = d[[f'GM_4a.{k}_{m}' for k in GM4A_ITEMS[m]]]
        answered_any = items.notna().any(axis=1)
        none12 = ~never & (r3a == 1)
        contradiction = none12 & items.isin(range(2, 8)).any(axis=1)        # QC-W4: no structural zero (B01)
        struct0 = never | (none12 & ~contradiction)
        not_asked = ~never & ~none12 & (r3b == 1) & ~answered_any
        for k in GM4A_ITEMS[m]:
            item = f'GM_4a.{k}_{m}'
            ri = d[item]
            out[item] = _freq(ri).mask(struct0 & ri.isna(), 0.0)
            out[f'{item}_NR'] = (ri.isna() & ~struct0 & ~not_asked).astype(int)
        out[f'GM_4a_{m}_NOT_ASKED'] = not_asked.astype(int)
        out[f'GM_4.1_{m}'] = r41.where(r41.isin([1, 2, 3, 4, 5, 6])).astype(float)
        out[f'GM_4.1_{m}_NR'] = (r41 == 99).astype(int)
        out[f'GM_4.1_{m}_BLANK'] = (~never & r41.isna()).astype(int)
    if sample == 1:
        for k in GB_A1_INCLUDED:
            out[f'GB_A1.{k}'] = d[f'GB_A1.{k}'].astype(float)
        for k in GB_A2_ITEMS:
            out[f'GB_A2.{k}'] = d[f'GB_A2.{k}'].astype(float)
    out = pd.DataFrame(out, index=d.index)
    expected = block_columns('E2' if sample == 2 else 'E4')
    if list(out.columns) != expected:
        raise SpecError('Output columns differ from the specification; stop.')
    return out
