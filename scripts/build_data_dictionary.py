"""Local data dictionary builder: metadata inventory + questionnaire only.

Never opens the SAV file or the raw archive and never reads participant rows. Inputs:
  private/metadata_inventory.csv   (read-only; SHA-256 checked before and after)
  docs/questionnaire_draft.csv     (planning draft, 82 rows)
  docs/questionnaire_source_v0.1.csv (structured from the public questionnaire PDF)
Outputs (local, never overwritten):
  private/data_dictionary_v0.1.csv         one row per original SAV variable
  private/data_dictionary_v0.1_issues.csv  issue register linked through issue_ids
Console output is an aggregate JSON summary only; label texts are never printed.

Mapping is deterministic. Variables without an explicit rule are UNMATCHED; variables whose
meaning cannot be established from questionnaire + metadata are AMBIGUOUS. No inclusion
decision is made and no feature allowlist is created.
"""
import argparse
import csv
import fnmatch
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metadata_inventory import FIELDS as FIELDS19  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'private' / 'metadata_inventory.csv'
DRAFT = ROOT / 'docs' / 'questionnaire_draft.csv'
QSOURCE = ROOT / 'docs' / 'questionnaire_source_v0.1.csv'
OUT_DICT = ROOT / 'private' / 'data_dictionary_v0.1.csv'
OUT_ISSUES = ROOT / 'private' / 'data_dictionary_v0.1_issues.csv'
EXPECTED_INVENTORY_SHA256 = 'df4129b45b175434c2182c065b24052d4607e15da9ad2988a7eb4553c3a28343'
EXPECTED_VARIABLES = 181

EXTRA = ['provenance', 'draft_pattern', 'mapping_rule', 'mapping_status', 'q_item_id',
         'q_note', 'sav_labelled_codes', 'sav_codes_not_in_questionnaire', 'code_check',
         'label_option_check', 'varlabel_check', 'locked_role', 'lock_basis', 'issue_ids',
         'allowlist_status']
OUT_FIELDS = FIELDS19 + EXTRA
ISSUE_FIELDS = ['issue_id', 'topic', 'variables', 'sources', 'finding', 'status', 'decision_needed']
PROVENANCE = ('SAV=sav_*; Q=questionnaire_page,question,valid_codes,special_codes,routing,q_item_id,q_note; '
              'DRAFT=block,decision,reason(draft part); AUDIT=structural_absence,target_overlap,transformation,'
              'evidence,status,checks,issue_ids')

# --- explicit mapping rules ---------------------------------------------------------------
# name -> list of candidate questionnaire items; several candidates are resolved only if exactly
# one candidate's printed options match all SAV value labels, otherwise AMBIGUOUS.
ALIASES = {
    'QUESTIONNAIRE': ['QUESTIONNAIRE_NO'],
    'SAMPLE': ['SUBSAMPLE_DESIGN'],
    'COUNTY': ['MUNICIPALITY'],
    'DISTRICT': ['DISTRICT'],
    'REGION': ['QUOTA_REGION', 'NUTS_II'],
    'SD_2_NÚM': ['SD_2'],
    'SD_3a_FATHER': ['SD_3_FATHER'],
    'SD_3b_MOTHER': ['SD_3_MOTHER'],
    'SD_9.9': ['SD_9.PNTA'],
}
# draft tokens that are not SAV names
DRAFT_TOKEN_REGEX = {
    'Questionnaire no.': r'^QUESTIONNAIRE$',
    'NUTS II': None,                               # no SAV variable expected
    'SD_3 parent education': r'^SD_3[ab]_(FATHER|MOTHER)$',
    'OG_5.*J': r'^OG_5\.\d+J(\.\d+)?$',
}
# meaning not derivable from questionnaire + metadata (see issue register)
AMBIGUOUS_BY_AUDIT = {'SD_5a': 'I-04'}
# discrepancy documented outside value labels, see issue register
DISCREPANCY_BY_AUDIT = {'SD_6': 'I-03', 'OG_5.3A': 'I-17', 'OG_5.4A': 'I-17'}
# questionnaire field is free entry or a design attribute; SAV coding of it is expected
SAV_CODED_FREE_ENTRY = {'MUNICIPALITY', 'DISTRICT', 'SUBSAMPLE_DESIGN', 'QUESTIONNAIRE_NO'}

LOCKED = [
    (r'^QUESTIONNAIRE$', 'EXCLUDE_LOCKED', 'K04 identifier'),
    (r'^(COUNTY|DISTRICT)$', 'EXCLUDE_LOCKED', 'K04 detailed geography'),
    (r'^TXT_', 'EXCLUDE_LOCKED', 'Protocol 5: unnecessary free text'),
    (r'^OG_[234]\.', 'EXCLUDE_LOCKED', 'K03 online-only OG_2-OG_4'),
    (r'^OG_5\.\d+J', 'EXCLUDE_LOCKED', 'Protocol 5: all OG_5 inputs (youth counterpart)'),
    (r'^OG_5\.[1-7]A$', 'TARGET_ONLY', 'Protocol 1: target items'),
    (r'^GB_A1\.(2|4|9|25)$', 'EXCLUDE_LOCKED', 'Scope lock 3.1: conceptual overlap / ambiguous'),
    (r'^GB_C[12]\.', 'EXCLUDE_LOCKED', 'Protocol 5: sample-2 health/consequence'),
    (r'^SD_8a$', 'EXCLUDE_LOCKED', 'K04 household income'),
    (r'^SAMPLE$', 'FILTER_ONLY', 'Protocol 1: subsample; never feature'),
]
LOCKED_RULES = [  # locked rules that do not decide inclusion
    (r'^SD_2_NÚM$', 'FILTER_AND_CANDIDATE', 'Protocol 1: eligibility age 19-34 (integer)'),
    (r'^GM_3a_(off|on)$', 'FILTER_AND_CANDIDATE', 'Protocol 1: eligibility 2-7 in either mode; 99 not participation'),
    (r'^SD_8$', 'CANDIDATE_WITH_LOCKED_RULE', 'K04: codes 7 and 9 form one nonresponse category'),
]
ROW_VERIFIED_03_1 = [r'^GM_1[ab]$', r'^GM_(2|3a|3b)_(off|on)$', r'^OG_[234]\.', r'^OG_5\.', r'^GB_A[12]\.', r'^GB_C[12]\.']
TARGET_OVERLAP = [
    (r'^OG_5\.[1-7]A$', 'TARGET'),
    (r'^OG_5\.\d+J', 'TARGET_COUNTERPART'),
    (r'^GB_A1\.(2|4|9|25)$', 'LOCKED_OVERLAP_OR_AMBIGUOUS'),
    (r'^GB_A1\.(13|14|21|22|23)$', 'PRIORITY_REVIEW (I-09)'),
    (r'^GB_A1\.', 'REVIEW_PENDING'),
    (r'^GB_C2\.', 'CONSEQUENCE_DOMAIN (excluded)'),
]

ISSUES = [
    dict(issue_id='I-01', topic='GM_4.1 expenditure categories', variables=r'^GM_4\.1_(off|on)$',
         sources='Q p.3; SAV value labels; 03.1 6.2',
         finding=('Questionnaire prints codes 1,2,3,4,5,5 with code 3 = "11 to 60" and a second code 5 = "More than 101". '
                  'SAV labels six codes 1-6: codes 1,2,4,5 correspond to the printed options; SAV code 3 is the 41-60 bracket '
                  '(printed "11 to 60" is a typo) and SAV code 6 is "more than 101" (printed as the second 5). Labels carry the euro sign. '
                  'The SAV variable label refers to calendar year 2022 ("last year"), whereas GM_3a refers to the past 12 months. '
                  '99 is not labelled in SAV; the questionnaire defines 99 as do not know/no response (observed in 03.1).'),
         status='PARTIALLY_RESOLVED',
         decision_needed='Code meaning and currency resolved by SAV. Decide how the reference-period difference (2022 vs past 12 months) is described; 99 handling follows protocol (nonresponse, not zero).'),
    dict(issue_id='I-02', topic='GM_4.2 exact monthly amount', variables=r'^GM_4\.2_(off|on)$',
         sources='Q p.3; SAV format and value labels; 03.1 6.2',
         finding=('Questionnaire: exact amount, nonresponse code 9999, no currency printed. SAV: format F9.2; the only labelled value is 9999.99 '
                  '("Not specified"); no currency word or symbol in the variable label; 9999 and 99 are unlabelled. 99 is not a special code in either '
                  'source, so a value of 99 must be kept as a real amount. Currency is probably EUR (GM_4.1 labels, SD_6 wording) but is not documented '
                  'for GM_4.2. Whether an exact 9999 occurs is unknown without a row check.'),
         status='PARTIALLY_RESOLVED',
         decision_needed='Accept or reject EUR as unit for GM_4.2 on indirect evidence; rule for an unlabelled exact 9999 if found after clearance; whether a log1p amount is a candidate at all (protocol 5).'),
    dict(issue_id='I-03', topic='SD_6 weekly money 9999.99', variables=r'^SD_6$',
         sources='Q p.13; SAV format; 03.1 6.2',
         finding=('Questionnaire: euros per week, nonresponse 9999 (spontaneous). SAV: F9.2 with no value labels; 03.1 found 9999.99 in 63.2% of all rows and '
                  'no exact 9999. The meaning of 9999.99 is not documented for SD_6; the GM_4.2 label ("Not specified") is not evidence for SD_6, and the '
                  'frequency is hard to reconcile with a spontaneous-only nonresponse option. Not resolvable from metadata and questionnaire.'),
         status='OPEN_SCIENTIFIC_DECISION',
         decision_needed='Protocol 1.5: if the meaning cannot be resolved, exclude. Confirm exclusion or name a documentary source that resolves the code.'),
    dict(issue_id='I-04', topic='SD_5a coding and SD_5b routing', variables=r'^SD_5[ab]$',
         sources='Q p.13; SAV value labels (keyword-level check); 03.1 6.2',
         finding=('Questionnaire: SD_5a is an open question on main occupation; SD_5b asks performance in that occupation (1-5); routing not printed. '
                  'SAV SD_5a has three labelled codes whose labels describe managerial responsibility for employees (none / 1-5 / 6 or more), '
                  'not an occupation; the SAV variable label still refers to occupation. 99 is unlabelled (observed in 03.1). '
                  'SD_5b codes 1-5 exist; two endpoint labels differ in wording from the questionnaire. Who received SD_5a/SD_5b is not documented.'),
         status='OPEN_SCIENTIFIC_DECISION',
         decision_needed='SD_5a measurement meaning conflicts between sources (AMBIGUOUS). Decide exclusion or acceptance of the SAV meaning; SD_5b routing needs a row-level check after clearance or exclusion.'),
    dict(issue_id='I-05', topic='GM_3a / GM_3b / GM_4a routing', variables=r'^GM_(3a|3b)_(off|on)$|^GM_4a\.',
         sources='Q p.2-3; 03.1 6.3',
         finding=('Printed routing: GM_3a=1 -> GM_4.1 (skips GM_3b and GM_4a); GM_3a 2-7/99 -> GM_3b; GM_3b=1 -> GM_4.1 (skips GM_4a); GM_3b 2-7/99 -> GM_4a. '
                  '03.1 verified GM_3b blank <=> GM_3a blank or 1. Consequence: GM_4a (past-12-month product frequency) is not asked when GM_3b=1, '
                  'even if GM_3a is 2-7, so a blank GM_4a is not "never" for those respondents (K03). GM_4a routing was not row-verified in 03.1. '
                  'GM_4a.11 (loot boxes) exists only online, as printed. 99 in GM_3a/GM_3b is unlabelled in SAV.'),
         status='OPEN_SCIENTIFIC_DECISION',
         decision_needed='E2 handling of GM_4a: explicit structural-absence category, exclusion, or another documented rule; row-level routing verification after clearance.'),
    dict(issue_id='I-06', topic='GM_4b', variables=r'^$',
         sources='Q p.2; SAV variable list',
         finding='GM_4b is named only in the duplication instruction; no GM_4b question is printed and no SAV variable exists.',
         status='RESOLVED_BY_METADATA', decision_needed='None; the draft row has no counterpart.'),
    dict(issue_id='I-07', topic='Repeated representations (age, region, gender, education)',
         variables=r'^(SD_2_NÚM|REGION|DISTRICT|COUNTY|SD_1|SD_3|SD_3a_FATHER|SD_3b_MOTHER)$',
         sources='Q p.1, p.13; SAV variable list and value labels',
         finding=('Age: only SD_2_NÚM (no banded age variable). Region: REGION has 7 codes whose labels match the questionnaire quota-region list '
                  '(including Azores and Madeira); the 5-code NUTS II list printed in the header has no SAV variable; DISTRICT (20) and COUNTY (308) '
                  'are detailed geography. Gender: SD_1 only (no separate quota variable). Education: SD_3 plus SD_3a_FATHER and SD_3b_MOTHER '
                  '(printed as one SD_3 question with two columns). No duplicate representation found.'),
         status='RESOLVED_BY_METADATA',
         decision_needed='None for mapping; REGION is the only region representation (K04). Small regional cells remain a disclosure-review item.'),
    dict(issue_id='I-08', topic='SD_9 household items', variables=r'^SD_9\.',
         sources='Q p.14; SAV variable list and value labels',
         finding=('Questionnaire: seven items plus an unnumbered "Prefer not to answer" row (Yes/No). SAV: SD_9.1-SD_9.7 (codes 1/2) and SD_9.9, which has a '
                  'single labelled code 1 meaning prefer not to answer/no response; SD_9.8 does not exist. How SD_9.1-9.7 are coded when SD_9.9=1 is not documented.'),
         status='PARTIALLY_RESOLVED',
         decision_needed='Nonresponse rule for SD_9 items (separate category vs exclusion); coding when SD_9.9=1 needs a row check after clearance.'),
    dict(issue_id='I-09', topic='GB_A1.13/.14/.21/.22/.23 semantic review', variables=r'^GB_A1\.(13|14|21|22|23)$',
         sources='Q p.9; scope lock 3.1; SAV variable labels (similarity check)',
         finding=('.13 "I have won at other times": past-win expectancy; no direct target equivalent, indirect link to chasing (OG_5.6A). '
                  '.14 "prayed and performed rituals": superstition / illusion of control; no target overlap found. '
                  '.21 "I really need to make money": financial motive; indirect proximity to chasing losses (OG_5.6A) and money items (OG_5.2A, OG_5.4A). '
                  '.22 "might miss the night of my life": urge / fear of missing out; partial proximity to preoccupation (OG_5.1A). '
                  '.23 "play half an hour then leave": stated stopping intention; inverse proximity to OG_5.3A and OG_5.4A and opposite '
                  'direction to the other belief items. The GB_A1 stem has no time frame ("feel/felt").'),
         status='OPEN_SCIENTIFIC_DECISION',
         decision_needed='Keep, exclude, or flag each item; observations are not automatic exclusions.'),
    dict(issue_id='I-10', topic='SD_8 income adequacy coding', variables=r'^SD_8$',
         sources='Q p.14; SAV value labels (option matching)',
         finding=('SAV order is reversed relative to the questionnaire and has four substantive labels: SAV 1 = Q4 "More than enough", SAV 2 = Q3 "Just enough", '
                  'SAV 3 = Q2 "Less than enough", SAV 4 = Q1 "Much less than enough". Q5 "Much more than enough" has no SAV label. '
                  'SAV 7 = refuses, 9 = does not know (not printed in the questionnaire).'),
         status='RESOLVED_BY_METADATA',
         decision_needed='Any ordinal treatment must follow SAV labels (higher code = less adequate). K04 7/9 rule unchanged. Occurrence of unlabelled 5 only checkable after clearance.'),
    dict(issue_id='I-11', topic='SD_1 prefer-not-to-say code', variables=r'^SD_1$',
         sources='Q p.13; SAV value labels',
         finding='Questionnaire code 4 = prefer not to say; SAV labels only codes 1-3.',
         status='NOTED', decision_needed='Rule for an unlabelled 4 if found after clearance (nonresponse, not a gender category).'),
    dict(issue_id='I-12', topic='OG_1 labels', variables=r'^OG_1$',
         sources='Q p.4; SAV value labels; 03.1 6.2',
         finding='Questionnaire: age entered as a number, 99 = no response. SAV labels only codes 2 and 3 (as ages in years); 99 unlabelled (observed in 03.1).',
         status='NOTED', decision_needed='Draft proposes exclusion (not in a locked block); confirm.'),
    dict(issue_id='I-13', topic='Prose scale vs table/SAV codes', variables=r'^(OG_4\.|GB_A1\.|GB_C2\.|GB_A2\.)',
         sources='Q p.4, p.9, p.12; SAV value labels',
         finding='OG_4 prose 1-5 vs SAV 1-7; GB_A1 prose "1 to 5" vs SAV 1-7; GB_C2 prose 0-5 vs SAV 1-7; GB_A2 printed codes incomplete, SAV 1-5.',
         status='RESOLVED_BY_METADATA', decision_needed='None; SAV codes govern (OG_4 and GB_C2 are locked exclusions).'),
    dict(issue_id='I-14', topic='Youth vs adult item order', variables=r'^OG_5\.[34][JA]$',
         sources='Q p.6-7',
         finding='OG_5.3J/5.4J are swapped relative to OG_5.3A/5.4A. Youth items are excluded; the target uses the A items only.',
         status='NOTED', decision_needed='None.'),
    dict(issue_id='I-16', topic='SD_8a household income brackets', variables=r'^SD_8a$',
         sources='Q p.14; SAV value labels',
         finding='Questionnaire: open question on total monthly household income. SAV: seven labelled income brackets plus code 9 = prefers not to answer.',
         status='NOTED', decision_needed='None; locked exclusion (K04).'),
    dict(issue_id='I-17', topic='OG_5.3A / OG_5.4A label order', variables=r'^OG_5\.[34]A$',
         sources='Q p.7-8; SAV variable labels (keyword check)',
         finding=('Adult questionnaire: OG_5.3A = felt bad when trying to reduce/stop; OG_5.4A = spent much more money than planned. '
                  'SAV variable labels are the other way round: the OG_5.3A label concerns spending money and the OG_5.4A label concerns '
                  'feeling bad when reducing/stopping, i.e. the SAV adult labels follow the youth item order (OG_5.3J/5.4J). '
                  'Which source is correct cannot be determined from metadata and questionnaire.'),
         status='OPEN_SCIENTIFIC_DECISION',
         decision_needed=('Target sum (0-7) is unaffected because both items enter the same unweighted count; the locked target is not changed. '
                          'Decide which item meaning is used in item-level documentation and reports, or describe the two items jointly.')),
    dict(issue_id='I-15', topic='Free text fields', variables=r'^TXT_',
         sources='SAV variable list',
         finding='Four string fields; there is no text field for GM_4a.98_on. Contents not read.',
         status='NOTED', decision_needed='None; locked exclusion.'),
]


class DictionaryError(RuntimeError):
    """Builder failure with a fixed message that is safe to print (no labels, no paths)."""


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


STOP = {'to', 'of', 'the', 'a', 'an', 'and', 'or', 'in', 'on', 'eur'}


def tokens(text):
    out = set()
    for t in re.findall(r'[a-z0-9]+', text.lower()):
        if t in STOP:
            continue
        out.add(t[:-1] if len(t) > 3 and t.endswith('s') else t)  # plural-insensitive
    return out


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def num(code):
    x = float(code)
    return int(x) if x == int(x) else x


def parse_options(text):
    out = []
    for part in filter(None, (text or '').split('|')):
        code, _, label = part.partition('=')
        out.append((num(code), label))
    return out


def match_option(label, options, fuzzy=True):
    """Return printed code for a SAV label, or None when not uniquely determined (never guessed).
    Fuzzy matching is used only when every printed code has a printed text."""
    t = tokens(label)
    exact = [c for c, o in options if tokens(o) == t]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1 or not fuzzy:
        return None
    scores = sorted(((jaccard(t, tokens(o)), c) for c, o in options), reverse=True)
    if not scores or scores[0][0] < 0.5:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.2:
        return None
    return scores[0][1]


def label_option_check(value_labels, options, printed_codes=()):
    """Compare SAV value labels with printed option texts. Codes printed without text
    (e.g. middle points of a 1-7 scale) are reported as code_only, not as a mismatch."""
    if not options:
        return 'NO_Q_OPTIONS'
    if not value_labels:
        return 'NO_SAV_LABELS'
    with_text = {c for c, _ in options}
    printed = set(printed_codes) | with_text
    complete = printed <= with_text
    same, diff, unresolved, code_only, not_printed = 0, [], [], [], []
    for code, label in sorted(value_labels.items(), key=lambda kv: float(kv[0])):
        c = num(code)
        m = match_option(label, options, fuzzy=complete)
        if m is not None and m == c:
            same += 1
        elif m is not None:
            diff.append(f'{c}->{m}')
        elif c in with_text:
            unresolved.append(str(c))
        elif c in printed:
            code_only.append(str(c))
        else:
            not_printed.append(str(c))
    parts = [f'same={same}']
    for key, vals in (('recoded', diff), ('unresolved', unresolved), ('code_only', code_only),
                      ('not_printed', not_printed)):
        if vals:
            parts.append(f'{key}=' + ','.join(vals))
    if diff:
        status = 'MISMATCH'
    elif unresolved or not_printed:
        status = 'PARTIAL'
    else:
        status = 'ALL_MATCH'
    return status + ' ' + ' '.join(parts)


def code_check(sav_codes, q_codes):
    s, q = set(sav_codes), set(q_codes)
    if not s and not q:
        return 'BOTH_NONE'
    if not s:
        return 'NO_SAV_VALUE_LABELS'
    if not q:
        return 'NO_Q_CODES'
    if s == q:
        return 'EQUAL'
    if s < q:
        return 'SAV_SUBSET'
    if s > q:
        return 'SAV_SUPERSET'
    return 'DIFFERENT'


def draft_regex(token):
    token = token.strip()
    if token in DRAFT_TOKEN_REGEX:
        return DRAFT_TOKEN_REGEX[token]
    return fnmatch.translate(token).replace('(?s:', '^(?:', 1)


def assign_draft(names, draft):
    owner, unused = {}, []
    for row in draft:
        hit = False
        for token in row['question_or_variable_pattern'].split(';'):
            rx = draft_regex(token)
            if rx is None:
                unused.append(token.strip())
                continue
            matched = [n for n in names if re.match(rx, n)]
            if not matched:
                unused.append(token.strip())
            for n in matched:
                owner.setdefault(n, []).append(row)
            hit = hit or bool(matched)
    return owner, unused


def first(rules, name):
    for rx, *rest in rules:
        if re.search(rx, name):
            return rest
    return None


def map_variable(name, inv_row, q_items):
    vl = json.loads(inv_row['sav_value_labels'] or '{}')
    if name in ALIASES:
        cands = [c for c in ALIASES[name] if c in q_items]
        if len(cands) == 1:
            return cands[0], 'ALIAS'
        fits = [c for c in cands
                if label_option_check(vl, parse_options(q_items[c]['q_option_texts'])).startswith('ALL_MATCH')]
        if len(fits) == 1:
            return fits[0], 'ALIAS_RESOLVED_BY_LABELS'
        return None, 'ALIAS_AMBIGUOUS'
    if name.startswith('TXT_'):
        base = name[4:]
        base = re.sub(r'_(off|on)$', '', base)
        q = base + '_TXT'
        return (q, 'TXT_PREFIX') if q in q_items else (None, 'NO_RULE')
    m = re.match(r'^(.*)_(off|on)$', name)
    if m and m.group(1) in q_items:
        return m.group(1), 'MODE_SUFFIX'
    if name in q_items:
        return name, 'EXACT_NAME'
    return None, 'NO_RULE'


def build(inventory_path=INVENTORY, draft_path=DRAFT, qsource_path=QSOURCE,
          expected_sha=EXPECTED_INVENTORY_SHA256, expected_vars=EXPECTED_VARIABLES,
          out_dict=OUT_DICT, out_issues=OUT_ISSUES):
    out_dict, out_issues = Path(out_dict), Path(out_issues)
    if out_dict.exists() or out_issues.exists():
        raise DictionaryError('Output already exists; not overwritten.')
    before = sha256(inventory_path)
    if before != expected_sha:
        raise DictionaryError('Metadata inventory hash mismatch; stop.')
    inv = read_csv(inventory_path)
    if [k for k in (inv[0].keys() if inv else [])] != FIELDS19:
        raise DictionaryError('Inventory schema differs from the 19-field tool schema; stop.')
    names = [r['variable'] for r in inv]
    if len(names) != expected_vars or len(set(names)) != expected_vars:
        raise DictionaryError('Inventory does not contain the expected unique variables; stop.')
    draft = read_csv(draft_path)
    q_items = {r['q_item_id']: r for r in read_csv(qsource_path)}
    owners, unused_tokens = assign_draft(names, draft)

    rows, conflicts = [], []
    for r in inv:
        name = r['variable']
        vl = json.loads(r['sav_value_labels'] or '{}')
        drows = owners.get(name, [])
        d = drows[0] if len(drows) == 1 else {}
        qid, rule = map_variable(name, r, q_items)
        q = q_items.get(qid, {})
        q_codes = [num(c) for c in filter(None, q.get('q_codes', '').split('|'))] or \
                  [c for c, _ in parse_options(q.get('q_option_texts', ''))]
        q_special = [num(m) for m in re.findall(r'(\d+(?:\.\d+)?)=', q.get('q_special_codes', ''))]
        sav_codes = sorted(num(c) for c in vl)
        extra_codes = [c for c in sav_codes if c not in q_codes and c not in q_special]
        cc = code_check(sav_codes, q_codes) if qid else ''
        lo = label_option_check(vl, parse_options(q.get('q_option_texts', '')), q_codes) if qid else ''

        if qid is None:
            status = 'AMBIGUOUS' if rule == 'ALIAS_AMBIGUOUS' else 'UNMATCHED'
        elif name in AMBIGUOUS_BY_AUDIT:
            status = 'AMBIGUOUS'
        elif name in DISCREPANCY_BY_AUDIT:
            status = 'MATCHED_WITH_DISCREPANCY'
        elif qid in SAV_CODED_FREE_ENTRY:
            status = 'MATCHED'
        elif cc not in ('EQUAL', 'BOTH_NONE') or lo.startswith(('MISMATCH', 'PARTIAL')) or extra_codes:
            status = 'MATCHED_WITH_DISCREPANCY'
        else:
            status = 'MATCHED'

        locked = first(LOCKED, name)
        rule_lock = first(LOCKED_RULES, name)
        role, basis = (locked or rule_lock or ['', ''])
        draft_decision = d.get('decision_status', '')
        if locked and draft_decision != role:
            conflicts.append(name)
        issue_ids = [i['issue_id'] for i in ISSUES if re.search(i['variables'], name)]
        if name in AMBIGUOUS_BY_AUDIT and AMBIGUOUS_BY_AUDIT[name] not in issue_ids:
            issue_ids.append(AMBIGUOUS_BY_AUDIT[name])

        if locked:
            row_status = 'LOCKED_PROTOCOL'
        elif status == 'AMBIGUOUS':
            row_status = 'AMBIGUOUS_REVIEW'
        elif status == 'UNMATCHED':
            row_status = 'UNMATCHED_REVIEW'
        else:
            row_status = 'PENDING_REVIEW'

        verified = any(re.search(rx, name) for rx in ROW_VERIFIED_03_1)
        transformation = 'NOT_DEFINED'
        if role == 'TARGET_ONLY':
            transformation = 'PROTOCOL: 1->0; 2-4->1; summed; no imputation'
        elif name == 'SD_8':
            transformation = 'PROTOCOL K04: 7 and 9 -> one nonresponse category; other mapping NOT_DEFINED'
        overlap = first(TARGET_OVERLAP, name)

        out = {k: r[k] for k in FIELDS19 if k.startswith('sav_') or k == 'variable'}
        out.update({
            'questionnaire_page': q.get('page', ''),
            'question': q.get('q_text', ''),
            'valid_codes': q.get('q_option_texts', '') or q.get('q_codes', ''),
            'special_codes': q.get('q_special_codes', ''),
            'routing': q.get('q_routing', ''),
            'structural_absence': ('03.1 6.3 routing check: 0 violations' if verified
                                   else 'Questionnaire routing only; not row-verified'),
            'target_overlap': overlap[0] if overlap else '',
            'block': d.get('candidate_block', ''),
            'decision': draft_decision,
            'transformation': transformation,
            'reason': ' | '.join(filter(None, [d.get('review_note', ''), f'lock: {basis}' if basis else ''])),
            'evidence': '; '.join(filter(None, [f"Q p.{q['page']}" if q.get('page') else '', 'SAV metadata',
                                                '03.1' if verified else '', ','.join(issue_ids)])),
            'status': row_status,
            'provenance': PROVENANCE,
            'draft_pattern': (drows[0]['question_or_variable_pattern'] if len(drows) == 1
                              else ('MULTIPLE' if drows else 'NONE')),
            'mapping_rule': rule,
            'mapping_status': status,
            'q_item_id': qid or '',
            'q_note': q.get('q_note', ''),
            'sav_labelled_codes': '|'.join(map(str, sav_codes)) if len(sav_codes) <= 20
                                  else f'{len(sav_codes)} codes {sav_codes[0]}-{sav_codes[-1]}',
            'sav_codes_not_in_questionnaire': '|'.join(map(str, extra_codes)) if qid and len(extra_codes) <= 20
                                              else (f'{len(extra_codes)} codes' if qid else ''),
            'code_check': cc,
            'label_option_check': lo,
            'varlabel_check': '',
            'locked_role': role,
            'lock_basis': basis,
            'issue_ids': ','.join(issue_ids),
            'allowlist_status': 'NOT_CREATED',
        })
        rows.append(out)

    if conflicts:
        raise DictionaryError(f'Draft decision conflicts with locked protocol role for {len(conflicts)} variable(s); stop.')

    # variable-label similarity (secondary check): within an item family the mapped item should be the
    # best match on distinctive tokens (tokens shared by most family members are removed)
    def famkey(qid):  # item families: same stem, last numeric component varies (e.g. GB_A1.#, OG_5.#A)
        return re.sub(r'\.\d+([A-Z]?)$', r'.#\1', qid) if re.search(r'\.\d+[A-Z]?$', qid) else qid
    fam = {}
    for qid in q_items:
        fam.setdefault(famkey(qid), []).append(qid)
    inv_by = {r['variable']: r for r in inv}
    mapped = [o for o in rows if o['q_item_id']]
    sav_fam = {}
    for o in mapped:
        sav_fam.setdefault(famkey(o['q_item_id']), []).append(tokens(inv_by[o['variable']]['sav_label']))

    def common(sets):
        if len(sets) < 3:
            return set()
        freq = {}
        for st in sets:
            for t in st:
                freq[t] = freq.get(t, 0) + 1
        return {t for t, n in freq.items() if n > len(sets) / 2}

    for out in mapped:
        qid = out['q_item_id']
        key = famkey(qid)
        members = fam.get(key, [qid])
        drop = common([tokens(q_items[m]['q_text']) for m in members]) | common(sav_fam.get(key, []))
        t = tokens(inv_by[out['variable']]['sav_label']) - drop
        if len(members) > 1:
            scored = sorted(((jaccard(t, tokens(q_items[m]['q_text']) - drop), m) for m in members), reverse=True)
            tie = len(scored) > 1 and scored[0][0] == scored[1][0]
            best = 'TIE' if tie else ('BEST_IS_MAPPED_ITEM' if scored[0][1] == qid else f'BEST_OTHER:{scored[0][1]}')
            out['varlabel_check'] = f'{best} j={scored[0][0]:.2f}'
        else:
            out['varlabel_check'] = f'SINGLE j={jaccard(t, tokens(q_items[qid]["q_text"])):.2f}'

    for out in rows:
        for k, v in out.items():
            if k.startswith('sav_') or k == 'variable':
                continue
            if isinstance(v, str) and v[:1] in ('=', '+', '-', '@'):
                raise DictionaryError('Formula-like cell produced; stop.')

    if sha256(inventory_path) != before:
        raise DictionaryError('Metadata inventory changed during run; stop.')
    out_dict.parent.mkdir(exist_ok=True)
    with out_dict.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with out_issues.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ISSUE_FIELDS)
        w.writeheader()
        w.writerows(ISSUES)
    if sha256(inventory_path) != before:
        raise DictionaryError('Metadata inventory changed during run; stop.')

    count = lambda key: {k: sum(1 for r in rows if r[key] == k) for k in sorted({r[key] for r in rows})}
    mapped_names = set(names)
    return {
        'variables': len(rows), 'unique_variables': len(mapped_names),
        'inventory_rows_equal_dictionary_rows': len(rows) == len(inv),
        'mapping_status': count('mapping_status'), 'row_status': count('status'),
        'locked_role': count('locked_role'), 'mapping_rule': count('mapping_rule'),
        'draft_rows': len(draft), 'draft_tokens_without_sav_variable': sorted(set(unused_tokens)),
        'variables_without_draft_row': sum(1 for r in rows if r['draft_pattern'] == 'NONE'),
        'variables_with_multiple_draft_rows': sum(1 for r in rows if r['draft_pattern'] == 'MULTIPLE'),
        'issues': len(ISSUES), 'allowlist_created': False,
        'inventory_sha256_unchanged': True, 'participant_rows_read': 0,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-metadata-only', required=True, action='store_true')
    p.parse_args(argv)
    try:
        report = build()
    except Exception as exc:  # fixed messages only; no labels or paths
        msg = str(exc) if isinstance(exc, DictionaryError) else type(exc).__name__
        print(json.dumps({'status': 'FAILED', 'reason': msg}, ensure_ascii=True))
        return 1
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
