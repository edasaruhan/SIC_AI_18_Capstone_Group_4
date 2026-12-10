"""QC runner: the 26 QC definitions mapped to executable code, private run folders with
VALID/INVALID markers, and the stage-1/2 ingest run (QC-00, 01, 02, 18, 19, 20, 03-17, W1-W3).

Rules: an ERROR failure stops the run and marks it INVALID; no correction, no
automatic zero, no participant removal, no feature removal, no alternative seed.
WARNINGs are recorded locally only.
The semantic checks QC-03-17 and W1-W3 are the existing semantic_transforms.run_qc, unchanged.
QC-02S and every sample-2 detailed check are assignment-5 work and cannot be executed here.
"""
import datetime as _dt
import hashlib
import json
import secrets
from pathlib import Path

import pandas as pd

import p2_cohort as co
import p2_config as cfg
import p2_disclosure as disc
import p2_guard as guard
import semantic_transforms as st
from p2_errors import CohortError, DisabledStageError, OutputExistsError, QCStop, SAFE_MESSAGE_TYPES
from p2_reader import read_minimal
from metadata_inventory import InventoryError
from preflight import EXPECTED, IntegrityError, sha256

DEFERRED = 'DEFERRED_ASSIGNMENT5'
SEMANTIC_IDS = [c for c, *_ in st.QC_CHECKS if c not in
                ('QC-00', 'QC-01', 'QC-02', 'QC-02S', 'QC-18', 'QC-19', 'QC-20', 'QC-21')]
QC_IMPL = {
    'QC-00': 'p2_reader.read_minimal -> preflight.verify_archive (before and after)',
    'QC-01': 'p2_reader.check_schema (metadata-only, full 181-variable schema)',
    'QC-02': 'p2_cohort.build_main_cohort (expected 497, compared not forced)',
    'QC-18': 'p2_cohort.target',
    'QC-19': 'p2_cohort.key_candidate_checks / qc19_passes',
    'QC-20': 'p2_cohort.row_order_record + private manifest hash',
    'QC-21': 'p2_split.build_split_plan / qc21_checks',
    'QC-02S': DEFERRED,
}
QC_IMPL.update({c: 'semantic_transforms.run_qc (R1 rules)' for c in SEMANTIC_IDS})
QC_IMPL['QC-15'] = 'RETIRED (R1-15): not run'
SEMANTIC_IDS = [c for c in SEMANTIC_IDS if c != 'QC-15']
ISO_CHECKS = ('ISO-PARTITION', 'ISO-S2-KEY', 'ISO-DISJOINT')   # minimal sample-2 isolation, not QC-02S
# Application code whose hashes every run records and every later stage compares: the P2 code lock
# files plus the reused P0/P1 modules (those are also among the protected files).
CODE_FILES = tuple(cfg.CODE_LOCK_FILES) + ('scripts/semantic_transforms.py', 'scripts/preflight.py',
                                           'scripts/metadata_inventory.py')


def check_registry(qc_table=None, expected_sha256=None):
    """The QC table of the P1 closure, the semantic module and this runner agree on all 26 checks."""
    ids = [c for c, *_ in st.QC_CHECKS]
    if len(ids) != len(set(ids)) or set(ids) != set(QC_IMPL):
        raise QCStop('QC registry differs from the P1 closure definitions; stop.')
    if qc_table is not None:
        if sha256(qc_table) != (expected_sha256 or cfg.binding_hash('qc_table')):
            raise QCStop('QC table hash differs from the P1 closure record; stop.')
        t = pd.read_csv(qc_table, encoding='utf-8-sig', dtype=str, keep_default_na=False)
        if set(t['check_id']) != set(ids) or any(st.QC_SEVERITY[r.check_id] != r.severity for r in t.itertuples()):
            raise QCStop('QC table ids or severities differ from the code; stop.')
    sev = [st.QC_SEVERITY[c] for c in ids]
    return {'checks': len(ids), 'error': sev.count('ERROR'), 'warning': sev.count('WARNING'),
            'retired': sorted(c for c in ids if st.QC_SEVERITY[c] == 'RETIRED'),
            'deferred': sorted(c for c, v in QC_IMPL.items() if v == DEFERRED)}


def run_deferred(check_id):
    raise DisabledStageError(f'{check_id} belongs to assignment 5 (sample 2); not executable in P2.0.')


def run_semantic_qc(frame, sample):
    """Sample-1 semantic QC only. Sample-2 detailed QC is assignment-5 work."""
    if sample != cfg.MAIN_SAMPLE:
        raise DisabledStageError('Sample-2 detailed QC belongs to assignment 5; not executable in P2.0.')
    return st.run_qc(frame, sample)


# ---------------------------------------------------------------- private run folders
def _now():
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def new_run_dir(base, mode):
    base = Path(base)
    d = base / 'runs' / f'{mode}_{_now()}_{secrets.token_hex(3)}'
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(d, name, obj):
    p = Path(d) / name
    try:
        with p.open('x', encoding='utf-8') as f:
            json.dump(obj, f, indent=1, sort_keys=True)
    except FileExistsError:
        raise OutputExistsError('Output file already exists; nothing overwritten.') from None
    return p


def write_csv(d, name, df):
    p = Path(d) / name
    try:
        with p.open('x', encoding='utf-8', newline='') as f:
            df.to_csv(f, index=False, lineterminator='\n')
    except FileExistsError:
        raise OutputExistsError('Output file already exists; nothing overwritten.') from None
    return p


def code_hashes():
    return {f: sha256(cfg.ROOT / f) for f in CODE_FILES}


def finalize_valid(d, mode, files, inputs):
    """Write RUN_VALID.json listing the SHA-256 of every output; only then are outputs usable."""
    rec = {'status': 'VALID', 'mode': mode, 'files': {f: sha256(Path(d) / f) for f in files},
           'inputs': inputs, 'code_sha256': code_hashes(), 'created_utc': _now()}
    return write_json(d, 'RUN_VALID.json', rec)


def mark_invalid(d, mode, reason, failed=()):
    if (Path(d) / 'RUN_VALID.json').exists():
        raise QCStop('Run already finalized; refusing to relabel.')
    write_json(d, 'RUN_INVALID.json', {'status': 'INVALID', 'mode': mode, 'reason': reason,
                                       'failed_checks': list(failed), 'created_utc': _now()})


def verify_valid_run(d, mode, same_code=True):
    """A finished run of the given mode whose listed outputs are unchanged and which was produced by the same
    application code that is running now. Returns (record, marker sha)."""
    d = Path(d)
    marker = d / 'RUN_VALID.json'
    if (d / 'RUN_INVALID.json').exists() or not marker.is_file():
        raise QCStop(f'No valid {mode} run at the given location; stop.')
    rec = json.loads(marker.read_text(encoding='utf-8'))
    if rec.get('status') != 'VALID' or rec.get('mode') != mode:
        raise QCStop(f'Run is not a valid {mode} run; stop.')
    for f, h in rec['files'].items():
        p = d / f
        if not p.is_file() or sha256(p) != h:
            raise QCStop('A run output changed after finalization; stop.')
    if same_code and rec.get('code_sha256') != code_hashes():
        raise QCStop(f'Application code changed since the {mode} run; stop (audited revision and re-run needed).')
    return rec, sha256(marker)


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


# ---------------------------------------------------------------- stage 1-2 ingest run
def _res(cid, status, n=0):
    sev = st.QC_SEVERITY.get(cid, 'ERROR')
    return {'check_id': cid, 'severity': sev, 'status': status, 'n': int(n)}


def _safe_summary(status, results, *, key_status=None, key_checks=None, iso=None, ledger=None, columns=None):
    population = cfg.EXPECTED_MAIN_ELIGIBLE
    checks = disc.qc_safe_checks(results, population)
    if ledger is not None:
        for c in checks:
            if c.get('disclosed_count', '').isdigit():
                entry = [{'population': 'main_cohort', 'measure': c['check_id'] + '_n',
                          'value': int(c['disclosed_count'])}]
                if ledger.record(entry):
                    c['disclosed_count'] = disc.SUPPRESSED
    out = {'stage': 'INGEST_QC', 'status': status, 'checks': checks,
           'failed_checks': [r['check_id'] for r in results if r['status'] == 'FAIL'],
           'warning_checks': [r['check_id'] for r in results if r['status'] == 'WARN'],
           'deferred_checks': ['QC-02S'], 'participant_rows_printed': 0, 'real_fit_attempts': 0,
           'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED', 'output_policy': 'aggregate only; protocol 6 thresholds'}
    if any(r['check_id'] == 'QC-02' for r in results):
        out['eligible_count'] = {'expected': population,
                                 'match': any(r['check_id'] == 'QC-02' and r['status'] == 'PASS' for r in results)}
    if key_status:
        out['key_candidate'] = key_status
    if key_checks is not None:
        out['key_checks'] = key_checks
    if iso is not None:
        out['isolation_checks'] = {k.lower().replace('-', '_'): v for k, v in iso.items()}
    if columns is not None:
        out['columns_loaded'] = columns
    guard.validate_safe_payload(out)
    return out


def run_ingest_qc(archive, out_base, *, expected=EXPECTED, schema=None, reader=None, tmp_root=None,
                  expected_n=cfg.EXPECTED_MAIN_ELIGIBLE, inputs=None, ledger=None):
    """Stage 1-2 on the main sample. Returns (run_dir, safe_summary). Raises QCStop on any ERROR failure
    after writing only the private QC log and RUN_INVALID marker."""
    run_dir = new_run_dir(out_base, 'INGEST_QC')
    results = []

    def stop(reason, failed):
        write_json(run_dir, 'qc_log_private.json', {'results': results, 'reason': reason})
        summary = _safe_summary('INVALID', results, ledger=ledger)
        write_json(run_dir, 'safe_summary.json', summary)
        mark_invalid(run_dir, 'INGEST_QC', reason, failed)
        raise QCStop(reason)

    try:
        raw = read_minimal(archive, expected, schema=schema, reader=reader, tmp_root=tmp_root)
    except SAFE_MESSAGE_TYPES as exc:
        cid = 'QC-00' if isinstance(exc, (IntegrityError, InventoryError)) else 'QC-01'
        results.append(_res(cid, 'FAIL'))
        stop(guard.safe_reason(exc), [cid])
    results += [_res('QC-00', 'PASS'), _res('QC-01', 'PASS')]

    kc = co.key_candidate_checks(raw.main[cfg.KEY_CANDIDATE], raw.s2_keys)
    iso = co.isolation_passes(kc, raw.partition_ok)
    for cid in ISO_CHECKS:
        results.append(_res(cid, 'PASS' if iso[cid] else 'FAIL'))
    if not all(iso.values()):
        stop('Sample isolation checks failed: ' + ','.join(c for c in ISO_CHECKS if not iso[c])
             + '; user decision required, no fallback key.', [c for c in ISO_CHECKS if not iso[c]])

    try:
        cohort = co.build_main_cohort(raw.main, expected_n)
    except CohortError as exc:
        cid = 'QC-18' if 'QC-18' in str(exc) else 'QC-02'
        if cid == 'QC-18':
            results.append(_res('QC-02', 'PASS'))
        results.append(_res(cid, 'FAIL'))
        stop(str(exc), [cid])
    results += [_res('QC-02', 'PASS'), _res('QC-18', 'PASS')]
    s2_keys, columns_loaded = raw.s2_keys, raw.columns_loaded
    del raw

    kc_main = co.key_candidate_checks(cohort.keys, None)
    q19 = co.qc19_passes(kc_main)
    results.append(_res('QC-19', 'PASS' if q19 else 'FAIL'))
    manifest = co.row_order_record(cohort)
    results.append(_res('QC-20', 'PASS'))
    sem = run_semantic_qc(cohort.frame, cfg.MAIN_SAMPLE)
    results += [_res(r['check_id'], r['status'], r['n']) for r in sem]

    failed = [r['check_id'] for r in results if r['status'] == 'FAIL']
    if failed:
        reason = 'Quality checks failed: ' + ','.join(failed) + '; outputs invalid.'
        if 'QC-15' in failed:
            reason += ' QC-15: user decision required on conditional SD_9; nothing excluded automatically.'
        if 'QC-19' in failed:
            reason += ' QC-19: user decision required; no fallback key.'
        stop(reason, failed)

    order_hash = canonical_hash([[int(r), float(k)] for r, k in zip(manifest['source_row'], manifest['key'])])
    files = ['cohort_manifest_private.csv', 's2_isolation_keys_private.csv', 'qc_log_private.json',
             'key_candidate_report_private.json', 'safe_summary.json']
    write_csv(run_dir, files[0], manifest)
    write_csv(run_dir, files[1], pd.DataFrame({'key': sorted(float(k) for k in s2_keys)}))
    write_json(run_dir, files[2], {'results': results, 'row_order_key_sha256': order_hash})
    key_status = 'CANDIDATE_PASSED_CHECKS' if all(kc.values()) and all(kc_main.values()) else 'CANDIDATE_FAILED_CHECKS'
    write_json(run_dir, files[3], {
        'candidate': cfg.KEY_CANDIDATE, 'checks_all_main_rows_and_s2': kc, 'checks_eligible_cohort': kc_main,
        'identity_meaning': 'user review of questionnaire/metadata required', 'decision': 'USER_DECISION_REQUIRED',
        'note': 'never a model input or external output; no automatic fallback key'})
    summary = _safe_summary('VALID', results, key_status=key_status, key_checks=kc_main, iso=iso, ledger=ledger,
                            columns=columns_loaded)
    summary['manifest_hash_recorded'] = True
    guard.validate_safe_payload(summary)
    write_json(run_dir, files[4], summary)
    finalize_valid(run_dir, 'INGEST_QC', files, dict(inputs or {}, row_order_key_sha256=order_hash))
    return run_dir, summary
