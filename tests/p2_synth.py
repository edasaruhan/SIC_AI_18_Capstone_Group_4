"""Fully synthetic population and SAV/ZIP builder for the P2 tests. Invented values only; no project data.

Canary values make leaks detectable: keys start at 7300001 and free-text cells hold 'CANARY_TXT_SECRET'.
"""
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import semantic_transforms as st  # noqa: E402
from preflight import sha256  # noqa: E402
from test_semantic_layer import NAMES, NAN, base_row  # noqa: E402

KEY_START = 7300001
TXT_CANARY = 'CANARY_TXT_SECRET'
SAV_NAME = 'synthetic_p2_survey.sav'
ON_ITEMS = [f'GM_4a.{k}_on' for k in st.GM4A_ITEMS['on']]
OFF_ITEMS = [f'GM_4a.{k}_off' for k in st.GM4A_ITEMS['off']]


def _online(r):
    r.update({'GM_1b': 1, 'GM_2_on': 3, 'GM_3a_on': 3, 'GM_3b_on': 2, 'GM_4.1_on': 2})
    r.update({k: 3 for k in ON_ITEMS})


def eligible_row(i, rng):
    r = base_row(1)
    r[st.AGE] = int(rng.integers(cfg.AGE_MIN, cfg.AGE_MAX + 1))
    for t in st.TARGET_ITEMS:
        r[t] = 1 if rng.random() < 0.55 else int(rng.integers(2, 5))
    kind = i % 6
    if kind == 1:
        _online(r)
    elif kind == 2:                                   # online-only eligibility via GM_3a_on
        _online(r)
        r.update({'GM_3a_off': 1, 'GM_3b_off': NAN})
        r.update({k: NAN for k in OFF_ITEMS})
    elif kind == 3:                                   # GM_4a skipped (GM_3b_off = 1)
        r.update({'GM_3b_off': 1})
        r.update({k: NAN for k in OFF_ITEMS})
    elif kind == 4:                                   # SD_9 declined (pattern B)
        r.update({v: NAN for v in st.SD9_ITEMS})
        r[st.SD9_AUX] = 1
    if i < 12:                                        # QC-W1 + QC-W2 (12 rows, disclosed as a number)
        r['GM_2_off'] = 1
    elif 12 <= i < 16 and kind in (0, 4, 5):          # QC-W3 (< 10 rows)
        r.update({'GM_3a_off': 2, 'GM_3b_off': 5})
    return r


def noneligible_row(i):
    r = base_row(1)
    if i % 4 == 0:
        r[st.AGE] = 18
    elif i % 4 == 1:
        r[st.AGE] = 40
    elif i % 4 == 2:
        r.update({'GM_3a_off': 1, 'GM_3b_off': NAN})
        r.update({k: NAN for k in OFF_ITEMS})
    else:
        r['OG_5.3A'] = NAN
    return r


def population(n_eligible=497, n_noneligible=40, n_s2=60, seed=7):
    rng = np.random.default_rng(seed)
    rows = [eligible_row(i, rng) for i in range(n_eligible)]
    rows += [noneligible_row(i) for i in range(n_noneligible)]
    rows += [base_row(2) for _ in range(n_s2)]
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    df = pd.DataFrame(rows, columns=NAMES)
    df['QUESTIONNAIRE'] = np.arange(KEY_START, KEY_START + len(df), dtype=float)
    txt = [c for c in NAMES if c.startswith('TXT_')]
    for c in NAMES:
        if c not in txt:
            df[c] = df[c].astype(float)
    for c in txt:
        df[c] = TXT_CANARY
    return df


def schema_for(df):
    return [(c, 'string' if c.startswith('TXT_') else 'double') for c in df.columns]


def write_zip(df, folder):
    import pyreadstat
    folder = Path(folder)
    sav = folder / SAV_NAME
    pyreadstat.write_sav(df, str(sav))
    payload = sav.read_bytes()
    zp = folder / 'synthetic_archive.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr('data/' + SAV_NAME, payload)
    sav.unlink()
    expected = dict(zip_sha256=sha256(zp), sav_sha256=hashlib.sha256(payload).hexdigest(), sav_name=SAV_NAME,
                    sav_bytes=len(payload), columns=df.shape[1], rows=len(df))
    return zp, expected


def write_authorization(path, archive_sha, modes, **override):
    a = {'authorization_type': guard.AUTH_TYPE, 'version': 1, 'status': 'AUTHORIZED',
         'authorized_by': 'project_owner', 'date': dt.date.today().isoformat(), 'modes': list(modes),
         'protocol_sha256': cfg.binding_hash('protocol'), 'clearance_sha256': cfg.binding_hash('clearance'),
         'archive_sha256': archive_sha, 'code_lock_sha256': guard.verify_code_lock(),
         'statement': guard.AUTH_STATEMENT}
    a.update(override)
    Path(path).write_text(json.dumps(a), encoding='utf-8')
    return Path(path)


def write_key_decision(path, ingest_sha, **override):
    a = {'decision_type': guard.KEY_TYPE, 'version': 1, 'status': 'KEY_APPROVED', 'approved_by': 'project_owner',
         'date': dt.date.today().isoformat(), 'key': cfg.KEY_CANDIDATE, 'ingest_run_valid_sha256': ingest_sha,
         'statement': guard.KEY_STATEMENT}
    a.update(override)
    Path(path).write_text(json.dumps(a), encoding='utf-8')
    return Path(path)


def write_scope_approval(path, proposal_sha, ingest_sha, key_sha, include_sd9, **override):
    a = {'approval_type': guard.SCOPE_TYPE, 'version': 1, 'status': 'FEATURE_SCOPE_APPROVED',
         'approved_by': 'project_owner', 'date': dt.date.today().isoformat(), 'allowlist_proposal_sha256': proposal_sha,
         'include_conditional_sd9': include_sd9, 'ingest_run_valid_sha256': ingest_sha, 'key_decision_sha256': key_sha,
         'code_lock_sha256': guard.verify_code_lock(), 'statement': guard.SCOPE_STATEMENT}
    a.update(override)
    Path(path).write_text(json.dumps(a), encoding='utf-8')
    return Path(path)


def manifest(n=497, seed=11, p1=0.55):
    """Synthetic cohort manifest (source_row, key, y, stratum) in source order."""
    rng = np.random.default_rng(seed)
    items = np.where(rng.random((n, 7)) < p1, 1, rng.integers(2, 5, size=(n, 7)))
    y = (items >= 2).sum(axis=1)
    rows = np.sort(rng.choice(np.arange(3 * n), size=n, replace=False))
    return pd.DataFrame({'source_row': rows, 'key': np.arange(KEY_START, KEY_START + n, dtype=float), 'y': y,
                         'stratum': np.minimum(y, 3)})
