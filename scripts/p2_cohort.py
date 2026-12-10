"""Deterministic cohort, target and local-key checks (protocol v1.0 section 1).

Main study (sample 1):
- SAMPLE = 1; age integer 19-34; GM_3a_off or GM_3a_on valid 2-7; OG_5.1A-OG_5.7A each 1-4;
- target = sum over the 7 items of (1 -> 0, 2..4 -> 1), integer 0-7; no target imputation;
- F2 is not an eligibility filter (it is checked by QC-04).
The expected eligible count (497) is compared, never forced; a mismatch stops (QC-02).

QUESTIONNAIRE is only a local key CANDIDATE: this module reports missing / uniqueness / integer-meaning /
cross-subsample disjointness checks and never chooses a key or builds a fallback key.
Sample 2: only the minimal key/partition isolation checks (ISO-*) are defined here; its detailed
cohort, target and semantic QC belong to assignment 5.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import p2_config as cfg
import semantic_transforms as st
from p2_errors import CohortError
from p2_reader import _Private


def eligibility_mask(df, sample=cfg.MAIN_SAMPLE):
    age = df[st.AGE]
    age_ok = age.notna() & (age % 1 == 0) & (age >= cfg.AGE_MIN) & (age <= cfg.AGE_MAX)
    gm_ok = df['GM_3a_off'].isin(cfg.GM3A_VALID) | df['GM_3a_on'].isin(cfg.GM3A_VALID)
    tgt_ok = df[st.TARGET_ITEMS].isin(cfg.TARGET_VALID).all(axis=1)
    return (df['SAMPLE'] == sample) & age_ok & gm_ok & tgt_ok


def target(df):
    """0-7 count; defined only when all 7 items are valid (no imputation)."""
    items = df[st.TARGET_ITEMS]
    if not items.isin(cfg.TARGET_VALID).all(axis=None):
        raise CohortError('QC-18 failed: target item outside 1-4 in the cohort; stop.')
    y = (items >= 2).sum(axis=1).astype(int)
    if y.min() < 0 or y.max() > 7:
        raise CohortError('QC-18 failed: target outside 0-7; stop.')
    return y


def strata(y):
    return np.minimum(np.asarray(y, dtype=int), cfg.STRATA_CAP)


@dataclass(repr=False)
class Cohort(_Private):
    frame: pd.DataFrame        # eligible sample-1 rows, key column removed, index = source row position
    y: pd.Series               # 0-7, same index
    keys: pd.Series            # key candidate values, same index (private manifests only)


def build_main_cohort(main, expected_n=cfg.EXPECTED_MAIN_ELIGIBLE):
    """QC-02 + QC-18. Rows stay in source order; nothing is dropped except non-eligible rows."""
    mask = eligibility_mask(main, cfg.MAIN_SAMPLE)
    n = int(mask.sum())
    if n != expected_n:
        raise CohortError('QC-02 failed: main-sample eligible count differs from the expected value; stop.')
    elig = main.loc[mask]
    y = target(elig)
    keys = elig[cfg.KEY_CANDIDATE].copy()
    frame = elig.drop(columns=[cfg.KEY_CANDIDATE])
    return Cohort(frame=frame, y=y, keys=keys)


def key_candidate_checks(keys_main, s2_keys=None):
    """QC-19 inputs and ISO key checks. Booleans only (no values). The decision stays with the user."""
    k = pd.Series(keys_main, dtype=float)
    non_missing = bool(k.notna().all())
    finite = bool(np.isfinite(k.dropna()).all())
    integer = bool(finite and (k.dropna() % 1 == 0).all())
    positive = bool(finite and (k.dropna() > 0).all())
    unique = bool(non_missing and k.is_unique)
    out = {'main_non_missing': non_missing, 'main_unique': unique, 'main_integer_valued': integer,
           'main_positive': positive, 'main_not_constant': bool(k.nunique() > 1)}
    if s2_keys is not None:
        s = pd.Series(s2_keys, dtype=float)
        out['s2_non_missing'] = bool(s.notna().all())
        out['s2_unique'] = bool(out['s2_non_missing'] and s.is_unique)
        out['disjoint_main_s2'] = bool(not set(k.dropna()) & set(s.dropna()))
    return out


def qc19_passes(checks):
    """QC-19 (ERROR): non-missing and unique within the main cohort."""
    return checks['main_non_missing'] and checks['main_unique']


def isolation_passes(checks, partition_ok):
    """ISO checks needed before any split: valid partition, sample-2 keys usable and disjoint."""
    return {'ISO-PARTITION': bool(partition_ok),
            'ISO-S2-KEY': bool(checks.get('s2_non_missing') and checks.get('s2_unique')),
            'ISO-DISJOINT': bool(checks.get('disjoint_main_s2'))}


def row_order_record(cohort):
    """QC-20: source row order strictly increasing; (source_row, key) list for the private manifest."""
    pos = np.asarray(cohort.frame.index, dtype=np.int64)
    if not (np.all(np.diff(pos) > 0) and cohort.keys.index.equals(cohort.frame.index)
            and cohort.y.index.equals(cohort.frame.index)):
        raise CohortError('QC-20 failed: source row order or alignment broken; stop.')
    return pd.DataFrame({'source_row': pos, 'key': cohort.keys.to_numpy(), 'y': cohort.y.to_numpy(),
                         'stratum': strata(cohort.y)})
