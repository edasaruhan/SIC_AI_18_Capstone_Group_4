"""Fixed configuration: paths, seeds, expected counts and processing modes.

Values come from protocol v1.0 (sections 1-2). Nothing here is
derived from participant data. Changing any value requires an audited revision.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
CONFIG = ROOT / 'config'
PRIVATE = ROOT / 'private'
P2_PRIVATE = PRIVATE / 'p2'                          # all P2 run outputs (local, restricted)
PROTECTED_HASHES_FILE = CONFIG / 'p2_protected_hashes.json'
AUTH_TEMPLATE_FILE = CONFIG / 'real_data_authorization.TEMPLATE.json'
CODE_LOCK_FILE = CONFIG / 'p2_code_lock.json'
# Files fixed by the P2 code lock. Templates are excluded: they carry the lock hash themselves.
CODE_LOCK_FILES = ('scripts/p2_config.py', 'scripts/p2_errors.py', 'scripts/p2_guard.py', 'scripts/p2_reader.py',
                   'scripts/p2_cohort.py', 'scripts/p2_qc.py', 'scripts/p2_disclosure.py', 'scripts/p2_split.py',
                   'scripts/p2_allowlist.py', 'scripts/p2_isolation.py', 'scripts/p2_cli.py',
                   'scripts/p2_diagnose.py', 'config/p2_protected_hashes.json')

# ---------------------------------------------------------------- protocol section 1
MAIN_SAMPLE = 1
SAMPLE2 = 2
AGE_MIN, AGE_MAX = 19, 34
GM3A_VALID = (2, 3, 4, 5, 6, 7)
TARGET_VALID = (1, 2, 3, 4)          # 1 -> 0, 2..4 -> 1
EXPECTED_MAIN_ELIGIBLE = 497         # QC-02; mismatch stops
EXPECTED_SAMPLE2_ELIGIBLE = 505      # QC-02S; assignment 5 only (not executable here)
EXPECTED_ROWS = 1993
EXPECTED_COLUMNS = 181
KEY_CANDIDATE = 'QUESTIONNAIRE'      # candidate only; the owner makes the final choice

# ---------------------------------------------------------------- protocol section 2 (T01-T03)
SPLIT_TEST_SIZE = 0.2
SEED_MAIN = 20261204                 # train_test_split random_state
SEED_OUTER = 20261205                # RepeatedStratifiedKFold
SEED_INNER_BASE = 20261300           # inner StratifiedKFold seed = base + j, j = 0..9
SEED_FINAL_INNER = 20261400          # assignment 5 only
OUTER_SPLITS, OUTER_REPEATS = 5, 2
INNER_SPLITS = 3
STRATA_CAP = 3                       # strata = min(y, 3); split only, the regressor gets y = 0..7
EXPECTED_DEV, EXPECTED_TEST = 397, 100

# ---------------------------------------------------------------- processing modes
# Real-data modes that a valid user authorization file may enable.
SEMANTIC_REVISION = 'R1'             # P1 semantic revision R1 (05.12.2026)
REAL_DATA_MODES = ('INGEST_QC', 'SPLIT', 'DEV_MATERIALIZE')
# QC_DIAGNOSE decomposed the four failed pre-R1 INGEST_QC checks QC-09, QC-10, QC-12, QC-15 (run once by the
# owner). Its definitions belong to the pre-R1 rules, so the mode is disabled from R1 on (historical code).
DIAGNOSED_CHECKS = ('QC-09', 'QC-10', 'QC-12', 'QC-15')
# Excluded numeric fields the diagnostic may read for QC only (never a model input).
DIAGNOSTIC_NUMERIC_EXTRA = ('GM_4a.98_off', 'GM_4a.98_on')
# Feature-scope lock: reads no participant data; needs the owner's feature-scope approval record.
ALLOWLIST_LOCK_MODE = 'ALLOWLIST_LOCK'
# Hard-disabled in this code version; no authorization file can enable them.
DISABLED_MODES = ('TEST_FINAL', 'SAMPLE2_VALIDATION', 'FINAL_INNER_SPLIT', 'MODEL_TRAINING', 'QC_DIAGNOSE')

# Disclosure thresholds for anything leaving the private area (protocol v1.0 section 6).
MIN_SUBGROUP = 30
MIN_CELL = 10

# Folders that indicate cloud synchronisation; real-data runs refuse such locations.
SYNC_MARKERS = ('onedrive', 'dropbox', 'google drive', 'googledrive', 'icloud', 'box sync', 'pcloud', 'mega')


def load_protected_hashes(path=PROTECTED_HASHES_FILE):
    """Return {relative path: sha256} from config/p2_protected_hashes.json (protected, never edited by P2 code)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return data['files']


def binding_hash(name, path=PROTECTED_HASHES_FILE):
    """SHA-256 of one binding document, by short name (protocol, clearance, ...)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return data['files'][data['binding'][name]]
