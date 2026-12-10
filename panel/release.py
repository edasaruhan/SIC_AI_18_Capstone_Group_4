"""Release folder validation for the aggregate-only panel.

The panel displays files exactly as they were exported and reviewed. It never computes, rounds, filters or
combines values. A folder is shown only if every check below passes; otherwise nothing is shown.

Release folder contract
- `panel_release.json` lists every displayed file with its SHA-256. The owner writes it after the per-output
  disclosure review; the synthetic fixture generator writes a synthetic one.
- Only known file names (the DEV_REPORT_EXPORT candidates, manifest excluded) may be listed; every listed file
  must exist with the recorded hash; no other file may be present in the folder.
- CSV files keep the export layout: '#' comment lines (attribution first), then the header in the exact column
  order of scripts/p2_report.py, then the rows in the fixed design order.
- A synthetic release must carry the synthetic marker in every CSV; a real release must not. Real releases
  need `approved_by` and `date`.

Column lists are copied from scripts/p2_report.py (TABLE_SPECS); tests compare them with the source text so a
change there cannot go unnoticed.
"""
import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

RELEASE_FILE = 'panel_release.json'
RELEASE_TYPE = 'YOUTHSHIELD_PANEL_RELEASE'
RELEASE_KEYS = {'release_type', 'version', 'synthetic', 'approved_by', 'date', 'source_stage', 'files'}
SOURCE_STAGES = ('ASSIGNMENT4_DEV_OOF',)
SYNTHETIC_MARKER = 'SYNTHETIC_FIXTURE_NOT_RESULTS'
ATTRIBUTION_TOKENS = ('Farias & Antunes', '10.17605/OSF.IO/JEK2T', 'CC BY 4.0')
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')

BLOCKS = ('E1', 'E2', 'E3', 'E4')
FAMILIES = ('Poisson', 'HGB')
LEARNER_ROWS = tuple((b, f) for b in BLOCKS for f in FAMILIES)
CONTRAST_ROWS = ('E2_Poisson_vs_E1_Poisson', 'E3_Poisson_vs_E2_Poisson', 'E4_Poisson_vs_E3_Poisson',
                 'E2_HGB_vs_E1_HGB', 'E3_HGB_vs_E2_HGB', 'E4_HGB_vs_E3_HGB')
MAIN_CONTRASTS = ('E3_Poisson_vs_E2_Poisson', 'E4_Poisson_vs_E3_Poisson')

# name -> (columns in export order, kind per column). Kinds: label, num (decimal or N/A), int, bool.
TABLES = {
    'learner_mpd': (('block', 'family', 'mpd', 'mpd_ci_low', 'mpd_ci_high', 'mpd_repeat_1', 'mpd_repeat_2', 'mae',
                     'mae_ci_low', 'mae_ci_high'),
                    ('label', 'label') + ('num',) * 8),
    'contrast_delta_mpd': (('contrast', 'main', 'delta_mpd', 'delta_mpd_ci_low', 'delta_mpd_ci_high',
                            'delta_mpd_repeat_1', 'delta_mpd_repeat_2'),
                           ('label', 'bool') + ('num',) * 5),
    'spearman': (('block', 'family', 'spearman', 'spearman_repeat_1', 'spearman_repeat_2', 'defined_repeats'),
                 ('label', 'label', 'num', 'num', 'num', 'int')),
    'calibration_difference': (('block', 'family', 'difference', 'difference_ci_low', 'difference_ci_high',
                                'difference_repeat_1', 'difference_repeat_2'),
                               ('label', 'label') + ('num',) * 5),
    'hgb_train_vs_oof': (('block', 'train_mpd_mean_over_outer', 'oof_mpd'), ('label', 'num', 'num')),
}
FIGURES = ('mpd_by_block.png', 'delta_mpd_forest.png')
ALLOWED_FILES = tuple(f'{t}.csv' for t in TABLES) + FIGURES


def expected_labels(table):
    if table == 'contrast_delta_mpd':
        return [(c,) for c in CONTRAST_ROWS]
    if table == 'hgb_train_vs_oof':
        return [(b,) for b in BLOCKS]
    return [tuple(r) for r in LEARNER_ROWS]


class ReleaseError(Exception):
    """The folder is not shown. `code` names the failed check; messages never quote file contents."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class Table:
    name: str
    comments: list
    columns: tuple
    rows: list            # list of tuples of the exact cell strings


@dataclass
class Release:
    folder: Path
    synthetic: bool
    approved_by: str
    date: str
    source_stage: str
    tables: dict = field(default_factory=dict)      # name -> Table
    figures: dict = field(default_factory=dict)     # file name -> bytes

    @property
    def attribution(self):
        for t in self.tables.values():
            return t.comments[0].lstrip('# ').strip()
        return None


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _is_num(s):
    if s == 'N/A':
        return True
    return re.fullmatch(r'-?\d+\.\d+', s) is not None


def _check_cell(kind, s):
    if kind == 'label':
        return True
    if kind == 'num':
        return _is_num(s)
    if kind == 'int':
        return re.fullmatch(r'\d+', s) is not None
    if kind == 'bool':
        return s in ('true', 'false')
    return False


def parse_table(name, data, synthetic):
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise ReleaseError('CSV_ENCODING', f'{name}: not UTF-8.') from None
    lines = text.split('\n')
    comments = []
    while lines and lines[0].startswith('#'):
        comments.append(lines.pop(0))
    if not comments or not all(tok in comments[0] for tok in ATTRIBUTION_TOKENS):
        raise ReleaseError('CSV_ATTRIBUTION', f'{name}: first comment line must be the data attribution.')
    marked = any(SYNTHETIC_MARKER in c for c in comments)
    if marked != synthetic:
        raise ReleaseError('SYNTHETIC_MARKER', f'{name}: synthetic marker does not match the release flag.')
    reader = list(csv.reader(io.StringIO('\n'.join(lines))))
    reader = [r for r in reader if r]                       # trailing newline
    if not reader:
        raise ReleaseError('CSV_HEADER', f'{name}: header missing.')
    columns, kinds = TABLES[name]
    if tuple(reader[0]) != columns:
        raise ReleaseError('CSV_HEADER', f'{name}: header differs from the export schema.')
    rows = [tuple(r) for r in reader[1:]]
    labels = expected_labels(name)
    if len(rows) != len(labels) or any(len(r) != len(columns) for r in rows):
        raise ReleaseError('CSV_ROWS', f'{name}: row count or width differs from the design.')
    n_label = sum(1 for k in kinds if k == 'label')
    for r, lab in zip(rows, labels):
        if r[:n_label] != lab:
            raise ReleaseError('CSV_ROWS', f'{name}: row labels differ from the fixed design order.')
        if not all(_check_cell(k, s) for k, s in zip(kinds, r)):
            raise ReleaseError('CSV_CELL', f'{name}: a cell has an unexpected format.')
    if name == 'contrast_delta_mpd':
        main = tuple(r[0] for r in rows if r[1] == 'true')
        if main != MAIN_CONTRASTS:
            raise ReleaseError('CSV_CELL', f'{name}: main contrast flags differ from the design.')
    return Table(name, comments, columns, rows)


def _read_manifest(folder):
    p = folder / RELEASE_FILE
    if not p.is_file():
        raise ReleaseError('RELEASE_MISSING', 'Release list is missing; nothing is shown.')
    try:
        m = json.loads(p.read_text(encoding='utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ReleaseError('RELEASE_INVALID', 'Release list is not valid JSON.') from None
    if not isinstance(m, dict) or set(m) != RELEASE_KEYS:
        raise ReleaseError('RELEASE_INVALID', 'Release list fields differ from the contract.')
    if m['release_type'] != RELEASE_TYPE or m['version'] != 1 or not isinstance(m['synthetic'], bool):
        raise ReleaseError('RELEASE_INVALID', 'Release type, version or synthetic flag is invalid.')
    if m['source_stage'] not in SOURCE_STAGES:
        raise ReleaseError('RELEASE_INVALID', 'Unknown source stage.')
    files = m['files']
    if not isinstance(files, dict) or not files:
        raise ReleaseError('RELEASE_INVALID', 'Release list names no files.')
    if any(f not in ALLOWED_FILES for f in files):
        raise ReleaseError('FILE_NOT_ALLOWED', 'Release list names a file outside the panel contract.')
    if any(not isinstance(h, str) or re.fullmatch(r'[0-9a-f]{64}', h) is None for h in files.values()):
        raise ReleaseError('RELEASE_INVALID', 'Every file needs a lowercase SHA-256.')
    if not m['synthetic']:
        if not isinstance(m['approved_by'], str) or not m['approved_by'].strip():
            raise ReleaseError('RELEASE_NOT_APPROVED', 'A real release needs approved_by.')
        if not isinstance(m['date'], str) or not DATE_RE.match(m['date']):
            raise ReleaseError('RELEASE_NOT_APPROVED', 'A real release needs a date (YYYY-MM-DD).')
    return m


def load_release(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ReleaseError('FOLDER_MISSING', 'Release folder not found; nothing is shown.')
    m = _read_manifest(folder)
    present = {p.name for p in folder.iterdir()} - {RELEASE_FILE}
    if present != set(m['files']):
        raise ReleaseError('FOLDER_MISMATCH', 'Folder content differs from the release list.')
    rel = Release(folder, m['synthetic'], m['approved_by'] or '', m['date'] or '', m['source_stage'])
    for name, digest in m['files'].items():
        p = folder / name
        if not p.is_file():
            raise ReleaseError('FOLDER_MISMATCH', 'A listed entry is not a regular file.')
        data = p.read_bytes()                         # read once: hash and parse the same bytes
        if sha256_bytes(data) != digest:
            raise ReleaseError('HASH_MISMATCH', f'{name}: hash differs from the release list.')
        if name.endswith('.csv'):
            t = name[:-4]
            rel.tables[t] = parse_table(t, data, m['synthetic'])
        else:
            if not data.startswith(PNG_SIGNATURE):
                raise ReleaseError('FIGURE_INVALID', f'{name}: not a PNG file.')
            rel.figures[name] = data
    return rel
