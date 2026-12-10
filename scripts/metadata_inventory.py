"""Optional local-only metadata inventory. Never reads participant rows.
Run only if metadata inspection is permitted. Output must be reviewed before sharing.

The SAV member is copied to a private temporary directory under the system temp
folder (per-user, not synced), read with metadataonly=True and removed in a
finally block. Leftover directories from an interrupted run carry a marker file
and are removed at the start of a later run once they are older than 24 hours
(younger ones may belong to an active run and are skipped). Deletion never
follows links: symlinks, junctions, reparse points or unexpected content stop
the run without deleting anything.
"""
import argparse
import csv
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path

from preflight import EXPECTED, IntegrityError, safe_reason, verify_archive

FIELDS = ['variable','sav_label','sav_type','sav_format','sav_value_labels','sav_missing_ranges','questionnaire_page','question','valid_codes','special_codes','routing','structural_absence','target_overlap','block','decision','transformation','reason','evidence','status']
OUTPUT_NAME = 'metadata_inventory.csv'
TEMP_PREFIX = 'ys_meta_'
MARKER = '.youthshield_metadata_tmp'
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / 'private'
ALLOWED_TEMP_FILES = {MARKER, 'source.sav'}
STALE_MIN_AGE_SECONDS = 24 * 3600
REPARSE_POINT = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


class InventoryError(RuntimeError):
    """Inventory failure with a fixed, path-free message that is safe to print."""


def build_rows(meta, expected=EXPECTED):
    if len(meta.column_names) != expected['columns'] or len(set(meta.column_names)) != expected['columns']:
        raise IntegrityError('Unexpected schema; stop.')
    if meta.number_rows is not None and meta.number_rows != expected['rows']:
        raise IntegrityError('Unexpected header row count; stop.')
    for name in meta.column_names:
        def lookup(attr, default):
            return (getattr(meta, attr, None) or {}).get(name, default)
        yield {'variable': name, 'sav_label': lookup('column_names_to_labels',''),
               'sav_type': lookup('readstat_variable_types',''),
               'sav_format': lookup('original_variable_types',''),
               'sav_value_labels': json.dumps(lookup('variable_value_labels',{}),ensure_ascii=False,default=str),
               'sav_missing_ranges': json.dumps(lookup('missing_ranges',[]),ensure_ascii=False,default=str),
               'status': 'PENDING_REVIEW'}


def _is_link_like(path):
    """True for symlinks, Windows junctions and any other reparse point (never followed)."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or (getattr(st, 'st_file_attributes', 0) & REPARSE_POINT):
        return True
    return bool(getattr(Path(path), 'is_junction', lambda: False)())


def _safe_remove_dir(d):
    """Delete one of our temp dirs without following links: only expected regular files, then rmdir.
    Anything unexpected (link, junction, subdirectory, unknown file) stops the run untouched."""
    d = Path(d)
    if _is_link_like(d) or not d.is_dir():
        raise InventoryError('Unsafe temporary entry (link or reparse point); stop.')
    entries = list(os.scandir(d))
    for e in entries:
        if e.name not in ALLOWED_TEMP_FILES or _is_link_like(e.path) or not e.is_file(follow_symlinks=False):
            raise InventoryError('Unexpected content in temporary directory; stop without deleting.')
    for e in entries:
        os.unlink(e.path)
    os.rmdir(d)


def remove_stale_temp(tmp_root=None, min_age_seconds=STALE_MIN_AGE_SECONDS, now=None):
    """Remove leftovers of interrupted runs.

    Only real directories carrying our regular-file marker are considered. Directories younger
    than min_age_seconds are skipped (they may belong to an active run). Links, junctions or
    reparse points with our prefix, or unexpected content, stop the run (InventoryError).
    """
    root = Path(tmp_root) if tmp_root else Path(tempfile.gettempdir())
    now = time.time() if now is None else now
    removed = skipped_recent = 0
    for d in sorted(root.glob(TEMP_PREFIX + '*')):
        if _is_link_like(d):
            raise InventoryError('Unsafe temporary entry (link or reparse point); stop.')
        if not d.is_dir():
            continue
        marker = d / MARKER
        if not marker.exists() or _is_link_like(marker) or not marker.is_file():
            continue  # not created by this tool
        if now - os.lstat(marker).st_mtime < min_age_seconds:
            skipped_recent += 1
            continue
        _safe_remove_dir(d)
        removed += 1
    return {'removed': removed, 'skipped_recent': skipped_recent}


def read_metadata(archive, expected, reader, tmp_root=None):
    """Copy the SAV member to a private temp dir, read metadata only, always remove the copy."""
    tmp = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX, dir=tmp_root))
    try:
        (tmp / MARKER).write_bytes(b'')
        with zipfile.ZipFile(archive) as z:
            members = [i for i in z.infolist() if Path(i.filename).name == expected['sav_name']]
            if len(members) != 1:
                raise IntegrityError('SAV member missing or duplicated.')
            sav = tmp / 'source.sav'
            with z.open(members[0]) as src, open(sav, 'xb') as dst:
                shutil.copyfileobj(src, dst)
        df, meta = reader(str(sav), metadataonly=True, user_missing=True, apply_value_formats=False)
        if len(df) != 0:
            raise InventoryError('Metadata-only reader returned rows; abort.')
        return meta
    finally:
        try:
            _safe_remove_dir(tmp)
        except (OSError, InventoryError):
            raise InventoryError('Temporary copy could not be removed; it will be removed on the next run '
                                 f'(system temp, prefix {TEMP_PREFIX}).') from None


def run(archive, out_dir=DEFAULT_OUT_DIR, expected=EXPECTED, reader=None, tmp_root=None):
    out_dir = Path(out_dir)
    output = out_dir / OUTPUT_NAME
    if output.exists():
        raise InventoryError('Inventory already exists; preserve existing review and rename manually.')
    if reader is None:
        import pyreadstat
        reader = pyreadstat.read_sav
    verify_archive(archive, expected)
    meta = read_metadata(archive, expected, reader, tmp_root)
    rows = list(build_rows(meta, expected))
    verify_archive(archive, expected)
    out_dir.mkdir(exist_ok=True)
    with output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return {'metadata_variables': len(rows), 'participant_rows_parsed': 0, 'status': 'LOCAL_REVIEW_REQUIRED'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--confirm-metadata-only', required=True, action='store_true')
    a = p.parse_args(argv)
    try:
        stale = remove_stale_temp()
        report = run(a.archive)
        report['stale_temp_dirs_removed'] = stale['removed']
        report['stale_temp_dirs_skipped_recent'] = stale['skipped_recent']
    except Exception as exc:  # report without traceback so no local path is printed
        msg = str(exc) if isinstance(exc, InventoryError) else safe_reason(exc)
        print(json.dumps({'status': 'FAILED', 'reason': msg}, ensure_ascii=True))
        return 1
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
