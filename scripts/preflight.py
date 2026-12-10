"""Read-only environment and archive integrity check; no participant parsing."""
import argparse
import hashlib
import importlib.metadata as md
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / 'config/source.json').read_text(encoding='utf-8'))
PACKAGES = ('pyreadstat', 'pandas', 'numpy', 'scikit-learn', 'scipy', 'matplotlib', 'pytest', 'streamlit')


class IntegrityError(ValueError):
    """Integrity failure with a fixed, path-free message that is safe to print."""


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return {'python': '.'.join(map(str, sys.version_info[:3])), 'packages': versions}


def verify_archive(path, expected=EXPECTED):
    before = sha256(path)
    if before != expected['zip_sha256']:
        raise IntegrityError('ZIP SHA-256 mismatch; stop, do not overwrite expected hash.')
    with zipfile.ZipFile(path) as z:
        matches = [i for i in z.infolist() if Path(i.filename).name == expected['sav_name']]
        if len(matches) != 1 or matches[0].file_size != expected['sav_bytes']:
            raise IntegrityError('SAV member missing, duplicated or wrong size.')
        with z.open(matches[0], 'r') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != expected['sav_sha256']:
            raise IntegrityError('SAV SHA-256 mismatch.')
    if sha256(path) != before:
        raise IntegrityError('Archive changed during check.')
    return {'zip_sha256_match': True, 'sav_sha256_match': True, 'archive_unchanged': True, 'sav_bytes': expected['sav_bytes']}


def safe_reason(exc):
    """Only fixed messages are printed; anything else is reduced to its type name (no paths)."""
    return str(exc) if isinstance(exc, IntegrityError) else type(exc).__name__


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='Optional existing ZIP; never extracted or parsed.')
    args = p.parse_args(argv)
    report = environment()
    if args.archive:
        try:
            report['integrity'] = verify_archive(args.archive)
        except Exception as exc:  # report without traceback so no local path is printed
            report['integrity'] = {'status': 'FAILED', 'reason': safe_reason(exc)}
            print(json.dumps(report, ensure_ascii=True, indent=2))
            return 1
    else:
        report['integrity'] = {'status': 'NOT_RUN'}
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
