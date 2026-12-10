"""Write a SYNTHETIC release folder for panel development and tests.

No project data is read. Values are random numbers from a fixed seed, are not results and carry the synthetic
marker in every CSV. The ΔMPD forest plot is drawn from the same synthetic contrast rows as its CSV and carries a
SYNTHETIC band; the other figure is a text-only placeholder. Usage:

    python make_synthetic_release.py [target_folder]      (default: panel/synthetic_release)
"""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import release as rl

SEED = 20261206          # fixture seed only; not a protocol seed
# First comment line: the data attribution. The reader requires its three parts: authors, DOI and licence
# (release.py, ATTRIBUTION_TOKENS).
ATTRIBUTION = ('Source data: Farias & Antunes, "National survey on online gambling activities among young people in '
               'Portugal", OSF, DOI 10.17605/OSF.IO/JEK2T, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). '
               'The data were modified and processed.')


def _num(v):
    return f'{v:.3f}'


def _interval(rng, centre, half):
    lo, hi = centre - rng.uniform(0.2, 1.0) * half, centre + rng.uniform(0.2, 1.0) * half
    return _num(lo), _num(hi)


def synthetic_rows(rng):
    rows = {}
    lm, sp, cd = [], [], []
    for b, f in rl.LEARNER_ROWS:
        m = rng.uniform(1.0, 3.0)
        lo, hi = _interval(rng, m, 0.3)
        mae = rng.uniform(0.5, 2.0)
        mlo, mhi = _interval(rng, mae, 0.2)
        lm.append((b, f, _num(m), lo, hi, _num(m + rng.uniform(-0.1, 0.1)), _num(m + rng.uniform(-0.1, 0.1)),
                   _num(mae), mlo, mhi))
        r1, r2 = rng.uniform(-0.2, 0.6), rng.uniform(-0.2, 0.6)
        sp.append((b, f, _num((r1 + r2) / 2), _num(r1), _num(r2), '2'))
        d1, d2 = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
        dlo, dhi = _interval(rng, (d1 + d2) / 2, 0.1)
        cd.append((b, f, _num((d1 + d2) / 2), dlo, dhi, _num(d1), _num(d2)))
    lm[0] = lm[0][:3] + ('N/A', 'N/A') + lm[0][5:]          # exercises the N/A display path
    rows['learner_mpd'], rows['spearman'], rows['calibration_difference'] = lm, sp, cd
    ct = []
    for c in rl.CONTRAST_ROWS:
        d = rng.uniform(-0.2, 0.4)
        lo, hi = _interval(rng, d, 0.25)
        ct.append((c, 'true' if c in rl.MAIN_CONTRASTS else 'false', _num(d), lo, hi,
                   _num(d + rng.uniform(-0.05, 0.05)), _num(d + rng.uniform(-0.05, 0.05))))
    rows['contrast_delta_mpd'] = ct
    rows['hgb_train_vs_oof'] = [(b, _num(rng.uniform(0.5, 1.5)), r[2]) for b, r in
                                zip(rl.BLOCKS, [x for x in lm if x[1] == 'HGB'])]
    return rows


def csv_text(name, rows):
    cols = rl.TABLES[name][0]
    lines = [f'# {ATTRIBUTION}',
             f'# share_status: {rl.SYNTHETIC_MARKER}; synthetic fixture, not a result.',
             f'# table: {name}; scale: MPD; 3 decimals (presentation rule)',
             ','.join(cols)]
    lines += [','.join(r) for r in rows]
    return '\n'.join(lines) + '\n'


def placeholder_png(path, title):
    img = Image.new('RGB', (960, 540), 'white')
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 951, 531], outline='black', width=3)
    for i, line in enumerate(('SYNTHETIC PLACEHOLDER - NOT A RESULT', title,
                              'The real figure is the reviewed export file, shown unchanged.')):
        d.text((40, 200 + 40 * i), line, fill='black')
    img.save(path, format='PNG')


CONTRAST_LABELS = {'E2_Poisson_vs_E1_Poisson': 'E2 vs E1 · Poisson', 'E3_Poisson_vs_E2_Poisson': 'E3 vs E2 · Poisson',
                   'E4_Poisson_vs_E3_Poisson': 'E4 vs E3 · Poisson', 'E2_HGB_vs_E1_HGB': 'E2 vs E1 · HGB',
                   'E3_HGB_vs_E2_HGB': 'E3 vs E2 · HGB', 'E4_HGB_vs_E3_HGB': 'E4 vs E3 · HGB'}


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):                   # very old Pillow: fixed bitmap font
        return ImageFont.load_default()


INK, MUTED, NEUTRAL, GRID = '#14213D', '#5B6475', '#9AA1AC', '#E4E0D8'
ACCENT, ACCENT_TINT = '#0F6E7A', '#E7F1F2'
WARN, WARN_BG = '#8A1C1C', '#FBEAE8'


def _nice_ticks(lo, hi):
    step = next(t for t in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if (hi - lo) / t <= 6)
    k, out = math.ceil(lo / step), []
    while k * step <= hi + 1e-12:
        out.append(round(k * step, 10))
        k += 1
    return out


def _arrow(d, tip, y, direction, colour):
    d.line([tip - 30 * direction, y, tip - 8 * direction, y], fill=colour, width=3)
    d.polygon([(tip, y), (tip - 12 * direction, y - 8), (tip - 12 * direction, y + 8)], fill=colour)


def forest_png(path, contrast_rows):
    """Synthetic ΔMPD forest plot drawn from the SAME rows that go into contrast_delta_mpd.csv.

    Columns used: contrast, main, delta_mpd, ci_low, ci_high (export order). The right-hand column prints those
    cells as exported (no rounding). The two main Poisson contrasts carry the single accent colour. The image
    carries a SYNTHETIC band; it is a fixture, not a result.
    """
    W, H = 1600, 930
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    f_band, f_title, f_sub, f_lab, f_val, f_small, f_tag = (_font(s) for s in (27, 40, 25, 30, 26, 23, 19))
    vals = [(r[0], r[1] == 'true', float(r[2]), float(r[3]), float(r[4]), r[2], r[3], r[4]) for r in contrast_rows]
    lo = min(0.0, min(v[3] for v in vals)); hi = max(0.0, max(v[4] for v in vals))
    pad = 0.08 * (hi - lo or 1.0); lo -= pad; hi += pad
    ticks = _nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    x0, x1, y0, row_h = 480, 1190, 262, 82
    y1 = y0 + row_h * len(vals)
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)

    # SYNTHETIC band, on the figure itself
    d.rectangle([0, 0, W, 70], fill=WARN_BG)
    d.rectangle([0, 0, 10, 70], fill=WARN)
    d.text((40, 20), 'SYNTHETIC DATA  -  random values from a fixed seed  -  NOT a project result', fill=WARN,
           font=f_band)
    d.text((40, 100), 'Change in prediction error when each group is added', fill=INK, font=f_title)
    d.text((40, 154), 'Delta MPD (mean Poisson deviance), held-out folds of the development set  -  synthetic '
           'fixture', fill=MUTED, font=f_sub)
    d.text((40, 218), 'CONTRAST', fill=MUTED, font=f_tag)
    d.text((x0, 218), 'DELTA MPD', fill=MUTED, font=f_tag)
    d.text((W - 40 - d.textlength('ESTIMATE  [95% INTERVAL]', font=f_tag), 218), 'ESTIMATE  [95% INTERVAL]',
           fill=MUTED, font=f_tag)
    d.line([40, 248, W - 40, 248], fill=GRID, width=2)

    for v in ticks:                                   # light vertical grid
        d.line([X(v), y0, X(v), y1], fill=GRID, width=1)
    for i, (c, main, dv, cl, ch, s_d, s_lo, s_hi) in enumerate(vals):
        y = y0 + row_h * (i + 0.5)
        if main:
            d.rounded_rectangle([24, y - row_h / 2 + 5, W - 24, y + row_h / 2 - 5], radius=8, fill=ACCENT_TINT)
        if i > 0 and vals[i - 1][0].split('_')[1] != c.split('_')[1]:   # family change: thin separator
            d.line([40, y - row_h / 2, W - 40, y - row_h / 2], fill=GRID, width=2)
        colour = ACCENT if main else NEUTRAL
        label = CONTRAST_LABELS[c]
        d.text((40, y - 17), label, fill=INK, font=f_lab)
        if main:
            tx = 40 + d.textlength(label, font=f_lab) + 16
            tw = d.textlength('MAIN', font=f_tag)
            d.rounded_rectangle([tx, y - 15, tx + tw + 20, y + 15], radius=15, outline=ACCENT, width=2)
            d.text((tx + 10, y - 11), 'MAIN', fill=ACCENT, font=f_tag)
        d.line([X(cl), y, X(ch), y], fill=colour, width=6 if main else 4)
        r = 12 if main else 9
        d.ellipse([X(dv) - r - 3, y - r - 3, X(dv) + r + 3, y + r + 3], fill='white')
        d.ellipse([X(dv) - r, y - r, X(dv) + r, y + r], fill=colour)
        cell = f'{s_d}  [{s_lo}, {s_hi}]'          # exported strings, not re-rounded
        d.text((W - 40 - d.textlength(cell, font=f_val), y - 15), cell, fill=INK if main else MUTED, font=f_val)
    d.line([X(0.0), y0 - 6, X(0.0), y1 + 6], fill=INK, width=2)   # thin zero line

    for v in ticks:
        t = f'{v:.2f}'
        d.text((X(v) - d.textlength(t, font=f_small) / 2, y1 + 16), t, fill=MUTED, font=f_small)
    ya = y1 + 72
    left, right = 'added group increased error', 'added group reduced error'
    d.text((X(0.0) - 24 - d.textlength(left, font=f_small), ya - 13), left, fill=MUTED, font=f_small)
    d.text((X(0.0) + 24, ya - 13), right, fill=MUTED, font=f_small)
    _arrow(d, X(0.0) - 64 - d.textlength(left, font=f_small), ya, -1, MUTED)
    _arrow(d, X(0.0) + 64 + d.textlength(right, font=f_small), ya, 1, MUTED)
    d.line([40, H - 74, W - 40, H - 74], fill=GRID, width=2)
    d.text((40, H - 54), 'Delta MPD = MPD(previous block) - MPD(new block). Dot = estimate, bar = 95% interval. '
           'Accent rows: the two main Poisson contrasts.', fill=MUTED, font=f_small)
    img.save(path, format='PNG')


def write_release(target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    existing = list(target.iterdir())
    if existing:                                   # only an earlier synthetic fixture may be replaced
        m = target / rl.RELEASE_FILE
        try:
            synthetic = json.loads(m.read_text(encoding='utf-8')).get('synthetic') is True
        except (OSError, ValueError, AttributeError):
            synthetic = False
        if not synthetic or any(not p.is_file() or (p.name not in rl.ALLOWED_FILES and p.name != rl.RELEASE_FILE)
                                for p in existing):
            raise SystemExit('Target folder is not empty and is not a synthetic fixture; nothing written.')
        for p in existing:
            p.unlink()
    rng = random.Random(SEED)
    files = {}
    all_rows = synthetic_rows(rng)
    for name, rows in all_rows.items():
        fn = f'{name}.csv'
        (target / fn).write_bytes(csv_text(name, rows).encode('utf-8'))
        files[fn] = rl.sha256_bytes((target / fn).read_bytes())
    for fn in rl.FIGURES:
        if fn == 'delta_mpd_forest.png':
            forest_png(target / fn, all_rows['contrast_delta_mpd'])
        else:
            placeholder_png(target / fn, fn)
        files[fn] = rl.sha256_bytes((target / fn).read_bytes())
    manifest = {'release_type': rl.RELEASE_TYPE, 'version': 1, 'synthetic': True, 'approved_by': None,
                'date': None, 'source_stage': 'ASSIGNMENT4_DEV_OOF', 'files': dict(sorted(files.items()))}
    (target / rl.RELEASE_FILE).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return target


if __name__ == '__main__':
    out = write_release(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'synthetic_release')
    print(f'Synthetic release written: {out}')
