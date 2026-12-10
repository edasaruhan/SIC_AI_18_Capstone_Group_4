"""Disclosure control for summaries meant for external evaluation (protocol v1.0 section 6).

- subgroups n >= 30, every displayed cell n >= 10, complementary suppression (a lone suppressed cell or
  a suppressed remainder below 10 can not be recovered from the total);
- a local release ledger checks totals and differences against earlier releases (differencing attack);
- passing these checks is NOT a guarantee that a summary is fit to share: every summary carries
  share_status = MANUAL_DISCLOSURE_REVIEW_REQUIRED.
"""
import json
from pathlib import Path

import p2_config as cfg

SUPPRESSED = 'SUPPRESSED'


def suppress_table(cells, min_cell=cfg.MIN_CELL, min_group=cfg.MIN_SUBGROUP):
    """One-way table {label: count} -> {'total': int|None, 'cells': {label: int|'SUPPRESSED'}}.

    Zero and small cells are suppressed alike; the marker does not tell primary from complementary."""
    total = int(sum(cells.values()))
    if total < min_group:
        return {'total': None, 'cells': {k: SUPPRESSED for k in cells}}
    hidden = {k for k, v in cells.items() if v < min_cell}
    # complementary suppression until the hidden part cannot be recovered and is itself >= min_cell
    while hidden and (len(hidden) == 1 or sum(cells[k] for k in hidden) < min_cell):
        rest = sorted((v, k) for k, v in cells.items() if k not in hidden)
        if not rest:
            break
        hidden.add(rest[0][1])
    if hidden and sum(cells[k] for k in hidden) < min_cell:
        return {'total': None, 'cells': {k: SUPPRESSED for k in cells}}
    return {'total': total, 'cells': {k: (SUPPRESSED if k in hidden else int(v)) for k, v in cells.items()}}


def disclose_count(n, population):
    """A count k out of a population N as a two-cell table {k, N-k}: '<10' style string or the number."""
    t = suppress_table({'k': int(n), 'rest': int(population) - int(n)})
    v = t['cells']['k']
    if v == SUPPRESSED:
        return '<10' if 0 < n < cfg.MIN_CELL else SUPPRESSED
    return str(v)


class ReleaseLedger:
    """Local record of numbers already released. A new number is blocked when, together with an earlier
    number for a nested or identical population and the same measure, it reveals a difference of 1..9 or
    contradicts it. Stored privately; never shared."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.entries = []
        if self.path and self.path.exists():
            self.entries = json.loads(self.path.read_text(encoding='utf-8'))

    @staticmethod
    def _nested(a, b, nesting):
        return a == b or (a, b) in nesting or (b, a) in nesting

    def violations(self, new_entries, nesting=()):
        """new_entries: [{'population', 'measure', 'value'}]; nesting: {(sub, super)} pairs."""
        nesting = set(nesting)
        out = []
        pool = list(self.entries)
        for e in new_entries:
            for old in pool:
                if old['measure'] != e['measure'] or not self._nested(old['population'], e['population'], nesting):
                    continue
                diff = abs(int(old['value']) - int(e['value']))
                if old['population'] == e['population'] and diff != 0:
                    out.append(('CONTRADICTS_EARLIER_RELEASE', e['population'], e['measure']))
                elif 0 < diff < cfg.MIN_CELL:
                    out.append(('DIFFERENCE_BELOW_THRESHOLD', e['population'], e['measure']))
            pool.append(e)
        return out

    def record(self, new_entries, nesting=()):
        bad = self.violations(new_entries, nesting)
        if bad:
            return bad
        self.entries.extend(new_entries)
        if self.path:
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.entries, indent=1), encoding='utf-8')
            tmp.replace(self.path)
        return []


def qc_safe_checks(qc_results, population):
    """External QC view: id, severity, status; WARN counts only through disclose_count."""
    rows = []
    for r in qc_results:
        row = {'check_id': r['check_id'], 'severity': r['severity'], 'check_status': r['status']}
        if r['status'] == 'WARN':
            row['disclosed_count'] = disclose_count(r['n'], population)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- range (band) output with band-aware suppression
BANDS = ((10, 49, '10-49'), (50, 99, '50-99'), (100, 249, '100-249'), (250, 499, '250-499'))


def band(n):
    """(label, low, high) for n >= 10; None below the cell threshold."""
    for lo, hi, label in BANDS:
        if lo <= n <= hi:
            return label, lo, hi
    return None


def banded_table(cells, total=None, total_known=False, min_cell=cfg.MIN_CELL, min_group=cfg.MIN_SUBGROUP):
    """One-way partition {label: exact n} -> (population label, {label: band | SUPPRESSED}).

    - population < min_group: everything suppressed;
    - cells < min_cell: suppressed (0 and 1-9 look the same; primary and complementary look the same);
    - complementary step for banded output, from an outside reader's view (every hidden cell looks the same,
      so its prior is 0..population): subtracting the shown bands from the population (exact only if it is a
      published design constant) must leave every hidden small cell an upper bound of at least 9, and a single
      hidden cell a lower bound of 0 (otherwise 'at least one case' would leak); else the smallest shown cell
      is hidden too, repeatedly."""
    tot = int(sum(cells.values()) if total is None else total)
    if tot < min_group or band(tot) is None and not total_known:
        return SUPPRESSED, {k: SUPPRESSED for k in cells}
    tl, tu = (tot, tot) if total_known else band(tot)[1:]
    hidden = {k for k, v in cells.items() if v < min_cell}

    def narrows():
        if not any(cells[k] < min_cell for k in hidden):
            return False
        vis = [k for k in cells if k not in hidden]
        s_lo = sum(band(cells[k])[1] for k in vis)
        s_hi = sum(band(cells[k])[2] for k in vis)
        if tu - s_lo < min_cell - 1:
            return True
        return len(hidden) == 1 and tl - s_hi > 0

    while narrows():
        vis = sorted((cells[k], k) for k in cells if k not in hidden)
        if not vis:
            break
        hidden.add(vis[0][1])
    pop = str(tot) if total_known else band(tot)[0]
    return pop, {k: (SUPPRESSED if k in hidden else band(v)[0]) for k, v in cells.items()}
