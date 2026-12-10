"""DEV_MODEL_EVALUATE: post-fit evaluation of a valid exploration run (protocol 4). No fit.

Uses the individual deviance of p2_model (fit side). Inputs: the exploration run's private out-of-fold
predictions, training losses and selections, and the dev target through DevDataAccess (same keys, same split).

Metrics: MPD and MAE as means of all N x R individual losses (no averaging of predictions first); null = mean
observed target of the evaluated participants; D2 = 1 - MPD/MPD_null, N/A when the null denominator is 0;
per-repeat MPD and delta MPD; Spearman per repeat for learners, combined only when both repeats are defined,
always N/A for Dummy; calibration per repeat and combined, plus plot bins (participant mean of the two OOF
predictions, four equal-frequency bins, ties never split, coinciding bounds merged, bins under n=10 merged
with a neighbour or suppressed); predictions above 7 (private quality summary); no clipping or epsilon.

Bootstrap: 2000 participant draws, seed 20261600, numpy default_rng; both repeats of a participant move
together (participant losses = mean of the two repeat losses); the same draws serve every model and contrast;
the null mean and denominator are recomputed per draw; invalid D2 draws counted; CI N/A when fewer than 95 %
of draws are valid; 2.5/97.5 percentiles.

By default the whole fit-time model lock and every locked file (fit, evaluation, XAI, G1 record)
must be unchanged. Only the evaluation file may differ, and only with an owner-approved revision record that names
the old/new evaluation file and model lock hashes; fit, XAI and G1 files must always equal their fit-time hashes.
A revision that would affect inner selection or training is refused (stop and report to the owner).
Numerical failures in metrics that must be defined stop; N/A is kept only for the protocol cases.
All outputs are private; the console carries process facts only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import xlogy  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import p2_config as cfg  # noqa: E402
import p2_guard as guard  # noqa: E402
import p2_model as pm  # noqa: E402
from p2_qc import finalize_valid, mark_invalid, new_run_dir, verify_valid_run, write_json  # noqa: E402
from preflight import sha256  # noqa: E402

CONTRASTS = tuple((f'{new}_{f}', f'{old}_{f}', f == 'Poisson' and new != 'E2')
                  for f in pm.FAMILIES for new, old in (('E2', 'E1'), ('E3', 'E2'), ('E4', 'E3')))
LIMITATIONS = ('Bootstrap intervals are conditional on the out-of-fold predictions of fitted models; they do not '
               'fully cover refit, split, selection or quota-sampling uncertainty. Nominal 95 %; no simultaneous '
               'coverage and no confirmatory p-values. Repeats and folds are not independent observations. '
               'Block differences are performance differences of separately tuned pipelines, not causal effects.')
METRICS_FILE = 'metrics_private.json'
BOOT_FILE = 'bootstrap_private.json'

REVISION_TYPE = 'YOUTHSHIELD_EVAL_REVISION_RECORD'
REVISION_TEMPLATE = cfg.CONFIG / 'dev_model_eval_revision.TEMPLATE.json'
REVISION_KEYS = {'revision_type', 'version', 'status', 'approved_by', 'date', 'exploration_run_valid_sha256',
                 'fit_file_sha256', 'previous_eval_file_sha256', 'new_eval_file_sha256',
                 'previous_model_lock_sha256', 'new_model_lock_sha256', 'results_seen', 'reason',
                 'scientific_impact_reviewed', 'all_models_reevaluated', 'affects_inner_selection_or_training',
                 'statement'}
REVISION_STATEMENT = ('I, the project owner, approve this evaluation-code revision after reviewing its scientific '
                      'impact. It does not affect inner candidate selection or training; all models are re-evaluated '
                      'with the same rules; earlier code, locks and outputs are kept.')


# ---------------------------------------------------------------- metrics
fin = pm.require_finite


def _spearman(y, mu):
    """N/A (None) only in the protocol case of a constant target or prediction; any other non-finite value is a
    numerical error and stops."""
    if np.ptp(y) == 0 or np.ptp(mu) == 0:
        return None
    return fin(float(spearmanr(y, mu).statistic), 'Spearman correlation')


def null_mpd(y):
    y = np.asarray(y, dtype=float)
    ybar = float(y.mean())
    if ybar == 0:
        return 0.0                                   # protocol 4: denominator 0, no invalid prediction is scored
    return fin(float(pm.individual_deviance(y, np.full(len(y), ybar)).mean()), 'null deviance')


def pair_metrics(y, P, learner=True):
    y = np.asarray(y, dtype=float)
    P = np.asarray(P, dtype=float)
    R = P.shape[0]
    dev = np.vstack([pm.individual_deviance(y, P[r]) for r in range(R)])
    mpd = fin(float(dev.mean()), 'MPD')
    mpd_rep = fin([float(v) for v in dev.mean(axis=1)], 'per-repeat MPD')
    err = np.abs(P - y)
    mae = fin(float(err.mean()), 'MAE')
    nm = null_mpd(y)
    sp_rep = [_spearman(y, P[r]) if learner else None for r in range(R)]
    obs = fin(float(y.mean()), 'observed mean')
    pred_rep = fin([float(v) for v in P.mean(axis=1)], 'predicted mean')
    ex = P[P > pm.TARGET_MAX] - pm.TARGET_MAX
    d2 = None if nm == 0 else fin(1.0 - mpd / nm, 'D2')            # None only for a zero null denominator
    return {
        'mpd': mpd, 'mpd_per_repeat': mpd_rep, 'mae': mae,
        'mae_per_repeat': fin([float(v) for v in err.mean(axis=1)], 'per-repeat MAE'), 'null_mpd': nm,
        'd2': d2,
        'd2_per_repeat': [None if nm == 0 else fin(1.0 - m / nm, 'D2') for m in mpd_rep],
        'spearman_per_repeat': sp_rep,
        'spearman_defined_repeats': sum(s is not None for s in sp_rep),
        'spearman': float(np.mean(sp_rep)) if learner and all(s is not None for s in sp_rep) else None,
        'calibration': {
            'per_repeat': [{'observed_mean': obs, 'predicted_mean': p, 'difference': p - obs} for p in pred_rep],
            'combined': {'observed_mean': obs, 'predicted_mean': float(P.mean()),
                         'difference': float(P.mean()) - obs}},
        'above_7': {'count': int(ex.size), 'mean_exceedance': float(ex.mean()) if ex.size else None,
                    'max_exceedance': float(ex.max()) if ex.size else None},
    }


def calibration_bins(y, P, n_bins=4, min_cell=cfg.MIN_CELL):
    """Plot bins only (never an MPD input). Ties are never split; coinciding bounds merge; small bins merge."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(P, dtype=float).mean(axis=0)
    n = len(p)
    srt = np.sort(p)
    cuts = np.asarray(sorted({float(srt[int(np.ceil(n * q / n_bins)) - 1]) for q in range(1, n_bins)}))
    lab = np.searchsorted(cuts, p, side='left')
    bins = [np.flatnonzero(lab == i) for i in range(len(cuts) + 1)]
    bins = [b for b in bins if b.size]
    while len(bins) > 1 and any(b.size < min_cell for b in bins):
        i = next(i for i, b in enumerate(bins) if b.size < min_cell)
        if i == 0:
            nb = 1
        elif i == len(bins) - 1:
            nb = i - 1
        else:
            nb = i - 1 if bins[i - 1].size < bins[i + 1].size else i + 1
        lo, hi = sorted((i, nb))
        bins[lo:hi + 1] = [np.sort(np.concatenate([bins[lo], bins[hi]]))]
    out = [{'n': int(b.size), 'observed_mean': fin(float(y[b].mean()), 'calibration mean'),
            'predicted_mean': fin(float(p[b].mean()), 'calibration mean'),
            'predicted_min': float(p[b].min()), 'predicted_max': float(p[b].max())} for b in bins]
    return {'bins': out, 'suppressed': len(bins) == 1 and bins[0].size < min_cell}


def compute_metrics(y, oof, train_df, selection_df):
    y = np.asarray(y, dtype=float)
    pairs = {m: pair_metrics(y, oof[m], learner=(m != 'Dummy')) for m in pm.PRED_COLUMNS}
    contrasts = {}
    for new, old, main in CONTRASTS:
        a, b = pairs[new], pairs[old]
        contrasts[f'{new}_vs_{old}'] = {
            'main': main, 'delta_mpd': fin(b['mpd'] - a['mpd'], 'delta MPD'),
            'delta_mpd_per_repeat': fin([o - w for o, w in zip(b['mpd_per_repeat'], a['mpd_per_repeat'])],
                                        'per-repeat delta MPD'),
            'delta_d2': None if a['d2'] is None or b['d2'] is None else fin(a['d2'] - b['d2'], 'delta D2')}
    train = {p: {'train_mpd_mean_over_outer': fin(float(g['train_mpd'].mean()), 'training deviance'),
                 'oof_mpd': pairs[p]['mpd']}
             for p, g in train_df.groupby('pair')}
    if set(train) != set(pm.PRED_COLUMNS):
        raise pm.ModelError('Training losses incomplete; stop.')
    sel = {}
    for (b, f), g in selection_df.groupby(['block', 'family']):
        counts = g['selected'].value_counts()
        sel[f'{b}_{f}'] = {'counts': {c: int(counts.get(c, 0)) for c in pm.candidate_order(f)},
                           'grid_boundary_selections': int(g['grid_boundary'].astype(bool).sum()) if f == 'Poisson' else None}
    return {'pairs': pairs, 'contrasts': contrasts,
            'calibration_plot_bins': {m: calibration_bins(y, oof[m]) for m in pm.PRED_COLUMNS},
            'training_vs_oof_deviance': train, 'selection_frequency': sel, 'limitations': LIMITATIONS,
            'note': 'Null and Dummy values, MPD with D2 together, and observed means are dev target summaries: private.'}


# ---------------------------------------------------------------- bootstrap
def summarize(v, n_boot):
    ok = np.isfinite(v)
    k = int(ok.sum())
    ci = None if k < 0.95 * n_boot else [float(x) for x in np.percentile(v[ok], [2.5, 97.5])]
    return {'valid_draws': k, 'ci95': ci}


def bootstrap_draws(y, P, n_boot=pm.N_BOOTSTRAP, seed=pm.SEED_BOOTSTRAP_DEV, contrasts=CONTRASTS):
    """Per-draw values (private, in memory). D2 is NaN exactly where the draw's null denominator is 0; every other
    value must be finite."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))              # one draw set shared by every model and contrast
    names = [m for m in pm.PRED_COLUMNS if m in P]
    Pm = {m: np.asarray(P[m], dtype=float) for m in names}
    L = {m: np.vstack([pm.individual_deviance(y, Pm[m][r]) for r in range(Pm[m].shape[0])]).mean(axis=0)
         for m in names}
    A = {m: np.abs(Pm[m] - y).mean(axis=0) for m in names}
    C = {m: Pm[m].mean(axis=0) - y for m in names}
    yb = y[idx]
    ybar = yb.mean(axis=1)
    safe = np.where(ybar > 0, ybar, 1.0)[:, None]
    null_b = np.where(ybar > 0, (2.0 * (xlogy(yb, yb / safe) - yb + safe)).mean(axis=1), 0.0)
    fin(null_b, 'bootstrap null deviance')
    valid = null_b > 0
    stats = {}
    for m in names:
        mpd_b = fin(L[m][idx].mean(axis=1), 'bootstrap MPD')
        d2_b = np.where(valid, 1.0 - mpd_b / np.where(valid, null_b, 1.0), np.nan)
        fin(d2_b[valid], 'bootstrap D2')
        stats[m] = {'mpd': mpd_b, 'd2': d2_b, 'mae': fin(A[m][idx].mean(axis=1), 'bootstrap MAE'),
                    'calibration_difference': fin(C[m][idx].mean(axis=1), 'bootstrap calibration difference')}
    deltas = {}
    for new, old, main in contrasts:
        if new in stats and old in stats:
            deltas[f'{new}_vs_{old}'] = {'main': main,
                                         'delta_mpd': fin(stats[old]['mpd'] - stats[new]['mpd'], 'bootstrap delta MPD'),
                                         'delta_d2': stats[new]['d2'] - stats[old]['d2']}
    return {'idx': idx, 'null': null_b, 'valid': valid, 'stats': stats, 'deltas': deltas}


def bootstrap(y, P, n_boot=pm.N_BOOTSTRAP, seed=pm.SEED_BOOTSTRAP_DEV, contrasts=CONTRASTS):
    d = bootstrap_draws(y, P, n_boot, seed, contrasts)
    out = {'n_boot': n_boot, 'seed': seed, 'method': 'participant bootstrap, percentile 2.5/97.5',
           'invalid_d2_draws': int((~d['valid']).sum()), 'pairs': {}, 'contrasts': {}, 'limitations': LIMITATIONS}
    for m, s in d['stats'].items():
        out['pairs'][m] = {k: summarize(v, n_boot) for k, v in s.items()}
    for name, c in d['deltas'].items():
        out['contrasts'][name] = {'main': c['main'], 'delta_mpd': summarize(c['delta_mpd'], n_boot),
                                  'delta_d2': summarize(c['delta_d2'], n_boot)}
    return out


# ---------------------------------------------------------------- code binding
def validate_eval_revision(path, expl_sha, fit_sha, old_eval, new_eval, old_lock, new_lock):
    if Path(path).resolve() == REVISION_TEMPLATE.resolve():
        raise guard.GuardError('The template is not a revision record; refused.')
    a = guard._read_json(path, 'Evaluation revision record')
    if not isinstance(a, dict) or set(a) != REVISION_KEYS:
        raise guard.GuardError('Evaluation revision fields differ from the required schema; refused.')
    if a['revision_type'] != REVISION_TYPE or a['version'] != 1 or a['status'] != 'APPROVED' or \
            a['approved_by'] != 'project_owner' or a['statement'] != REVISION_STATEMENT:
        raise guard.GuardError('Evaluation revision is not a valid project-owner approval; refused.')
    guard._check_date(a['date'], 'Evaluation revision')
    if a['affects_inner_selection_or_training'] is not False:
        raise guard.GuardError('A change that affects inner selection or training is not an evaluation revision; '
                               'stop and report to the owner; refused.')
    if a['scientific_impact_reviewed'] is not True or a['all_models_reevaluated'] is not True or \
            type(a['results_seen']) is not bool:
        raise guard.GuardError('Evaluation revision lacks the required review statements; refused.')
    if not (isinstance(a['reason'], str) and 0 < len(a['reason']) <= 240 and guard._FIXED_TEXT.match(a['reason'])):
        raise guard.GuardError('Evaluation revision reason must be a short plain text; refused.')
    h = guard._h
    if (h(a['exploration_run_valid_sha256']), h(a['fit_file_sha256']), h(a['previous_eval_file_sha256']),
            h(a['new_eval_file_sha256']), h(a['previous_model_lock_sha256']), h(a['new_model_lock_sha256'])) != \
            (expl_sha, fit_sha, old_eval, new_eval, old_lock, new_lock):
        raise guard.GuardError('Evaluation revision is bound to a different run, code or lock version; refused.')
    return sha256(path)


def check_eval_code(exploration_dir, revision_path, expl_sha, lock_path=None):
    """Default: the whole fit-time model lock and every locked file are unchanged. With an approved
    revision record only the evaluation file may differ; the fit file, the XAI file and the G1 record must equal
    their fit-time hashes, and the record names the old and new evaluation file and model lock hashes. XAI changes
    are never accepted here (separate authorization and audit)."""
    rec, _ = verify_valid_run(exploration_dir, pm.MODE)
    fit_time = rec['inputs'].get('model_files_sha256') or {}
    fit_lock = rec['inputs'].get('model_lock_sha256')
    integ = 'INTEGRITY_CHECK_FAILED'
    if set(fit_time) != set(pm.MODEL_LOCK_FILES) or not fit_lock:
        raise pm.ModelError('Exploration run does not record the full model lock; stop.', integ)
    cur = pm.current_model_file_hashes()
    cur_lock = sha256(lock_path or pm.MODEL_LOCK_FILE)
    changed = {f for f in pm.MODEL_LOCK_FILES if cur[f] != fit_time[f]}
    if not changed:
        if cur_lock != fit_lock:
            raise pm.ModelError('Model lock differs from the exploration run although its files do not; stop.', integ)
        if revision_path is not None:
            raise guard.GuardError('Evaluation code is unchanged; a revision record must not be given; refused.')
        return None
    if changed != {pm.EVAL_FILE}:
        raise pm.ModelError('Fit, XAI or environment files changed since the exploration run; stop.', integ)
    if revision_path is None:
        raise pm.ModelError('Evaluation code changed since the exploration run; an approved evaluation revision '
                            'record is required; stop.', integ)
    return validate_eval_revision(revision_path, expl_sha, fit_time[pm.FIT_FILE], fit_time[pm.EVAL_FILE],
                                  cur[pm.EVAL_FILE], fit_lock, cur_lock)


# ---------------------------------------------------------------- real evaluation (owner terminal only)
def load_oof(exploration_dir, cv, n):
    df = pm.read_csv_exact(Path(exploration_dir) / pm.OOF_FILE)
    if list(df.columns) != ['dev_position', 'repeat', 'outer_j'] + list(pm.PRED_COLUMNS) or \
            len(df) != cfg.OUTER_REPEATS * n:
        raise pm.ModelError('Out-of-fold file layout differs from the exploration design; stop.')
    P = {m: np.full((cfg.OUTER_REPEATS, n), np.nan) for m in pm.PRED_COLUMNS}
    for r in range(cfg.OUTER_REPEATS):
        sub = df[df['repeat'] == r].sort_values('dev_position')
        if sub['dev_position'].tolist() != list(range(n)):
            raise pm.ModelError('Out-of-fold file does not hold every dev participant once per repeat; stop.')
        for m in pm.PRED_COLUMNS:
            P[m][r] = sub[m].to_numpy(dtype=float)
        jj = sub['outer_j'].to_numpy()
        for j in range(len(cv)):
            if j // cfg.OUTER_SPLITS == r and not np.all(jj[cv.outer(j)[1]] == j):
                raise pm.ModelError('Out-of-fold rows do not match the shared CV indices; stop.')
    return P


def run_evaluate(exploration_dir, dev_dir, split_dir, ingest_dir, lock_path, out_base, ledger, auth_sha, *,
                 revision_sha=None, expected_n=cfg.EXPECTED_DEV):
    rec, expl_sha = verify_valid_run(exploration_dir, pm.MODE)
    data, cv, _, shas = pm.load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n)
    if any(rec['inputs'].get(k) != v for k, v in shas.items()):
        raise pm.ModelError('Exploration run belongs to different inputs; stop.', 'INPUT_VERIFICATION_FAILED')
    y = np.asarray(data.y)
    oof = load_oof(exploration_dir, cv, len(y))
    train_df = pm.read_csv_exact(Path(exploration_dir) / pm.TRAIN_LOSS_FILE)
    sel_df = pm.read_csv_exact(Path(exploration_dir) / pm.SELECTION_FILE)
    run_dir = new_run_dir(out_base, pm.EVAL_MODE)
    try:
        ledger.acquire(run_dir.name)
    except pm.ModelError as exc:
        mark_invalid(run_dir, pm.EVAL_MODE, pm.private_reason(exc))
        raise
    try:
        ledger.mark_authorization(auth_sha, pm.EVAL_MODE)
        with pm.single_thread():                                    # one thread for the whole computation
            metrics = compute_metrics(y, oof, train_df, sel_df)
            boot = bootstrap(y, oof)
        write_json(run_dir, METRICS_FILE, metrics)
        write_json(run_dir, BOOT_FILE, boot)
        cur = pm.current_model_file_hashes()
        finalize_valid(run_dir, pm.EVAL_MODE, [METRICS_FILE, BOOT_FILE], dict(
            shas, exploration_run_valid_sha256=expl_sha, model_files_sha256=cur,
            model_lock_sha256=sha256(pm.MODEL_LOCK_FILE), eval_revision_sha256=revision_sha,
            authorization_sha256=auth_sha))
    except BaseException as exc:
        if not (run_dir / 'RUN_VALID.json').exists() and not (run_dir / 'RUN_INVALID.json').exists():
            mark_invalid(run_dir, pm.EVAL_MODE, pm.private_reason(exc))
        raise
    finally:
        ledger.release()
    return run_dir, {'stage': pm.EVAL_MODE, 'status': 'VALID', 'integrity_checks_passed': True,
                     'environment_check_passed': True, 'participant_rows_printed': 0,
                     'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}
