"""DEV_MODEL_PERMUTATION: grouped permutation on stored outer models and dev OOF data only (protocol 6).

The real run belongs to assignment 5 (dev OOF only), on E4-Poisson and the final selected pair
(one run if they coincide; a selected Dummy has zero importance by definition). No fit and no refit: stored outer
pipelines are only asked to predict.

The real-data path of this module is DISABLED (p2_model.REAL_PERMUTATION_ENABLED = False; the `permute`
command is refused and no permutation authorization type exists). The assignment-5 run calls the grouping and
per-fold functions below from scripts/p2_final.py, bound to the final selection record and the fit-time model lock.

Groups follow the locked three-level scheme: source (source_group), routing family (routing_family)
and block increment (block), all read from semantic_transforms.derived_columns. Columns of a group move together
under the same row permutation, before the encoder/scaler (the stored pipeline receives the permuted
deterministic-layer columns). Per outer split j, 10 permutations from numpy default_rng(20261700 + j); the same
indices serve every group, level and pair of that split. The held-out MPD increase is averaged over outer splits
weighted by the number of evaluated participants; the spread over permutation indices is descriptive, not a CI.

Limitations kept with every result: group scores are not additive; at source level routing sources stay fixed,
so combinations the questionnaire routing does not allow can arise; routing-sensitive interpretation is made
at family level only (FAM_GM_off, FAM_GM_on). Explanations of a selected model are post-selection; block
differences are not causal. All outputs are private.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402

import numpy as np  # noqa: E402

import p2_config as cfg  # noqa: E402
import p2_model as pm  # noqa: E402
import semantic_transforms as st  # noqa: E402
from p2_errors import DisabledStageError  # noqa: E402
from p2_qc import finalize_valid, mark_invalid, new_run_dir, verify_valid_run, write_json  # noqa: E402

LEVELS = ('source', 'family', 'block')
PERM_FILE = 'permutation_private.json'
NOTES = {
    'additivity': 'Group scores are not additive; scores of different groups or levels are never summed.',
    'routing': ('At source level routing sources stay fixed, which can create combinations the questionnaire '
                'routing does not allow; routing-sensitive interpretation is made at family level only '
                '(FAM_GM_off, FAM_GM_on).'),
    'post_selection': 'Explanations of a selected pair are post-selection; block differences are not causal.',
    'spread': 'Spread over permutation indices is descriptive, not an independent confidence interval.',
}


def permutation_groups(columns):
    """{level: {group: [columns in input order]}}; every column belongs to exactly one group per level."""
    spec = {d['column']: d for d in st.derived_columns()}
    key = {'source': 'source_group', 'family': 'routing_family', 'block': 'block'}
    groups = {lvl: {} for lvl in LEVELS}
    for c in columns:
        for lvl in LEVELS:
            groups[lvl].setdefault(spec[c][key[lvl]], []).append(c)
    return groups


def fold_permutations(j, n_val, n_perm=pm.N_PERMUTATIONS):
    rng = np.random.default_rng(pm.SEED_PERM_BASE + j)
    return [rng.permutation(n_val) for _ in range(n_perm)]


def permute_fold(model, Xv, yv, groups, perms):
    yv = np.asarray(yv, dtype=float)
    base = pm.require_finite(float(pm.individual_deviance(yv, model.predict(Xv)).mean()), 'permutation base MPD')
    out = {}
    for lvl in LEVELS:
        for g, cols in groups[lvl].items():
            inc = []
            for p in perms:
                Xp = Xv.copy()
                for c in cols:                              # same row permutation for every column of the group
                    Xp[c] = Xv[c].to_numpy()[p]
                inc.append(pm.require_finite(float(pm.individual_deviance(yv, model.predict(Xp)).mean()) - base,
                                             'permutation MPD increase'))
            out[f'{lvl}:{g}'] = inc
    return base, out


def aggregate(folds):
    """folds: [(n_val, {group: [increase per permutation index]})]. Participant-weighted over outer splits."""
    w = np.asarray([n for n, _ in folds], dtype=float)
    res = {}
    for g in folds[0][1]:
        per = np.asarray([inc[g] for _, inc in folds], dtype=float)          # (folds, permutations)
        weighted = pm.require_finite((per * w[:, None]).sum(axis=0) / w.sum(), 'permutation summary')
        res[g] = {'mpd_increase_weighted_mean': float(weighted.mean()), 'spread_min': float(weighted.min()),
                  'spread_max': float(weighted.max()), 'n_permutations': int(per.shape[1]),
                  'n_outer_splits': int(per.shape[0])}
    return res


def run_permutation(exploration_dir, dev_dir, split_dir, ingest_dir, lock_path, out_base, ledger, auth_sha, pairs, *,
                    expected_n=cfg.EXPECTED_DEV):
    if not pm.REAL_PERMUTATION_ENABLED:
        raise DisabledStageError('Real grouped permutation is assignment-5 work; disabled in this code version.')
    rec, expl_sha = verify_valid_run(exploration_dir, pm.MODE)
    if pm.current_model_file_hashes() != rec['inputs'].get('model_files_sha256'):
        raise pm.ModelError('Model extension files changed since the exploration run; stop.', 'INTEGRITY_CHECK_FAILED')
    data, cv, _, shas = pm.load_verified_inputs(dev_dir, split_dir, ingest_dir, lock_path, expected_n)
    if any(rec['inputs'].get(k) != v for k, v in shas.items()):
        raise pm.ModelError('Exploration run belongs to different inputs; stop.', 'INPUT_VERIFICATION_FAILED')
    manifest = json.loads((Path(exploration_dir) / pm.MODEL_MANIFEST).read_text(encoding='utf-8'))['models']
    entries = {(m['outer_j'], m['pair']): m for m in manifest}
    run_dir = new_run_dir(out_base, pm.PERM_MODE)
    try:
        ledger.acquire(run_dir.name)
    except pm.ModelError as exc:
        mark_invalid(run_dir, pm.PERM_MODE, pm.private_reason(exc))
        raise
    try:
        ledger.mark_authorization(auth_sha, pm.PERM_MODE)
        y = np.asarray(data.y)
        results = {}
        for pair in pairs:
            cols = pm.block_columns(pair.split('_')[0])
            groups = permutation_groups(cols)
            folds = []
            with pm.single_thread():
                for j in range(len(cv)):
                    va = cv.outer(j)[1]
                    model = pm.load_model(exploration_dir, entries[(j, pair)])
                    with pm._Watch():
                        _, inc = permute_fold(model, data.X.iloc[va][cols], y[va], groups,
                                              fold_permutations(j, len(va)))
                    folds.append((len(va), inc))
            results[pair] = {'groups': {lvl: {g: list(c) for g, c in groups[lvl].items()} for lvl in LEVELS},
                             'importance': aggregate(folds)}
        write_json(run_dir, PERM_FILE, {'pairs': results, 'notes': NOTES, 'seed_base': pm.SEED_PERM_BASE,
                                        'n_permutations': pm.N_PERMUTATIONS})
        finalize_valid(run_dir, pm.PERM_MODE, [PERM_FILE], dict(
            shas, exploration_run_valid_sha256=expl_sha, pairs=list(pairs), authorization_sha256=auth_sha,
            xai_file_sha256=pm.current_model_file_hashes()[pm.XAI_FILE]))
    except BaseException as exc:
        if not (run_dir / 'RUN_VALID.json').exists() and not (run_dir / 'RUN_INVALID.json').exists():
            mark_invalid(run_dir, pm.PERM_MODE, pm.private_reason(exc))
        raise
    finally:
        ledger.release()
    return run_dir, {'stage': pm.PERM_MODE, 'status': 'VALID', 'integrity_checks_passed': True,
                     'environment_check_passed': True, 'participant_rows_printed': 0,
                     'share_status': 'MANUAL_DISCLOSURE_REVIEW_REQUIRED'}
