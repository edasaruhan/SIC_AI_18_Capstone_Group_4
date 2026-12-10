"""G1 environment verification (protocol v1.0 section 7). Synthetic data only; no participant data.

Checks, in order:
  1. the interpreter is the project .venv, Python 3.12.10;
  2. thread variables (OpenMP/BLAS) are set to 1 before any numerical library is imported;
  3. pip check is clean, pip freeze equals requirements-lock.txt line for line, imported versions equal the lock;
  4. synthetic smoke test of the protocol section 5 pipelines (Poisson, HGB, Dummy): predictions finite and
     strictly positive, own individual Poisson deviance equals sklearn's, bit-identical refits with the same
     seed, ConvergenceWarning raised as an error, unknown nominal category encoded as all zeros, fully empty
     training column kept by the Poisson imputer;
  5. thread pools report one thread, also under threadpool_limits(1).

The record holds Python/OS/CPU/thread-pool facts, the full freeze and its hash and timings. It never holds an
absolute path, user name or computer name. An existing record is never overwritten. Nothing is changed in the
environment: on any mismatch the record says FAIL and the exit code is 1 (no silent upgrade or downgrade).
Numerical libraries are imported only inside functions so that the thread variables are set first.
"""
import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = ROOT / 'requirements-lock.txt'
DEFAULT_OUT = ROOT / 'config' / 'g1_env_record.json'
RECORD_TYPE = 'YOUTHSHIELD_G1_ENVIRONMENT_RECORD'
EXPECTED_PYTHON = '3.12.10'
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'NUMEXPR_NUM_THREADS')
NUMERIC_MODULES = ('numpy', 'scipy', 'sklearn', 'pandas')
# import name -> distribution name in the lock
IMPORT_CHECK = {'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy', 'sklearn': 'scikit-learn',
                'pyreadstat': 'pyreadstat', 'matplotlib': 'matplotlib', 'joblib': 'joblib',
                'threadpoolctl': 'threadpoolctl'}
POOL_KEYS = ('user_api', 'internal_api', 'prefix', 'version', 'num_threads', 'threading_layer', 'architecture')

# Protocol section 3 fixed parameters, used here on synthetic data only (smoke test, outside the fit budget).
HGB_RANDOM_STATE = 20261500
HGB_H1 = dict(max_leaf_nodes=7, max_depth=3, min_samples_leaf=20, l2_regularization=1.0)
SYNTH_SEED = 7          # synthetic data generator only; not a protocol seed
N_TRAIN, N_EVAL = 300, 100


class G1Error(RuntimeError):
    pass


# ---------------------------------------------------------------- helpers (no numerical imports)
def configure_thread_env():
    """Set every thread variable to 1. Returns True if no numerical module was imported before."""
    clean = not any(m in sys.modules for m in NUMERIC_MODULES)
    for v in THREAD_VARS:
        os.environ[v] = '1'
    return clean


def _norm_req(line):
    name, _, ver = line.strip().partition('==')
    return f"{name.strip().lower().replace('_', '-')}=={ver.strip()}"


def parse_requirements(text):
    return sorted(_norm_req(x) for x in text.splitlines()
                  if x.strip() and not x.lstrip().startswith(('#', '-')) and '==' in x)


def compare_freeze(freeze_lines, lock_lines):
    f, k = set(freeze_lines), set(lock_lines)
    return {'equal': f == k, 'missing_from_env': sorted(k - f), 'not_in_lock': sorted(f - k)}


def freeze_hash(lines):
    return hashlib.sha256(('\n'.join(sorted(lines)) + '\n').encode('utf-8')).hexdigest()


def pools_single_threaded(pools):
    return bool(pools) and all(p.get('num_threads') == 1 for p in pools)


def private_markers():
    """Strings that must never appear in the record (absolute paths, user and computer names)."""
    marks = {str(ROOT), str(ROOT).replace('\\', '/'), str(Path.home()), str(Path.home()).replace('\\', '/'),
             sys.prefix, sys.executable, sys.base_prefix}
    for v in ('USERNAME', 'USER', 'COMPUTERNAME'):
        if os.environ.get(v):
            marks.add(os.environ[v])
    if platform.node():
        marks.add(platform.node())
    return {m for m in marks if m and len(m) >= 3}


def contains_private(text, markers=None):
    low = text.lower()
    return any(m.lower() in low for m in (private_markers() if markers is None else markers))


def own_mean_poisson_deviance(y, mu):
    """Protocol section 4: d(y, mu) = 2[y log(y/mu) - y + mu]; for y = 0, d = 2 mu. Mean of individual losses."""
    import numpy as np
    from scipy.special import xlogy
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if not (np.all(np.isfinite(mu)) and np.all(mu > 0)):
        raise G1Error('Predictions must be finite and strictly positive.')
    return float(np.mean(2.0 * (xlogy(y, y / mu) - y + mu)))


def _pip(*args):
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1', PYTHONIOENCODING='utf-8')
    r = subprocess.run([sys.executable, '-m', 'pip', *args], capture_output=True, text=True, env=env,
                       encoding='utf-8', timeout=300, check=False)
    return r.returncode, r.stdout


def _pools(limit=None):
    from threadpoolctl import threadpool_info, threadpool_limits
    if limit is None:
        info = threadpool_info()
    else:
        with threadpool_limits(limits=limit):
            info = threadpool_info()
    return [{k: p.get(k) for k in POOL_KEYS} for p in info]


# ---------------------------------------------------------------- synthetic smoke
def synthetic_frame(seed=SYNTH_SEED, n_train=N_TRAIN, n_eval=N_EVAL):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    n = n_train + n_eval
    cont = rng.normal(size=n)
    ordinal = rng.integers(0, 7, size=n).astype(float)
    bnan = rng.integers(0, 2, size=n).astype(float)
    ind = rng.integers(0, 2, size=n)
    nom = rng.choice(['A', 'B', 'C', 'MISSING'], size=n)
    cont[rng.random(n) < 0.1] = np.nan
    ordinal[rng.random(n) < 0.1] = np.nan
    bnan[rng.random(n) < 0.1] = np.nan
    empty = np.full(n, np.nan)
    empty[n_train:] = rng.normal(size=n_eval)          # empty in training, present at evaluation
    nom[n_train] = 'UNSEEN'                             # category never seen in training
    lam = np.exp(0.1 + 0.4 * np.nan_to_num(cont) + 0.08 * np.nan_to_num(ordinal) + 0.3 * ind)
    y = np.minimum(rng.poisson(lam), 7)
    X = pd.DataFrame({'cont': cont, 'ordinal': ordinal, 'empty': empty, 'bnan': bnan, 'ind': ind, 'nom': nom})
    return X, y


NUMERIC = ['cont', 'ordinal', 'empty']
HGB_NUMERIC = ['cont', 'ordinal']   # 'empty' is probed separately for HGB (see EmptyTrainingColumnToZero in scripts/p2_model.py)
BINARY_NAN = ['bnan']
PASSTHROUGH = ['ind']
NOMINAL = ['nom']


def poisson_pipeline(alpha=1.0):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    pre = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                          ('scale', StandardScaler())]), NUMERIC),
        ('bnan', SimpleImputer(strategy='median', keep_empty_features=True), BINARY_NAN),
        ('pass', 'passthrough', PASSTHROUGH),
        ('nom', OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=False), NOMINAL)],
        remainder='drop')
    return Pipeline([('pre', pre), ('model', PoissonRegressor(alpha=alpha, solver='lbfgs', max_iter=2000, tol=1e-6))])


def hgb_pipeline():
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    pre = ColumnTransformer([
        ('num', 'passthrough', HGB_NUMERIC + BINARY_NAN + PASSTHROUGH),
        ('nom', OneHotEncoder(handle_unknown='ignore', drop=None, sparse_output=False), NOMINAL)],
        remainder='drop')
    return Pipeline([('pre', pre), ('model', hgb_model())])


def hgb_model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss='poisson', learning_rate=0.05, max_iter=100, early_stopping=False,
                                         random_state=HGB_RANDOM_STATE, categorical_features=None, **HGB_H1)


def probe_hgb_all_nan_training_column(seed=SYNTH_SEED):
    """Finding G1-B01 (informational, not an acceptance criterion). Protocol section 5 expects HGB to be unable
    to split on a numeric column without any valid training value. This probe records what the installed
    version actually does, and whether a constant-filled copy of such a column gives predictions bit-identical
    to leaving the column out (no evaluation information used)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n, m = 300, 80
    X0 = np.column_stack([rng.normal(size=n), rng.integers(0, 7, n).astype(float)])
    X0[rng.random(n) < 0.1, 0] = np.nan
    y = np.minimum(rng.poisson(np.exp(0.2 + 0.4 * np.nan_to_num(X0[:, 0]))), 7)
    Xe0 = np.column_stack([rng.normal(size=m), rng.integers(0, 7, m).astype(float)])
    eval_extra = rng.normal(size=m)                     # arbitrary evaluation values for the extra column
    out = {'raises_on_all_nan_training_column': False, 'error_type': None}
    try:
        hgb_model().fit(np.column_stack([X0, np.full(n, np.nan)]), y)
    except Exception as exc:  # noqa: BLE001 - the exception type is the recorded fact
        out.update(raises_on_all_nan_training_column=True, error_type=type(exc).__name__)
    ref = hgb_model().fit(X0, y).predict(Xe0)
    same = []
    for c in (0.0, 1.0):
        p = hgb_model().fit(np.column_stack([X0, np.full(n, c)]), y).predict(np.column_stack([Xe0, eval_extra]))
        same.append(p.tobytes() == ref.tobytes())
    out['constant_fill_bit_identical_to_column_left_out'] = all(same)
    for name, col in (('constant', np.full(n, 3.0)), ('one_value_plus_nan', np.where(rng.random(n) < 0.5, 3.0, np.nan))):
        try:
            hgb_model().fit(np.column_stack([X0, col]), y)
            out[f'{name}_training_column_fits'] = True
        except Exception:  # noqa: BLE001
            out[f'{name}_training_column_fits'] = False
    return out


def _valid(pred):
    import numpy as np
    return bool(np.all(np.isfinite(pred)) and np.all(pred > 0))


def smoke():
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.base import clone
    from sklearn.dummy import DummyRegressor
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import PoissonRegressor
    from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

    X, y = synthetic_frame()
    tr, ev = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + N_EVAL)
    Xtr, Xev, ytr, yev = X.iloc[tr], X.iloc[ev], y[tr], y[ev]
    out, t = {}, {}

    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name, make in (('poisson', poisson_pipeline), ('hgb', hgb_pipeline)):
            t0 = time.perf_counter()
            base = make()
            a = clone(base).fit(Xtr, ytr).predict(Xev)
            b = clone(base).fit(Xtr, ytr).predict(Xev)
            t[f'{name}_two_fits'] = round(time.perf_counter() - t0, 3)
            out[f'{name}_predictions_valid'] = _valid(a) and _valid(b)
            out[f'{name}_bit_identical_refit'] = a.tobytes() == b.tobytes()
            own = own_mean_poisson_deviance(yev, a)
            ref = float(mean_poisson_deviance(yev, a))
            out[f'{name}_mpd_matches_sklearn'] = bool(np.isclose(own, ref, rtol=1e-12, atol=1e-15))
            out[f'{name}_mae_finite'] = bool(np.isfinite(mean_absolute_error(yev, a)))
            rho = spearmanr(yev, a).statistic
            out[f'{name}_spearman_finite'] = bool(np.isfinite(rho))

    dummy = DummyRegressor(strategy='mean').fit(Xtr, ytr)
    d = dummy.predict(Xev)
    out['dummy_predictions_valid'] = _valid(d)
    null_mpd = own_mean_poisson_deviance(yev, np.full(len(yev), yev.mean()))
    out['d2_computable'] = bool(null_mpd > 0)

    pipe = poisson_pipeline().fit(Xtr, ytr)
    pre = pipe.named_steps['pre']
    enc = pre.transform(Xev)
    n_levels = len(pre.named_transformers_['nom'].categories_[0])
    out['poisson_empty_training_column_kept'] = enc.shape[1] == len(NUMERIC) + len(BINARY_NAN) + len(PASSTHROUGH) + n_levels
    unseen_row = int(np.flatnonzero(Xev['nom'].to_numpy() == 'UNSEEN')[0])
    out['unknown_category_all_zero'] = bool(np.all(enc[unseen_row, -n_levels:] == 0))
    out['hgb_categorical_features_none'] = hgb_pipeline().named_steps['model'].get_params()['categorical_features'] is None

    raised = False
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        try:
            PoissonRegressor(alpha=1e-6, solver='lbfgs', max_iter=1, tol=1e-12).fit(
                pre.transform(Xtr), ytr)
        except ConvergenceWarning:
            raised = True
    out['convergence_warning_raised_as_error'] = raised
    return out, t


# ---------------------------------------------------------------- run
def _now():
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def verify(clean_env):
    t_all = time.perf_counter()
    checks, rec = {}, {}
    in_venv = sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == (ROOT / '.venv').resolve()
    checks['interpreter_is_project_venv'] = in_venv
    checks['python_version_expected'] = platform.python_version() == EXPECTED_PYTHON
    checks['thread_env_set_before_numeric_import'] = bool(clean_env) and all(
        os.environ.get(v) == '1' for v in THREAD_VARS)

    code, _ = _pip('check')
    checks['pip_check_clean'] = code == 0
    code, freeze_out = _pip('freeze')
    freeze = parse_requirements(freeze_out) if code == 0 else []
    lock = parse_requirements(LOCK_FILE.read_text(encoding='utf-8'))
    cmp = compare_freeze(freeze, lock)
    checks['freeze_equals_lock'] = code == 0 and cmp['equal']

    import importlib
    import importlib.metadata as md
    locked = dict(x.split('==') for x in lock)
    versions, ok = {}, True
    for mod, dist in IMPORT_CHECK.items():
        m = importlib.import_module(mod)
        v = getattr(m, '__version__', None) or md.version(dist)
        versions[mod] = v
        ok = ok and v == locked.get(dist) and md.version(dist) == locked.get(dist)
    checks['import_versions_equal_lock'] = ok

    t0 = time.perf_counter()
    smoke_out, timings = smoke()
    timings['smoke_total'] = round(time.perf_counter() - t0, 3)
    checks.update({f'smoke_{k}': v for k, v in smoke_out.items()})
    t0 = time.perf_counter()
    probe = probe_hgb_all_nan_training_column()
    timings['probe_g1_b01'] = round(time.perf_counter() - t0, 3)
    findings = {}
    if probe['raises_on_all_nan_training_column']:
        findings['G1-B01'] = dict(probe, summary=(
            'HGB raises on a numeric column with no valid training value; protocol section 5 expects the column '
            'to be unusable for splits instead. Informational; owner decision needed before G2/G3.'))

    pools = _pools()
    pools_lim = _pools(limit=1)
    checks['thread_pools_single_threaded'] = pools_single_threaded(pools)
    checks['thread_pools_single_threaded_under_limits'] = pools_single_threaded(pools_lim)
    checks['openmp_pool_present'] = any(p['user_api'] == 'openmp' for p in pools)
    checks['blas_pool_present'] = any(p['user_api'] == 'blas' for p in pools)
    timings['total'] = round(time.perf_counter() - t_all, 3)

    status = 'PASS' if all(checks.values()) else 'FAIL'
    rec.update({
        'record_type': RECORD_TYPE, 'version': 1, 'created_utc': _now(), 'protocol_section': '7',
        'status': status, 'checks': checks, 'findings': findings, 'probe_g1_b01': probe,
        'interpreter': 'project .venv' if in_venv else 'NOT_PROJECT_VENV',
        'python': {'version': platform.python_version(), 'implementation': platform.python_implementation(),
                   'compiler': platform.python_compiler(), 'build': list(platform.python_build())},
        'os': {'system': platform.system(), 'release': platform.release(), 'version': platform.version(),
               'machine': platform.machine()},
        'cpu': {'processor': platform.processor(), 'logical_cpus': os.cpu_count()},
        'thread_env': {v: os.environ.get(v) for v in THREAD_VARS},
        'thread_pools': pools, 'thread_pools_under_limits_1': pools_lim,
        'freeze': freeze, 'freeze_sha256': freeze_hash(freeze),
        'freeze_vs_lock': {'missing_from_env': cmp['missing_from_env'], 'not_in_lock': cmp['not_in_lock']},
        'requirements_lock_sha256': hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest(),
        'import_versions': versions,
        'smoke_design': {'data': 'synthetic only', 'n_train': N_TRAIN, 'n_eval': N_EVAL,
                         'pipelines': 'protocol section 5 Poisson (alpha 1) and HGB (H1), Dummy mean',
                         'outside_fit_budget': True},
        'timings_seconds': timings,
        'timing_note': 'synthetic wall-clock on this machine; not a guarantee for real-data runs',
        'network_blocked_in_process': True, 'participant_data_used': False, 'real_fit_attempts': 0,
    })
    return rec


def write_record(rec, out):
    out = Path(out)
    if out.exists():
        raise G1Error('Record already exists; it is never overwritten. Choose another output path.')
    text = json.dumps(rec, indent=1, ensure_ascii=True, sort_keys=False) + '\n'
    if contains_private(text):
        raise G1Error('Record would contain an absolute path, user name or computer name; not written.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', encoding='utf-8', newline='\n') as fh:
        fh.write(text)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main(argv=None):
    clean = configure_thread_env()                  # before any numerical import
    p = argparse.ArgumentParser(description='G1 environment verification (synthetic only).')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p2_guard as guard
    guard.block_network()
    try:
        rec = verify(clean)
        sha = write_record(rec, args.out)
    except G1Error as exc:
        sys.stdout.write(json.dumps({'status': 'FAILED', 'reason': str(exc)}) + '\n')
        return 1
    finally:
        guard.restore_network()
    failed = sorted(k for k, v in rec['checks'].items() if not v)
    sys.stdout.write(json.dumps({'status': rec['status'], 'checks_total': len(rec['checks']),
                                 'checks_failed': failed, 'findings': sorted(rec['findings']),
                                 'record_sha256': sha,
                                 'participant_data_used': False, 'real_fit_attempts': 0}) + '\n')
    return 0 if rec['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
