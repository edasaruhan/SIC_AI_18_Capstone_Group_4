"""G1 environment verification tests (protocol v1.0 section 7). Synthetic data only."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import numpy as np  # noqa: E402
from sklearn.metrics import mean_poisson_deviance  # noqa: E402

import g1_env_verify as g1  # noqa: E402

IN_PROJECT_VENV = sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == (g1.ROOT / '.venv').resolve()


class TestFreezeComparison(unittest.TestCase):
    def test_normalisation_and_equality(self):
        lock = g1.parse_requirements('# comment\r\nScikit_Learn==1.9.1\r\nnumpy==2.4.4\r\n\r\n')
        frz = g1.parse_requirements('numpy==2.4.4\nscikit-learn==1.9.1\n-e something\n')
        self.assertEqual(lock, ['numpy==2.4.4', 'scikit-learn==1.9.1'])
        self.assertTrue(g1.compare_freeze(frz, lock)['equal'])

    def test_version_mismatch_missing_and_extra(self):
        lock = ['numpy==2.4.4', 'pandas==3.0.2']
        c = g1.compare_freeze(['numpy==2.4.5', 'pandas==3.0.2', 'extra==1.0'], lock)
        self.assertFalse(c['equal'])
        self.assertEqual(c['missing_from_env'], ['numpy==2.4.4'])
        self.assertEqual(c['not_in_lock'], ['extra==1.0', 'numpy==2.4.5'])

    def test_freeze_hash_order_independent(self):
        self.assertEqual(g1.freeze_hash(['b==1', 'a==2']), g1.freeze_hash(['a==2', 'b==1']))
        self.assertNotEqual(g1.freeze_hash(['a==2']), g1.freeze_hash(['a==3']))

    def test_project_lock_parses(self):
        lock = g1.parse_requirements(g1.LOCK_FILE.read_text(encoding='utf-8'))
        self.assertIn('scikit-learn==1.9.1', lock)
        self.assertIn('threadpoolctl==3.8.0', lock)


class TestThreadsAndPrivacy(unittest.TestCase):
    def test_pool_check(self):
        self.assertFalse(g1.pools_single_threaded([]))
        self.assertTrue(g1.pools_single_threaded([{'num_threads': 1}, {'num_threads': 1}]))
        self.assertFalse(g1.pools_single_threaded([{'num_threads': 1}, {'num_threads': 2}]))

    def test_configure_thread_env_sets_every_variable(self):
        saved = {v: os.environ.get(v) for v in g1.THREAD_VARS}
        try:
            clean = g1.configure_thread_env()
            self.assertFalse(clean)                       # numpy is already imported in this process
            self.assertTrue(all(os.environ[v] == '1' for v in g1.THREAD_VARS))
        finally:
            for v, val in saved.items():
                if val is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = val

    def test_private_markers_detected(self):
        self.assertTrue(g1.contains_private(json.dumps({'p': str(g1.ROOT)})))
        self.assertTrue(g1.contains_private(json.dumps({'p': str(Path.home())})))
        self.assertTrue(g1.contains_private('x', markers={'X'}))
        self.assertFalse(g1.contains_private('{"status": "PASS"}', markers={'secretname'}))

    def test_record_never_overwritten_and_never_holds_paths(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'rec.json'
            g1.write_record({'status': 'PASS'}, out)
            before = out.read_bytes()
            with self.assertRaises(g1.G1Error):
                g1.write_record({'status': 'PASS'}, out)
            self.assertEqual(out.read_bytes(), before)
            with self.assertRaises(g1.G1Error):
                g1.write_record({'where': str(g1.ROOT)}, Path(t) / 'other.json')
            self.assertFalse((Path(t) / 'other.json').exists())


class TestMetricsAndSmoke(unittest.TestCase):
    def test_own_deviance_equals_sklearn_including_zero_targets(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 8, size=200)
        y[:20] = 0
        mu = rng.uniform(0.05, 6.0, size=200)
        self.assertAlmostEqual(g1.own_mean_poisson_deviance(y, mu), float(mean_poisson_deviance(y, mu)), places=12)
        self.assertAlmostEqual(g1.own_mean_poisson_deviance([0, 0], [0.5, 1.5]), 2.0, places=15)   # y = 0: d = 2 mu

    def test_invalid_predictions_refused(self):
        for mu in ([1.0, 0.0], [1.0, -0.1], [1.0, np.nan], [1.0, np.inf]):
            with self.subTest(mu=mu), self.assertRaises(g1.G1Error):
                g1.own_mean_poisson_deviance([1, 2], mu)

    def test_smoke_all_true(self):
        out, timings = g1.smoke()
        self.assertTrue(out)
        self.assertEqual([k for k, v in out.items() if v is not True], [])
        self.assertIn('poisson_two_fits', timings)

    def test_hgb_pipeline_parameters(self):
        p = g1.hgb_pipeline().named_steps['model'].get_params()
        self.assertIsNone(p['categorical_features'])
        self.assertEqual((p['loss'], p['learning_rate'], p['max_iter'], p['early_stopping'], p['random_state']),
                         ('poisson', 0.05, 100, False, 20261500))
        q = g1.poisson_pipeline().named_steps['model'].get_params()
        self.assertEqual((q['solver'], q['max_iter'], q['tol']), ('lbfgs', 2000, 1e-6))

    def test_probe_g1_b01_records_behaviour(self):
        p = g1.probe_hgb_all_nan_training_column()
        self.assertEqual(set(p), {'raises_on_all_nan_training_column', 'error_type',
                                  'constant_fill_bit_identical_to_column_left_out',
                                  'constant_training_column_fits', 'one_value_plus_nan_training_column_fits'})
        self.assertTrue(p['constant_fill_bit_identical_to_column_left_out'])
        self.assertTrue(p['constant_training_column_fits'])
        self.assertTrue(p['one_value_plus_nan_training_column_fits'])


@unittest.skipUnless(IN_PROJECT_VENV, 'G1 end-to-end run needs the project .venv interpreter')
class TestEndToEnd(unittest.TestCase):
    def test_fresh_process_run_passes_and_refuses_second_write(self):
        script = g1.ROOT / 'scripts' / 'g1_env_verify.py'
        env = {k: v for k, v in os.environ.items() if k not in g1.THREAD_VARS}
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'g1.json'
            r = subprocess.run([sys.executable, '-B', str(script), '--out', str(out)], capture_output=True,
                               text=True, env=env, timeout=600, check=False)
            self.assertEqual(r.returncode, 0, r.stdout[-400:])
            line = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertEqual(line['status'], 'PASS')
            self.assertEqual(line['checks_failed'], [])
            rec = json.loads(out.read_text(encoding='utf-8'))
            self.assertTrue(rec['checks']['thread_env_set_before_numeric_import'])
            self.assertTrue(rec['checks']['thread_pools_single_threaded'])
            self.assertFalse(g1.contains_private(out.read_text(encoding='utf-8')))
            self.assertFalse(rec['participant_data_used'])
            self.assertEqual(rec['real_fit_attempts'], 0)
            before = out.read_bytes()
            r2 = subprocess.run([sys.executable, '-B', str(script), '--out', str(out)], capture_output=True,
                                text=True, env=env, timeout=600, check=False)
            self.assertEqual(r2.returncode, 1)
            self.assertEqual(out.read_bytes(), before)


class TestHygiene(unittest.TestCase):
    def test_no_network_print_or_pickle(self):
        src = (g1.ROOT / 'scripts' / 'g1_env_verify.py').read_text(encoding='utf-8')
        net = re.compile(r'^\s*(import|from)\s+(socket|urllib|http|requests|ftplib|smtplib|telnetlib|xmlrpc|'
                         r'asyncio|ssl|webbrowser)\b', re.M)
        self.assertEqual(net.findall(src), [])
        self.assertNotRegex(src, r'(?<![\w.])print\(')
        self.assertNotIn('pickle', src)

    def test_no_numerical_import_at_module_level(self):
        src = (g1.ROOT / 'scripts' / 'g1_env_verify.py').read_text(encoding='utf-8')
        top = re.findall(r'^(?:import|from)\s+(\w+)', src, re.M)
        self.assertFalse(set(top) & {'numpy', 'scipy', 'sklearn', 'pandas', 'threadpoolctl'})


if __name__ == '__main__':
    unittest.main()
