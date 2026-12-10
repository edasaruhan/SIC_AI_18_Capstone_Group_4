"""U1 regression test (protocol v1.0, section 5). Synthetic data only.

Poisson numeric imputation uses SimpleImputer(strategy='median', keep_empty_features=True):
a numeric column that is entirely missing in a training fold is kept (not dropped) and
filled with 0, so the column layout and the grouped-permutation mapping stay stable.
"""
import unittest

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def u1_imputer():
    return SimpleImputer(strategy='median', keep_empty_features=True)


class TestU1KeepEmptyFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261204)
        self.X_train = rng.normal(size=(40, 3))
        self.X_train[:, 1] = np.nan          # entirely missing in this training fold
        self.X_train[::7, 2] = np.nan        # partially missing
        self.y_train = rng.poisson(1.0, size=40)
        self.X_eval = rng.normal(size=(6, 3))
        self.X_eval[0, 1] = np.nan
        self.X_eval[1, 2] = np.nan

    def test_empty_column_kept_and_filled_with_zero(self):
        imp = u1_imputer().fit(self.X_train)
        Xt = imp.transform(self.X_train)
        self.assertEqual(Xt.shape, self.X_train.shape)
        self.assertTrue(np.all(Xt[:, 1] == 0.0))
        self.assertFalse(np.isnan(Xt).any())

    def test_partial_column_uses_training_median(self):
        imp = u1_imputer().fit(self.X_train)
        med = np.nanmedian(self.X_train[:, 2])
        Xe = imp.transform(self.X_eval)
        self.assertEqual(Xe.shape, self.X_eval.shape)
        self.assertAlmostEqual(Xe[1, 2], med)
        self.assertEqual(Xe[0, 1], 0.0)

    def test_default_would_drop_column(self):
        # Documents why the flag is required: the default changes the column count.
        with self.assertWarns(UserWarning):
            Xt = SimpleImputer(strategy='median').fit_transform(self.X_train)
        self.assertEqual(Xt.shape[1], self.X_train.shape[1] - 1)

    def test_pipeline_layout_and_zero_coefficient(self):
        pipe = make_pipeline(u1_imputer(), StandardScaler(),
                             PoissonRegressor(alpha=1.0, solver='lbfgs', max_iter=2000, tol=1e-6))
        pipe.fit(self.X_train, self.y_train)
        coef = pipe[-1].coef_
        self.assertEqual(coef.shape, (3,))
        self.assertAlmostEqual(coef[1], 0.0, places=12)   # nothing learnable from an empty column
        pred = pipe.predict(self.X_eval)
        self.assertTrue(np.all(np.isfinite(pred)) and np.all(pred > 0))


if __name__ == '__main__':
    unittest.main()
