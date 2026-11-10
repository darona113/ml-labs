import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error
from threadpoolctl import threadpool_limits

from src.data import DAY, load_split
from src.models import (BoostingClassifier, BoostingRegressor, ForestClassifier, ForestRegressor,
                        KNNClassifier, KNNRegressor, LinearRegressor, LogisticClassifier,
                        TreeClassifier, TreeRegressor)


class ModelChecks(unittest.TestCase):
    def test_knn_uniform_and_exact_matches(self):
        X = np.array([[0.0], [1.0], [1.0], [3.0]])
        query = np.array([[1.0], [2.8]])
        np.testing.assert_allclose(KNNRegressor(3, 'distance').fit(X, [1, 4, 8, 12]).predict(query)[0], 6)
        np.testing.assert_allclose(KNNRegressor(3).fit(X, [1, 4, 8, 12]).predict(query), [13/3, 8])
        np.testing.assert_array_equal(KNNClassifier(3).fit(X, [0, 0, 1, 1]).predict(query), [0, 1])

    def test_linear_and_logistic_against_sklearn(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(180, 3)) * [1, 4, 0.2]
        y = X @ [1.1, 0.2, -3] + rng.normal(size=len(X))
        with threadpool_limits(limits=1):
            custom = LinearRegressor(alpha=3.0).fit(X, y)
            ref = Ridge(alpha=3.0).fit(X, y)
            np.testing.assert_allclose(custom.predict(X), ref.predict(X), atol=1e-10)
            label = (y > 1.25).astype(int)
            custom = LogisticClassifier(C=0.3, class_weight='balanced').fit(X, label)
            ref = LogisticRegression(C=0.3, class_weight='balanced', tol=1e-10,
                                     solver='newton-cholesky').fit(X, label)
            np.testing.assert_allclose(custom.predict_proba(X), ref.predict_proba(X), atol=1e-7)

    def test_cart_finds_a_known_partition(self):
        X = np.column_stack((np.ones(8), np.arange(8)))
        reg = TreeRegressor(max_depth=1, min_samples_leaf=2).fit(X, [3]*4 + [7]*4)
        clf = TreeClassifier(max_depth=1, min_samples_leaf=2).fit(X, [0]*4 + [1]*4)
        self.assertEqual(reg.features_[0], 1)
        self.assertEqual(reg.thresholds_[0], 3.5)
        np.testing.assert_array_equal(reg.predict(X), [3]*4 + [7]*4)
        np.testing.assert_array_equal(clf.predict(X), [0]*4 + [1]*4)

    def test_forest_and_boosting_learn_a_step(self):
        X = np.linspace(-2, 2, 200).reshape(-1, 1)
        label = (X[:, 0] > 0.4).astype(int)
        y = 5 * label + 2
        for model in (ForestClassifier(n_estimators=12), BoostingClassifier(n_estimators=18)):
            p = model.fit(X, label).predict_proba(X)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertLess(log_loss(label, p), 0.18)
        for model in (ForestRegressor(n_estimators=12), BoostingRegressor(n_estimators=18)):
            self.assertLess(mean_squared_error(y, model.fit(X, y).predict(X)), 0.25)
        forest = ForestRegressor(n_estimators=5).fit(X, y)
        fitted = ForestRegressor(n_estimators=5).fit(X, y)
        np.testing.assert_array_equal(forest.predict(X), fitted.predict(X))
        self.assertGreater(np.ptp([t.thresholds_[0] for t in forest.trees_]), 0)


class ProtocolChecks(unittest.TestCase):
    def test_duplicate_shopper_features_stay_together(self):
        data = load_split('classification')
        train, test = [pd.util.hash_pandas_object(x, index=False).to_numpy()
                       for x in (data.X_train, data.X_test)]
        self.assertFalse(set(train) & set(test))
        self.assertLess(abs(data.y_train.mean() - data.y_test.mean()), 0.02)
        for tr, val in data.folds:
            self.assertFalse(set(train[tr]) & set(train[val]))

    def test_energy_holdout_and_folds_respect_the_gap(self):
        data = load_split('regression')
        gap = pd.Timedelta(minutes=10 * (DAY + 1))
        self.assertEqual(data.X_test.date.min() - data.X_train.date.max(), gap)
        for tr, val in data.folds:
            self.assertEqual(data.X_train.date.iloc[val].min() - data.X_train.date.iloc[tr].max(), gap)


if __name__ == '__main__':
    unittest.main()
