"""Модели с собственным обучением и предсказанием; только NumPy."""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


class BinaryDecision:
    """Единое соглашение для бинарного класса и вероятностей."""

    def predict_proba(self, X):
        p = self.positive_probability(X)
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return (self.positive_probability(X) > 0.5).astype(int)


class KNN:
    def __init__(self, n_neighbors=5, weights='uniform'):
        self.k = n_neighbors
        self.weights = weights

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if not 1 <= self.k <= len(self.X):
            raise ValueError('Число соседей должно быть от 1 до размера выборки')
        self.norm2 = np.einsum('ij,ij->i', self.X, self.X)
        return self

    def mean_neighbors(self, X):
        X = np.ascontiguousarray(X, dtype=float)
        result = np.empty(len(X))
        for start in range(0, len(X), 192):
            batch = X[start:start + 192]
            norm2 = np.einsum('ij,ij->i', batch, batch)
            squared = -2 * (batch @ self.X.T) + norm2[:, None] + self.norm2
            np.maximum(squared, 0, out=squared)
            idx = np.argpartition(squared, self.k - 1, axis=1)[:, :self.k]
            values = self.y[idx]
            if self.weights == 'uniform':
                result[start:start + len(batch)] = values.mean(axis=1)
                continue
            dist2 = np.take_along_axis(squared, idx, axis=1)
            # Для точного совпадения используем только совпавших соседей.
            near = dist2 <= 16 * np.finfo(float).eps * np.maximum(1, norm2[:, None])
            weights = np.ones_like(dist2)
            np.divide(1, np.sqrt(dist2), out=weights, where=~near)
            weights = np.where(near.any(axis=1, keepdims=True), near, weights)
            result[start:start + len(batch)] = (values * weights).sum(axis=1) / weights.sum(axis=1)
        return result


class KNNClassifier(BinaryDecision, KNN):
    positive_probability = KNN.mean_neighbors


class KNNRegressor(KNN):
    predict = KNN.mean_neighbors


class LinearRegressor:
    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        xbar, ybar = X.mean(axis=0), y.mean()
        A, b = X - xbar, y - ybar
        if self.alpha:
            # Добавленные строки соответствуют штрафу alpha * ||w||².
            A = np.vstack((A, np.sqrt(self.alpha) * np.eye(X.shape[1])))
            b = np.r_[b, np.zeros(X.shape[1])]
        cutoff = max(A.shape) * np.finfo(float).eps
        self.coef_ = np.linalg.lstsq(A, b, rcond=cutoff)[0]
        self.intercept_ = ybar - xbar @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


class LogisticClassifier(BinaryDecision):
    def __init__(self, C=1.0, class_weight=None, max_iter=100):
        self.C, self.class_weight, self.max_iter = C, class_weight, max_iter

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        A = np.column_stack((np.ones(len(y)), X))
        weights = np.ones(len(y))
        if self.class_weight == 'balanced':
            counts = np.bincount(y.astype(int), minlength=2)
            weights = len(y) / (2 * counts[y.astype(int)])
        penalty = np.r_[0.0, np.full(A.shape[1] - 1, 1 / self.C)]

        def loss(w):
            z = A @ w
            return weights @ (np.logaddexp(0, z) - y * z) + 0.5 * (penalty * w) @ w

        w = np.zeros(A.shape[1])
        for i in range(self.max_iter):
            p = sigmoid(A @ w)
            g = A.T @ (weights * (p - y)) + penalty * w
            if np.linalg.norm(g, ord=np.inf) < 1e-6:
                break
            H = A.T @ (A * (weights * p * (1 - p))[:, None]) + np.diag(penalty)
            direction = np.linalg.solve(H, g)
            current = loss(w)
            step = 1.0
            while step > 2**-25 and loss(w - step * direction) > current - 1e-4 * step * (g @ direction):
                step *= 0.5
            change = step * direction
            w -= change
            if np.linalg.norm(change, ord=np.inf) < 1e-9:
                break
        self.n_iter_ = i + 1
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def positive_probability(self, X):
        return sigmoid(np.asarray(X) @ self.coef_ + self.intercept_)


class CART:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        n_try = {'sqrt': max(1, int(np.sqrt(n_features))),
                 'log2': max(1, int(np.log2(n_features)))}.get(self.max_features, n_features)
        # Формат узла: [значение, признак, порог, левый узел, правый узел].
        nodes = []

        def grow(rows, depth):
            target = y[rows]
            mean = target.mean()
            node = len(nodes)
            nodes.append([mean, -1, 0.0, -1, -1])
            n = len(rows)
            if (self.max_depth is not None and depth >= self.max_depth
                    or n < 2 * self.min_leaf or np.ptp(target) <= 1e-14):
                return node

            cols = (np.arange(n_features) if n_try == n_features
                    else rng.choice(n_features, n_try, replace=False))
            data = X[np.ix_(rows, cols)]
            order = np.argsort(data, axis=0, kind='stable')
            sorted_x = np.take_along_axis(data, order, axis=0)
            left_sizes = np.arange(self.min_leaf, n - self.min_leaf + 1)
            pos = left_sizes - 1
            # Уменьшение SSE для центрированных y; для 0/1 оно пропорционально Джини.
            left_sum = np.cumsum((target - mean)[order], axis=0)[pos, :]
            gain = left_sum**2 * (1 / left_sizes + 1 / (n - left_sizes))[:, None]
            gain[sorted_x[pos, :] >= sorted_x[pos + 1, :]] = -np.inf
            ri, ci = np.unravel_index(gain.argmax(), gain.shape)
            if gain[ri, ci] <= 1e-12:
                return node
            j, split = int(cols[ci]), pos[ri]
            lo, hi = sorted_x[split:split + 2, ci]
            threshold = lo + (hi - lo) / 2
            if threshold >= hi:  # соседние представимые числа
                threshold = lo
            left_mask = X[rows, j] <= threshold
            left, right = grow(rows[left_mask], depth + 1), grow(rows[~left_mask], depth + 1)
            nodes[node][1:] = [j, threshold, left, right]
            return node

        grow(np.arange(len(y)), 0)
        values, features, thresholds, left, right = np.asarray(nodes).T
        self.values_, self.thresholds_ = values, thresholds
        self.features_, self.left_, self.right_ = (x.astype(int) for x in (features, left, right))
        return self

    def leaves(self, X):
        X = np.asarray(X)
        out = np.zeros(len(X), dtype=int)
        active = np.arange(len(X))
        while active.size:
            node = out[active]
            features = self.features_[node]
            split = features >= 0
            active, node, features = active[split], node[split], features[split]
            out[active] = np.where(X[active, features] <= self.thresholds_[node],
                                   self.left_[node], self.right_[node])
        return out

    def values(self, X):
        return self.values_[self.leaves(X)]


class TreeClassifier(BinaryDecision, CART):
    positive_probability = CART.values


class TreeRegressor(CART):
    predict = CART.values


class RandomForest:
    def __init__(self, n_estimators=36, max_depth=8, min_samples_leaf=2,
                 max_features='sqrt', random_state=42):
        self.n_estimators = n_estimators
        self.tree_args = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                              max_features=max_features)
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(y), len(y))
            tree = CART(**self.tree_args, random_state=int(rng.integers(2**32)))
            self.trees_.append(tree.fit(X[rows], y[rows]))
        return self

    def average(self, X):
        return np.mean([tree.values(X) for tree in self.trees_], axis=0)


class ForestClassifier(BinaryDecision, RandomForest):
    positive_probability = RandomForest.average


class ForestRegressor(RandomForest):
    predict = RandomForest.average


class GradientBoosting:
    binary = False

    def __init__(self, n_estimators=60, learning_rate=0.1, max_depth=2,
                 min_samples_leaf=12, random_state=42):
        self.n_estimators, self.rate = n_estimators, learning_rate
        self.tree_args = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                              random_state=random_state)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        prior = np.clip(y.mean(), 1e-12, 1 - 1e-12) if self.binary else y.mean()
        self.initial_ = np.log(prior / (1 - prior)) if self.binary else prior
        scores = np.full(len(y), self.initial_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            p = sigmoid(scores) if self.binary else scores
            residual = y - p
            tree = TreeRegressor(**self.tree_args).fit(X, residual)
            leaf = tree.leaves(X)
            if self.binary:
                # Ньютоновское обновление логита отдельно для каждого листа.
                n = len(tree.values_)
                numerator = np.bincount(leaf, weights=residual, minlength=n)
                denominator = np.bincount(leaf, weights=p * (1 - p), minlength=n)
                tree.values_[:] = np.divide(numerator, denominator, out=np.zeros(n),
                                            where=denominator > 1e-12)
            scores += self.rate * tree.values_[leaf]
            self.trees_.append(tree)
        return self

    def score_raw(self, X):
        scores = np.full(len(X), self.initial_)
        for tree in self.trees_:
            scores += self.rate * tree.values(X)
        return scores


class BoostingClassifier(BinaryDecision, GradientBoosting):
    binary = True

    def positive_probability(self, X):
        return sigmoid(self.score_raw(X))


class BoostingRegressor(GradientBoosting):
    predict = GradientBoosting.score_raw
