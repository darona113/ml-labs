"""Одинаковая оценка библиотечных и собственных моделей."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn import dummy, ensemble, linear_model, neighbors, tree
from sklearn.metrics import (
    average_precision_score, f1_score, mean_absolute_error, precision_score,
    r2_score, recall_score, root_mean_squared_error,
)
from threadpoolctl import threadpool_limits

from . import models
from .data import ROOT, SEED, load_split, matrices


ALGORITHMS = {
    'knn': 'KNN', 'linear': 'Логистическая / линейная регрессия',
    'tree': 'Решающее дерево', 'forest': 'Случайный лес', 'boosting': 'Градиентный бустинг',
}
TASKS = ('classification', 'regression')
STAGES = ('baseline', 'improved', 'custom', 'custom_improved')
STAGE_LABELS = {
    'baseline': 'sklearn · исходная', 'improved': 'sklearn · улучшенная',
    'custom': 'NumPy · исходная', 'custom_improved': 'NumPy · улучшенная',
    'dummy': 'Простой ориентир',
}


def default_params(algorithm, task):
    return {
        'knn': dict(n_neighbors=5, weights='uniform'),
        'linear': dict(C=1.0, class_weight=None) if task == 'classification' else dict(alpha=0.0),
        'tree': dict(max_depth=8, min_samples_leaf=2),
        'forest': dict(n_estimators=36, max_depth=8, min_samples_leaf=2, max_features='sqrt'),
        'boosting': dict(n_estimators=60, learning_rate=0.1, max_depth=2, min_samples_leaf=12),
    }[algorithm]


def alternatives(algorithm, task):
    if algorithm == 'knn':
        return [dict(n_neighbors=7, weights='distance'), dict(n_neighbors=15),
                dict(n_neighbors=25, weights='distance'), dict(n_neighbors=45)]
    if algorithm == 'linear':
        if task == 'classification':
            return [dict(C=0.05), dict(C=0.2), dict(C=1.0, class_weight='balanced'),
                    dict(C=0.1, class_weight='balanced')]
        return [dict(alpha=a) for a in (1, 10, 100, 1000)]
    if algorithm == 'tree':
        return [dict(max_depth=4, min_samples_leaf=16), dict(max_depth=6, min_samples_leaf=10),
                dict(max_depth=10, min_samples_leaf=10), dict(max_depth=12, min_samples_leaf=25)]
    if algorithm == 'forest':
        return [dict(max_depth=5, min_samples_leaf=12), dict(max_depth=12, min_samples_leaf=4),
                dict(n_estimators=64, max_depth=12, min_samples_leaf=6),
                dict(n_estimators=48, max_depth=8, min_samples_leaf=5, max_features='log2')]
    return [dict(n_estimators=90, learning_rate=0.05), dict(max_depth=3, min_samples_leaf=20),
            dict(n_estimators=90, max_depth=3, learning_rate=0.07),
            dict(max_depth=4, min_samples_leaf=30)]


def profiles(algorithm, task):
    use_scale = algorithm in ('knn', 'linear')
    if task == 'classification':
        base = [(), ('onehot',), ('behavior',), ('onehot', 'behavior')]
        return base + ([('scale',), ('onehot', 'scale'), ('onehot', 'behavior', 'scale')]
                       if use_scale else [])
    base = [(), ('calendar',), ('thermal',), ('calendar', 'thermal')]
    return base + ([('scale',), ('calendar', 'scale'), ('calendar', 'thermal', 'scale')]
                   if use_scale else [])


def estimator(algorithm, task, params, custom=False):
    classification = task == 'classification'
    p = dict(params)
    if algorithm in ('tree', 'forest', 'boosting'):
        p['random_state'] = SEED
    if custom:
        pair = {
            'knn': (models.KNNClassifier, models.KNNRegressor),
            'linear': (models.LogisticClassifier, models.LinearRegressor),
            'tree': (models.TreeClassifier, models.TreeRegressor),
            'forest': (models.ForestClassifier, models.ForestRegressor),
            'boosting': (models.BoostingClassifier, models.BoostingRegressor),
        }[algorithm]
        return pair[0 if classification else 1](**p)

    if algorithm == 'linear':
        if classification:
            return linear_model.LogisticRegression(**p, solver='newton-cholesky', max_iter=500, tol=1e-9)
        if p['alpha']:
            return linear_model.Ridge(**p, solver='svd')
        return linear_model.LinearRegression()
    pair = {
        'knn': (neighbors.KNeighborsClassifier, neighbors.KNeighborsRegressor),
        'tree': (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor),
        'forest': (ensemble.RandomForestClassifier, ensemble.RandomForestRegressor),
        'boosting': (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor),
    }[algorithm]
    return pair[0 if classification else 1](**p)


def raw_predictions(model, task, X_train, y_train, X_eval):
    model.fit(X_train, y_train)
    return model.predict_proba(X_eval)[:, 1] if task == 'classification' else model.predict(X_eval)


def metrics(task, y, raw, threshold=0.5):
    if task == 'classification':
        pred = raw > threshold
        return {
            'F1': f1_score(y, pred, zero_division=0),
            'AP': average_precision_score(y, raw),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
        }
    return {'MAE': mean_absolute_error(y, raw), 'RMSE': root_mean_squared_error(y, raw),
            'R2': r2_score(y, raw)}


@lru_cache(maxsize=8)
def cv_matrices(task, profile):
    split = load_split(task)
    return [(*matrices(split.X_train.iloc[tr], split.X_train.iloc[val], task, profile),
             split.y_train[tr], split.y_train[val]) for tr, val in split.folds]


def cv_rows(algorithm, task, profile, params, phase, thresholds):
    scores = [[] for _ in thresholds]
    for X_train, X_val, y_train, y_val in cv_matrices(task, profile):
        model = estimator(algorithm, task, params)
        raw = raw_predictions(model, task, X_train, y_train, X_val)
        for row, threshold in zip(scores, thresholds):
            row.append(metrics(task, y_val, raw, threshold))
    rows = []
    for row, threshold in zip(scores, thresholds):
        main = 'F1' if task == 'classification' else 'MAE'
        rows.append(dict(task=task, phase=phase, profile='+'.join(profile) or 'base',
                         params=json.dumps(params, sort_keys=True), threshold=threshold,
                         **{m: float(np.mean([fold[m] for fold in row])) for m in row[0]},
                         fold_1=row[0][main], fold_2=row[1][main], fold_3=row[2][main],
                         cv_std=float(np.std([fold[main] for fold in row]))))
    return rows


def rank_cv(rows, task):
    # При равенстве оставляем вариант, проверенный раньше.
    return sorted(rows, key=(lambda r: (-r['F1'], -r['AP'])) if task == 'classification'
                  else (lambda r: (r['MAE'], r['RMSE'])))


def select(algorithm, task):
    """Выбор преобразований, затем гиперпараметров и порога без доступа к тесту."""
    base = default_params(algorithm, task)
    classification = task == 'classification'
    neutral_threshold = 0.5 if classification else None
    with threadpool_limits(limits=1):
        prep = [r for profile in profiles(algorithm, task)
                for r in cv_rows(algorithm, task, profile, base, 'features', [neutral_threshold])]
        best_profile = rank_cv(prep, task)[0]['profile']
        profile = tuple(best_profile.split('+')) if best_profile != 'base' else ()
        thresholds = [0.5, 0.25, 0.35, 0.40, 0.60] if classification else [None]
        tuned = [r for change in [{}] + alternatives(algorithm, task)
                 for r in cv_rows(algorithm, task, profile, base | change, 'tuning', thresholds)]
    best = rank_cv(tuned, task)[0]
    table = pd.DataFrame(prep + tuned)
    table['threshold'] = pd.to_numeric(table['threshold'])
    return (profile, json.loads(best['params']), best['threshold']), table


def evaluate(algorithm, task, chosen, stages):
    """Финальная оценка выбранных конфигураций на отложенной части."""
    split = load_split(task)
    base = (), default_params(algorithm, task), 0.5 if task == 'classification' else None
    result, predictions = [], {}
    cached = {}
    with threadpool_limits(limits=1):
        for stage in stages:
            profile, params, threshold = chosen if stage.endswith('improved') else base
            if profile not in cached:
                cached[profile] = matrices(split.X_train, split.X_test, task, profile)
            train, test = cached[profile]
            model = estimator(algorithm, task, params, custom=stage.startswith('custom'))
            raw = raw_predictions(model, task, train, split.y_train, test)
            predictions[stage] = (raw, threshold)
            result.append(dict(algorithm=algorithm, task=task, stage=stage,
                               profile='+'.join(profile) or 'base', threshold=threshold,
                               params=json.dumps(params, sort_keys=True), n_test=len(split.y_test),
                               **metrics(task, split.y_test, raw, threshold)))
    table = pd.DataFrame(result)
    table['threshold'] = pd.to_numeric(table['threshold'])
    return table, predictions


def dummy_scores(task):
    split = load_split(task)
    train, test = np.zeros((len(split.y_train), 1)), np.zeros((len(split.y_test), 1))
    model = (dummy.DummyClassifier(strategy='prior') if task == 'classification'
             else dummy.DummyRegressor(strategy='median'))
    raw = raw_predictions(model, task, train, split.y_train, test)
    return metrics(task, split.y_test, raw)


def save_results(algorithm, results, cv_tables):
    directory = ROOT / 'results'
    directory.mkdir(exist_ok=True)
    results.to_csv(directory / f'{algorithm}_test.csv', index=False, float_format='%.9f', lineterminator='\n')
    pd.concat(cv_tables, ignore_index=True).to_csv(directory / f'{algorithm}_cv.csv', index=False,
                                                   float_format='%.9f', lineterminator='\n')
