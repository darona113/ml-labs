"""Графики и сравнения по рассчитанным значениям."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from .data import ROOT, load_split
from .experiments import ALGORITHMS, STAGES, STAGE_LABELS, TASKS, dummy_scores


SHORT = dict(knn='KNN', linear='Логистическая / линейная', tree='Дерево',
             forest='Случайный лес', boosting='Градиентный бустинг')
COLORS = ['#537cab', '#007e79', '#8f73a5', '#ca633f']


def show_split():
    c, r = [load_split(task) for task in TASKS]
    display(pd.DataFrame({
        'Набор': ['Сессии магазина', 'Энергопотребление'],
        'Обучение': [len(c.y_train), len(r.y_train)],
        'Отложенная часть': [len(c.y_test), len(r.y_test)],
        'Размеры CV (train / val)': [', '.join(f'{len(tr)} / {len(val)}' for tr, val in split.folds)
                                     for split in (c, r)],
    }))
    print(f'Покупки: {c.y_train.mean():.1%} на обучении и {c.y_test.mean():.1%} на тесте.')
    print(f'Энергия: обучение {r.X_train.date.min()} — {r.X_train.date.max()}; '
          f'тест {r.X_test.date.min()} — {r.X_test.date.max()}.')


def show_training_data():
    c, r = [load_split(task) for task in TASKS]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.3), layout='constrained')
    frequency = np.bincount(c.y_train)
    ax[0].bar(['Нет покупки', 'Покупка'], frequency, color=[COLORS[0], COLORS[1]])
    for i, n in enumerate(frequency):
        ax[0].text(i, n, str(n), ha='center', va='bottom')
    ax[0].set(ylim=(0, 1.13 * frequency.max()), title='Классы в обучающей выборке', ylabel='Сессии')
    ax[1].hist(r.y_train, bins=32, color=COLORS[0])
    ax[1].set(yscale='log', title='Энергия в обучающей выборке',
              xlabel='Вт·ч за 10 минут', ylabel='Наблюдения (лог. шкала)')
    plt.show()


def show_cv(task, choice, table):
    metric, extra = ('F1', 'AP') if task == 'classification' else ('MAE', 'RMSE')
    cols = ['profile', metric, extra, 'fold_1', 'fold_2', 'fold_3', 'cv_std']
    display(Markdown(f'**{ "Классификация" if task == "classification" else "Регрессия" }**'))
    prep = table[table.phase == 'features'].copy()
    prep['изменение'] = prep[metric] - prep.iloc[0][metric]
    display(prep[cols + ['изменение']].round(4).reset_index(drop=True))
    tuned = table[table.phase == 'tuning'].sort_values([metric, extra],
                                                     ascending=(task != 'classification'), kind='stable')
    tuning_cols = ['params', 'threshold'] if task == 'classification' else ['params']
    display(tuned[tuning_cols + cols].head(6).round(4).reset_index(drop=True))
    profile, params, threshold = choice
    selected = '+'.join(profile) or 'base'
    print(f'Выбор по CV: {selected}, {params}' + (f', порог {threshold:.2f}' if threshold else ''))
    weakest = prep.loc[prep[metric].idxmin() if task == 'classification' else prep[metric].idxmax()]
    best = prep.loc[prep.profile == selected].iloc[0]
    print(f'Преобразования: base {metric}={prep.iloc[0][metric]:.4f}; '
          f'выбранный профиль {metric}={best[metric]:.4f}; '
          f'наименьшее качество у {weakest.profile} ({weakest[metric]:.4f}).')


def show_scores(results):
    for task in TASKS:
        table = results.loc[results.task == task].copy()
        cols = ['F1', 'AP', 'Precision', 'Recall'] if task == 'classification' else ['MAE', 'RMSE', 'R2']
        table = table.set_index(table.stage.map(STAGE_LABELS))[cols]
        table.loc[STAGE_LABELS['dummy']] = pd.Series(dummy_scores(task))
        display(Markdown(f'**{ "Классификация" if task == "classification" else "Регрессия (MAE и RMSE в Вт·ч)" }**'))
        display(table.round(4).rename_axis('Вариант'))


def show_diagnostics(predictions):
    c, r = [load_split(task) for task in TASKS]
    scores_c, scores_r = (predictions[t] for t in TASKS)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), layout='constrained')
    for stage, color in zip(STAGES, COLORS):
        PrecisionRecallDisplay.from_predictions(c.y_test, scores_c[stage][0], ax=ax[0],
                                                name=STAGE_LABELS[stage], color=color)
    ax[0].axhline(c.y_test.mean(), color='0.55', ls=':', lw=1)
    ax[0].set(title='Классификация: precision–recall', xlabel='Полнота', ylabel='Точность')
    ax[0].legend(loc='upper right', fontsize=7)
    raw, threshold = scores_c['custom_improved']
    ConfusionMatrixDisplay.from_predictions(c.y_test, raw > threshold, ax=ax[1], colorbar=False,
                                           cmap='Blues', display_labels=['Нет', 'Да'])
    ax[1].set(title='Покупка: NumPy с улучшениями', xlabel='Предсказано', ylabel='Фактически')
    plt.show()

    fig, ax = plt.subplots(figsize=(10.5, 3), layout='constrained')
    # Суточные средние показывают дрейф; метрики выше рассчитаны по 10-минутным точкам.
    frame = pd.DataFrame({'Факт': r.y_test,
                          STAGE_LABELS['improved']: scores_r['improved'][0],
                          STAGE_LABELS['custom_improved']: scores_r['custom_improved'][0]},
                         index=r.X_test.date)
    frame.resample('D').mean().plot(ax=ax, color=['#243a52', COLORS[1], COLORS[3]], marker='.', lw=1.3)
    ax.set(title='Энергопотребление на тесте по дням', xlabel='', ylabel='Среднее, Вт·ч / 10 мин')
    ax.legend(fontsize=8)
    plt.show()


def describe_changes(results):
    for task in TASKS:
        metric = 'F1' if task == 'classification' else 'MAE'
        unit = '' if task == 'classification' else ' Вт·ч'
        title = 'Классификация' if task == 'classification' else 'Регрессия'
        table = results[results.task == task].set_index('stage')
        comparisons = [('baseline', 'improved', 'Улучшения sklearn'),
                       ('baseline', 'custom', 'Собственная реализация к исходному sklearn'),
                       ('custom', 'custom_improved', 'Перенос улучшений в NumPy'),
                       ('improved', 'custom_improved', 'NumPy с улучшениями к улучшенному sklearn')]
        lines = []
        for a, b, label in comparisons:
            first, second = table.loc[a, metric], table.loc[b, metric]
            delta = second - first
            outcome = 'практически без изменения' if abs(delta) < 0.00005 else (
                'выше качество' if (delta > 0) == (task == 'classification') else 'ниже качество')
            lines.append(f'- {label}: **{first:.4f} → {second:.4f}**{unit} '
                         f'(Δ {delta:+.4f}{unit}; {outcome}).')
        if task == 'classification':
            b, i = table.loc['baseline'], table.loc['improved']
            extra = (f'После улучшений sklearn: точность {b.Precision:.3f} → {i.Precision:.3f}, '
                     f'полнота {b.Recall:.3f} → {i.Recall:.3f}, AP {b.AP:.3f} → {i.AP:.3f}. '
                     'Порог меняет рабочую точку, но сам по себе не меняет AP.')
        else:
            b, i = table.loc['baseline'], table.loc['improved']
            extra = (f'После улучшений sklearn: RMSE {b.RMSE:.2f} → {i.RMSE:.2f} Вт·ч, '
                     f'R² {b.R2:.3f} → {i.R2:.3f}. '
                     'MAE и RMSE могут двигаться в разные стороны, если меняются ошибки на пиках.')
        display(Markdown(f'**{title}: {metric}**\n\n' + '\n'.join(lines) + '\n\n' + extra))


def read_all_results():
    frame = pd.concat([pd.read_csv(ROOT / 'results' / f'{a}_test.csv') for a in ALGORITHMS],
                      ignore_index=True)
    key = ['algorithm', 'task', 'stage']
    if len(frame) != len(ALGORITHMS) * len(TASKS) * len(STAGES) or frame.duplicated(key).any():
        raise ValueError('В сравнении должны быть все 40 уникальных оценок')
    for task in TASKS:
        if not frame.loc[frame.task == task, 'n_test'].eq(len(load_split(task).y_test)).all():
            raise ValueError(f'Размер теста для {task} не совпадает')
    return frame


def overview(frame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    for task, metric, ax in zip(TASKS, ('F1', 'MAE'), axes):
        pivot = frame[frame.task == task].pivot(index='algorithm', columns='stage', values=metric)
        pivot = pivot.reindex(index=ALGORITHMS, columns=STAGES)
        pivot.index = pivot.index.map(SHORT)
        pivot.columns = [STAGE_LABELS[s] for s in STAGES]
        pivot.iloc[::-1].plot.barh(ax=ax, color=COLORS, width=0.8, legend=False)
        ax.axvline(dummy_scores(task)[metric], ls=':', color='0.35', lw=1)
        ax.set(xlabel='F1 покупки (выше лучше)' if task == 'classification' else 'MAE, Вт·ч (ниже лучше)',
               ylabel='')
        display(pivot.round(4))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=4, fontsize=8)
    plt.show()


def best_results(frame):
    for task in TASKS:
        f = frame[frame.task == task].copy()
        metric, extra = ('F1', 'AP') if task == 'classification' else ('MAE', 'RMSE')
        ranking = f.sort_values([metric, extra], ascending=(task == 'regression'))
        dummy = dummy_scores(task)[metric]
        best = ranking.iloc[0]
        sklearn = ranking[~ranking.stage.str.startswith('custom')].iloc[0]
        custom = ranking[ranking.stage.str.startswith('custom')].iloc[0]
        changes = f.pivot(index='algorithm', columns='stage', values=metric)
        delta = changes.improved - changes.baseline
        significant = delta.abs() > 0.00005
        better = ((delta > 0) if task == 'classification' else (delta < 0)) & significant
        title = 'Классификация' if task == 'classification' else 'Регрессия'
        unit = '' if task == 'classification' else ' Вт·ч'
        ties = ranking[np.isclose(ranking[metric], best[metric], atol=5e-9, rtol=0)
                       & np.isclose(ranking[extra], best[extra], atol=5e-9, rtol=0)]
        leaders = '; '.join(f'{SHORT[r.algorithm]} ({STAGE_LABELS[r.stage]})' for r in ties.itertuples())
        context = ('F1 ориентира равен нулю, потому что он не предсказывает покупки при пороге 0.5.'
                   if task == 'classification' else
                   'Ни одна обученная модель не обошла медиану по MAE.' if (f[metric] > dummy).all() else
                   'Сравнение с медианой показывает практический выигрыш по MAE.')
        if task == 'regression':
            context += (f' Лучший RMSE модели: {f.RMSE.min():.2f} Вт·ч против '
                        f'{dummy_scores(task)["RMSE"]:.2f} Вт·ч у медианы.')
        display(Markdown(f'''**{title}.** Лучшая основная метрика среди исследуемых моделей:
**{leaders}** — {metric} **{best[metric]:.4f}**{unit}, {extra} {best[extra]:.4f}{unit}.
Лучший sklearn: {SHORT[sklearn.algorithm]} ({sklearn[metric]:.4f}{unit}); лучшая реализация NumPy:
{SHORT[custom.algorithm]} ({custom[metric]:.4f}{unit}). Простой ориентир: {dummy:.4f}{unit}.
Подбор улучшил библиотечную модель на тесте в {better.sum()} из {len(better)} семейств. {context}
'''))
        view = ranking[['algorithm', 'stage', metric, extra] +
                       (['Precision', 'Recall'] if task == 'classification' else ['R2'])].copy()
        view.algorithm = view.algorithm.map(SHORT)
        view.stage = view.stage.map(STAGE_LABELS)
        display(view.reset_index(drop=True).round(4))
