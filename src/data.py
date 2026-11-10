"""Данные варианта 19 группы 406 и фиксированный протокол разбиения."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DAY = 144  # 144 десятиминутных интервала
CAT = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
BASE_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/'
FILES = {
    'classification': ('00468', 'online_shoppers_intention.csv', 12330,
                       'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'),
    'regression': ('00374', 'energydata_complete.csv', 19735,
                   '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'),
}
ENERGY_MIRROR = ('https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/'
                 'e3e4c27a4ae2b41b21f84b4c9ac2d822d3d0ace1/energydata_complete.csv')


def load_frame(task):
    folder, filename, expected, digest = FILES[task]
    path = ROOT / 'data' / filename
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        sources = [f'{BASE_URL}{folder}/{filename}']
        if task == 'regression':
            sources.insert(0, ENERGY_MIRROR)
        error = None
        for url in sources:
            try:
                with urlopen(url, timeout=45) as response:
                    payload = response.read()
                if sha256(payload).hexdigest() != digest:
                    raise ValueError('Контрольная сумма не совпала')
                break
            except (OSError, ValueError) as exc:
                error = exc
        else:
            raise RuntimeError(f'Не удалось скачать {filename}; см. README.') from error
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Файл {filename} отличается от версии UCI; см. README.')
    frame = pd.read_csv(path)
    if len(frame) != expected or frame.isna().any().any():
        raise ValueError(f'Неверный размер или пропуски в {filename}; проверьте файл UCI.')
    return frame


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    folds: list


@lru_cache(maxsize=2)
def load_split(task):
    data = load_frame(task)
    if task == 'classification':
        # Одинаковые доступные признаки всегда попадают в один блок.
        X = data.drop(columns=['Revenue', 'PageValues'])
        y = data['Revenue'].astype(int).to_numpy()
        groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
        split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        train, test = next(split.split(X, y, groups))
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=SEED + 1)
        folds = list(cv.split(X.iloc[train], y[train], groups[train]))
    elif task == 'regression':
        data['date'] = pd.to_datetime(data['date'], format='%Y-%m-%d %H:%M:%S')
        data = data.sort_values('date').reset_index(drop=True)
        if not data['date'].diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all():
            raise ValueError('Временная сетка должна иметь постоянный шаг 10 минут')
        y = data['Appliances'].to_numpy(dtype=float)
        X = data.drop(columns=['Appliances', 'rv1', 'rv2'])
        cut = int(0.8 * len(data))
        train, test = np.arange(cut - DAY), np.arange(cut, len(data))
        folds = list(TimeSeriesSplit(n_splits=3, gap=DAY).split(train))
    else:
        raise ValueError(f'Неизвестная задача: {task}')
    return Split(X.iloc[train], X.iloc[test], y[train], y[test], folds)


def features(X, task, profile):
    """Построчные признаки без подгонки по данным других наблюдений."""
    X = X.copy()
    if task == 'classification' and 'behavior' in profile:
        count = ['Administrative', 'Informational', 'ProductRelated']
        duration = [f'{name}_Duration' for name in count]
        total = X[count].sum(axis=1)
        elapsed = X[duration].sum(axis=1)
        X['ProductShare'] = X['ProductRelated'] / total.clip(lower=1)
        X['SecondsPerPage'] = np.log1p(elapsed / total.clip(lower=1))
        X['TotalPages'] = np.log1p(total)
        X[count + duration] = np.log1p(X[count + duration])
    if task == 'regression':
        date = X.pop('date')
        if 'calendar' in profile:
            hour = (date.dt.hour * 60 + date.dt.minute) / 1440
            weekday = date.dt.dayofweek / 7
            X['HourSin'], X['HourCos'] = np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)
            X['WeekSin'], X['WeekCos'] = np.sin(2 * np.pi * weekday), np.cos(2 * np.pi * weekday)
            X['IsWeekend'] = (date.dt.dayofweek >= 5).astype(float)
        if 'thermal' in profile:
            rooms = [i for i in range(1, 10) if i != 6]
            temp = X[[f'T{i}' for i in rooms]]
            humidity = X[[f'RH_{i}' for i in rooms]]
            X['IndoorOutdoorTemp'] = temp.mean(axis=1) - X['T_out']
            X['RoomTempRange'] = temp.max(axis=1) - temp.min(axis=1)
            X['IndoorOutdoorHumidity'] = humidity.mean(axis=1) - X['RH_out']
    return X


def matrices(X_train, X_eval, task, profile):
    train, test = (features(x, task, profile) for x in (X_train, X_eval))
    if task == 'regression':
        if 'scale' in profile:
            scaler = StandardScaler()
            return scaler.fit_transform(train), scaler.transform(test)
        return train.to_numpy(dtype=float), test.to_numpy(dtype=float)
    num = [name for name in train if name not in CAT]
    encoder = (OneHotEncoder(handle_unknown='ignore', sparse_output=False) if 'onehot' in profile
               else OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    # One-hot столбцы остаются 0/1, чтобы редкие категории не получили чрезмерный вес.
    if 'scale' in profile and 'onehot' not in profile:
        from sklearn.pipeline import make_pipeline
        encoder = make_pipeline(encoder, StandardScaler())
    transformer = ColumnTransformer([
        ('num', StandardScaler() if 'scale' in profile else 'passthrough', num),
        ('cat', encoder, CAT),
    ])
    return transformer.fit_transform(train), transformer.transform(test)


if __name__ == '__main__':
    for name in FILES:
        print(name, load_frame(name).shape)
