"""Ансамбль LightGBM и нейросетей для ранжирования выдачи."""

from contextlib import ExitStack
import gc

import numpy as np
import pandas as pd

from . import neural, terms, contrast, signals
from .metric import groups, ndcg10

# Веса применяются к сырым скорам. Для каждого варианта MLP берём среднее трёх сетей.
WEIGHTS = {"softmax_terms": 0.40, "mlp_peers": 0.20, "mlp_terms": 0.20, "lambdarank": 0.20}
SOURCES = {
    "softmax_terms": ["base", "text", "extra", "expl_context", "sequence", "derived",
                      "lex", "peers", "terms"],
    "lambdarank": ["base", "text", "extra", "expl_context"],
}


def matrices(sources, train_idx, pred_idx):
    """Загружаем столбцы по одному, чтобы не держать в памяти неактивные выдачи."""
    with ExitStack() as stack:
        archives = [stack.enter_context(np.load(name + ".npz")) for name in sources]
        fields = {k: archive for archive in archives for k in archive.files}
        train = np.empty((len(train_idx), len(fields)), dtype="f", order="F")
        test = np.empty((len(pred_idx), len(fields)), dtype="f", order="F")
        for j, (field, archive) in enumerate(fields.items()):
            v = archive[field]
            train[:, j] = v[train_idx]
            test[:, j] = v[pred_idx]
    return train, test, list(fields)


def softmax_objective(y, sizes, ideal, day_weight):
    """Сравниваем объявления внутри выдачи, нормируя вес действия на IDCG."""
    g = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    gain = y / ideal[g]
    total = np.add.reduceat(gain, starts)[g]

    def objective(raw, dataset):
        if np.max(np.abs(raw)) > 500:
            raw = raw - np.maximum.reduceat(raw, starts)[g]
        probability = np.exp(raw)
        probability /= np.add.reduceat(probability, starts)[g]
        gradient = (total * probability - gain) * day_weight
        hessian = total * probability * (1 - probability) * day_weight
        return gradient, hessian

    return objective


def boost(kind, train_idx, pred_idx, sid, y, old, threads):
    import lightgbm as lgb

    x, v, names = matrices(SOURCES[kind], train_idx, pred_idx)
    # Если во всём обучении все признаки постоянны, дерево не сможет разделить строки.
    def varies(column):
        if np.isnan(column[0]):
            return np.isfinite(column).any()
        return np.any(column != column[0])

    if not any(varies(column) for column in x.T):
        print(f"  Все признаки модели {kind} постоянны. Для этой модели использую pctr.", flush=True)
        return v[:, names.index("pctr")].astype(float)
    target = y[train_idx]
    sizes, ideal = groups(sid[train_idx], target)
    rank = kind == "lambdarank"
    seed = 721 if rank else 220
    day_weight = np.where(old[train_idx], 0.55 if rank else 0.67, 1.0)
    # Небольшие наборы требуют меньших листьев.
    leaf_size = min(320 if rank else 280, max(1, len(train_idx) // 180))
    params = dict(num_threads=threads, learning_rate=0.062 if rank else 0.087,
                  num_leaves=13 if rank else 14, max_depth=6, min_data_in_leaf=leaf_size,
                  lambda_l2=1.5 if rank else 2.1, max_bin=127, feature_fraction=0.83 if rank else 0.61,
                  bagging_fraction=0.86, bagging_freq=1, force_col_wise=True, metric="None",
                  verbosity=-1, seed=seed, feature_fraction_seed=seed, bagging_seed=seed)
    if len(train_idx) < 500:
        params.update(min_data_in_bin=1, bagging_fraction=1.0, feature_fraction=1.0)
    if rank:
        params.update(objective="lambdarank", label_gain=[0, 1, 2, 3], lambdarank_truncation_level=11)
        rounds = 150
    else:
        params["objective"] = softmax_objective(target, sizes, ideal, day_weight)
        rounds = 215
    dataset = lgb.Dataset(x, label=target, group=sizes.astype("int32"),
                          weight=day_weight if rank else None, feature_name=names)
    try:
        model = lgb.train(params, dataset, num_boost_round=rounds)
    except lgb.basic.LightGBMError as exc:
        if "num_features()" in str(exc):
            print(f"  В модели {kind} нет признаков для разделения строк. Использую pctr.", flush=True)
            return v[:, names.index("pctr")].astype(float)
        raise ValueError(f"Ошибка ранжирования {kind}. {exc}") from exc
    return model.predict(v, raw_score=True, num_threads=threads)


def fit_predict(train_idx, pred_idx, sid, y, day, old, threads):
    """Сформировать прогноз через взвешенную сумму исходных скоров."""
    if not len(train_idx):
        raise ValueError("В train нет ни одной выдачи с target > 0.")
    starts = np.r_[0, np.flatnonzero(np.diff(sid[train_idx])) + 1]
    gains = y[train_idx]
    if np.all(np.maximum.reduceat(gains, starts) == np.minimum.reduceat(gains, starts)):
        raise ValueError("В train нужна хотя бы одна выдача с разными значениями target.")

    # Метки собственного дня исключаются. Если день только один, признак нейтрален.
    if len(np.unique(day[train_idx])) < 2:
        zeros = np.zeros(len(sid), dtype="f")
        np.savez("terms.npz", **{"term_" + key: zeros for key in terms.NAMES})
    else:
        print("  Статистика слов с исключением дня выдачи", flush=True)
        terms.build(train_idx, pred_idx, sid, y, day)

    # Последний обучающий день идёт отдельным блоком. Выдачи не разрываются.
    newest = day[train_idx] == day[train_idx].max()
    nn_idx = np.r_[train_idx[~newest], train_idx[newest]]
    result = np.zeros(len(pred_idx), dtype=float)
    for i, (name, weight) in enumerate(WEIGHTS.items(), 1):
        print(f"  Модель {i}/{len(WEIGHTS)} — {name}", flush=True)
        if name in neural.NETWORKS:
            scores = neural.predict(nn_idx, pred_idx, sid, y, old, name)
        else:
            scores = boost(name, train_idx, pred_idx, sid, y, old, threads)
        if name == "softmax_terms":
            softmax_terms = scores.astype(float)
        result += weight * scores.astype(float)
        del scores
        gc.collect()
    baseline = result / sum(WEIGHTS.values())
    print("  Обучение сетей с дополнительными признаками", flush=True)
    signals.build()
    contrast.build()
    extra = contrast.predict(nn_idx, pred_idx, sid, y, old)
    candidate = (1 - contrast.WEIGHT) * baseline + contrast.WEIGHT * extra
    del extra
    gc.collect()
    from . import refine
    print("  Уточнение начальной оценки с помощью LightGBM", flush=True)
    tree5 = refine.predict(train_idx, pred_idx, sid, y, old, threads)
    gc.collect()
    from . import focus
    print("  Сравнение цены и релевантности внутри выдачи", flush=True)
    targeted = focus.predict(nn_idx, pred_idx, sid, y, old)
    gc.collect()
    return (0.4 * candidate
            + 0.2 * softmax_terms
            + 0.2 * tree5
            + 0.2 * targeted)


def run(threads, validate=False):
    if validate:
        raise ValueError("Для проверки используйте отдельный блокнот Ranking-R5-Validation.")
    data = pd.read_parquet("data.parquet", columns=["sid", "day", "target"])
    sid, day, y = (data[k].to_numpy() for k in data.columns)
    train = np.isfinite(y)
    _, ideal = groups(sid, y)
    active = train & (ideal[sid] > 0)
    return fit_predict(np.flatnonzero(active), np.flatnonzero(~train), sid, y, day,
                       np.load("old.npy"), threads)
