"""Полносвязные сети для ранжирования внутри выдачи на NumPy."""

from contextlib import ExitStack
from typing import NamedTuple

import numpy as np

from .metric import groups


class Network(NamedTuple):
    seed: int
    epochs: int
    hidden: int
    past_weight: float
    dropout: float


# Внутри варианта усредняются скоры трёх независимо обученных сетей.
NETWORKS = {
    "mlp_peers": (
        Network(913, 7, 40, 0.60, 0.09),
        Network(412, 7, 48, 0.78, 0.10),
        Network(46, 8, 32, 0.85, 0.12),
    ),
    "mlp_terms": (
        Network(204, 7, 48, 0.65, 0.08),
        Network(621, 7, 40, 0.89, 0.12),
        Network(921, 6, 32, 0.6, 0.08),
    ),
}


LEX = (
    "edit_prec ordered numeric_gap subseq_f1 idf4_p typical_sqrt novel extra_common "
    "rel_edit rel_prec rel_ordered rel_span rel_idfr rel_idff rel_common"
)
PEERS = (
    "similarity closest near_ratio viewed_match viewed_price price_diff price_deviation price_rank "
    "age_diff ctr_diff ctr_rank query_diff cost_neighbors cost_match cost_query age_match joint_rank"
)


def _features(train_idx, predict_idx, old, variant, files):
    """Читаем по одному признаку. Статистики нормировки берём только из train."""
    idx = np.concatenate((train_idx, predict_idx))
    n = len(train_idx)
    width = 109 + len(LEX.split()) + len(PEERS.split())
    if variant == "mlp_terms":
        width += 6
    train = np.empty((n, width), dtype="f")
    test = np.empty((len(predict_idx), width), dtype="f", order="F")
    column = 0

    def get(key):
        return files[key][key][idx]

    def add(values, mean=0, scale=1, limit=4):
        nonlocal column
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(mean):
            train[:, column] = test[:, column] = 0
        else:
            normalized = np.asarray((values - mean) / scale, dtype="f")
            normalized[~np.isfinite(normalized)] = 0
            np.clip(normalized, -limit, limit, out=normalized)
            train[:, column] = normalized[:n]
            test[:, column] = normalized[n:]
        column += 1

    def standardize(keys, weight, log=False, prefix=""):
        for key in keys.split():
            values = get(prefix + key)
            if log:
                values = np.log1p(values)
            sample = values[:n]
            if np.isfinite(sample).any():
                add(values, np.nanmean(sample), np.nanstd(sample) / weight)
            else:
                add(values, scale=0)

    # Вероятность открытия, положение в выдаче и разброс вероятностей.
    add(~old[idx], 0.5, 0.5)
    mean_p = get("pmean")
    std_p = get("pstd")
    add(get("pctr"), 0.15, 0.1)
    add(mean_p, 0.14, 0.1)
    add(std_p, 0.03, 0.015)
    add(std_p / (mean_p + 0.01), 0.3, 0.15)
    add(mean_p > 0.16, 0.5, 0.5)
    add(get("pzscore"))
    add(get("plog_odds_diff"), 0, 0.35)
    add(get("prel"), 1, 0.3)
    add(get("ptoprel"), 0.6, 0.25)
    add(get("ppct"), 0.5, 0.3)
    add(get("pmdiff"), 0, 0.04)
    standardize("prank", 1, log=True)
    add(get("prank") == 1, 0, 0.7)

    # Цена и возраст объявления относительно конкурентов.
    standardize("size category cmedian cstd amedian astd", 0.65)
    standardize("q_freq loc_freq", 0.55, log=True)
    add(get("size") == 35, 0.6, 0.5)
    standardize("price item_age_days price_copies price_mod price_mod100 arank", 0.8, log=True)
    standardize("azscore apct cmdiff czscore cpct cabsz cabsm", 0.9)
    add(get("price") == 0, 0, 0.7)

    # Просмотры объявления и предпочтения покупателя по цене.
    add(get("user_history_present"), 0.7, 0.6)
    add(get("user_logcat_view_share_7d"), 0.35, 0.4)
    standardize("user_views_7d", 0.65, log=True)
    standardize("user_logcat_views_7d", 0.7, log=True)
    add(np.log1p(get("user_logcat_hours_since_view")), 3.5, 1.35)
    add(get("user_logcat_pop"), 1, 0.28)
    add(get("user_item_any"), 0, 0.22, limit=5)
    add(np.log1p(get("user_item_views_7d")), 0, 0.45)
    add(get("user_item_share") ** 0.5, 0, 0.15)
    add(get("user_item_hours_since_view"), 72, 30)
    add(get("user_item_last") == 0, 0, 0.32)
    add(get("user_item_hr_diff") == 0, 0, 0.4)
    add(np.log1p(get("user_item_count")), 0, 0.65)
    add(get("price_vs_user_logcat_median_7d"), 0, 1.5)
    add(get("user_abs_dist"), 1, 1.2)
    add(get("user_abs_rel"), 0, 0.8)
    add(get("user_rank_dist") / get("size"), 0.5, 0.29)
    add(get("user_abs_dist") == 0, 0, 0.65)
    add(get("user_med_vs_q"), 0, 1.4)

    # Тексты и частотность сочетаний запроса с объявлением.
    lengths = "q_chars q_nums n_chars n_words n_nums n_caps n_latin special position copies stem_rank"
    scores = (
        "exact_recall exact_precision stem_precision rel_specificity shared shared_rare "
        "num_recall gram_f1 gram_precision rel_recall rel_gram rel_fuzzy rel_stem"
    )
    frequencies = "title_lfreq_diff title_price_diff title_p_diff tq_lfreq_diff item_lfreq_diff iq_lfreq_diff"
    shifts = "iq_p_diff iq_p_z_diff item_p_diff item_p_z_diff"
    standardize(lengths, 0.65, log=True, prefix="txt_")
    standardize(scores, 0.85, prefix="txt_")
    standardize(frequencies, 0.60)
    for key in shifts.split():
        add(np.arcsinh(get(key) * 250), 0, 1.35)

    # Признаки повторных показов для пакетного прогноза.
    for key in ("ctx_gap", "ctx_prev_gap"):
        gap = get(key)
        add(np.isfinite(gap), 0, 0.7)
        add(np.log1p(gap), 3.7, 2)
    add(get("ctx_same_query"), 0.5, 0.55)
    add(get("ctx_shared_count"), 15, 15)
    add(get("ctx_next_count") / get("size"))
    for key, scale in (
        ("delta", 0.003), ("residual", 0.015), ("surprise", 0.6),
        ("peak_shift", 0.04), ("prev_delta", 0.005), ("prev_residual", 0.04),
    ):
        add(np.arcsinh(get("ctx_" + key) / scale), 0, 0.78, limit=6)
    for key, scale in (
        ("adj", 1), ("pick", 1), ("prevpick", 1),
        ("rise5", 0.035), ("nseenrel", 1), ("pseenrel", 1),
    ):
        add(np.arcsinh(get("seq_" + key) / scale), limit=5)

    standardize(LEX, 0.65, prefix="lex_")
    standardize(PEERS, 0.60, prefix="peer_")

    if variant == "mlp_terms":
        standardize("mean worst best query category bigram", 0.75, prefix="term_")

    if column != width:
        raise ValueError(f"Вариант {variant}: ожидалось {width} входов сети, собрано {column}")
    return train, test


def _fit(train, y, old, sizes, ideal, batch, config):
    """Обучение сети с активацией SiLU и softmax по отдельным выдачам."""
    rng = np.random.default_rng(config.seed)
    offset = np.r_[0, np.cumsum(sizes)]
    weights = np.where(old, config.past_weight, 1.0)
    # Целевой вес пропорционален target с поправкой на идеальный DCG@10.
    gain = (weights * y / np.repeat(ideal, sizes)).astype("f")
    total_gain = np.repeat(np.add.reduceat(gain, offset[:-1]), sizes)
    group = np.repeat(np.arange(len(sizes), dtype="i"), sizes)

    width, hidden = train.shape[1], config.hidden
    w = (rng.standard_normal((width, hidden), dtype="f") * (0.72 / np.sqrt(width))).astype("f")
    b = np.zeros((1, hidden), "f")
    v = rng.standard_normal(hidden, dtype="f") * 0.06
    params = [w, b, v]
    avg_grad = [np.zeros_like(p) for p in params]
    avg_square = [np.zeros_like(p) for p in params]
    step = 0
    snapshots = []

    for epoch in range(config.epochs):
        # Границы батчей проходят только между выдачами.
        first = rng.integers(30, batch)
        cuts = np.asarray([0, *range(first, len(sizes), batch), len(sizes)])
        for k in rng.permutation(len(cuts) - 1):
            left, right = cuts[k:k + 2]
            start, end = offset[left], offset[right]
            x = train[start:end]
            z = x @ w + b
            sigmoid = 1 / (1 + np.exp(-z))
            h = z * sigmoid
            mask = rng.random(h.shape, dtype="f") >= config.dropout
            h *= mask
            logits = h @ v

            starts = offset[left:right] - start
            local_group = group[start:end] - left
            if logits.max() > 70 or logits.min() < -70:
                logits -= np.maximum.reduceat(logits, starts)[local_group]
            prob = np.exp(logits)
            prob /= np.add.reduceat(prob, starts)[local_group]
            grad = (total_gain[start:end] * prob - gain[start:end]) / (right - left)
            dv = h.T @ grad
            dz = grad[:, None] * v[None, :]
            dz *= mask
            dz *= sigmoid * (1 + z * (1 - sigmoid))
            db = dz.sum(0, keepdims=True)
            dw = x.T @ dz

            # AdamW с коротким разогревом и косинусным снижением шага.
            step += 1
            progress = (epoch + (step - 1) % len(cuts) / (len(cuts) - 1)) / config.epochs
            lr = 0.004 * min(1, step / 25) * (0.25 + 0.75 * np.cos(1.5708 * progress) ** 2)
            factor = lr * np.sqrt(1 - 0.99**step) / (1 - 0.9**step)
            for p, g, avg, var in zip(params, [dw, db, dv], avg_grad, avg_square):
                avg *= 0.9
                avg += 0.1 * g
                var *= 0.99
                var += 0.01 * g * g
                p *= 1 - lr * 0.05
                p -= factor * avg / (np.sqrt(var) + 1e-7)

        if epoch >= config.epochs // 2:
            snapshots.append([p.copy() for p in params])

    return [np.mean(history, axis=0) for history in zip(*snapshots)]


def _score(test, params):
    w, b, v = params
    result = np.empty(len(test), "f")
    for start in range(0, len(test), 8192):
        section = slice(start, start + 8192)
        z = test[section] @ w + b
        z /= 1.0 + np.exp(-z)
        result[section] = z @ v
    return result


def predict(train_idx, predict_idx, sid, y, old, variant):
    """Вернуть сырые скоры в порядке predict_idx для одного варианта MLP.

    Обучающие выдачи должны идти целыми группами и иметь хотя бы одно действие.
    Массив old указывает строки из периода с прежним распределением pctr.
    """
    if len(train_idx) == 0:
        raise ValueError("Нет обучающих выдач с действиями")
    if len(predict_idx) == 0:
        return np.empty(0, dtype="f")

    old = np.asarray(old, dtype=bool)
    train_y = y[train_idx]
    sizes, ideal = groups(sid[train_idx], train_y)
    if np.any(ideal <= 0):
        raise ValueError("В train_idx включена выдача без действий")

    sources = ["base", "text", "extra", "expl_context", "sequence", "lex", "peers"]
    if variant == "mlp_terms":
        sources.append("terms")
    with ExitStack() as stack:
        archives = [stack.enter_context(np.load(name + ".npz")) for name in sources]
        files = {key: archive for archive in archives for key in archive.files}
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            train, test = _features(train_idx, predict_idx, old, variant, files)

    scores = []
    batch = 112
    for network in NETWORKS[variant]:
        params = _fit(train, train_y, old[train_idx], sizes, ideal, batch, network)
        scores.append(_score(test, params))
    result = np.mean(scores, axis=0)
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Нейросеть {variant} вернула некорректные скоры")
    return result