"""Пакетные признаки повторов внутри дня.

При прогнозе доступны все показы тестового набора, включая последующие.
Эти признаки нельзя использовать для онлайн-ранжирования в момент показа.
"""

import numpy as np
import pandas as pd


def _pairs(frame):
    """Сопоставить повторные показы по объявлению и числу просмотров.

    Такое совпадение не доказывает, что запросы оставил один покупатель.
    Когда возможно, уточняем интервал по времени с последнего просмотра.
    """
    item = frame["item_id"].to_numpy()
    views = frame["user_views_7d"].fillna(-1).to_numpy()
    age = frame["item_age_days"].to_numpy()
    hours = frame["user_logcat_hours_since_view"].to_numpy()
    order = np.lexsort((hours, age, views, item)).astype(np.int32)
    pairs = []
    for step in range(1, 11):
        x, y = order[:-step], order[step:]
        same = (item[x] == item[y]) & (views[x] == views[y]) & (views[x] >= 0)
        x, y = x[same], y[same]
        dt = (age[y] - age[x]) * 86400
        refined = np.round((hours[y] - hours[x]) * 3600)
        exact = np.isfinite(refined) & (abs(dt - refined) <= np.maximum(3, age[x] * 0.012))
        dt = np.where(exact, refined, dt)
        valid = (dt > 0.5) & (dt <= 28800)
        pairs.append((x[valid], y[valid], dt[valid], exact[valid]))
    return pairs


def _nearest(frame, pairs):
    """Изменения pCTR соседних показов относительно других общих объявлений."""
    out = {}
    sid = frame["sid"].to_numpy()
    p = frame["pctr"].to_numpy()
    query = frame["query"].to_numpy()
    logit = np.log((p + 0.0001) / (1.0001 - p))
    n = int(sid.max()) + 1

    def emit(name, idx, values, default=np.nan):
        column = np.full(len(frame), default, np.float32)
        column[idx] = values
        out["ctx_" + name] = column

    def summarize(x, y, dt, previous):
        diff = p[y] - p[x]
        change = logit[y] - logit[x]
        key = sid[x].astype(np.int64) * n + sid[y]

        def transform(values, how):
            return pd.Series(values).groupby(key, sort=False).transform(how).to_numpy()

        count = transform(diff, "size")
        residual = change - transform(change, "median")
        spread = transform(abs(residual), "median")
        counts_per_search = np.bincount(sid[x], minlength=n)[sid]
        if previous:
            emit("prev_gap", x, dt)
            emit("prev_same_query", x, query[x] == query[y])
            emit("prev_residual", x, residual)
            emit("prev_delta", x, -diff)
            emit("prev_count", slice(None), counts_per_search)
        else:
            emit("gap", x, dt)
            emit("same_query", x, query[x] == query[y])
            emit("shared_count", x, count)
            emit("delta", x, diff)
            emit("logit_delta", x, change)
            emit("residual", x, residual)
            emit("surprise", x, residual / (0.008 + spread))
            emit("next_count", slice(None), counts_per_search)
            jumps = np.bincount(sid[x[residual > 0.12]], minlength=n)
            emit("high_change", slice(None), jumps[sid])

    x, y, dt, _ = pairs[0]
    valid = dt <= 14400
    summarize(x[valid], y[valid], dt[valid], previous=False)
    summarize(y[valid], x[valid], dt[valid], previous=True)

    # Дополнительно проверяем до шести следующих показов за два часа.
    x, y, dt, _ = (np.concatenate(part) for part in zip(*pairs[:6]))
    valid = (query[x] == query[y]) & (dt <= 7200)
    x, y = x[valid], y[valid]
    peak = np.full(len(frame), -np.inf, np.float32)
    np.maximum.at(peak, x, logit[y] - logit[x])
    peak[~np.isfinite(peak)] = np.nan
    out["ctx_peak_shift"] = peak
    emit("count_same", slice(None), np.bincount(x, minlength=len(frame)))
    return out


def _sequence(frame, pairs):
    """Изменения между несколькими показами и их сила для разных интервалов."""
    out = {}
    sid = frame["sid"].to_numpy()
    p = frame["pctr"].to_numpy()
    query = frame["query"].to_numpy()
    views = frame["user_views_7d"].fillna(-1).to_numpy()
    sizes = np.bincount(sid)
    logit = np.log((p + 0.0003) / (1.0003 - p))

    def emit(name, values):
        out["seq_" + name] = np.asarray(values, dtype=np.float32)

    def aggregate(values, key, how):
        return pd.Series(values).groupby(key, sort=False).transform(how).to_numpy(np.float32)

    def highest(rows, values):
        maxima = np.full(len(sid), -np.inf, np.float32)
        np.maximum.at(maxima, rows, values)
        maxima[~np.isfinite(maxima)] = np.nan
        return maxima

    x, y, dt, exact = (np.concatenate(part) for part in zip(*pairs))
    key = sid[x].astype(np.int64) * len(sizes) + sid[y]
    count = aggregate(dt, key, "size")
    valid = (count >= 2) | exact | ((views[x] > 0) & (query[x] == query[y]))
    x, y, dt, exact, key, count = [v[valid] for v in (x, y, dt, exact, key, count)]
    delta = logit[y] - logit[x]
    median = aggregate(delta, key, "median")
    residual = delta - median
    mad = aggregate(abs(residual), key, "median")
    ratio = residual / (mad + 0.008)
    relative = delta / (abs(median) + mad + 0.008)
    std = aggregate(residual, key, "std")

    def forward(name, values):
        emit(name, highest(x, values))

    forward("delta", p[y] - p[x])
    forward("absrise", residual)
    forward("relmax", relative)
    forward("adj", ratio)
    forward("confadj", ratio * (count / (count + 4)))
    forward("pick", np.minimum(ratio, relative))
    forward("shiftvsmed", p[y] - p[x] - aggregate(p[y] - p[x], key, "median"))
    forward("signal", residual / (0.001 + std))
    forward("rise5", np.where(dt >= 5, delta, -np.inf))
    forward("rise30", np.where(dt >= 30, delta, -np.inf))
    forward("rise120", np.where(dt >= 120, delta, -np.inf))
    forward("riseearly", np.where(dt <= 60, delta, -np.inf))
    forward("diffquery", np.where(query[x] != query[y], delta, -np.inf))
    forward("firstgap", -dt)
    forward("lastgap", dt)
    forward("sz", count)

    # Сохраняем контекст того повтора, где стандартизованный рост был максимален.
    best = np.flatnonzero(highest(x, ratio)[x] == ratio)
    for name, values in [
        ("bestd", delta), ("bestgap", dt), ("bestsize", count),
        ("bestmed", median), ("bestmad", mad), ("bestexact", exact),
    ]:
        column = np.full(len(sid), np.nan, np.float32)
        column[x[best]] = values[best]
        emit(name, column)

    emit("peakprev", highest(y, delta))
    emit("prevadj", highest(y, ratio))
    emit("prevpick", highest(y, np.minimum(ratio, relative)))
    emit("prevdt", highest(y, -dt))

    def mean(values):
        return (np.bincount(sid, weights=values) / sizes)[sid]

    for prefix, rows in [("p", y), ("n", x)]:
        total = np.bincount(rows, minlength=len(sid))
        same = np.bincount(rows[query[x] == query[y]], minlength=len(sid))
        emit(prefix + "seenrel", total - mean(total))
        emit(prefix + "same", same - mean(same))
        emit(prefix + "samefrac", (same > 0) - mean(same > 0))
        emit(prefix + "old", highest(rows, dt))
        emit(prefix + "diff", np.bincount(rows[query[x] != query[y]], minlength=len(sid)))
    return out


def build():
    """Вычислить признаки отдельно по дням, не связывая train с test."""
    columns = [
        "sid", "day", "pctr", "item_age_days", "query", "user_views_7d",
        "item_id", "user_logcat_hours_since_view", "target",
    ]
    data = pd.read_parquet("data.parquet", columns=columns)
    is_test = data.pop("target").isna()
    by_day = data.groupby([is_test, data["day"]], sort=False, dropna=False).indices
    for filename, compute in [("expl_context.npz", _nearest), ("sequence.npz", _sequence)]:
        # Каждый набор отдельно, чтобы ограничить пиковую память на больших файлах.
        result = {}
        for indices in by_day.values():
            frame = data.iloc[indices].copy()
            frame["sid"] = pd.factorize(frame["sid"], sort=False)[0].astype(np.int32)
            features = compute(frame, _pairs(frame))
            for name, column in features.items():
                if name not in result:
                    result[name] = np.empty(len(data), dtype=np.float32)
                result[name][indices] = column
            del frame, features
        np.savez(filename, **result)
        del result