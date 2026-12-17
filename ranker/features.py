"""Числовые признаки для пакетного ранжирования объявлений.

Строки data.parquet упорядочены по выдачам. Номера sid идут подряд с нуля.
Метки действий здесь не используются.
"""

import numpy as np
import pandas as pd


class _Searches:
    """Агрегаты по выдачам с возвратом результата на каждую строку."""

    def __init__(self, sid):
        self.sid = sid
        self.n = np.bincount(sid)
        self.starts = np.r_[0, np.cumsum(self.n[:-1])]

    def mean(self, v):
        total = np.add.reduceat(v.astype(np.float64), self.starts)
        return (total / self.n).astype(np.float32)[self.sid]

    def std(self, v):
        return np.sqrt(self.mean((v - self.mean(v)) ** 2))

    def minimum(self, v):
        return np.minimum.reduceat(v, self.starts)[self.sid]

    def maximum(self, v):
        return np.maximum.reduceat(v, self.starts)[self.sid]

    def median(self, v):
        grouped = pd.Series(v).groupby(self.sid, sort=False)
        return grouped.transform("median").to_numpy(np.float32)

    def rank(self, v, descending=False):
        grouped = pd.Series(v).groupby(self.sid, sort=False)
        return grouped.rank(ascending=not descending, method="average").to_numpy(np.float32)

    def residual(self, response, predictor):
        """Остаток линейной регрессии с небольшой регуляризацией внутри выдачи."""
        x = predictor - self.mean(predictor)
        y = response - self.mean(response)
        slope = self.mean(y * x) / (self.mean(x ** 2) + 0.001)
        return y - slope * x


def _count(keys):
    codes = pd.factorize(keys, sort=False, use_na_sentinel=False)[0]
    return np.bincount(codes)[codes].astype(np.float32)


def _center(values, keys):
    grouped = pd.Series(values).groupby(keys, sort=False)
    return values - grouped.transform("mean").to_numpy(np.float32)


def _save(filename, features):
    np.savez(filename, **{k: np.asarray(v, dtype=np.float32) for k, v in features.items()})


def build():
    """Подготовить базовые признаки и статистики повторов для обеих выборок."""
    data = pd.read_parquet("data.parquet")

    def col(name):
        return data[name].to_numpy()

    sid = col("sid")
    group = _Searches(sid)
    size = group.n[sid].astype(np.float32)
    p = col("pctr")
    age = col("item_age_days")
    price = col("price").astype(np.float32, copy=False)
    title, query, item = (col(k).astype(np.uint64, copy=False) for k in ("title", "query", "item_id"))
    excluded = {"item_id", "sid", "title", "query", "target", "day", "location_id"}
    base = {k: col(k) for k in data.columns if k not in excluded}
    base["size"] = size
    base["loc_freq"] = _count(col("location_id"))
    base["q_freq"] = _count(query)

    # Сходство цены с просмотренными товарами и объём недавних просмотров.
    cat = col("user_logcat_views_7d")
    views = col("user_item_views_7d")
    hours = col("user_item_hours_since_view")
    cat_hours = col("user_logcat_hours_since_view")
    distance = col("price_vs_user_logcat_median_7d")
    cat_share = col("user_logcat_view_share_7d")

    base["user_abs_dist"] = abs(distance)
    base["user_rank_dist"] = group.rank(abs(distance))
    base["user_abs_rel"] = abs(distance) - group.mean(np.nan_to_num(abs(distance), nan=0))
    base["user_med_vs_q"] = group.mean(np.nan_to_num(distance, nan=0))
    base["user_price_vs_q"] = abs(base["user_med_vs_q"])
    base["user_min_dist"] = group.minimum(np.nan_to_num(abs(distance), nan=12))
    base["user_item_share"] = views / (1 + cat)
    base["user_logcat_rel"] = cat / np.maximum(group.maximum(cat), 1)
    base["user_logcat_share_diff"] = cat_share - group.mean(cat_share)
    cat_key = ((sid.astype(np.int64) << 24) + np.nan_to_num(cat).astype(np.int64))
    base["user_logcat_pop"] = _count(cat_key) / size
    base["user_item_sum"] = group.mean(views) * size
    base["user_other_items_sum"] = base["user_item_sum"].round() - views
    base["user_item_hr_diff"] = hours - cat_hours
    base["user_item_last"] = hours - group.minimum(np.nan_to_num(hours, nan=1000))
    base["user_item_count"] = group.mean(views > 0) * size
    base["user_last_cat_diff"] = cat_hours - group.minimum(np.nan_to_num(cat_hours, nan=1000))
    base["user_item_any"] = views > 0

    # Позиция и отклонения от типичных значений в текущей выдаче.
    log_age = np.log1p(age)
    log_price = np.log1p(price)
    for k, v in [("p", p), ("a", log_age), ("c", log_price)]:
        mean = group.mean(v)
        std = np.sqrt(group.mean((v - mean) ** 2))
        median = group.median(v)
        base[k + "mean"] = mean
        base[k + "std"] = std
        base[k + "diff"] = v - mean
        base[k + "median"] = median
        base[k + "mdiff"] = v - median
        base[k + "zscore"] = (v - mean) / (std + 1e-5)
        rank = group.rank(v, descending=(k == "p"))
        base[k + "rank"] = rank
        base[k + "pct"] = (rank - 0.5) / size
        base[k + "topdiff"] = v - (group.maximum(v) if k == "p" else group.minimum(v))
        base[k + "min"] = group.minimum(v)
        if k == "p":
            base["pmax"] = group.maximum(p)
            base["prel"] = p / (mean + 0.0001)
            base["ptoprel"] = p / (base["pmax"] + 0.0001)
            base["plog_odds_diff"] = (
                np.log((p + 0.0001) / (1.0001 - p))
                - np.log((mean + 0.0001) / (1.0001 - mean))
            )
        else:
            base[k + "absm"] = abs(v - median)
            base[k + "absz"] = abs(base[k + "zscore"])

    # Цена хранится как float32. Собираем номер выдачи и биты цены в один ключ.
    price_key = (sid.astype(np.uint64) << 32) + price.view(np.uint32)
    title_key = title ^ sid.astype(np.uint64)
    base["price_copies"] = _count(price_key)
    base["price_mod"] = np.minimum(price % 1000, 1000 - price % 1000)
    base["price_mod100"] = price % 100
    base["age_mindist"] = age - np.floor(age)
    base["same_title"] = _count(title_key)
    base["title_p_rel"] = _center(p, title_key)
    base["title_c_rel"] = _center(log_price, title_key)
    base["price_title"] = _count(title ^ price_key)
    base["c_peer_p_rel"] = _center(p, price_key)
    base["num_same_title"] = group.mean(base["same_title"] > 1)
    base["num_price0"] = group.mean(price == 0)
    _save("base.npz", base)
    del base, price_key, title_key, cat_key

    # Сравнение с другими показами объявления или похожего заголовка.
    extra = {}
    p_diff = p - group.mean(p)
    for keys, k in [(title, "title"), (title ^ query, "tq"), (item, "item"), (item ^ query, "iq")]:
        count = _count(keys)
        extra[k + "_freq"] = count
        extra[k + "_lfreq_diff"] = np.log(count) - group.mean(np.log(count))
        extra[k + "_p_diff"] = _center(p, keys)
        extra[k + "_price_diff"] = _center(log_price, keys)
        extra[k + "_age_diff"] = _center(log_age, keys)
        extra[k + "_p_z_diff"] = _center(p_diff, keys)
    _save("extra.npz", extra)


def derive():
    """Сформировать взаимодействия между ценой, pCTR, историей и текстом."""
    sid = pd.read_parquet("data.parquet", columns=["sid"])["sid"].to_numpy()
    group = _Searches(sid)
    old = np.load("old.npy")
    with np.load("base.npz") as base, np.load("text.npz") as text:
        _interactions(group, old, base, text)


def _interactions(group, old, base, text):
    out = {}

    def put(name, value):
        out[name] = np.asarray(value, dtype=np.float32)

    p = base["pctr"]
    mean_p, std_p = base["pmean"], base["pstd"]
    logit = np.log((p + 0.0005) / (1.0005 - p))
    typical = np.log((mean_p + 0.0005) / (1.0005 - mean_p))
    diff = logit - typical

    # В исходном наборе в ранние дни распределение pCTR было шире.
    put("old", old)
    put("cv", std_p / (mean_p + 0.0001))
    put("lp2", np.where(old, 0.69, 1) * diff)
    put("ppctold", base["ppct"] * old)
    put("lp3", diff * np.where(old, 0, 1))
    put("pstdadjusted", (p - mean_p) / np.maximum(std_p + 0.08 * mean_p, 0.001))
    put("logrelp", logit - group.mean(logit))
    put("logrelz", (logit - group.mean(logit)) / (group.std(logit) + 0.001))
    put("p_smooth", (p - mean_p) / (std_p + 0.6 * mean_p + 0.015))
    put("p_smooth_2", (p - mean_p) / (0.15 * mean_p + std_p + 0.01))
    put("p_adapt", (p - mean_p) / np.sqrt((mean_p + 0.001) * (1.001 - mean_p)))
    odds = np.exp(diff.clip(-5, 5) * 2)
    put("pprob", odds / group.mean(odds))
    put("ppctr_gap", p - group.maximum(np.where(p == group.maximum(p), 0, p)))

    price = base["price"]
    log_price = np.log(1 + price)
    log_age = np.log(1 + base["item_age_days"])
    put("age_by_price", (log_age - group.mean(log_age)) * (log_price - group.mean(log_price)))
    put("pctrvsprice", group.residual(logit, log_price))
    put("pctrvstitle", group.residual(logit, text["txt_rel_fuzzy"]))
    put("pctrvsage", group.residual(logit, log_age))
    put("pricevsage", group.residual(log_price, log_age))
    put("agevsprice", group.residual(log_age, log_price))
    put("medianvsage", log_age / (base["amedian"] + 0.2))
    put("pricevslog", np.abs(log_price - group.mean(log_price)))
    put("price_vsp", log_price - group.mean(log_price * p) / np.maximum(mean_p, 0.0001))

    similarity = np.exp(-2 * base["user_abs_dist"])
    put("history_price_similarity", similarity - group.mean(np.nan_to_num(similarity)))
    put("history_price_closest", base["user_abs_dist"] - base["user_min_dist"])
    put("history_price_z", base["user_abs_dist"] / (base["cstd"] + 0.2))
    put("history_score", base["user_abs_rel"] / (base["cstd"] + 0.2))
    put("history_pct", base["user_rank_dist"] / base["size"])
    put("history_price_align", base["user_med_vs_q"] * base["czscore"])
    viewed = base["user_item_views_7d"] > 0
    put("history_item_price", log_price - group.mean(log_price * viewed) / np.maximum(group.mean(viewed), 1e-5))
    last_view = np.nan_to_num(base["user_item_hours_since_view"], nan=250)
    put("history_item_min", last_view - base["user_logcat_hours_since_view"])
    roundness = np.select([price % v == 0 for v in (1000, 500, 100, 50)], [4, 3, 2, 1], 0)
    put("isround", roundness)

    def centered(key):
        value = text["txt_" + key]
        return value - group.mean(value)

    put("relnumerals", centered("n_nums"))
    put("relcaps", centered("n_caps"))
    put("rellength", centered("n_chars"))
    put("relwords", centered("n_words"))
    put("relprec", centered("stem_precision"))
    put("relchar", centered("gram_precision"))
    put("relrank_fuzzy", group.rank(-text["txt_rel_fuzzy"]) / base["size"])
    put("relrank_gram", group.rank(-text["txt_rel_gram"]) / base["size"])
    put("rel_shared", centered("shared"))
    put("rel_caps", text["txt_n_caps"] / (text["txt_n_chars"] + 1))
    put("rel_pos", centered("position"))
    put("rel_lat", text["txt_n_latin"] / (text["txt_n_chars"] + 1))
    put("rel_grammar", centered("gram_f1"))
    put("rel_num", centered("num_recall"))
    put("rel_gram_z", text["txt_rel_gram"] / (group.std(text["txt_rel_gram"]) + 0.07))
    put("rel_fz_z", text["txt_rel_fuzzy"] / (group.std(text["txt_rel_fuzzy"]) + 0.05))
    _save("derived.npz", out)