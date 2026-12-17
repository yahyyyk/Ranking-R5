"""Ценовые ориентиры, история и конкуренция внутри текущей выдачи."""

import gc

import numpy as np
import pandas as pd

from .features import _Searches


def _codes(*arrays):
    # Индекс устойчив к совпадениям отдельных значений в разных выдачах.
    frame = pd.DataFrame(dict(enumerate(arrays)))
    return frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy()


def build():
    """Входные признаки без меток. Порядок строк совпадает с data.parquet."""
    columns = ["sid", "price", "pctr", "item_age_days",
               "user_item_views_7d", "user_item_hours_since_view", "user_logcat_views_7d",
               "user_logcat_median_view_price_7d", "user_logcat_hours_since_view"]
    f = pd.read_parquet("data.parquet", columns=columns)
    sid = f.sid.to_numpy()
    g = _Searches(sid)
    size = g.n[sid].astype("f")
    cost = np.log1p(f.price.to_numpy()).astype("f")
    age = f.item_age_days.to_numpy()
    p = f.pctr.to_numpy()
    hist = f.user_logcat_median_view_price_7d.to_numpy()
    delta = cost - np.log1p(np.maximum(hist, 0))
    dist = np.abs(delta)
    views = f.user_item_views_7d.fillna(0).to_numpy(dtype="f")
    seen = (views > 0).astype("f")
    hours = f.user_item_hours_since_view.to_numpy()
    out = {}

    def add(name, value):
        out["local_" + name] = np.asarray(value, dtype="f")

    def relative(name, value):
        add(name, value - g.mean(value))

    def neighborhood(keys, prefix):
        key = _codes(sid, *keys)
        cnt = np.bincount(key)
        count = cnt[key].astype("f")

        def mean(v):
            return (np.bincount(key, weights=v) / cnt).astype("f")[key]

        def top(v):
            values = np.full(len(cnt), -np.inf, dtype="f")
            np.maximum.at(values, key, v)
            return values[key]

        add(prefix+"_share", count / size)
        add(prefix+"_freq_ratio", count / g.maximum(count))
        add(prefix+"_p", p-mean(p))
        add(prefix+"_lead", p-top(p))
        add(prefix+"_p_mean", mean(p)-g.mean(p))
        add(prefix+"_price", cost-mean(cost))
        add(prefix+"_prev", np.maximum(0, mean(seen)*count-seen))
        add(prefix+"_age", np.log1p(age)-mean(np.log1p(age)))
        add(prefix+"_rarity", g.mean(1/count))

    history_key = f.user_logcat_views_7d.fillna(-1).to_numpy(dtype="f")
    neighborhood([history_key, np.nan_to_num(hist, nan=-1)], "segment")
    gc.collect()

    # Близость к ценам из истории и положение в распределении цен выдачи.
    add("price_delta", delta)
    add("price_gap", dist)
    add("price_gap_frac", np.expm1(-dist))
    add("price_same", delta == 0)
    add("price_below", delta < 0)
    gap = np.nan_to_num(dist, nan=12)
    add("price_from_best", gap - g.minimum(gap))
    relative("price_near", np.exp(-5*gap))
    relative("price_nearest", np.exp(-15*gap))
    add("budget", np.log1p(np.maximum(hist, 0)) - g.median(cost))
    add("gap_by_history", gap / (1 + np.log1p(np.maximum(history_key, 0))))
    add("price_band", np.exp(-np.abs(cost - g.median(cost))))
    add("price_log", cost)
    add("price_scale", (cost - g.median(cost)) / (0.15 + g.median(np.abs(cost-g.median(cost)))))
    add("price_to_min", cost-g.minimum(cost))
    add("price_to_max", g.maximum(cost)-cost)
    add("fresh", age<1)
    relative("young", np.exp(-age/3))
    relative("freshness", np.exp(-age/30))

    # Ценовые ориентиры других объявлений, которые уже смотрел покупатель.
    weight = seen * (1 + np.log1p(views)) / (1 + np.nan_to_num(hours, nan=168).clip(0)/48)
    den = g.mean(weight)*size-weight
    num = g.mean(weight*cost)*size-weight*cost
    anchor = np.divide(num, den, out=np.full_like(cost, np.nan), where=den>1e-4)
    add("anchor_diff", cost-anchor)
    add("anchor_dist", np.abs(cost-anchor))
    add("seen_p", p-g.maximum(p*seen))
    add("seen_age", np.log1p(age)-g.minimum(np.where(seen>0, np.log1p(age), 25)))
    relative("recency", weight)
    add("category_hour_gap", np.abs(hours - f.user_logcat_hours_since_view.to_numpy()))
    add("price_if_seen", np.where(seen>0, delta, np.nan))

    # Относительный приоритет pctr, отрыв соседей и шансы при разных температурах.
    z = np.log((p+0.0001)/(1.0001-p))
    center = z - g.mean(z)
    std = g.std(z)
    add("p_logit", center)
    add("p_spread", std)
    add("p_scaled", center / (0.12 + std))
    add("p_from_top", (z-g.maximum(z))/(std+0.08))
    for beta in (2, 5):
        e = np.exp(beta*(z-g.maximum(z)))
        share = e / np.maximum(g.mean(e)*size, 1e-6)
        add(f"share{beta}", share)
        add(f"entropy{beta}", -g.mean(share*np.log(share+1e-12))*size)
    for name,v in [("p",z),("cost",cost),("budget",gap)]:
        order=np.lexsort((v,sid))
        a,b=order[:-1],order[1:]
        keep=sid[a]==sid[b]
        a,b=a[keep],b[keep]
        diff=v[b]-v[a]
        lo=np.full(len(v),np.nan,dtype="f")
        hi=lo.copy()
        lo[b],hi[a]=diff,diff
        add(name+"_left",lo)
        add(name+"_right",hi)
        add(name+"_neighbor",np.fmin(lo,hi))

    with np.load("text.npz") as x, np.load("lex.npz") as lex:
        quality = (x["txt_fuzzy_recall"]+x["txt_gram_f1"]+lex["lex_ordered"])/3
        add("match",quality)
        add("match_pct",g.rank(quality)/size)
        add("match_diff", quality-g.maximum(quality))
        add("p_match_res", g.residual(center,quality))
        add("cost_match_res", g.residual(cost,quality))
        add("p_vs_price", g.residual(center, gap))
        add("match_by_budget", quality * np.exp(-gap))
        add("exact_top", (x["txt_exact_recall"]==1) & (x["txt_num_recall"]!=0))
    np.savez("local.npz",**out)