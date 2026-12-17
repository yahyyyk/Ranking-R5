"""Динамика относительного pctr на пересекающихся выдачах. Только пакетный прогноз."""
from contextlib import ExitStack

import numpy as np
import pandas as pd

from . import context, neural
from .metric import groups

# Одна дополнительная группа сетей. Коэффициент зафиксирован до сравнения.
WEIGHT = .35
CONFIG = (
    neural.Network(3271, 8, 48, .70, .12),
    neural.Network(5923, 7, 48, .65, .10),
    neural.Network(9011, 8, 40, .80, .11),
)


def _changes(f):
    """Сравнения выполняются только для пар выдач с несколькими общими товарами."""
    sid = f.sid.to_numpy()
    p = f.pctr.to_numpy().astype('f')
    q = f['query'].to_numpy()
    price = np.log1p(f.price.to_numpy())
    logit = np.log((p + .0003)/(1.0003 - p))
    n = len(sid)
    out = {}
    a, b, dt, exact = (np.concatenate(z) for z in zip(*context._pairs(f)))
    key = sid[a].astype('int64') * (int(sid.max())+1) + sid[b]
    code = pd.factorize(key, sort=False)[0]
    count = np.bincount(code)
    keep = (count[code] >= 3) & (dt <= 10800)
    a, b, dt, code = (v[keep] for v in (a, b, dt, code))
    count = np.bincount(code)

    def center(v):
        return v - (np.bincount(code, weights=v)/np.maximum(1, count))[code]

    def peak(name, idx, v):
        result = np.full(n, -np.inf, dtype='f')
        np.maximum.at(result, idx, np.nan_to_num(v, nan=-np.inf))
        result[~np.isfinite(result)] = 0.
        out[name] = result

    # Оценка зависимости сдвига от исходного logit. Исключаем вклад самого
    # объявления из оценки величины шума и учитываем число общих позиций.
    def total(v):
        return np.bincount(code, weights=v)[code]

    x = center(logit[a])
    delta = logit[b] - logit[a]
    y = center(delta)
    m = count[code]
    # После фильтра по времени может остаться единственный показ. У него нет
    # соседей для оценки наклона. Тогда peak оставляет только исходные признаки.
    others = np.where(m > 1, m - 1, np.nan)
    slope = (total(x*y) - x*y*m/others)/(.015 + np.maximum(0,total(x*x) - x*x*m/others))
    residual = (y - slope*x)*m/others
    noise = np.sqrt(np.maximum(0,total(residual**2)-residual**2)/others)
    ratio = residual/(.003 + noise)
    strength = np.arcsinh(ratio) * np.sqrt((m-1)/(m+3))
    gap = np.log1p(dt)
    same = q[a] == q[b]
    rank = lambda v: pd.Series(v).groupby(code,sort=False).rank(pct=True).to_numpy()
    jump = rank(logit[b]) - rank(logit[a])
    for name, rows, z, direction in [('next',a,strength,1),('prev',b,strength,-1)]:
        peak(name+'_rise', rows, z)
        peak(name+'_fall', rows, -z)
        peak(name+'_rank', rows, jump)
        peak(name+'_d', rows, np.arcsinh(residual/.006))
        peak(name+'_close', rows, z * np.minimum(1,dt/8) / (1 + dt/600))
        peak(name+'_raw', rows, np.arcsinh(delta/.01))
        peak(name+'_overlap', rows, m/np.bincount(sid)[sid[rows]])
        peak(name+'_same', rows, z*same)
        peak(name+'_edit', rows, z*(~same))
        peak(name+'_inverse_gap', rows, 1/(1+gap))
        # Сдвиг других товаров схожей цены за вычетом текущего.
        bin_id = pd.factorize(code*10000 + np.floor(price[rows]*3).astype('int64'))[0]
        siblings = (np.bincount(bin_id,weights=direction*strength)[bin_id]-direction*strength)
        peak(name+'_similar',rows,siblings/np.sqrt(np.bincount(bin_id)[bin_id]))

    return out


def build(blocks=None):
    """В промышленном запуске каждый день теста образует отдельный блок."""
    cols = ['sid','day','pctr','price','item_age_days','query','user_views_7d',
            'item_id','user_logcat_hours_since_view','target']
    data = pd.read_parquet('data.parquet', columns=cols)
    test = data.pop('target').isna().to_numpy()
    if blocks is None:
        blocks = test.astype('i')
    out = {}
    for idx in data.groupby([test, data.day, blocks], sort=False).indices.values():
        f = data.iloc[idx].copy()
        f['sid'] = pd.factorize(f.sid,sort=False)[0].astype('i')
        for k, v in _changes(f).items():
            if k not in out:
                out[k] = np.zeros(len(data),dtype='f')
            out[k][idx] = v
    np.savez('contrast.npz', **out)


def predict(tr, va, sid, y, old):
    """Сеть с исходными входами, изменением рангов и устойчивыми сдвигами pctr."""
    sources = ['base','text','extra','expl_context','sequence','lex','peers','terms']
    with ExitStack() as stack:
        archives = [stack.enter_context(np.load(name+'.npz')) for name in sources]
        files = {k:a for a in archives for k in a.files}
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            train, test = neural._features(tr, va, old, 'mlp_terms', files)
    idx = np.r_[tr, va]
    cols = []
    for path, fields in [('contrast',None), ('derived','p_adapt p_smooth_2 rel_fz_z relrank_fuzzy rel_gram_z relprec pctrvsprice pctrvstitle history_score history_price_align history_price_similarity'), ('local','local_segment_p local_segment_share local_match_pct local_p_match_res local_price_scale local_price_near local_match_by_budget local_recency local_anchor_dist local_young local_p_from_top local_p_left local_p_right')]:
        with np.load(path+'.npz') as src:
            for k in (fields.split() if fields else src.files):
                v = src[k][idx].astype('f')
                valid = v[:len(tr)][np.isfinite(v[:len(tr)])]
                if len(valid) and valid.std() > 1e-6:
                    v = np.clip(np.nan_to_num((v-valid.mean())/valid.std(),nan=0),-6,6)*.60
                else:
                    v.fill(0)
                cols.append(v)
    extra = np.column_stack(cols)
    del cols
    train = np.ascontiguousarray(np.column_stack((train, extra[:len(tr)])))
    test = np.asfortranarray(np.column_stack((test, extra[len(tr):])))
    del extra
    sizes, ideal = groups(sid[tr],y[tr])
    scores = []
    for cfg in CONFIG:
        params = neural._fit(train, y[tr], old[tr], sizes, ideal, 96, cfg)
        scores.append(neural._score(test,params))
    return np.mean(scores,axis=0).astype(float)