"""Деревья уточняют начальную оценку, учитывающую и pctr, и соответствие запросу."""
import numpy as np
from . import focus
from .metric import groups


def prior(idx,old):
    # Начальное приближение не использует действия покупателей.
    with np.load('derived.npz') as d,np.load('base.npz') as b:
        z=d['logrelp'][idx].astype('d')
        q=d['rel_fz_z'][idx]
        gram=d['rel_gram_z'][idx]
        history=d['history_price_similarity'][idx]
        seen=b['user_item_any'][idx]
        return (np.where(old[idx],.96,1.63)*np.clip(z,-1.2,1.2)
                +.22*np.clip(q,-2.5,2.5)+.18*np.clip(gram,-2.5,2.5)
                +.46*np.nan_to_num(history)+.38*np.nan_to_num(seen))


def predict(tr,va,sid,y,old,threads):
    import lightgbm as lgb
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        x,v=focus.matrices(tr,va,sid,old)
    t=y[tr]
    sizes,ideal=groups(sid[tr],t)
    a=np.r_[0,np.cumsum(sizes[:-1])]
    g=np.repeat(np.arange(len(a)),sizes)
    initial=prior(tr,old)
    gain=t/ideal[g]
    total=np.add.reduceat(gain,a)[g]
    emphasis=np.where(old[tr],.70,1.0)

    def loss(raw,dataset):
        z=raw+initial
        p=np.exp(z-np.maximum.reduceat(z,a)[g])
        p/=np.add.reduceat(p,a)[g]
        return emphasis*(total*p-gain),emphasis*total*p*(1-p)

    out=prior(va,old)
    if len(tr)<500 or not np.any(x!=x[:1]): return out
    params=dict(objective=loss,metric='None',learning_rate=.087,max_bin=95,num_leaves=12,
                lambda_l2=3.5,max_depth=5,min_data_in_leaf=min(280,max(2,len(tr)//180)),
                feature_fraction=.69,bagging_fraction=.88,bagging_freq=1,
                force_col_wise=True,verbosity=-1,seed=521,num_threads=threads)
    dataset=lgb.Dataset(x,label=t,group=sizes.astype('i'))
    booster=lgb.train(params,dataset,num_boost_round=155)
    return out+booster.predict(v,raw_score=True,num_threads=threads)
