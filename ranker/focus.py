"""Listwise-модель с признаками конкуренции и согласованности сигналов внутри выдачи."""
import numpy as np
from contextlib import ExitStack
from . import neural
from .metric import groups

CONFIG=(
    neural.Network(956,9,40,.72,.10),
    neural.Network(1371,8,48,.85,.14),
    neural.Network(3207,8,32,.58,.10),
)


def matrices(tr,va,sid,old):
    idx=np.r_[tr,va]
    first=np.r_[0,np.flatnonzero(np.diff(sid[idx]))+1]
    count=np.diff(np.r_[first,len(idx)])
    pos=np.repeat(np.arange(len(first),dtype='i'),count)
    def mean(v):
        return (np.add.reduceat(v.astype('d'),first)/count).astype('f')[pos]
    def relative(v):
        return v-mean(v)
    def spread(v):
        return np.sqrt(mean(relative(v)**2))
    def ratio(v,s):
        return relative(v)/(spread(v)+s)
    def high(v):
        return np.maximum.reduceat(v,first)[pos]
    def attention(v):
        exp=np.exp(v-high(v))
        return exp/(mean(exp)+1e-8)
    def ave(v,w):
        return mean(v*w)/(mean(w)+1e-7)
    def get(k):
        return files[k][k][idx].astype('f')
    values=[]
    def add(v,scale=1.,limit=5.):
        v=np.asarray(v,dtype='f')
        if scale is None:
            f=v[:len(tr)]
            f=f[np.isfinite(f)]
            if not len(f) or f.std()<1e-7:return
            v=(v-f.mean())/f.std()*.53
        else: v=v/scale
        values.append(np.clip(np.nan_to_num(v),-limit,limit))
    def fields(keys,log=False):
        for k in keys.split():
            v=get(k)
            add(np.log1p(v) if log else v,None)

    with ExitStack() as stack:
        sources=['base','text','extra','expl_context','sequence','lex','peers','terms','contrast','local','derived']
        archives=[stack.enter_context(np.load(name+'.npz')) for name in sources]
        files={k:a for a in archives for k in a.files}
        p=get('pctr')
        cost=np.log1p(get('price'))
        age=np.log1p(get('item_age_days'))
        logits=np.log((p+.0004)/(1.0004-p))
        z=relative(logits)
        # На последних днях pctr имеет меньшую дисперсию.
        reg=np.where(old[idx],.7,1.).astype('f')
        add(reg-.85,.15)
        add((mean(p)-.14),.095)
        add(spread(p)-.031,.02)
        add(z*reg,.25)
        add(z,.35)
        add(ratio(logits,.10))
        add(ratio(p,.007+.10*mean(p)))
        add(relative(p),.04)
        add(get('ppct')-.5,.30)
        add(get('ptoprel')-.6,.25)
        add(get('prank')==1,.6)
        add(z-high(z),.38)
        fields('size category p_adapt lp3 p_smooth_2 local_p_right local_p_left')
        fields('price item_age_days price_copies price_mod100 loc_freq q_freq arank',True)
        fields('azscore apct cmdiff czscore cpct cabsz cabsm amedian astd cmedian cstd')
        add(cost==0,.6)
        add(relative(np.exp(-age)),.2)
        add(relative(np.exp(-get('item_age_days')/14)),.32)

        # Давность, близость бюджета и относительное положение по цене.
        views=np.nan_to_num(get('user_logcat_views_7d'))
        hv=np.nan_to_num(get('user_item_views_7d'))
        delta=get('price_vs_user_logcat_median_7d')
        band=np.nan_to_num(abs(delta),nan=12)
        closeness=np.exp(-1.5*band)
        fields('user_history_present user_logcat_view_share_7d user_logcat_pop')
        fields('user_views_7d user_logcat_views_7d user_logcat_hours_since_view user_item_count',True)
        add(hv>0,.22)
        add(np.log1p(hv),.4)
        add((get('user_item_last')==0),.35)
        add((get('user_item_hr_diff')==0),.32)
        add(get('user_item_share')**.5,.15)
        add((get('user_item_hours_since_view')-72),35)
        add(relative(np.nan_to_num(delta)),1.0)
        add(relative(closeness),.25)
        add(ratio(closeness,.18))
        add((band==0),.52)
        add(relative(np.exp(-6*band)),.27)
        add(ratio(np.log1p(band),.14))
        add(relative(np.nan_to_num(band)/(1+np.nan_to_num(band))),.23)
        fields('history_score history_price_align history_pct user_abs_rel user_med_vs_q local_anchor_dist local_recency')
        # Цена в сегменте близкого запроса. Для весов используем только исходные признаки.
        fuzzy=get('txt_fuzzy_recall')
        gram=get('txt_gram_f1')
        prec=get('txt_stem_precision')
        sem=.53*fuzzy+.32*gram+.15*get('lex_ordered')
        add(relative(fuzzy),.18)
        add(relative(gram),.16)
        add(relative(prec),.23)
        add(ratio(sem,.06))
        add(sem-high(sem),.23)
        fields('rel_fz_z relrank_fuzzy relrank_gram rel_gram_z local_match_pct local_p_match_res')
        fields('txt_q_chars txt_q_nums txt_n_chars txt_n_words txt_n_nums txt_n_latin txt_n_caps txt_copies txt_position',True)
        fields('txt_exact_recall txt_num_recall txt_stem_precision txt_shared txt_gram_precision txt_rel_recall txt_rel_specificity txt_rel_stem lex_rel_ordered lex_rel_edit lex_rel_idfr lex_rel_idff lex_rel_prec lex_rel_span lex_numeric_gap lex_phrase')
        fields('peer_viewed_match peer_viewed_price peer_age_diff peer_price_diff peer_price_rank peer_joint_rank peer_query_diff peer_closest peer_ctr_diff peer_similarity')
        fields('term_mean term_worst term_best term_query term_category term_bigram')
        fields('title_lfreq_diff title_p_diff item_lfreq_diff iq_lfreq_diff')
        for k in ['item_p_diff','iq_p_diff','item_p_z_diff']:
            add(np.arcsinh(get(k)*250),1.35)
        # Насколько поддерживают один и тот же товар независимые критерии.
        q=ratio(sem,.06)
        pr=ratio(logits,.13)
        price=ratio(cost,.26)
        history=relative(closeness)*np.minimum(1,np.log1p(views)/1.8)
        prior=1.55*reg*z+.62*q+history
        add(prior)
        add(np.log1p(attention(prior))-.6,.6)
        add(prior-high(prior),1.2)
        add(q*pr,1.3)
        add(price*q,1.5)
        for a,b in [(q,pr),(q,price),(price,pr),(history,pr)]:
            corr=mean(a*b)
            add(corr,.45)
            add(a-corr*b/(mean(b*b)+.2))
        for w in [attention(2.5*reg*z),attention(2.*q),attention(prior*2)]:
            center=ave(cost,w)
            scale=np.sqrt(ave((cost-center)**2,w))+.25
            add((cost-center)/scale)
            add(relative(abs(cost-center))/scale)
            add(relative(np.exp(-2*abs(cost-center))),.27)
            add(relative(abs(sem-ave(sem,w))),.21)
        # Абсолютные и относительные изменения при показах общих товаров.
        for k in ['ctx_gap','ctx_prev_gap']:
            gap=get(k)
            add(np.isfinite(gap),.65)
            add(np.log1p(gap)-3.7,2)
        add(get('ctx_same_query')-.5,.55)
        add(get('ctx_shared_count')-15,15)
        add(get('ctx_next_count')/get('size'))
        for k,scale in [('ctx_delta',.002),('ctx_residual',.012),('ctx_surprise',.6),
                        ('ctx_peak_shift',.04),('ctx_prev_delta',.005),('ctx_prev_residual',.04),
                        ('seq_adj',1),('seq_pick',1),('seq_prevpick',1),('seq_rise5',.035),
                        ('seq_nseenrel',1),('seq_pseenrel',1),('seq_relmax',1),('seq_signal',1)]:
            add(np.arcsinh(get(k)/scale),.85,6)
        fields('next_rise next_fall next_rank next_close next_raw next_overlap next_inverse_gap prev_rise prev_fall prev_rank prev_raw')
        for key,scale in [('seq_pick',1.),('seq_delta',.003),('ctx_residual',.008)]:
            v=np.arcsinh(np.nan_to_num(get(key))/scale)
            add(v-high(v),2.)
            add(relative(v),.8)
    a=np.empty((len(tr),len(values)),'f')
    b=np.empty((len(va),len(values)),'f',order='F')
    for j,v in enumerate(values):
        a[:,j]=v[:len(tr)]
        b[:,j]=v[len(tr):]
    return a,b


def predict(tr,va,sid,y,old):
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        train,test=matrices(tr,va,sid,old)
    sizes,ideal=groups(sid[tr],y[tr])
    scores=[]
    for cfg in CONFIG:
        params=neural._fit(train,y[tr],old[tr],sizes,ideal,104,cfg)
        scores.append(neural._score(test,params))
    return np.mean(scores,axis=0).astype(float)
