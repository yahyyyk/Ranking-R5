#include "tokens.hpp"

// Агрегаты для каждой пары (ключ, день) хранятся отдельно.
// При прогнозе не читаем значения текущего обучающего дня.
struct Stats {float residual, expected;};
extern "C" void terms(int n, int *qo,unsigned char *qv,int *to,unsigned char *tv,
                      int *start,int ng, int *fold, int days, int *cat,
                      float *res, float *expected, Stats *table, int bits, float *out) {
    u32 count=1u<<bits;
    for(int g=0;g<ng;g++){
        int a=start[g],b=start[g+1];
        if(fold[a]<0 || (!out && fold[a]>=days)) continue;
        Text query(qv+qo[a],qv+qo[a+1]);
        u32 qhash=2166136261u;
        for(auto &t:query.words) qhash=(qhash^t.h)*16777619u;
        for(int i=a;i<b;i++){
            int d=fold[i];
            if(d<0 || (!out && d>=days))continue;
            Text title(tv+to[i],tv+to[i+1]);
            auto estimate=[&](u32 level,u32 h,float prior){
                // Отдельное пространство хешей на каждый вид признака.
                h^=h>>16; h*=0x7feb352du; h^=h>>15;
                Stats *row=table+size_t(level*count+(h&(count-1)))*days;
                if(!out){
                    row[d].residual+=res[i];
                    row[d].expected+=expected[i];
                    return 0.f;
                }
                float r=0, e=0;
                for(int k=0;k<days;k++) if(k!=d){
                    r+=row[k].residual;
                    e+=row[k].expected;
                }
                return r/(e+prior);
            };
            float sum=0,lo=0,hi=0,q=0,c=0,pairs=0;
            int extra=0;
            title.unique_keys([&](u32 h){
                for(auto &t:query.words) if(t.h==h) return;
                float z=estimate(0,h,15.f);
                sum+=z;
                lo=min(lo,z); hi=max(hi,z);
                q+=estimate(1,qhash*16777619u^h,5.f);
                c+=estimate(2,u32(cat[i])*16777619u^h,9.f);
                ++extra;
            });
            for(size_t j=1;j<title.words.size();j++){
                u32 key=title.words[j-1].h*16777619u^title.words[j].h;
                pairs+=estimate(3,key,8.f);
            }
            if(out){
                float *r=out+6*i;
                r[0]=safe_ratio(sum,extra);r[1]=lo;r[2]=hi;
                r[3]=safe_ratio(q,extra);r[4]=safe_ratio(c,extra);
                r[5]=safe_ratio(pairs,max(0,int(title.words.size())-1));
            }
        }
    }
}