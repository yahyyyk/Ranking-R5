#include "tokens.hpp"
using Freq=unordered_map<u32,int>;
static inline vector<u32> grams(const string &s){
    vector<u32> v; v.reserve(s.size());
    u32 window=1;
    for(unsigned char c:s){
        window=((window<<8)|c)&0xffffff;
        if(window>65535)v.push_back(window);
    }
    if(window>1)v.push_back(((window<<8)|1)&0xffffff);
    sort(v.begin(),v.end());return v;
}
extern "C" int run(int n, int *qo,unsigned char *qv,int *to,unsigned char *tv,int *start,int ng,float *out,int width){
    // Первый проход считает частоту терминов по заголовкам train.
    if(!out){
        for(int i=0;i<n;i++){
            Text t(tv+to[i],tv+to[i+1]);
            t.unique_keys([](u32 h){df[h]++;});
        }
        total+=n;
        return 0;
    }
    // Второй проход сравнивает каждый заголовок с запросом и другими объявлениями.
    constexpr int MAX=34;
    if(width!=MAX)return -1;
    for(int g=0;g<ng;g++){
        int a=start[g],b=start[g+1];
        Freq local; local.reserve((b-a)*6);
        unordered_map<string,int> copies;
        vector<Text> titles; titles.reserve(b-a);
        for(int i=a;i<b;i++){
            titles.emplace_back(tv+to[i],tv+to[i+1]);
            auto &t=titles.back();
            copies[t.joint]++;
            t.unique_keys([&](u32 h){local[h]++;});
        }
        double ggram=0,gfuzzy=0,gstem=0;
        vector<float> allstem; allstem.reserve(b-a);
        for(int i=a;i<b;i++){
            Text q(qv+qo[i],qv+qo[i+1]); auto &t=titles[i-a];
            float *row=out+i*width;
            int k=0;
            auto add=[&](float f){row[k++]=f;};
            int nq=q.words.size(),nt=t.words.size();
            add(q.count);add(nq);add(q.nums);add(t.count);add(nt);add(t.nums);
            add(t.caps);add(t.latin);add(t.special);
            size_t pos=q.joint.empty()?string::npos:t.joint.find(q.joint);
            add(pos!=string::npos);add(pos==0);
            float exact=0,first=0,last=0;
            int location=100;
            float qr=0,qs=0,fz=0,worst=1,num=0,rq=0,rqs=0;
            for(int j=0;j<nq;j++){
                auto &w=q.words[j];
                float best=0;
                for(int l=0;l<nt;l++){
                    auto &v=t.words[l];
                    if(w.num!=v.num||w.s[0]!=v.s[0])continue;
                    if(w.s==v.s){
                        exact++;first+=j==0;last+=j==nq-1;num+=w.num;
                        location=min(location,l);best=1;break;
                    }
                    if(!w.num){
                        int len=min(w.s.size(),v.s.size()),pref=1;
                        while(pref<len&&w.s[pref]==v.s[pref])pref++;
                        if(pref>=2)best=max(best,safe_ratio(2*pref,w.s.size()+v.s.size()));
                    }
                }
                float weight=w.weight();
                float rw=log(1.0+(b-a)/(1.0+local[w.h]));
                qs+=weight; qr+=weight*(best>=.70f);
                rqs+=rw;rq+=rw*best;
                fz+=weight*best;worst=min(worst,best);
            }
            int exact_title=0,extra_num=0;
            float tp=0,ts=0,rs=0,rt=0,common=0,rare=1;
            for(auto &v:t.words){
                bool match=false;
                bool full=false;
                for(auto &w:q.words)if(w.h==v.h){match=true;if(w.s==v.s){full=true;break;}}
                exact_title+=full; extra_num+=v.num&&!full;
                float weight=v.weight();
                ts+=weight; tp+=weight*match;
                float rw=log(1.0+(b-a)/(1.0+local[v.h]));
                rt+=rw;rs+=rw*match;
                float freq=safe_ratio(local[v.h],b-a);
                common+=freq;rare=min(freq,rare);
            }
            add(safe_ratio(exact,nq));add(safe_ratio(exact_title,nt));add(first);add(last);add(location);
            float stem=safe_ratio(qr,qs),fuzzy=safe_ratio(fz,qs);
            add(stem);add(safe_ratio(tp,ts));add(fuzzy);add(worst);
            add(q.nums?num/q.nums:-1);add(extra_num);
            auto x=grams(q.joint),y=grams(t.joint);
            size_t u=0,v=0,m=0;
            while(u<x.size()&&v<y.size()){
                if(x[u]==y[v]){m++;u++;v++;}
                else if(x[u]<y[v])u++;else v++;
            }
            float gram=safe_ratio(2*m,x.size()+y.size());
            add(safe_ratio(m,x.size()));add(safe_ratio(m,y.size()));add(gram);
            add(safe_ratio(rq,rqs));add(safe_ratio(rs,rt));add(safe_ratio(common,nt));add(rare);add(copies[t.joint]);
            if(k!=30)return -2;
            ggram+=gram;gfuzzy+=fuzzy;gstem+=stem;allstem.push_back(stem);
        }
        sort(allstem.begin(),allstem.end());
        for(int i=a;i<b;i++){
            float *r=out+i*width;
            r[30]=r[24]-ggram/(b-a);
            r[31]=r[18]-gfuzzy/(b-a);
            r[32]=r[16]-gstem/(b-a);
            r[33]=allstem.end()-upper_bound(allstem.begin(),allstem.end(),r[16]);
        }
    }
    return 0;
}