#include "tokens.hpp"
#include <cstdlib>
// Сходство слов по общему префиксу и расстоянию Левенштейна.
float word_match(const Token &x,const Token &y){
    auto &s=x.s; auto &t=y.s;
    if(s==t)return 1;
    if(x.num!=y.num)return 0;
    int a=s.size(),b=t.size(),l=min(a,b),m=max(a,b);
    if(l<2||m>300)return 0;
    int pref=0;
    while(pref<l&&s[pref]==t[pref])pref++;
    float p=(pref==l&&l>=3)?.86f:0;
    if(l*2<m)return x.num?0:p;
    int d[305];for(int j=0;j<=b;j++)d[j]=j;
    for(int i=1;i<=a;i++){
        int prev=d[0];d[0]=i;
        for(int j=1;j<=b;j++){
            int old=d[j];
            d[j]=min(1+min(d[j-1],d[j]),prev+(s[i-1]!=t[j-1]));
            prev=old;
        }
    }
    float score=1-d[b]/float(m);
    if(x.num)return score*score*.7f;
    if(pref>=3&&pref>=l-2)p=max(p, .68f+.22f*pref/l);
    return max(p,score>=.5f?score:0);
}
// Уникальные четырёхсимвольные фрагменты с отметками границ.
struct QGram{
    vector<u32> keys;
    QGram(const string &x){
        u32 v=1;
        keys.reserve(x.size());
        for(unsigned char c:x){
            v=(v<<8)|c; if(v>=0x1000000)keys.push_back(v);
        }
        if(v>255)keys.push_back(v<<8|1u);
        sort(keys.begin(),keys.end());
        keys.erase(unique(keys.begin(),keys.end()),keys.end());
    }
};
using Freq=unordered_map<u32,int>;
extern "C" int run(int n, int *qo,unsigned char *qv,int *to,unsigned char *tv,int *start,int ng,float *out,int width){
    if(!out){
        for(int i=0;i<n;i++){
            Text t(tv+to[i],tv+to[i+1]);
            if(t.words.size()>=256 || t.joint.size()>=640) return -1;
            t.unique_keys([](u32 h){df[h]++;});
        }
        total+=n;
        return 0;
    }
    if(width!=32)return -3;
    for(int g=0;g<ng;g++){
        int a=start[g],b=start[g+1],sz=b-a;
        vector<Text> titles; titles.reserve(sz);
        vector<QGram> gs; gs.reserve(sz); Freq freq;freq.reserve(sz*25);
        for(int i=a;i<b;i++){
            titles.emplace_back(tv+to[i],tv+to[i+1]);
            if(titles.back().words.size()>=256 || titles.back().joint.size()>=640) return -1;
            gs.emplace_back(titles.back().joint);
            for(auto h:gs.back().keys) freq[h]++;
        }
        const int ni=7;
        int idx[ni]={0,1,3,7,10,12,16};
        float avg[ni]={},best[ni]={};
        for(int i=a;i<b;i++){
            Text q(qv+qo[i],qv+qo[i+1]); auto &t=titles[i-a];
            float *row=out+i*width;
            int k=0;
            auto add=[&](float f){row[k++]=f;};
            int nq=q.words.size(),nt=t.words.size();
            float qr=0,qt=0,tp=0,tt=0,weak=1,big=0,ngap=0;
            float hit[256]={},old[256]={},lcs[256]={};
            if(nt>=256||nq>=256)return -1;
            for(int j=0;j<nq;j++){
                auto &w=q.words[j]; float top=0,adj=0,gap=1,diag=0,ll=0;
                for(int l=0;l<nt;l++){
                    auto &v=t.words[l];
                    float s=word_match(w,v);
                    if(w.num&&v.num){
                        double x=strtod(w.s.c_str(),nullptr),y=strtod(v.s.c_str(),nullptr);
                        if(isfinite(x+y))gap=min(gap,float(abs(x-y)/(max(x,y)+1)));
                    }
                    hit[l]=max(hit[l],s);top=max(top,s);
                    adj=max(adj,s*diag);diag=old[l];old[l]=s;
                    float before=lcs[l+1];
                    lcs[l+1]=max(max(lcs[l],lcs[l+1]),ll+s);ll=before;
                }
                if(w.num)ngap+=gap;
                if(j)big+=adj;
                float ww=w.weight();qr+=ww*top*top;qt+=ww;weak=min(weak,top);
            }
            for(int l=0;l<nt;l++){float ww=t.words[l].weight();tp+=ww*hit[l]*hit[l];tt+=ww;}
            add(safe_ratio(qr,qt));add(safe_ratio(tp,tt));add(weak);
            add(safe_ratio(lcs[nt],nq));add(nq>1?big/(nq-1):-1);
            add(q.nums?ngap/q.nums:-1);
            // Самый длинный общий фрагмент и общая подпоследовательность.
            int d[640]={},prev[640]={},mx=0;
            int ntc=t.joint.size(),nqc=q.joint.size();
            if(ntc>=640)return -2;
            for(char c:q.joint){
                int diag=0;
                for(int l=ntc;l>=1;l--){
                    d[l]=c==t.joint[l-1]?1+d[l-1]:0;mx=max(mx,d[l]);
                }
                for(int l=1;l<=ntc;l++){
                    int hold=prev[l];prev[l]=max(max(prev[l-1],hold),diag+(c==t.joint[l-1]));diag=hold;
                }
            }
            add(safe_ratio(mx,ntc));add(safe_ratio(mx,nqc));add(safe_ratio(2*prev[ntc],nqc+ntc));
            add(safe_ratio(prev[ntc],nqc));
            QGram qg(q.joint);
            auto &gg=gs[i-a].keys;
            float qw=0,tw=0,inter=0,common=0,common2=0,novel=0,extra=0,nextra=0;
            for(auto h:qg.keys){
                float w=log(1.0+sz/(1.+freq[h]));qw+=w;
                if(binary_search(gg.begin(),gg.end(),h))inter+=w;
            }
            for(auto h:gg){
                int f=freq[h];
                float w=log(1.0+sz/(1.+f));tw+=w;
                float z=(f-1.f)/max(1,sz-1);
                common+=z; common2+=sqrt(z); novel+=f==1;
                if(!binary_search(qg.keys.begin(),qg.keys.end(),h)){extra+=z;nextra++;}
            }
            add(safe_ratio(inter,qw));add(safe_ratio(inter,tw));add(safe_ratio(2*inter,qw+tw));
            add(safe_ratio(common,gg.size()));add(safe_ratio(common2,gg.size()));add(safe_ratio(novel,gg.size()));
            add(safe_ratio(extra,nextra));add(safe_ratio(nextra,gg.size()));
            if(k!=18||width!=k+ni*2)return -3;
            for(int l=0;l<ni;l++){float v=row[idx[l]];avg[l]+=v;best[l]=max(best[l],v);}
        }
        for(int i=a;i<b;i++){
            float *row=out+i*width;
            for(int l=0;l<ni;l++){
                float v=row[idx[l]];
                row[18+l]=v-avg[l]/sz;
                row[18+ni+l]=v-best[l];
            }
        }
    }
    return 0;
}