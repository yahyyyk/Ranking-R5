#include "tokens.hpp"
extern "C" int peers(int *to, unsigned char *tv, int *start, int ng, float *x,
                     float *out, int width) {
    if(width != 23) return -1;
    for(int g=0; g<ng; ++g) {
        int base=start[g], n=start[g+1]-base;
        if(n>4096) return -2;
        vector<vector<u32>> keys(n);
        vector<float> similarity(size_t(n)*n);
        for(int i=0;i<n;++i){
            Text t(tv+to[base+i], tv+to[base+i+1]);
            t.unique_keys([&](u32 h){keys[i].push_back(h);});
            for(int j=0;j<i;++j){
                int common=0;
                for(auto a:keys[i])
                    for(auto b:keys[j]) common+=a==b;
                float dice=safe_ratio(2*common, keys[i].size()+keys[j].size());
                similarity[i*n+j]=similarity[j*n+i]=dice;
            }
        }
        for(int i=0;i<n;++i){
            float *u=x+5*(base+i), *r=out+width*(base+i);
            float sum=0, cost=0, age=0, joint=0;
            for(int j=0;j<n;++j){
                if(i==j) continue;
                float *v=x+5*(base+j);
                float s=similarity[i*n+j], c=u[0]-v[0], a=u[1]-v[1];
                float p=u[2]-v[2], q=u[4]-v[4];
                // Вес текстовых соседей, близких цен и близких возрастов.
                float w=s*s*s*s, wc=1/(1+25*c*c), wa=1/(1+100*a*a);
                sum+=w; cost+=wc; age+=wa; joint+=wc*w;
                r[0]+=s;
                r[1]=max(r[1],s);
                r[2]+=s>=0.6f;
                if(v[3]>0) {
                    r[3]=max(r[3],s);
                    r[4]=max(r[4],s*wc);
                }
                r[5]+=w*c;
                r[6]+=w*abs(c);
                r[7]+=w*((c>0)-(c<0));
                r[8]+=w*a;
                r[9]+=w*p;
                r[10]+=w*((p>0)-(p<0));
                r[11]+=w*q;
                r[13]+=wc*s;
                r[14]+=wc*a;
                r[15]+=wc*q;
                r[17]+=wa*s;
                r[18]+=wa*c;
                r[19]+=wa*p;
                r[20]+=wc*w*p;
                r[21]+=wc*w*((p>0)-(p<0));
            }
            int others=max(n-1,1);
            r[0]/=others; r[2]/=others;
            for(int k=5;k<=11;++k) r[k]=safe_ratio(r[k],sum);
            r[12]=cost/others;
            for(int k=13;k<=15;++k) r[k]=safe_ratio(r[k],cost);
            r[16]=age/others;
            for(int k=17;k<=19;++k) r[k]=safe_ratio(r[k],age);
            r[20]=safe_ratio(r[20],joint);
            r[21]=safe_ratio(r[21],joint);
            r[22]=joint/others;
        }
    }
    return 0;
}