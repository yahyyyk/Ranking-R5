#pragma once
// Общий разбор запросов и заголовков для текстовых признаков.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
using namespace std;
using u32=uint32_t;
constexpr unsigned mask=(1u<<22)-1;
static int df[mask+1], total=0;
struct Token {
    string s;
    u32 h;
    bool num;
    float weight()const{return log((total+10.0)/(df[h]+5.0));}
};
struct Text {
    vector<Token> words;
    string joint;
    int count=0, caps=0, latin=0, special=0, nums=0;
    Text(const unsigned char *p,const unsigned char *end){
        words.reserve(9);
        string s;
        bool prev=false;
        auto flush=[&](){
            if(s.empty()) return;
            unsigned h=2166136261u;
            // У слов сравниваем начало, у числовых кодов учитываем до 16 знаков.
            for(size_t i=0;i<min(size_t(prev?16:5),s.size());i++)
                h=(h^static_cast<unsigned char>(s[i]))*16777619u;
            words.push_back({s,h&mask,prev}); nums+=prev;
            joint+=s; s.clear();
        };
        static const char *map[]={"a","b","v","g","d","e","zh","z","i","i","k","l","m","n","o","p","r","s","t","u","f","h","c","ch","sh","sh","","i","","e","yu","ya"};
        while(p<end){
            unsigned c=*p++;
            if(c>=192){
                int more=c<224?1:(c<240?2:3);
                c&=127u>>(more+1);
                while(more-- && p<end) c=(c<<6)|(*p++&63);
            }
            count++;
            if(c==1025||c==1105)c=1077;
            bool upper=(c>=1040&&c<=1071)||(c>='A'&&c<='Z');
            if(upper) {caps++; c+=32;}
            bool num=c>='0'&&c<='9';
            bool lat=c>='a'&&c<='z';
            bool ru=c>=1072&&c<=1103;
            if(!num&&!lat&&!ru){
                special+=c!=32;
                flush(); continue;
            }
            if(num!=prev)flush();
            prev=num;
            latin+=lat;
            if(ru)s+=map[c-1072];else s.push_back(char(c));
        }
        flush();
    }
    template<class Fn> void unique_keys(Fn f)const{
        for(auto it=words.begin();it!=words.end();it++) {
            bool first=true;
            for(auto prev=words.begin();prev!=it;prev++) if(prev->h==it->h){first=false;break;}
            if(first) f(it->h);
        }
    }
};
static inline float safe_ratio(float a,float b){return b?a/b:0;}