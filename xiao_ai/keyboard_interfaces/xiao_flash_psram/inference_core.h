#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include "src/layouts.h"
#include "src/xiao_int8_head.h"

// The common inference path receives the real flash/PSRAM/SD views from its caller.
// The CPU regression harness supplies the same views and a scalar reference dot.
extern "C" int pocketgpt_head_dot_s8(const std::int8_t*,const std::int8_t*,std::int32_t*,int);
void matrix_vector(const MatrixSpec&, const float*, float*);
bool embedding_row(unsigned, float*);
uint64_t usec();
void cooperate();
extern const Config* cfg;
extern const uint8_t* partition;
extern float* keys;
extern float* values;
extern bool failed;
extern uint64_t ioMicros;
constexpr int width = 448, kvWidth = 112, headWidth = 56, context = 64;
alignas(16) static float hidden[448], normalized[448], query[448], currentK[112], currentV[112];
alignas(16) static float attentionOut[448], projection[448], gate[1344], up[1344];
static float rcos[64][28], rsin[64][28];

static float half_value(uint16_t h) {
    uint32_t sign=(uint32_t(h&0x8000u)<<16), mant=h&1023u, exp=(h>>10)&31u;
    if (exp == 0) {
        if (!mant) return __builtin_bit_cast(float,sign);
        return (h&0x8000u ? -1.f : 1.f)*std::ldexp(float(mant),-24);
    }
    uint32_t bits=sign | ((exp==31 ? 255u : exp+112u)<<23) | (mant<<13);
    return __builtin_bit_cast(float,bits);
}
static void init_rope() {
    for (int p=0;p<context;p++) for (int g=0;g<headWidth/2;g++) {
        float phase=p/std::pow(10000.f,2.f*g/headWidth);
        rcos[p][g]=std::cos(phase); rsin[p][g]=std::sin(phase);
    }
}
static void rotate(float* x, int heads, int position) {
    for (int h=0;h<heads;h++) for (int g=0;g<headWidth/2;g++) {
        float* pair=x+h*headWidth+2*g;
        float a=pair[0], b=pair[1], c=rcos[position][g], s=rsin[position][g];
        pair[0]=a*c-b*s; pair[1]=a*s+b*c;
    }
}
static void rms(const float* x, unsigned norm, float* output) {
    const auto weights=reinterpret_cast<const uint16_t*>(partition+cfg->norms)+norm*width;
    float sum=0;
    for (int j=0;j<width;j++) sum+=x[j]*x[j];
    float scale=1.f/std::sqrt(sum/width+1e-5f);
    for (int j=0;j<width;j++) output[j]=x[j]*scale*half_value(weights[j]);
}
static void attend(unsigned layer,unsigned pos) {
    auto* layerK=keys+layer*context*kvWidth;
    auto* layerV=values+layer*context*kvWidth;
    std::memcpy(layerK+pos*kvWidth,currentK,sizeof(currentK));
    std::memcpy(layerV+pos*kvWidth,currentV,sizeof(currentV));
    for (unsigned h=0;h<8;h++) {
        float scores[64], peak=-std::numeric_limits<float>::infinity(), sum=0;
        unsigned kvOffset=h/4*headWidth;
        for (unsigned t=0;t<=pos;t++) {
            const float* key=layerK+t*kvWidth+kvOffset;
            float dot=0;
            for (int d=0;d<headWidth;d++) dot+=query[h*headWidth+d]*key[d];
            scores[t]=dot*(1.f/std::sqrt(float(headWidth)));
            peak=std::max(peak,scores[t]);
        }
        for (unsigned t=0;t<=pos;t++) { scores[t]=std::exp(scores[t]-peak); sum+=scores[t]; }
        for (int d=0;d<headWidth;d++) {
            float value=0;
            for (unsigned t=0;t<=pos;t++) value+=scores[t]/sum*layerV[t*kvWidth+kvOffset+d];
            attentionOut[h*headWidth+d]=value;
        }
    }
}
static bool forward(unsigned id,unsigned pos) {
    if (id>=cfg->vocab || pos>=context || !embedding_row(id,hidden)) return false;
    for (unsigned l=0;l<cfg->depth;l++) {
        auto* m=cfg->matrices+7*l;
        rms(hidden,2*l,normalized);
        matrix_vector(m[0],normalized,query);
        matrix_vector(m[1],normalized,currentK);
        matrix_vector(m[2],normalized,currentV);
        if (failed) return false;
        rotate(query,8,pos); rotate(currentK,2,pos); attend(l,pos);
        matrix_vector(m[3],attentionOut,projection);
        for (int i=0;i<width;i++) hidden[i]+=projection[i];
        rms(hidden,2*l+1,normalized);
        matrix_vector(m[4],normalized,gate); matrix_vector(m[5],normalized,up);
        for (int j=0;j<1344;j++) gate[j]=(gate[j]/(1.f+std::exp(-gate[j])))*up[j];
        matrix_vector(m[6],gate,projection);
        if (failed) return false;
        for (int i=0;i<width;i++) hidden[i]+=projection[i];
        cooperate();
    }
    return true;
}
static int next_token() {
    rms(hidden,2*cfg->depth,normalized);
    const uint8_t* q=partition+cfg->head;
    const auto* scales=reinterpret_cast<const uint16_t*>(q+cfg->vocab*224);
    const auto* ids=reinterpret_cast<const uint32_t*>(scales+cfg->vocab*7);
    const auto* rq=reinterpret_cast<const int8_t*>(ids+5);
    const auto* rs=reinterpret_cast<const float*>(rq+5*width);
    xiao_int8_head::Activations input{};
    xiao_int8_head::GroupScratch scratch{};
    if (!input.quantize(normalized)) return -1;
    int best=-1;
    float maxScore=-std::numeric_limits<float>::infinity();
    unsigned repair=0;
    for (unsigned token=0;token<cfg->vocab;token++) {
        float score;
        bool ok;
        if (repair<5 && token==ids[repair]) {
            ok=xiao_int8_head::score_repair_row<pocketgpt_head_dot_s8>(rq+repair*width,rs[repair],input,score);
            repair++;
        } else {
            ok=xiao_int8_head::score_packed_row<pocketgpt_head_dot_s8,half_value>(q+token*224,scales+token*7,input,scratch,score);
        }
        if (!ok) return -1;
        if (score>maxScore) { maxScore=score; best=int(token); }
    }
    return repair==5 ? best : -1;
}
struct Answer {
    int ids[24]{}, count=0;
    uint64_t prefill=0, first=0, total=0, head=0, io=0;
};
static bool run_sequence(const uint16_t* prompt,unsigned n,unsigned cap,Answer& out,const uint16_t* fixed=nullptr,
                         void (*on_token)(const Answer&)=nullptr) {
    if (!cfg || n<2 || n+cap>64 || cap==0 || cap>24 || prompt[0]!=4 || prompt[n-1]!=5) return false;
    failed=false; ioMicros=0;
    uint64_t start=usec();
    for (unsigned p=0;p<n;p++) if (!forward(prompt[p],p)) return false;
    out.prefill=usec()-start;
    for (unsigned i=0;i<cap;i++) {
        auto begin=usec();
        int id=next_token();
        out.head+=usec()-begin;
        if (id<0) return false;
        if (!i) out.first=usec()-start;
        out.ids[out.count++]=id;
        if (id>=10 && on_token) on_token(out);
        if ((!fixed && id<10) || i+1==cap) break;
        if (!forward(fixed ? fixed[i] : unsigned(id),n+i)) return false;
    }
    out.total=usec()-start; out.io=ioMicros;
    return true;
}
