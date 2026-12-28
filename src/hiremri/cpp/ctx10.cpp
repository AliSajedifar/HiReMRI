// Original implementation for MASK_CTX10_ADAPT1; no third-party source copied.
// Inclusive 32-bit arithmetic interval; uint64_t products; MSB-first bits.
// E1/E2 emit equal high bits, E3 postpones the complement. Finalization emits
// one identifying bit plus pending complements, then byte-aligns with zeroes
// and appends exactly four zero bytes. The decoder has no implicit zero reads.
// Its simultaneous canonical bit writer rejects all alternate terminal streams.
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>

using Bytes = std::vector<uint8_t>;
constexpr uint64_t TOP=0xffffffffULL, HALF=0x80000000ULL, Q=0x40000000ULL;
struct Writer {
    Bytes out; unsigned bit=0;
    void put(unsigned v) {
        if (!bit) out.push_back(0);
        out.back() |= uint8_t(v << (7-bit)); bit=(bit+1)&7;
    }
    void finish() { bit=0; out.insert(out.end(),4,0); }
};
struct Encoder {
    uint64_t lo=0,hi=TOP,pending=0; Writer writer;
    void emit(unsigned v) { writer.put(v); while(pending) {writer.put(v^1); --pending;} }
    void symbol(unsigned b, unsigned c0, unsigned c1) {
        uint64_t cut=lo+((hi-lo+1)*c0)/(c0+c1);
        if(b)lo=cut;else hi=cut-1;
        for (;;) {
            if(hi<HALF)emit(0);
            else if(lo>=HALF) {emit(1);lo-=HALF;hi-=HALF;}
            else if(lo>=Q && hi<3*Q) {++pending;lo-=Q;hi-=Q;}
            else break;
            lo=lo*2;hi=hi*2+1;
        }
    }
    Bytes finish() {++pending;emit(lo<Q ? 0 : 1);writer.finish();return writer.out;}
};
struct Decoder {
    const uint8_t* data; size_t size,pos=0; uint64_t lo=0,hi=TOP,code=0;
    unsigned read() {
        if(pos>=size*8)throw std::runtime_error("Finite payload exhausted");
        unsigned v=(data[pos/8]>>(7-pos%8))&1;++pos;return v;
    }
    Decoder(const uint8_t* p,size_t n):data(p),size(n) {for(unsigned i=0;i<32;++i)code=code*2+read();}
    unsigned symbol(unsigned c0,unsigned c1) {
        if(code<lo || code>hi)throw std::runtime_error("Code outside interval");
        uint64_t cut=lo+((hi-lo+1)*c0)/(c0+c1);
        unsigned b=code>=cut;if(b)lo=cut;else hi=cut-1;
        for (;;) {
            if(hi<HALF){}
            else if(lo>=HALF){lo-=HALF;hi-=HALF;code-=HALF;}
            else if(lo>=Q && hi<3*Q){lo-=Q;hi-=Q;code-=Q;}
            else break;
            lo=lo*2;hi=hi*2+1;code=code*2+read();
        }
        return b;
    }
};
static size_t count(unsigned D,unsigned H,unsigned W) {
    if(!D || !H || !W || D>512 || H>512 || W>512 || uint64_t(D)*H*W>16777216)
        throw std::runtime_error("Geometry bound");
    return size_t(D)*H*W;
}
static unsigned context(const uint8_t* m,size_t i,unsigned d,unsigned h,unsigned w,unsigned H,unsigned W) {
    size_t plane=size_t(H)*W;
    return (w ? m[i-1] : 0)
        | ((w>1 ? m[i-2] : 0)<<1)
        | ((h ? m[i-W] : 0)<<2)
        | ((h&&w ? m[i-W-1] : 0)<<3)
        | ((h&&w+1<W ? m[i-W+1] : 0)<<4)
        | ((h>1 ? m[i-2*W] : 0)<<5)
        | ((d ? m[i-plane] : 0)<<6)
        | ((d&&w ? m[i-plane-1] : 0)<<7)
        | ((d&&h ? m[i-plane-W] : 0)<<8)
        | ((d&&w+1<W ? m[i-plane+1] : 0)<<9);
}
struct Counts {
    std::array<std::array<unsigned,2>,1024> c;
    Counts(){for(auto& x:c)x={1,1};}
    void update(unsigned ctx,unsigned b){
        auto& x=c[ctx];++x[b];
        if(x[0]+x[1]>=32768){x[0]=(x[0]+1)/2;x[1]=(x[1]+1)/2;}
    }
};
extern "C" int ctx10_encode(const uint8_t* m,unsigned D,unsigned H,unsigned W,uint8_t* dst,size_t capacity,size_t* written) {
    try {
        size_t n=count(D,H,W);for(size_t i=0;i<n;++i)if(m[i]>1)return 2;
        Encoder e;Counts c;size_t i=0;
        for(unsigned d=0;d<D;++d)for(unsigned h=0;h<H;++h)for(unsigned w=0;w<W;++w,++i){
            unsigned k=context(m,i,d,h,w,H,W);e.symbol(m[i],c.c[k][0],c.c[k][1]);c.update(k,m[i]);
        }
        auto b=e.finish();if(b.size()>capacity)return 3;
        std::memcpy(dst,b.data(),b.size());*written=b.size();return 0;
    }catch(...){return 1;}
}
extern "C" int ctx10_decode(const uint8_t* data,size_t bytes,unsigned D,unsigned H,unsigned W,uint8_t* dst,size_t capacity,size_t* consumed_bits) {
    try {
        size_t n=count(D,H,W);if(capacity!=n || bytes<5 || bytes>n*2+16)return 2;
        Decoder dec(data,bytes);Encoder canonical;Counts c;size_t i=0;
        for(unsigned d=0;d<D;++d)for(unsigned h=0;h<H;++h)for(unsigned w=0;w<W;++w,++i){
            unsigned k=context(dst,i,d,h,w,H,W),b=dec.symbol(c.c[k][0],c.c[k][1]);
            canonical.symbol(b,c.c[k][0],c.c[k][1]);dst[i]=uint8_t(b);c.update(k,b);
        }
        auto expected=canonical.finish();
        if(expected.size()!=bytes || std::memcmp(expected.data(),data,bytes))return 4;
        *consumed_bits=dec.pos;return 0;
    }catch(...){return 1;}
}
