// Exact integer reverse-bin state loop of bimamba_codec.codec.rans.encode.
// Mapping, tails, validation, Budget and floating metadata stay in Python.
#include <cstdint>
#include <cstddef>
extern "C" int batch2_forward_bins_v1(const uint32_t* bins,uint64_t n,
    uint8_t* output,uint64_t capacity,uint64_t renorm_cap,uint64_t* receipt) {
    if(!bins || !output || !receipt || capacity<4 || n>(capacity-4)/2)return 1;
    const uint64_t lower=1ull<<23,total=1ull<<16;
    uint64_t state=lower,used=0;
    for(uint64_t k=n;k>0;--k) {
        uint64_t start=bins[2*(k-1)],freq=bins[2*(k-1)+1];
        if(freq==0 || start>=total || start+freq>total)return 2;
        uint64_t threshold=((lower>>16)<<8)*freq,shifts=0;
        while(state>=threshold) {
            if(used>=capacity-4)return 3;
            output[4+used++]=static_cast<uint8_t>(state&255);state>>=8;
            if(++shifts>renorm_cap)return 4;
        }
        state=(state/freq)*total+state%freq+start;
        if(state<lower || state>=(lower<<8))return 5;
    }
    for(uint64_t i=0;i<used/2;++i){auto v=output[4+i];output[4+i]=output[4+used-1-i];output[4+used-1-i]=v;}
    for(unsigned i=0;i<4;++i)output[i]=static_cast<uint8_t>((state>>(8*i))&255);
    receipt[0]=state;receipt[1]=used;return 0;
}
