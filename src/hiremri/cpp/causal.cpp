// Exact single-threaded phase reconstruction; no parsing, entropy or features.
#include <cstdint>
#include <climits>

static constexpr uint64_t N = 40ULL * 64 * 64;
static constexpr int offsets0[9][3] = {
    {-2,0,0},{0,-2,0},{0,0,-2},{-1,-1,0},{-1,1,0},
    {-1,0,-1},{-1,0,1},{0,-1,-1},{0,-1,1}};
static constexpr int offsets1[15][3] = {
    {-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1},
    {-2,0,0},{0,-2,0},{0,0,-2},{-1,-1,0},{-1,1,0},
    {-1,0,-1},{-1,0,1},{0,-1,-1},{0,-1,1}};

static void sort_small(int64_t* values, unsigned size) {
    for (unsigned i=1;i<size;++i) {
        const int64_t value=values[i];unsigned j=i;
        while (j>0 && values[j-1]>value) { values[j]=values[j-1];--j; }
        values[j]=value;
    }
}

extern "C" int side4_causal_phase_v1(
    uint32_t phase, int32_t center, uint64_t voxels,
    const uint8_t* required, const uint8_t* activity,
    int64_t* dense, uint8_t* known,
    const int64_t* sites, uint64_t nsites,
    const int64_t* sequence, uint64_t nsequence,
    const uint64_t* ends, uint64_t groups,
    const int32_t* routes, uint64_t* consumed,
    int64_t* residuals, uint8_t* buckets, uint64_t output_capacity,
    uint64_t* stats, uint64_t stats_capacity) {
    // The NumPy binding establishes actual dtype, contiguity and capacities.
    if (!required || !activity || !dense || !known || !sites || !sequence ||
        !ends || !routes || !consumed || !residuals || !buckets || !stats ||
        stats_capacity != 8 || voxels != N || phase > 1 || nsites > N ||
        nsequence > N || groups < 4 || groups > 8 || output_capacity != nsites)
        return 1;
    for (unsigned i=0;i<8;++i) stats[i]=0;
    stats[3]=phase;
    if (ends[0] != 0 || ends[groups] != nsequence) return 1;
    for (uint64_t g=0;g<groups;++g) {
        if (ends[g] > ends[g+1] || ends[g+1] > nsequence) return 1;
        consumed[g]=0;
    }
    bool seen[8]={false,false,false,false,false,false,false,false};
    for (unsigned b=0;b<4;++b) {
        const int32_t lo=routes[2*b], hi=routes[2*b+1];
        if (lo < 0 || static_cast<uint64_t>(lo) >= groups || seen[lo]) return 1;
        seen[lo]=true;
        if (hi != -1) {
            if (hi < 0 || static_cast<uint64_t>(hi) >= groups || seen[hi]) return 1;
            seen[hi]=true;
        }
    }
    for (uint64_t g=0;g<groups;++g) if (!seen[g]) return 1;
    for (uint64_t i=0;i<nsequence;++i)
        if (sequence[i] < INT32_MIN || sequence[i] > INT32_MAX) return 2;
    uint64_t population=0;
    for (uint64_t i=0;i<N;++i) {
        if (required[i]>1 || activity[i]>1 || known[i]>1) return 2;
        const unsigned parity=static_cast<unsigned>((i/4096+(i/64)%64+i%64)&1);
        const bool before=phase==1 && required[i] && parity==0;
        if (known[i] != before || (!before && dense[i]!=0) ||
            (before && (dense[i]<INT32_MIN || dense[i]>INT32_MAX))) return 2;
        if (required[i] && parity==phase) ++population;
    }
    if (population != nsites) return 3;
    stats[4]=population;
    int64_t previous=-1;
    for (uint64_t j=0;j<nsites;++j) {
        const int64_t d=sites[3*j], h=sites[3*j+1], w=sites[3*j+2];
        if (d<0 || d>=40 || h<0 || h>=64 || w<0 || w>=64) return 3;
        const int64_t at=(d*64+h)*64+w;
        if (at<=previous || !required[at] || ((d+h+w)&1)!=phase) return 3;
        previous=at;
    }
    const unsigned neighbors=phase==0 ? 9 : 15;
    for (uint64_t j=0;j<nsites;++j) {
        const int d=static_cast<int>(sites[3*j]);
        const int h=static_cast<int>(sites[3*j+1]);
        const int w=static_cast<int>(sites[3*j+2]);
        const uint64_t at=static_cast<uint64_t>((d*64+h)*64+w);
        int64_t values[15], deviations[15];
        unsigned size=0;
        for (unsigned k=0;k<neighbors;++k) {
            const int* offset=phase==0 ? offsets0[k] : offsets1[k];
            const int a=d+offset[0], b=h+offset[1], c=w+offset[2];
            if (a<0 || a>=40 || b<0 || b>=64 || c<0 || c>=64) continue;
            const uint64_t near=static_cast<uint64_t>((a*64+b)*64+c);
            if (!required[near]) continue;
            const unsigned parity=static_cast<unsigned>((a+b+c)&1);
            if (!known[near] || (parity==phase && near>=at)) return 4;
            if (phase==1 && parity!=(k<6 ? 0U : 1U)) return 4;
            if (size>=15) return 1;
            values[size++]=dense[near];
            ++stats[1];
        }
        sort_small(values,size);
        const int64_t prediction=size ? values[(size-1)/2] : static_cast<int64_t>(center);
        for (unsigned k=0;k<size;++k) {
            const int64_t difference=values[k]-prediction;
            deviations[k]=difference<0 ? -difference : difference;
        }
        sort_small(deviations,size);
        const uint64_t mad=size ? static_cast<uint64_t>(deviations[(size-1)/2]) : 0;
        unsigned bucket=0;
        for (uint64_t value=mad+1; value>1 && bucket<3; value>>=1) ++bucket;
        const int32_t high=routes[2*bucket+1];
        const uint64_t group=static_cast<uint64_t>(high!=-1 && activity[at] ? high : routes[2*bucket]);
        if (group>=groups || consumed[group]>=ends[group+1]-ends[group]) return 5;
        const uint64_t index=ends[group]+consumed[group];
        if (index>=nsequence) return 5;
        const int64_t residual=sequence[index];
        const int64_t value=prediction+residual;
        ++consumed[group];++stats[2];
        if (value<INT32_MIN || value>INT32_MAX) return 6;
        dense[at]=value;known[at]=1;residuals[j]=residual;buckets[j]=static_cast<uint8_t>(bucket);
        ++stats[0];
    }
    for (uint64_t g=0;g<groups;++g)
        if (consumed[g]!=ends[g+1]-ends[g]) return 7;
    for (uint64_t i=0;i<N;++i) {
        const unsigned parity=static_cast<unsigned>((i/4096+(i/64)%64+i%64)&1);
        const bool expected=required[i] && (phase==1 || parity==0);
        if (known[i]!=expected || (!required[i] && dense[i]!=0)) return 7;
    }
    return 0;
}
