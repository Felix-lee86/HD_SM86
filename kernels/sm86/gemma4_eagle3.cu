// Gemma-4 한국어 EAGLE-3 전용 모듈. 타깃 커널과 독립적으로 컴파일한다.
#include <cuda_fp16.h>
#include "fitq2_sm86.cuh"

namespace {
constexpr unsigned ALL = 0xffffffffu;
constexpr int D = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(ALL, v, i);
    return v;
}

// 256스레드 블록이 행 하나를 축약한다. 체크포인트에서 w=1을 검증한다.
__device__ __forceinline__ float inv_rms(float ss, int width) {
    __shared__ float tmp[8];
    const int t = threadIdx.x;
    ss = warp_sum(ss);
    if (!(t & 31)) tmp[t >> 5] = ss;
    __syncthreads();
    return rsqrtf(warp_sum((t & 31) < 8 ? tmp[t & 31] : 0.f) / width + 1.e-6f);
}
}

// 각 행에서 두 입력을 독립적으로 정규화한다. 잔차에는 정규화한 은닉만 남긴다.
extern "C" __global__ void e3_norm_cat(const float* emb, const float* hidden,
                                      float* z, float* residual, int h) {
    const int row = blockIdx.x >> 1, second = blockIdx.x & 1;
    const float* x = (second ? hidden : emb) + row * h;
    float ss = 0;
    for (int j = threadIdx.x; j < h; j += 256) ss = fmaf(x[j], x[j], ss);
    const float inv = inv_rms(ss, h);
    for (int j = threadIdx.x; j < h; j += 256) {
        const float v = x[j] * inv;
        z[blockIdx.x * h + j] = v;
        if (second && residual) residual[j] = v;
    }
}

// Q/K는 Neox 전체 회전, 12B만 헤드 RMS. KV는 [위치, KV 헤드, 256].
// 프리필은 q=null과 명시 위치, 그래프는 장치 메타의 위치를 쓴다.
extern "C" __global__ void e3_rope_append(float* q, const float* k, const float* v,
    half* keys, half* vals, const float* freq, const int* meta, int base,
    int nkv, int cells, int qk_norm) {
    const int j = threadIdx.x, head = blockIdx.x;
    const bool query = head >= nkv;
    const int pos = (q ? meta[0] : base) + blockIdx.y;
    const int src = (blockIdx.y * nkv + head) * D;
    const int dst = ((pos % cells) * nkv + head) * D;
    const float* x = query ? q + (head - nkv) * D : k + src;
    float a = x[j], b = x[j ^ 128];
    if (qk_norm) {
        const float inv = inv_rms(a*a, D);
        a *= inv;
        b *= inv;
    }
    // Q를 제자리로 쓰기 전 상대 절반을 모두 읽어야 한다.
    __syncthreads();
    float sn, cs;
    sincosf(pos * freq[j & 127], &sn, &cs);
    float y = a*cs + (j < 128 ? -b : b)*sn;
    if (query) q[(head - nkv) * D + j] = y;
    else {
        keys[dst + j] = __float2half_rn(y);
        vals[dst + j] = __float2half_rn(v[src + j]);
    }
}

// 한 워프가 한 질의 헤드의 위치 부분집합을 온라인 소프트맥스로 축약한다.
// 과거 라운드의 추측 행은 읽지 않는다. 유효 구간은 [max(start,p+1-window),p].
extern "C" __global__ void e3_attn_split(const float* q, const half* keys, const half* vals,
    const int* meta, float* partial, int window, int cells) {
    const int lane = threadIdx.x, h = blockIdx.x, nq = gridDim.x;
    const int pos = meta[0], first = max(meta[1], pos + 1 - window);
    float query[8], acc[8] = {};
#pragma unroll
    for (int i=0; i<8; ++i) query[i] = q[h*D + i*32 + lane];
    float m = -INFINITY, l = 0.f;
    for (int p = first + blockIdx.y; p <= pos; p += gridDim.y) {
        const int offset = ((p % cells) * (nq/2) + h/2) * D + lane;
        float dot = 0;
#pragma unroll
        for (int i=0; i<8; ++i) dot = fmaf(query[i], __half2float(keys[offset+i*32]), dot);
        const float s = warp_sum(dot) * (1.f/16);
        const float high = fmaxf(m,s), a = __expf(m-high), b = __expf(s-high);
        l = l*a + b;
        m = high;
#pragma unroll
        for (int i=0; i<8; ++i) acc[i] = acc[i]*a + b*__half2float(vals[offset+i*32]);
    }
    float* out = partial + (blockIdx.y*nq+h)*(D+4);
#pragma unroll
    for (int i=0; i<8; ++i) out[i*32+lane] = acc[i];
    if (!lane) { out[D]=m; out[D+1]=l; }
}

extern "C" __global__ void e3_attn_merge(const float* partial, float* out, int splits) {
    const int h = blockIdx.x, i = threadIdx.x, stride = gridDim.x*(D+4);
    const float* a = partial + h*(D+4);
    float high = -INFINITY;
    for (int s=0; s<splits; ++s) high = fmaxf(high,a[s*stride+D]);
    float dot = 0, l = 0;
    for (int s=0; s<splits; ++s) {
        const float w = __expf(a[s*stride+D]-high);
        dot = fmaf(w,a[s*stride+i],dot);
        l = fmaf(w,a[s*stride+D+1],l);
    }
    out[h*D+i] = dot/l;
}

// 26B down 전용. 2112=33×64. 회전과 A8의 블록 크기는 모두 64다.
extern "C" __global__ void e3_quant64(const float* x, const unsigned* signs,
    int8_t* quant, float* scales, int* sums) {
    const int lane=threadIdx.x, i=blockIdx.x*64+2*lane;
    unsigned sign=signs[i/32]>>(i&31);
    float a=(sign&1) ? -x[i] : x[i], b=(sign&2) ? -x[i+1] : x[i+1];
    float u=a+b, v=a-b;
#pragma unroll
    for (int d=1; d<32; d*=2) {
        float p=__shfl_xor_sync(ALL,u,d), q=__shfl_xor_sync(ALL,v,d);
        u=(lane&d) ? p-u : p+u;
        v=(lane&d) ? q-v : q+v;
    }
    u*=0.125f; v*=0.125f;
    float peak=fmaxf(1.e-8f,fmaxf(fabsf(u),fabsf(v)));
#pragma unroll
    for (int d=16; d; d>>=1) peak=fmaxf(peak,__shfl_xor_sync(ALL,peak,d));
    float inv=127.f/peak;
    int p=__float2int_rn(u*inv), q=__float2int_rn(v*inv);
    quant[i]=p;
    quant[i+1]=q;
    int sum=__reduce_add_sync(ALL,p+q);
    if (!lane) { scales[blockIdx.x]=peak/127.f; sums[blockIdx.x]=sum; }
}

extern "C" __global__ void e3_fq4_gemv64(const void* streams, const float* rows,
    const int4* x, const float* scales, const int* sums, float* y, float unit) {
    const int r=blockIdx.x*blockDim.x+threadIdx.x;
    float acc=0;
#pragma unroll 1
    for (int b=0; b<33; ++b) {
        int dot=0;
#pragma unroll
        for (int t=0; t<4; ++t) {
            int k=4*b+t;
            uint4 w=fq2::load_row_t<FQ2_CODE_FQ4>(streams,2816,2112,r,k);
            int4 a=x[k];
            dot=__dp4a(int(w.x),a.x,dot);
            dot=__dp4a(int(w.y),a.y,dot);
            dot=__dp4a(int(w.z),a.z,dot);
            dot=__dp4a(int(w.w),a.w,dot);
        }
        acc=fmaf(scales[b],dot-fq2_centre_s8(FQ2_CODE_FQ4)*sums[b],acc);
    }
    y[r]=acc*(unit*rows[r]);
}
