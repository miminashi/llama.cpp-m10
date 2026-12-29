#pragma once
// Lightning indexer for a few tokens on NVIDIA GPUs without __dp4a (e.g. Maxwell): 4 heads of 128 dims, f16 keys.
// The scores are bound by reading the keys, so all tokens of a launch share one read of each key.
// A lane holds 4 dims of 8 keys and of all queries. The 8 keys x 4 heads dot products of a token are reduced with a transposing butterfly.

#include "fattn-dec-nodp4a.cuh"

namespace lightning_indexer_nodp4a {

constexpr int NW         = 4;  // warps per block
constexpr int NH         = 4;  // heads
constexpr int NK         = 8;  // keys per warp and step
constexpr int MAX_BLOCKS = 40;
constexpr int MAX_TOKENS = 4;

template <int N>
static __global__ void few(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ W, const char * __restrict__ M, char * __restrict__ D,
        const int n_kv, const int64_t nbq1, const int64_t nbq2, const int64_t nbk2, const int64_t nbw1, const int64_t nbm1, const int64_t nbd1) {
    const int lane = threadIdx.x;
    const int head = lane % NH;

    float q[N][NH][4];
    float w[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float4 v = __ldg((const float4 *) (Q + t*nbq2 + h*nbq1) + lane);
            q[t][h][0] = v.x; q[t][h][1] = v.y; q[t][h][2] = v.z; q[t][h][3] = v.w;
        }
        w[t] = __ldg((const float *) (W + t*nbw1) + head);
    }

    for (int k0 = (blockIdx.x*NW + threadIdx.y)*NK; k0 < n_kv; k0 += gridDim.x*NW*NK) {
        uint2 raw[NK];
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            raw[k] = __ldg((const uint2 *) (K + min(k0 + k, n_kv - 1)*nbk2) + lane);
        }
        float s[N][32];
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            const float2 a = __half22float2(*(const __half2 *) &raw[k].x);
            const float2 b = __half22float2(*(const __half2 *) &raw[k].y);
#pragma unroll
            for (int t = 0; t < N; ++t) {
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    s[t][k*NH + h] = fmaf(q[t][h][3], b.y, fmaf(q[t][h][2], b.x, fmaf(q[t][h][1], a.y, q[t][h][0]*a.x)));
                }
            }
        }
        const int i = k0 + lane/NH;
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = fmaxf(fattn_dec_nodp4a::reduce_transpose(s[t], lane), 0.0f)*w[t];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if (head == 0 && i < n_kv) {
                ((float *) (D + t*nbd1))[i] = v + __half2float(__ldg((const __half *) (M + t*nbm1) + i));
            }
        }
    }
}

} // namespace lightning_indexer_nodp4a
