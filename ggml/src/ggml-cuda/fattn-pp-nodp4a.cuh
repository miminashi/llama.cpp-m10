#pragma once
// Prompt processing (many queries) attention with f16 K/V for GPUs with slow shared memory and no fp16 math (Maxwell).
//
// Principle: the kernel is bound by fp32 FMA only if there are few shared memory loads per FMA (about one 16-byte load
// per 16 FMA). The generic tile kernel loads both operands for each small tile and needs 5 times more. Here:
//   - a lane owns E = D/32 dims. Q and the accumulators of its C query columns stay in registers,
//   - per K row a lane loads its E dims once and uses them for C columns; the same for V,
//   - the partial dot products are reduced over the warp by a transposing butterfly: lane j ends with one (row, column)
//     score, so there is one exp per lane for 32 scores,
//   - all warps of the block share the K/V tile, which is loaded from global memory while the current one is used.
// A column is one query of one Q head. Scores are in log2 units.

#include <cfloat>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>

namespace fattn_pp_nodp4a {

constexpr float LOG2E      = 1.4426950408889634f;
constexpr float LN2        = 0.6931471805599453f;
constexpr float MAX_OFFSET = 3.0f; // headroom of the running max, log2 units

constexpr int D  = 256;
constexpr int E  = D/32; // dims per lane

struct alignas(16) half8 {
    half2 h[4];
};

static __device__ __forceinline__ half8 load_half8(const char * p) {
    const uint4 u = __ldg((const uint4 *) p);
    half8 r;
    memcpy(&r, &u, sizeof(r));
    return r;
}

// the E dims of this lane in the row of a shared memory tile
static __device__ __forceinline__ void store_dims(float * row, const half8 & x) {
    const float2 a = __half22float2(x.h[0]);
    const float2 b = __half22float2(x.h[1]);
    const float2 c = __half22float2(x.h[2]);
    const float2 d = __half22float2(x.h[3]);
    ((float4 *) row)[2*threadIdx.x + 0] = make_float4(a.x, a.y, b.x, b.y);
    ((float4 *) row)[2*threadIdx.x + 1] = make_float4(c.x, c.y, d.x, d.y);
}

static __device__ __forceinline__ void load_dims(float (&x)[E], const float * row) {
    const float4 a = ((const float4 *) row)[2*threadIdx.x + 0];
    const float4 b = ((const float4 *) row)[2*threadIdx.x + 1];
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}

// Every lane numbers the 32 (row, column) scores of a step relative to its own one: number i is the score of lane ^ i.
// a and b are the partial scores i and i ^ N: the partner lane ^ N has score i of this lane as its number i ^ N, so it sends
// its b. No select is necessary.
static __device__ __forceinline__ float merge(const float a, const float b, const int N) {
    return a + __shfl_xor_sync(0xFFFFFFFFu, b, N);
}

// Partial scores of the relative rows [r0, r0 + NR) for the C relative columns, merged over the log2(NR) lane bits of the rows.
// The recursion merges rows as soon as they are ready, which keeps only O(log(NR)) row results in registers.
template <int C, int NR>
struct row_scores {
    static __device__ __forceinline__ void get(const float * tile, const int r0, const float (&q)[C][E], float (&s)[C]) {
        float t[C];
        row_scores<C, NR/2>::get(tile, r0,        q, s);
        row_scores<C, NR/2>::get(tile, r0 + NR/2, q, t);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            s[c] = merge(s[c], t[c], C*NR/2);
        }
    }
};

template <int C>
struct row_scores<C, 1> {
    static __device__ __forceinline__ void get(const float * tile, const int r0, const float (&q)[C][E], float (&s)[C]) {
        float k[E];
        load_dims(k, tile + ((int) (threadIdx.x/C) ^ r0)*D);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            s[c] = k[0]*q[c][0];
        }
#pragma unroll
        for (int e = 1; e < E; ++e) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                s[c] = fmaf(k[e], q[c][e], s[c]);
            }
        }
    }
};

// NT: K/V rows per shared memory tile. C columns per warp. Grid: x = tile of NW*C queries, y = parallel blocks over K/V, z = Q head.
// ROWS: read the K/V rows listed in KV_rows, one list of ne11 entries per sequence, -1 is padding. A block then has the C queries
// that share a list for the NW heads that share a K/V head: warp = head. Grid: x = tile of C queries, z = K/V head.
// Signature of fattn_kernel_t, K/V strides in bytes.
template <int C, int NW, int NT, bool ROWS>
__launch_bounds__(NW*32, 1)
static __global__ void attend(
        const float2 * Q_f2, const char * K, const char * V, const half * mask, const float * sinks,
        const int * KV_max, const int * KV_rows, float * dst, float2 * dst_meta,
        const float scale, const float max_bias, const float m0, const float m1, const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3 ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01, const int32_t s02, const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31, const int64_t s32, const int64_t s33,
        const fattn_bias_indexed bias) {
    (void) sinks; (void) max_bias; (void) m0; (void) m1; (void) n_head_log2; (void) logit_softcap;
    (void) ne00; (void) ne03; (void) ne10; (void) ne13; (void) ne31; (void) ne32; (void) s32; (void) bias;

    constexpr int R  = 32/C;    // rows per warp step, one score per lane
    constexpr int RL = NT/NW;   // rows of a tile that a warp loads
    constexpr int NQ = ROWS ? C : NW*C; // queries per block
    static_assert((C == 4 || C == 8) && NT % R == 0 && RL*NW == NT, "bad shape");

    __shared__ float4 sm_k_f4[NT*D/4];
    __shared__ float4 sm_v_f4[NT*D/4];
    __shared__ float4 sm_w_f4[NW*8];
    float * sm_k = (float *) sm_k_f4;
    float * sm_v = (float *) sm_v_f4;
    float * sm_w = (float *) sm_w_f4 + threadIdx.y*32;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int c_own = lane % C;
    const int r_own = lane / C;

    const int n_q       = ne01.z;
    const int nz        = ROWS ? ne12 : ne02;
    const int sequence  = blockIdx.z / nz;
    const int head      = ROWS ? (blockIdx.z - sequence*nz)*NW + warp : blockIdx.z - sequence*nz;
    const int kv_head   = head / (ne02/ne12);
    const int query0    = blockIdx.x*NQ + (ROWS ? 0 : warp*C);

    K += nb13*sequence + (int64_t) nb12*kv_head;
    V += nb23*sequence + (int64_t) nb22*kv_head;

    // columns past the last query repeat query 0 of the tile, they are not written
    const auto query_of = [&](const int c) {
        const int query = query0 + c;
        return query < n_q ? query : (int) blockIdx.x*NQ;
    };

    float q[C][E]; // relative columns: q[c] is column c_own ^ c
    float acc[C][E];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const float * Qc = (const float *) (Q_f2 + (int64_t) s03*sequence + (int64_t) s02*head + (int64_t) s01*query_of(c_own ^ c));
#pragma unroll
        for (int e = 0; e < E; ++e) {
            q[c][e]   = Qc[lane*E + e] * (scale*LOG2E);
            acc[c][e] = 0.0f;
        }
    }
    const half * mask_own = mask + s33*(sequence % ne33) + (int64_t) s31*query_of(c_own);

    // running max and sum of column c_own
    float m_own = -FLT_MAX/2.0f;
    float l_own = 0.0f;

    const int     k_end  = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    const int     k_step = gridDim.y*NT;
    int           k0     = blockIdx.y*NT;
    const char *  Kp     = K + (ROWS ? 0 : (int64_t) nb11*(k0 + warp*RL)) + lane*sizeof(half8);
    const char *  Vp     = V + (ROWS ? 0 : (int64_t) nb21*(k0 + warp*RL)) + lane*sizeof(half8);
    const int *   rows   = ROWS ? KV_rows + (int64_t) sequence*ne11 + warp*RL : nullptr;
    const int64_t K_step = (int64_t) nb11*k_step;
    const int64_t V_step = (int64_t) nb21*k_step;

    half8 k_next[RL];
    half8 v_next[RL];
    const auto fetch = [&]() {
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            const int64_t row = ROWS ? max(__ldg(rows + k0 + i), 0) : i;
            k_next[i] = load_half8(Kp + row*nb11);
            v_next[i] = load_half8(Vp + row*nb21);
        }
    };

    if (k0 < k_end) {
        fetch();
    }
    while (k0 < k_end) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < RL; ++i) {
            store_dims(sm_k + (warp*RL + i)*D, k_next[i]);
            store_dims(sm_v + (warp*RL + i)*D, v_next[i]);
        }
        __syncthreads();

        const int k_cur = k0;
        k0 += k_step;
        if constexpr (!ROWS) {
            Kp += K_step;
            Vp += V_step;
        }
        if (k0 < k_end) {
            fetch();
        }

#pragma unroll 1 // a longer loop body does not fit in the instruction cache
        for (int rb = 0; rb < NT; rb += R) {
            const half mask_h = mask_own[k_cur + rb + r_own]; // early, the load has a long latency
            float s[C];
            row_scores<C, R>::get(sm_k + rb*D, 0, q, s);
            // the lane bits of the columns
            if constexpr (C == 8) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[c] = merge(s[c], s[c + 4], 4);
                }
            }
            s[0] = merge(s[0], s[2], 2);
            s[1] = merge(s[1], s[3], 2);
            const float score = merge(s[0], s[1], 1) + __half2float(mask_h)*LOG2E;

            if (__any_sync(0xFFFFFFFFu, score > m_own)) {
                float mx = score;
#pragma unroll
                for (int o = C; o < 32; o <<= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
                }
                const float m_new = mx > m_own ? mx + MAX_OFFSET : m_own;
                const float r     = exp2f(m_own - m_new);
                m_own  = m_new;
                l_own *= r;
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const float rc = __shfl_sync(0xFFFFFFFFu, r, c);
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        acc[c][e] *= rc;
                    }
                }
            }
            const float w = exp2f(score - m_own);
            l_own += w; // of the rows of this lane, reduced at the end

            // the lanes of a warp run in lockstep, only the compiler must keep the order of the store and the loads
            sm_w[lane] = w;
            asm volatile("" ::: "memory");

#pragma unroll
            for (int r = 0; r < R; ++r) {
                float wr[C];
#pragma unroll
                for (int c = 0; c < C; c += 4) {
                    const float4 w4 = *(const float4 *) (sm_w + r*C + c);
                    wr[c + 0] = w4.x; wr[c + 1] = w4.y; wr[c + 2] = w4.z; wr[c + 3] = w4.w;
                }
                float v[E];
                load_dims(v, sm_v + (rb + r)*D);
#pragma unroll
                for (int e = 0; e < E; ++e) {
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        acc[c][e] = fmaf(wr[c], v[e], acc[c][e]);
                    }
                }
            }
            asm volatile("" ::: "memory");
        }
    }

#pragma unroll
    for (int o = C; o < 32; o <<= 1) {
        l_own += __shfl_xor_sync(0xFFFFFFFFu, l_own, o);
    }

#pragma unroll
    for (int c = 0; c < C; ++c) {
        const float den = __shfl_sync(0xFFFFFFFFu, l_own, c);
        const float mc  = __shfl_sync(0xFFFFFFFFu, m_own, c);
        const int query = query0 + c;
        if (query >= n_q) {
            continue;
        }
        const int64_t j_dst = ((int64_t) (sequence*n_q + query)*ne02 + head)*gridDim.y + blockIdx.y;
        const float norm = gridDim.y != 1 ? 1.0f : den == 0.0f ? 0.0f : 1.0f/den;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            dst[j_dst*D + lane*E + e] = acc[c][e]*norm;
        }
        if (gridDim.y != 1 && lane == 0) {
            dst_meta[j_dst] = make_float2(mc*LN2, den);
        }
    }
}

} // namespace fattn_pp_nodp4a
