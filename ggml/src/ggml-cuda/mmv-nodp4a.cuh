#pragma once
// Matrix-vector product for k-quants on NVIDIA GPUs without __dp4a (compute capability < 6.1, e.g. Maxwell).
//
// Principle: on these GPUs the int8 dot product of the generic MMVQ path is emulated byte by byte and the kernels
// become instruction-bound well below the memory bandwidth. Here the weights are dequantized in registers and
// multiplied with the fp32 activations by FMA, so the kernel is bound by reading the weights:
//   - a lane reads 16 bytes of quants (32 weights) per step; 8 lanes cover one 256-weight super-block,
//   - a warp processes R rows at once, the activations a lane needs are loaded once and reused for the R rows,
//   - per-block scales are decoded without branches from whole 32-bit words,
//   - weights become floats by byte_perm into the mantissa (bf), not by int-to-float conversion,
//   - with 16-byte aligned rows (k a multiple of 2048) mvg is used: all loads are 16 bytes wide, also for Q6_K.
//   - for 2-4 vectors (mvgn) the weights are decoded once and used for all vectors, each column bit-identical to mvg.
// Self-contained (byte offsets of the ggml block layouts), so the same code can be tested outside ggml.

#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

namespace mmv_nodp4a {

constexpr int QK = 256;

// 16 bytes from an address that is only 2-byte aligned (Q6_K blocks are 210 bytes)
static __device__ __forceinline__ uint4 load16_unaligned(const uint8_t * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t sh = 8u * (uint32_t) (a & 3);
    const uint32_t w0 = __ldg(w), w1 = __ldg(w + 1), w2 = __ldg(w + 2), w3 = __ldg(w + 3), w4 = __ldg(w + 4);
    return make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                      __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
}

// 0.5 + b/256 for byte k of v (each byte < 128): the byte goes to the top mantissa bits, which is cheaper than an
// int-to-float conversion (quarter rate on Maxwell). A dot product of such weights is 0.5*sum(x) + sum(b*x)/256.
static __device__ __forceinline__ float bf(uint32_t v, int k) {
    return __uint_as_float(__byte_perm(v, 0x3F000000u, 0x7054 | (k << 8)));
}

// 16 bytes at p, where p is M bytes past a 16-byte boundary (M even, known at compile time): 16-byte loads only
template <int M>
static __device__ __forceinline__ uint4 load16_m(const uint8_t * p) {
    if constexpr (M == 0) {
        return __ldg((const uint4 *) p);
    } else {
        const uint4 * a = (const uint4 *) (p - M);
        const uint4 c0 = __ldg(a), c1 = __ldg(a + 1);
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        constexpr int o = M / 4;
        if constexpr (M % 4 == 0) {
            return make_uint4(w[o], w[o + 1], w[o + 2], w[o + 3]);
        } else {
            return make_uint4(__byte_perm(w[o], w[o + 1], 0x5432), __byte_perm(w[o + 1], w[o + 2], 0x5432),
                              __byte_perm(w[o + 2], w[o + 3], 0x5432), __byte_perm(w[o + 3], w[o + 4], 0x5432));
        }
    }
}

template <int I, int N, typename F>
static __device__ __forceinline__ void static_for(F && f) {
    if constexpr (I < N) {
        f(std::integral_constant<int, I>{});
        static_for<I + 1, N>(f);
    }
}

// Q4_K / Q5_K scales and mins of sub-blocks 2c and 2c+1 from the three 32-bit words of scales[12]
static __device__ __forceinline__ void k4_scales(int c, uint32_t u0, uint32_t u1, uint32_t u2,
                                                 float & sc1, float & sc2, float & m1, float & m2) {
    const uint32_t d = c < 2 ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
    const uint32_t m = c < 2 ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
    const int b = 16 * (c & 1);
    sc1 = (float) ((d >> b) & 0xFF); sc2 = (float) ((d >> (b + 8)) & 0xFF);
    m1  = (float) ((m >> b) & 0xFF); m2  = (float) ((m >> (b + 8)) & 0xFF);
}

// Each type: block size, where a lane's 16 low-nibble and 16 high-nibble weights sit inside the super-block
// (x offsets), the raw data a lane loads from a block, its weights as bytes < 128 (decode, 4 bytes per word) and
// the lane's partial dot product of the block from the sums dl, dh of bf(weight) * x and the activation sums sl, sh.
// Lane coordinates inside its 8-lane group: p = 0..7.

struct q4_K {
    static constexpr int bytes = 144;  // d, dmin, scales[12], qs[128]
    struct raw { uint4 hd, q; };
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int c = p >> 1, h = p & 1;
        return { __ldg((const uint4 *) blk), __ldg((const uint4 *) (blk + 16 + c*32 + 16*h)) };
    }
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) { return load(blk, p); }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const uint32_t qw[4] = {w.q.x, w.q.y, w.q.z, w.q.w};
#pragma unroll
        for (int t = 0; t < 4; t++) { l[t] = qw[t] & 0x0F0F0F0Fu; h[t] = (qw[t] >> 4) & 0x0F0F0F0Fu; }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        float sc1, sc2, m1, m2; k4_scales(p >> 1, w.hd.y, w.hd.z, w.hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &w.hd.x);
        return 256.f*dm.x*(sc1*(dl - 0.5f*sl) + sc2*(dh - 0.5f*sh)) - dm.y*(m1*sl + m2*sh);
    }
};

struct q5_K {
    static constexpr int bytes = 176;  // d, dmin, scales[12], qh[32], qs[128]
    struct raw { uint4 hd, qh, q; };
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int c = p >> 1, h = p & 1;
        return { __ldg((const uint4 *) blk), __ldg((const uint4 *) (blk + 16 + 16*h)), __ldg((const uint4 *) (blk + 48 + c*32 + 16*h)) };
    }
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) { return load(blk, p); }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const int c = p >> 1;
        const uint32_t qw[4] = {w.q.x, w.q.y, w.q.z, w.q.w}, hw[4] = {w.qh.x, w.qh.y, w.qh.z, w.qh.w};
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t g = hw[t] >> (2*c);  // bit 0 / 1 of each byte: bit 2c / 2c+1 of each qh byte
            l[t] = (qw[t] & 0x0F0F0F0Fu) | ((g << 4) & 0x10101010u);
            h[t] = ((qw[t] >> 4) & 0x0F0F0F0Fu) | ((g << 3) & 0x10101010u);
        }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        return q4_K::combine({w.hd, w.q}, p, dl, dh, sl, sh);
    }
};

struct q6_K {
    static constexpr int bytes = 210;  // ql[128], qh[64], scales[16] (int8), d
    struct raw { uint4 ql, qh; int s1, s2; unsigned short d; };
    // p: half n = p/4 (128 weights each), q = p%4; low nibbles -> 128n + 16q + k, high nibbles -> +64
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int n = p >> 2, q = p & 3; lo = 128*n + 16*q; hi = lo + 64; }
    static __device__ __forceinline__ raw load(const uint8_t * blk, int p) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        const int8_t * sc = (const int8_t *) (blk + 192 + 8*n);
        return { load16_unaligned(blk + 64*n + 16*q), load16_unaligned(blk + 128 + 32*n + 16*odd),
                 __ldg(sc + odd + 2*upper), __ldg(sc + odd + 2*upper + 4), __ldg((const unsigned short *) (blk + 208)) };
    }
    // the same for a block M bytes past a 16-byte boundary
    template <int M> static __device__ __forceinline__ raw load_m(const uint8_t * blk, int p) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        // scales and d: bytes 192..209, from the 32 bytes at the 16-byte boundary before byte 192
        const uint4 * a = (const uint4 *) (blk + 192 - M);
        const uint4 c0 = __ldg(a), c1 = __ldg(a + 1);
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        constexpr int o = M / 4, b0 = M % 4;
        // scales[8n + odd + 2 upper] and the one 4 bytes later: byte b0 + odd + 2 upper of the word pairs at o + 2n, o + 2n + 1
        const uint32_t p0 = n ? w[o + 2] : w[o], p1 = n ? w[o + 3] : w[o + 1], p2 = n ? w[o + 4] : w[o + 2];
        const int sel = b0 + odd + 2*upper;
        return { load16_m<M>(blk + 64*n + 16*q), load16_m<M>(blk + 128 + 32*n + 16*odd),
                 (int8_t) __byte_perm(p0, p1, sel), (int8_t) __byte_perm(p1, p2, sel),
                 (unsigned short) (w[(16 + M) / 4] >> (8*((16 + M) % 4))) };
    }
    static __device__ __forceinline__ void decode(const raw & w, int p, uint32_t * l, uint32_t * h) {
        const int upper = (p >> 1) & 1;
        // qh bit pairs: (0,4) for ql[l], (2,6) for ql[l+32]; moved to bits 4,5 of each byte
        const int shl = 4 - 2*upper, shh = 2*upper;
        const uint32_t lw[4] = {w.ql.x, w.ql.y, w.ql.z, w.ql.w}, hw[4] = {w.qh.x, w.qh.y, w.qh.z, w.qh.w};
#pragma unroll
        for (int t = 0; t < 4; t++) {
            l[t] = (lw[t] & 0x0F0F0F0Fu) | ((hw[t] << shl) & 0x30303030u);
            h[t] = ((lw[t] >> 4) & 0x0F0F0F0Fu) | ((hw[t] >> shh) & 0x30303030u);
        }
    }
    static __device__ __forceinline__ float combine(const raw & w, int p, float dl, float dh, float sl, float sh) {
        const float d = __half2float(__ushort_as_half(w.d));
        return 256.f*d*((float) w.s1*(dl - 0.625f*sl) + (float) w.s2*(dh - 0.625f*sh));
    }
};

template <typename T>
static __device__ __forceinline__ float dot(const typename T::raw & w, int p, const float * xl, const float * xh, float sl, float sh) {
    uint32_t l[4], h[4];
    T::decode(w, p, l, h);
    float dl = 0.f, dh = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            dl += bf(l[t], k) * xl[4*t + k];
            dh += bf(h[t], k) * xh[4*t + k];
        }
    }
    return T::combine(w, p, dl, dh, sl, sh);
}

// Lane group s of a warp: acc[r] += its part of row row0 + r over blocks i = i0, i0 + di, ... < nb. Rows beyond nrows
// read the last row, so that all loads are unconditional. XS: x is staged in shared memory (padded, see xpad).
constexpr int XSB = QK + 16;  // floats per staged super-block: +4 per 64 so that the 8 lanes of a group read distinct banks
static __device__ __forceinline__ int xpad(int k) { return k + 4*(k >> 6); }

template <typename T, int R, bool XS>
static __device__ __forceinline__ void rows_dot(const uint8_t * __restrict__ W, const float * __restrict__ x, int64_t row_stride,
                                                int row0, int nrows, int i0, int di, int nb, int p, float * acc) {
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        acc[r] = 0.f;
        wr[r] = W + (int64_t) min(row0 + r, nrows - 1)*row_stride + (int64_t) i0*T::bytes;
    }
    for (int i = i0; i < nb; i += di) {
        typename T::raw w[R];
#pragma unroll
        for (int r = 0; r < R; r++) { w[r] = T::load(wr[r], p); wr[r] += di*T::bytes; }
        float xl[16], xh[16];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float4 a, b;
            if (XS) {
                a = ((const float4 *) &x[i*XSB + xpad(lo)])[t];
                b = ((const float4 *) &x[i*XSB + xpad(hi)])[t];
            } else {
                a = __ldg((const float4 *) (x + (int64_t) i*QK + lo) + t);
                b = __ldg((const float4 *) (x + (int64_t) i*QK + hi) + t);
            }
            xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
            xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
        }
        float sl = 0.f, sh = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] += dot<T>(w[r], p, xl, xh, sl, sh);
    }
}

// mv with each 8-lane group on rows of its own (rows row0 + 4r of the warp, r < RG) over all super-blocks, in chunks of 8.
// With 16-byte aligned rows (nb % 8 == 0) super-block i starts 2*(i % 8) bytes past a 16-byte boundary in every row:
// a compile-time constant in a loop unrolled by 8, so that Q6_K (210-byte blocks) is read with 16-byte loads only.
// The activations of a chunk are staged in shared memory, the 4 groups of a warp read the same ones.
constexpr int G_CHUNK = 8;

template <typename T, int RG>
static __device__ __forceinline__ void mvg_body(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int nb, int64_t row_stride, float * xs) {
    const int wrow0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4*RG;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7, tid = threadIdx.y*32 + lane;
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[RG];
    float acc[RG];
#pragma unroll
    for (int r = 0; r < RG; r++) {
        acc[r] = 0.f;
        wr[r] = W + (int64_t) min(wrow0 + s + 4*r, nrows - 1)*row_stride;
    }
    for (int i0 = 0; i0 < nb; i0 += G_CHUNK) {  // every warp takes part in the staging, also with rows beyond nrows
        if (i0 > 0) __syncthreads();
        for (int k = tid*4; k < G_CHUNK*QK; k += blockDim.x*blockDim.y*4) {
            *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + (int64_t) i0*QK + k));
        }
        __syncthreads();
        if (wrow0 >= nrows) continue;
        // one super-block of the chunk, ld loads it
        auto block = [&](int u, auto ld) {
            typename T::raw w[RG];
#pragma unroll
            for (int r = 0; r < RG; r++) w[r] = ld(wr[r] + (i0 + u)*T::bytes);
            float xl[16], xh[16];
#pragma unroll
            for (int t = 0; t < 4; t++) {
                const float4 a = ((const float4 *) &xs[u*XSB + xpad(lo)])[t];
                const float4 b = ((const float4 *) &xs[u*XSB + xpad(hi)])[t];
                xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
                xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
            }
            float sl = 0.f, sh = 0.f;
#pragma unroll
            for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
            for (int r = 0; r < RG; r++) acc[r] += dot<T>(w[r], p, xl, xh, sl, sh);
        };
        if constexpr (T::bytes % 16 != 0) {
            static_for<0, G_CHUNK>([&](auto u) {
                constexpr int U = decltype(u)::value;
                block(U, [&](const uint8_t * b) { return T::template load_m<2*U>(b, p); });
            });
        } else {
#pragma unroll 2
            for (int u = 0; u < G_CHUNK; u++) {
                block(u, [&](const uint8_t * b) { return T::load(b, p); });
            }
        }
    }
    if (wrow0 >= nrows) return;
#pragma unroll
    for (int r = 0; r < RG; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (p == 0 && wrow0 + s + 4*r < nrows) y[wrow0 + s + 4*r] = a;
    }
}

template <typename T, int RG, int MINB>
static __global__ void __launch_bounds__(256, MINB) mvg(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                       int nrows, int nb, int64_t row_stride) {
    __shared__ __align__(16) float xs[G_CHUNK*XSB];
    mvg_body<T, RG>(W, x, y, nrows, nb, row_stride, xs);
}

// mvg for N vectors x_j = x + j*x_stride (y_j = y + j*y_stride): the weights of a super-block are loaded and decoded
// once, then each vector takes the operations of mvg in the same order, so every column is bit-identical to mvg.
// The activations of the N vectors are staged XC super-blocks at a time, with the sums of their 16-float segments
// (the sl, sh of mvg), which are computed once per block instead of once per warp.
template <int N, int XC> struct mvgn_smem {
    float x[N*XC*XSB];
    float sum[N*XC*16];
};

template <typename T, int RG, int N, int XC>
static __device__ __forceinline__ void mvgn_body(const uint8_t * __restrict__ W, const float * __restrict__ x, int64_t x_stride,
                                                 float * __restrict__ y, int64_t y_stride, int nrows, int nb, int64_t row_stride,
                                                 mvgn_smem<N, XC> & sm) {
    static_assert(G_CHUNK % XC == 0, "XC must divide G_CHUNK");
    const int wrow0 = (blockIdx.x * blockDim.y + threadIdx.y) * 4*RG;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7, tid = threadIdx.y*32 + lane, nt = blockDim.x*blockDim.y;
    int lo, hi; T::xoff(p, lo, hi);
    const uint8_t * wr[RG];
    float acc[RG][N];
#pragma unroll
    for (int r = 0; r < RG; r++) {
        wr[r] = W + (int64_t) min(wrow0 + s + 4*r, nrows - 1)*row_stride;
#pragma unroll
        for (int j = 0; j < N; j++) acc[r][j] = 0.f;
    }
    // super-block U of the chunk at i0, staged at slot u
    auto block = [&](int i0, int U, int u, auto ld) {
        typename T::raw w[RG];
        uint32_t l[RG][4], h[RG][4];
        float dl[RG][N], dh[RG][N];
#pragma unroll
        for (int r = 0; r < RG; r++) {
            w[r] = ld(wr[r] + (i0 + U)*T::bytes);
            T::decode(w[r], p, l[r], h[r]);
#pragma unroll
            for (int j = 0; j < N; j++) { dl[r][j] = 0.f; dh[r][j] = 0.f; }
        }
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float wl[RG][4], wh[RG][4];
#pragma unroll
            for (int r = 0; r < RG; r++) {
#pragma unroll
                for (int k = 0; k < 4; k++) { wl[r][k] = bf(l[r][t], k); wh[r][k] = bf(h[r][t], k); }
            }
#pragma unroll
            for (int j = 0; j < N; j++) {
                const float * xb = sm.x + (j*XC + u)*XSB;
                const float4 a = ((const float4 *) &xb[xpad(lo)])[t];
                const float4 b = ((const float4 *) &xb[xpad(hi)])[t];
                const float xl[4] = {a.x, a.y, a.z, a.w}, xh[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int r = 0; r < RG; r++) {
#pragma unroll
                    for (int k = 0; k < 4; k++) { dl[r][j] += wl[r][k] * xl[k]; dh[r][j] += wh[r][k] * xh[k]; }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; j++) {
            const float * sb = sm.sum + (j*XC + u)*16;
            const float sl = sb[lo/16], sh = sb[hi/16];
#pragma unroll
            for (int r = 0; r < RG; r++) acc[r][j] += T::combine(w[r], p, dl[r][j], dh[r][j], sl, sh);
        }
    };
    for (int i0 = 0; i0 < nb; i0 += G_CHUNK) {
        static_for<0, G_CHUNK/XC>([&](auto sc) {
            constexpr int S0 = decltype(sc)::value * XC;
            // every warp takes part in the staging, also with rows beyond nrows; a thread stages 16-float segments
            __syncthreads();
            for (int g = tid; g < N*XC*16; g += nt) {
                const int j = g / (XC*16), f = 16*(g - j*(XC*16));
                const float4 * src = (const float4 *) (x + j*x_stride + (int64_t) (i0 + S0)*QK + f);
                float * dst = sm.x + (j*XC + f / QK)*XSB + xpad(f % QK);
                float sum = 0.f;
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const float4 v = __ldg(src + t);
                    ((float4 *) dst)[t] = v;
                    sum += v.x; sum += v.y; sum += v.z; sum += v.w;
                }
                sm.sum[g] = sum;
            }
            __syncthreads();
            if (wrow0 < nrows) {
                if constexpr (T::bytes % 16 != 0) {
                    static_for<0, XC>([&](auto u) {
                        constexpr int U = S0 + decltype(u)::value;
                        block(i0, U, decltype(u)::value, [&](const uint8_t * b) { return T::template load_m<2*U>(b, p); });
                    });
                } else {
#pragma unroll 2
                    for (int u = 0; u < XC; u++) {
                        block(i0, S0 + u, u, [&](const uint8_t * b) { return T::load(b, p); });
                    }
                }
            }
        });
    }
    if (wrow0 >= nrows) return;
#pragma unroll
    for (int r = 0; r < RG; r++) {
#pragma unroll
        for (int j = 0; j < N; j++) {
            float a = acc[r][j];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (p == 0 && wrow0 + s + 4*r < nrows) y[j*y_stride + wrow0 + s + 4*r] = a;
        }
    }
}

template <typename T, int RG, int N, int XC, int MINB>
static __global__ void __launch_bounds__(256, MINB) mvgn(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                        int nrows, int nb, int64_t row_stride, int64_t x_stride, int64_t y_stride) {
    __shared__ __align__(16) mvgn_smem<N, XC> sm;
    mvgn_body<T, RG, N, XC>(W, x, x_stride, y, y_stride, nrows, nb, row_stride, sm);
}

// MUL_MAT_ID strides from one token to the next (ids in int32, x and y in floats)
struct tok_strides { int64_t ids, x, y; };

// the experts of the device are ids off .. off + n - 1, other ids (and negative ones) are skipped
struct id_range { int off, n; };

// mvg for MUL_MAT_ID, as mv_ids: blockIdx.y is the expert slot c, blockIdx.z the token if MT, the weights are those of expert ids[c]
template <typename T, int RG, int MINB, bool MT>
static __global__ void __launch_bounds__(256, MINB) mvg_ids(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                           const int32_t * __restrict__ ids, int nrows, int nb, int64_t row_stride,
                                                           int64_t expert_stride, int nx, int64_t x_stride, int64_t y_stride, tok_strides ts, id_range ir) {
    __shared__ __align__(16) float xs[G_CHUNK*XSB];
    const int c = blockIdx.y;
    const int t = MT ? blockIdx.z : 0;
    const int gid = ids[t*ts.ids + c];
    const int id = gid - ir.off;
    x += t*ts.x;
    y += t*ts.y + (int64_t) c*y_stride;
    if (gid < 0 || id < 0 || id >= ir.n) {
        // an id outside ir skips the expert, its rows of the result are zero
        const int rows_per_block = blockDim.y*4*RG;
        for (int k = threadIdx.y*32 + threadIdx.x; k < rows_per_block; k += blockDim.x*blockDim.y) {
            const int row = blockIdx.x*rows_per_block + k;
            if (row < nrows) y[row] = 0.f;
        }
        return;
    }
    mvg_body<T, RG>(W + (int64_t) id*expert_stride, x + (int64_t) (c % nx)*x_stride, y, nrows, nb, row_stride, xs);
}

// y[row] = sum_k W[row][k] x[k]; W rows are nb super-blocks, row stride in bytes
template <typename T, int R>
static __global__ void __launch_bounds__(128) mv(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int nb, int64_t row_stride) {
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    float acc[R];
    rows_dot<T, R, false>(W, x, row_stride, row0, nrows, s, 4, nb, p, acc);
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

// mv with the activation vector, which every row reads, staged once per block in shared memory: the lanes of mv read
// their 32 activations of a super-block scattered over ~16 cache lines per warp instruction, which costs ~1 ms of the
// ~7 ms of a token. The arithmetic and its order are those of mv: bit-identical.
template <typename T, int R>
static __global__ void __launch_bounds__(256) mv_xs(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                   int nrows, int nb, int64_t row_stride) {
    extern __shared__ float xs[];
    for (int k = (threadIdx.y*32 + threadIdx.x)*4; k < nb*QK; k += blockDim.x*blockDim.y*4) {
        *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + k));
    }
    __syncthreads();
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    float acc[R];
    rows_dot<T, R, true>(W, xs, row_stride, row0, nrows, s, 4, nb, p, acc);
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

// mv_xs for MUL_MAT_ID: blockIdx.y is the expert slot c, blockIdx.z the token if MT, the weights are those of expert ids[c].
// With few super-blocks per row (nb < 4) the 4 lane groups of a warp split into GS groups per row, so that a warp
// computes 4/GS row sets at once and no lane group idles.
template <typename T, int R, int GS, bool MT>
static __global__ void __launch_bounds__(256) mv_ids(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                    const int32_t * __restrict__ ids, int nrows, int nb, int64_t row_stride,
                                                    int64_t expert_stride, int nx, int64_t x_stride, int64_t y_stride, tok_strides ts, id_range ir) {
    extern __shared__ float xs[];
    const int c = blockIdx.y;
    const int t = MT ? blockIdx.z : 0;
    const int gid = ids[t*ts.ids + c];
    const int id = gid - ir.off;
    x += t*ts.x;
    y += t*ts.y + (int64_t) c*y_stride;
    if (gid < 0 || id < 0 || id >= ir.n) {
        // an id outside ir skips the expert, its rows of the result are zero
        const int rows_per_block = blockDim.y*(4/GS)*R;
        for (int k = threadIdx.y*32 + threadIdx.x; k < rows_per_block; k += blockDim.x*blockDim.y) {
            const int row = blockIdx.x*rows_per_block + k;
            if (row < nrows) y[row] = 0.f;
        }
        return;
    }
    W += (int64_t) id*expert_stride;
    x += (int64_t) (c % nx)*x_stride;
    for (int k = (threadIdx.y*32 + threadIdx.x)*4; k < nb*QK; k += blockDim.x*blockDim.y*4) {
        *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + k));
    }
    __syncthreads();
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    const int row0 = ((blockIdx.x * blockDim.y + threadIdx.y) * (4/GS) + s / GS) * R;
    float acc[R];
    rows_dot<T, R, true>(W, xs, row_stride, row0, nrows, s % GS, GS, nb, p, acc);
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 8*GS/2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if ((lane & (8*GS - 1)) == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

// mv_ids for Q6_K with NB = 1, 2 or 4 super-blocks per row and no gap between the rows: G_CHUNK super-blocks are
// G_CHUNK/NB whole rows that start at a 16-byte boundary, thus all loads are 16 bytes wide as in mvg.
// Each 8-lane group computes one such set of rows.
template <int NB, bool MT>
static __global__ void __launch_bounds__(128) mv_ids_q6s(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                        const int32_t * __restrict__ ids, int nrows, int64_t expert_stride,
                                                        int nx, int64_t x_stride, int64_t y_stride, tok_strides ts, id_range ir) {
    constexpr int R = G_CHUNK/NB;
    __shared__ __align__(16) float xs[NB*XSB];
    const int c = blockIdx.y;
    const int t = MT ? blockIdx.z : 0;
    const int gid = ids[t*ts.ids + c];
    const int id = gid - ir.off;
    x += t*ts.x;
    y += t*ts.y + (int64_t) c*y_stride;
    const int tid = threadIdx.y*32 + threadIdx.x, nth = blockDim.x*blockDim.y;
    if (gid < 0 || id < 0 || id >= ir.n) {
        // an id outside ir skips the expert, its rows of the result are zero
        const int rows_per_block = blockDim.y*4*R;
        for (int k = tid; k < rows_per_block; k += nth) {
            const int row = blockIdx.x*rows_per_block + k;
            if (row < nrows) y[row] = 0.f;
        }
        return;
    }
    x += (int64_t) (c % nx)*x_stride;
    for (int k = tid*4; k < NB*QK; k += nth*4) {
        *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + k));
    }
    __syncthreads();
    const int lane = threadIdx.x, p = lane & 7;
    const int set = (blockIdx.x*blockDim.y + threadIdx.y)*4 + (lane >> 3);
    if (set*R >= nrows) return;
    const uint8_t * w = W + (int64_t) id*expert_stride + (int64_t) set*(G_CHUNK*q6_K::bytes);
    int lo, hi; q6_K::xoff(p, lo, hi);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    static_for<0, NB>([&](auto bc) {
        constexpr int b = decltype(bc)::value;
        float xl[16], xh[16], sl = 0.f, sh = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float4 u = ((const float4 *) &xs[b*XSB + xpad(lo)])[q];
            const float4 v = ((const float4 *) &xs[b*XSB + xpad(hi)])[q];
            xl[4*q] = u.x; xl[4*q+1] = u.y; xl[4*q+2] = u.z; xl[4*q+3] = u.w;
            xh[4*q] = v.x; xh[4*q+1] = v.y; xh[4*q+2] = v.z; xh[4*q+3] = v.w;
        }
#pragma unroll
        for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
        static_for<0, R>([&](auto rc) {
            constexpr int i = decltype(rc)::value*NB + b;
            const typename q6_K::raw v = q6_K::load_m<(q6_K::bytes*i) % 16>(w + i*q6_K::bytes, p);
            acc[decltype(rc)::value] += dot<q6_K>(v, p, xl, xh, sl, sh);
        });
    });
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (p == 0 && set*R + r < nrows) y[set*R + r] = a;
    }
}

constexpr int ROWS_PER_WARP = 4, WARPS_PER_BLOCK = 2;

// mv_xs: rows per warp and warps per block tuned on Qwen3.5-2B matrix shapes
constexpr int XS_ROWS_PER_WARP = 4, XS_WARPS_PER_BLOCK = 8;
constexpr size_t XS_MAX_BYTES = 48*1024;  // shared memory of a block without opt-in

// mvg: rows per group and warps per block measured on M10 at m = 256..4096, k = 2048 and 14336; the register cap
// (min. blocks per SM) helps Q4_K / Q5_K, not Q6_K
constexpr int G_RG = 2, G_WARPS = 4;
constexpr int Q6S_WARPS = 4;

static inline bool mvg_ok(int nb, const void * W, int64_t row_stride) {
    return nb % G_CHUNK == 0 && (uintptr_t) W % 16 == 0 && row_stride % 16 == 0;
}

// type_id: 0 = Q4_K, 1 = Q5_K, 2 = Q6_K. ncols must be a multiple of 256, x 16-byte aligned.
static inline void launch(int type_id, const void * W, const float * x, float * y, int nrows, int ncols,
                          int64_t row_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    const uint8_t * w = (const uint8_t *) W;
    if (mvg_ok(nb, W, row_stride)) {
        const dim3 block(32, G_WARPS), grid((nrows + G_WARPS*4*G_RG - 1) / (G_WARPS*4*G_RG));
        switch (type_id) {
            case 0: mvg<q4_K, G_RG, 3><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 1: mvg<q5_K, G_RG, 3><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 2: mvg<q6_K, G_RG, 1><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        }
        return;
    }
    const size_t xs_bytes = (size_t) nb*XSB*sizeof(float);
    if (xs_bytes <= XS_MAX_BYTES) {
        const dim3 block(32, XS_WARPS_PER_BLOCK), grid((nrows + XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP - 1) / (XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP));
        switch (type_id) {
            case 0: mv_xs<q4_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 1: mv_xs<q5_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 2: mv_xs<q6_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
        }
        return;
    }
    const dim3 block(32, WARPS_PER_BLOCK), grid((nrows + WARPS_PER_BLOCK*ROWS_PER_WARP - 1) / (WARPS_PER_BLOCK*ROWS_PER_WARP));
    switch (type_id) {
        case 0: mv<q4_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 1: mv<q5_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 2: mv<q6_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
    }
}

// MUL_MAT_ID: for token t < ntok and expert slot c < nchannels y_tc = W[ids_t[c] - ir.off] x_t(c % nx), with x_t = x + t*ts.x,
// y_t = y + t*ts.y, ids_t = ids + t*ts.ids; y_tc is zero if ids_t[c] < 0 or ids_t[c] - ir.off is not in [0, ir.n). Same requirements as
// launch(); x and y strides in floats (x strides multiples of 4), expert_stride in bytes. Returns false if not supported: Q6_K only with mvg or mv_ids_q6s, mv_ids is slower than MMVQ for it.
constexpr int MAX_TOKENS = 8;

template <int GS, bool MT>
static inline void launch_ids_impl(int type_id, const uint8_t * w, const float * x, float * y, const int32_t * ids, int nrows, int nb,
                                   int64_t row_stride, int64_t expert_stride, int nchannels, int nx, int64_t x_stride, int64_t y_stride,
                                   int ntok, const tok_strides & ts, const id_range & ir, cudaStream_t stream) {
    constexpr int rows_per_block = XS_WARPS_PER_BLOCK*(4/GS)*XS_ROWS_PER_WARP;
    const dim3 block(32, XS_WARPS_PER_BLOCK), grid((nrows + rows_per_block - 1) / rows_per_block, nchannels, ntok);
    const size_t xs_bytes = (size_t) nb*XSB*sizeof(float);
    switch (type_id) {
        case 0: mv_ids<q4_K, XS_ROWS_PER_WARP, GS, MT><<<grid, block, xs_bytes, stream>>>(w, x, y, ids, nrows, nb, row_stride, expert_stride, nx, x_stride, y_stride, ts, ir); break;
        case 1: mv_ids<q5_K, XS_ROWS_PER_WARP, GS, MT><<<grid, block, xs_bytes, stream>>>(w, x, y, ids, nrows, nb, row_stride, expert_stride, nx, x_stride, y_stride, ts, ir); break;
    }
}

template <bool MT>
static inline bool launch_ids_mt(int type_id, const uint8_t * w, const float * x, float * y, const int32_t * ids, int nrows, int nb,
                                 int64_t row_stride, int64_t expert_stride, int nchannels, int nx, int64_t x_stride, int64_t y_stride,
                                 int ntok, const tok_strides & ts, const id_range & ir, cudaStream_t stream) {
    if (mvg_ok(nb, w, row_stride) && expert_stride % 16 == 0) {
        const dim3 block(32, G_WARPS), grid((nrows + G_WARPS*4*G_RG - 1) / (G_WARPS*4*G_RG), nchannels, ntok);
        switch (type_id) {
            case 0: mvg_ids<q4_K, G_RG, 3, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, nb, row_stride, expert_stride, nx, x_stride, y_stride, ts, ir); break;
            case 1: mvg_ids<q5_K, G_RG, 3, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, nb, row_stride, expert_stride, nx, x_stride, y_stride, ts, ir); break;
            case 2: mvg_ids<q6_K, G_RG, 1, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, nb, row_stride, expert_stride, nx, x_stride, y_stride, ts, ir); break;
        }
        return true;
    }
    if (type_id == 2) {
        if ((nb != 1 && nb != 2 && nb != 4) || nrows % (G_CHUNK/nb) != 0 || row_stride != nb*q6_K::bytes ||
                (uintptr_t) w % 16 != 0 || expert_stride % 16 != 0) {
            return false;
        }
        const int rows_per_block = Q6S_WARPS*4*(G_CHUNK/nb);
        const dim3 block(32, Q6S_WARPS), grid((nrows + rows_per_block - 1) / rows_per_block, nchannels, ntok);
        switch (nb) {
            case 1: mv_ids_q6s<1, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, expert_stride, nx, x_stride, y_stride, ts, ir); break;
            case 2: mv_ids_q6s<2, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, expert_stride, nx, x_stride, y_stride, ts, ir); break;
            case 4: mv_ids_q6s<4, MT><<<grid, block, 0, stream>>>(w, x, y, ids, nrows, expert_stride, nx, x_stride, y_stride, ts, ir); break;
        }
        return true;
    }
    if ((size_t) nb*XSB*sizeof(float) > XS_MAX_BYTES) {
        return false;
    }
    if (nb >= 4) {
        launch_ids_impl<4, MT>(type_id, w, x, y, ids, nrows, nb, row_stride, expert_stride, nchannels, nx, x_stride, y_stride, ntok, ts, ir, stream);
    } else if (nb >= 2) {
        launch_ids_impl<2, MT>(type_id, w, x, y, ids, nrows, nb, row_stride, expert_stride, nchannels, nx, x_stride, y_stride, ntok, ts, ir, stream);
    } else {
        launch_ids_impl<1, MT>(type_id, w, x, y, ids, nrows, nb, row_stride, expert_stride, nchannels, nx, x_stride, y_stride, ntok, ts, ir, stream);
    }
    return true;
}

static inline bool launch_ids(int type_id, const void * W, const float * x, float * y, const int32_t * ids, int nrows, int ncols,
                              int64_t row_stride, int64_t expert_stride, int nchannels, int nx, int64_t x_stride, int64_t y_stride,
                              int ntok, const tok_strides & ts, const id_range & ir, cudaStream_t stream) {
    const int nb = ncols / QK;
    const uint8_t * w = (const uint8_t *) W;
    if (ntok > 1) {
        return ntok <= MAX_TOKENS &&
            launch_ids_mt<true>(type_id, w, x, y, ids, nrows, nb, row_stride, expert_stride, nchannels, nx, x_stride, y_stride, ntok, ts, ir, stream);
    }
    return launch_ids_mt<false>(type_id, w, x, y, ids, nrows, nb, row_stride, expert_stride, nchannels, nx, x_stride, y_stride, 1, ts, ir, stream);
}

// N vectors (2..MAX_N), x_j = x + j*x_stride, y_j = y + j*y_stride (in floats, x_stride a multiple of 4). Same
// requirements as launch(). Returns false if not supported (only mvg shapes).
constexpr int MAX_N = 4;

// mvgn: measured on M10 at m = 256..4096, k = 2048 and 14336
template <int N> constexpr int GN_XC = N <= 3 ? 8 : 4;
constexpr int GN_WARPS = 8, GN_MINB = 2;

template <int N>
static inline void launch_n_impl(int type_id, const uint8_t * w, const float * x, float * y, int nrows, int nb,
                                 int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const dim3 block(32, GN_WARPS), grid((nrows + GN_WARPS*4*G_RG - 1) / (GN_WARPS*4*G_RG));
    switch (type_id) {
        case 0: mvgn<q4_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 1: mvgn<q5_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 2: mvgn<q6_K, G_RG, N, GN_XC<N>, GN_MINB><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
    }
}

static inline bool launch_n(int type_id, int n, const void * W, const float * x, float * y, int nrows, int ncols,
                            int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    if (!mvg_ok(nb, W, row_stride)) {
        return false;
    }
    const uint8_t * w = (const uint8_t *) W;
    switch (n) {
        case 2: launch_n_impl<2>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 3: launch_n_impl<3>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 4: launch_n_impl<4>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        default: return false;
    }
    return true;
}

// Q8_0 (34-byte blocks: fp16 d, 32 int8): y = W x with fp32 x, so no quantization of x is needed.
// An int8 weight becomes a float by byte_perm of (q ^ 0x80) into the low byte of 2^23 and one subtraction.
constexpr int Q8_QK = 32, Q8_BYTES = 34;

static __device__ __forceinline__ float q8_dot4(uint32_t q, const float * x, float s) {
    const uint32_t u = q ^ 0x80808080u;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        s = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650 | k)) - 8388736.0f, x[k], s);
    }
    return s;
}

// mvq8: a block of NW warps does R rows (block index bx), 4 lanes per Q8_0 block (8 weights each), as MMVQ does for Q8_0.
// With GLU, Wg holds the gate rows and y = silu(Wg x) * (W x).
// N columns of x (xs floats apart) give N columns of y (ys floats apart), each bit-identical to N == 1.
template <int NW, int R, bool GLU, int N>
static __device__ __forceinline__ void mvq8_body(const uint8_t * __restrict__ W, const uint8_t * __restrict__ Wg, const float * __restrict__ x,
                                                 float * __restrict__ y, int nrows, int nb, int64_t row_stride, int64_t xs, int64_t ys, int bx) {
    constexpr int NS = GLU ? 2 : 1;
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int row0 = R*bx;
    const int p = tid % 4;
    // rows beyond nrows read row 0 of the block
    int64_t roff[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        roff[r] = row0 + r < nrows ? r*row_stride : 0;
    }
    const uint8_t * w0[NS] = { W + row0*row_stride + 2 + 8*p };
    if constexpr (GLU) {
        w0[1] = Wg + row0*row_stride + 2 + 8*p;
    }
    float acc[NS][R][N] = {{{0.f}}};
    for (int i = tid / 4; i < nb; i += NW*8) {
        float xv[N][8];
#pragma unroll
        for (int c = 0; c < N; c++) {
            const float4 * xp = (const float4 *) (x + c*xs + Q8_QK*i + 8*p);
            const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            xv[c][0] = x0.x; xv[c][1] = x0.y; xv[c][2] = x0.z; xv[c][3] = x0.w;
            xv[c][4] = x1.x; xv[c][5] = x1.y; xv[c][6] = x1.z; xv[c][7] = x1.w;
        }
#pragma unroll
        for (int m = 0; m < NS; m++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint16_t * q = (const uint16_t *) (w0[m] + roff[r] + Q8_BYTES*i);
                const uint32_t q0 = __ldg(q) | ((uint32_t) __ldg(q + 1) << 16);
                const uint32_t q1 = __ldg(q + 2) | ((uint32_t) __ldg(q + 3) << 16);
                const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) (w0[m] + roff[r] + Q8_BYTES*i - 2 - 8*p))));
#pragma unroll
                for (int c = 0; c < N; c++) {
                    acc[m][r][c] = fmaf(d, q8_dot4(q1, xv[c] + 4, q8_dot4(q0, xv[c], 0.f)), acc[m][r][c]);
                }
            }
        }
    }
    __shared__ float red[NW > 1 ? NW - 1 : 1][NS][R][N][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int m = 0; m < NS; m++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int c = 0; c < N; c++) {
                    red[threadIdx.y - 1][m][r][c][threadIdx.x] = acc[m][r][c];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < N; c++) {
#pragma unroll
            for (int m = 0; m < NS; m++) {
#pragma unroll
                for (int l = 0; l < NW - 1; l++) {
                    acc[m][r][c] += red[l][m][r][c][threadIdx.x];
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc[m][r][c] += __shfl_xor_sync(0xFFFFFFFFu, acc[m][r][c], o);
                }
            }
            if (threadIdx.x == 0 && row0 + r < nrows) {
                if constexpr (GLU) {
                    const float g = acc[1][r][c];
                    y[row0 + r + c*ys] = acc[0][r][c] * (g / (1.0f + expf(-g)));
                } else {
                    y[row0 + r + c*ys] = acc[0][r][c];
                }
            }
        }
    }
}

template <int NW, int R, int N>
static __global__ void __launch_bounds__(NW*32, 1) mvq8(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                        int nrows, int nb, int64_t row_stride, int64_t xs, int64_t ys) {
    mvq8_body<NW, R, false, N>(W, nullptr, x, y, nrows, nb, row_stride, xs, ys, blockIdx.x);
}

template <int NW, int R, int N>
static __global__ void __launch_bounds__(NW*32, 1) mvq8_glu(const uint8_t * __restrict__ W, const uint8_t * __restrict__ Wg,
                                                            const float * __restrict__ x, float * __restrict__ y, int nrows, int nb, int64_t row_stride,
                                                            int64_t xs, int64_t ys) {
    mvq8_body<NW, R, true, N>(W, Wg, x, y, nrows, nb, row_stride, xs, ys, blockIdx.x);
}

// float weights: WT 0 = F32 (4 per 16 bytes), 1 = F16, 2 = BF16 (8 per 16 bytes), converted to fp32 in registers
template <int WT> struct wf {
    static constexpr int E = WT == 0 ? 4 : 8;
    static __device__ __forceinline__ float h(uint32_t u, int k) {
        const uint32_t v = k ? u >> 16 : u & 0xFFFFu;
        return WT == 1 ? __half2float(__ushort_as_half((unsigned short) v)) : __uint_as_float(v << 16);
    }
    static __device__ __forceinline__ float dot(const uint4 w, const float * __restrict__ x, int i, float acc) {
        const float4 x0 = __ldg((const float4 *) x + (E/4)*i);
        if constexpr (WT == 0) {
            return fmaf(__uint_as_float(w.x), x0.x, fmaf(__uint_as_float(w.y), x0.y, fmaf(__uint_as_float(w.z), x0.z,
                        fmaf(__uint_as_float(w.w), x0.w, acc))));
        } else {
            const float4 x1 = __ldg((const float4 *) x + (E/4)*i + 1);
            acc = fmaf(h(w.x, 0), x0.x, acc); acc = fmaf(h(w.x, 1), x0.y, acc);
            acc = fmaf(h(w.y, 0), x0.z, acc); acc = fmaf(h(w.y, 1), x0.w, acc);
            acc = fmaf(h(w.z, 0), x1.x, acc); acc = fmaf(h(w.z, 1), x1.y, acc);
            acc = fmaf(h(w.w, 0), x1.z, acc); acc = fmaf(h(w.w, 1), x1.w, acc);
            return acc;
        }
    }
};

// float rows: a block of NW warps does R rows, a lane reads 16 bytes of a row per step (ncols a multiple of wf<WT>::E,
// 16-byte aligned rows)
template <int WT, int NW, int R, int N>
static __device__ __forceinline__ void mvf_body(const void * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int ncols, int64_t row_stride, int64_t xs, int64_t ys, int bx) {
    const int tid = 32*threadIdx.y + threadIdx.x;
    const int row0 = R*bx;
    const uint4 * wr[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        wr[r] = (const uint4 *) ((const uint8_t *) W + min(row0 + r, nrows - 1)*row_stride);
    }
    float acc[R][N] = {{0.f}};
    for (int i = tid; i < ncols/wf<WT>::E; i += NW*32) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 w = __ldg(wr[r] + i);
#pragma unroll
            for (int c = 0; c < N; c++) {
                acc[r][c] = wf<WT>::dot(w, x + c*xs, i, acc[r][c]);
            }
        }
    }
    __shared__ float red[NW > 1 ? NW - 1 : 1][R][N][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int c = 0; c < N; c++) {
                red[threadIdx.y - 1][r][c][threadIdx.x] = acc[r][c];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < N; c++) {
#pragma unroll
            for (int l = 0; l < NW - 1; l++) {
                acc[r][c] += red[l][r][c][threadIdx.x];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc[r][c] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][c], o);
            }
            if (threadIdx.x == 0 && row0 + r < nrows) y[row0 + r + c*ys] = acc[r][c];
        }
    }
}

template <int WT, int NW, int R, int N>
static __global__ void __launch_bounds__(NW*32, 1) mvf(const void * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                       int nrows, int ncols, int64_t row_stride, int64_t xs, int64_t ys) {
    mvf_body<WT, NW, R, N>(W, x, y, nrows, ncols, row_stride, xs, ys, blockIdx.x);
}

// up to Q8_MULTI Q8_0 or float matrices with the same x in one launch: blocks blk[j] .. blk[j + 1] - 1 of the grid do matrix j.
// wt[j]: -1 = Q8_0, else the float type of mvf_body
constexpr int Q8_MULTI = 4;
struct q8_multi {
    const uint8_t * W[Q8_MULTI];
    float * y[Q8_MULTI];
    int nrows[Q8_MULTI];
    int64_t row_stride[Q8_MULTI];
    int64_t ys[Q8_MULTI];
    int wt[Q8_MULTI];
    int blk[Q8_MULTI + 1];
};

template <int NW, int R, int N>
static __global__ void __launch_bounds__(NW*32, 1) mvq8_multi(const q8_multi m, const float * __restrict__ x, int ncols, int64_t xs) {
    int j = 0;
#pragma unroll
    for (int k = 1; k < Q8_MULTI; k++) {
        j += blockIdx.x >= m.blk[k];
    }
    if (m.wt[j] == 0) {
        mvf_body<0, NW, R, N>(m.W[j], x, m.y[j], m.nrows[j], ncols, m.row_stride[j], xs, m.ys[j], blockIdx.x - m.blk[j]);
    } else if (m.wt[j] == 1) {
        mvf_body<1, NW, R, N>(m.W[j], x, m.y[j], m.nrows[j], ncols, m.row_stride[j], xs, m.ys[j], blockIdx.x - m.blk[j]);
    } else if (m.wt[j] == 2) {
        mvf_body<2, NW, R, N>(m.W[j], x, m.y[j], m.nrows[j], ncols, m.row_stride[j], xs, m.ys[j], blockIdx.x - m.blk[j]);
    } else {
        mvq8_body<NW, R, false, N>(m.W[j], nullptr, x, m.y[j], m.nrows[j], ncols / Q8_QK, m.row_stride[j], xs, m.ys[j], blockIdx.x - m.blk[j]);
    }
}

// mvq8s: a block stages RT rows x C Q8_0 blocks in shared memory with 16-byte loads (the next tile is loaded while the
// current one is used), thread (c, g) does block c of rows R*g .. R*g + R-1. Needs nb % C == 0 and 16-byte aligned rows.
template <int RT, int C, int R, int N>
static __global__ void __launch_bounds__(C*RT/R) mvq8s(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                       int nrows, int nb, int64_t row_stride, int64_t xs, int64_t ys) {
    constexpr int NT = C*RT/R;
    constexpr int ROWB = C*Q8_BYTES;
    constexpr int NV = RT*ROWB/16;
    constexpr int PT = (NV + NT - 1)/NT;
    __shared__ __align__(16) uint8_t tile[RT*ROWB + 16];  // +16: the last block reads one word past its quants
    const int t = threadIdx.x;
    const int c = t % C, g = t / C;
    const int row0 = blockIdx.x*RT;
    uint4 pre[PT];
    const auto load = [&](int i0) {
#pragma unroll
        for (int j = 0; j < PT; j++) {
            const int idx = t + NT*j;
            if (NV % NT == 0 || idx < NV) {
                const int row = min(row0 + idx / (ROWB/16), nrows - 1);
                pre[j] = __ldg((const uint4 *) (W + row*row_stride + i0*Q8_BYTES) + idx % (ROWB/16));
            }
        }
    };
    float acc[R][N] = {{0.f}};
    load(0);
    for (int i0 = 0; i0 < nb; i0 += C) {
#pragma unroll
        for (int j = 0; j < PT; j++) {
            const int idx = t + NT*j;
            if (NV % NT == 0 || idx < NV) ((uint4 *) tile)[idx] = pre[j];
        }
        __syncthreads();
        if (i0 + C < nb) load(i0 + C);
        float xv[N][Q8_QK];
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float4 * xp = (const float4 *) (x + n*xs + (i0 + c)*Q8_QK);
#pragma unroll
            for (int k = 0; k < Q8_QK/4; k++) {
                const float4 v = __ldg(xp + k);
                xv[n][4*k] = v.x; xv[n][4*k + 1] = v.y; xv[n][4*k + 2] = v.z; xv[n][4*k + 3] = v.w;
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int a = (g*R + r)*ROWB + c*Q8_BYTES;  // even: the quants start 2 or 0 bytes past a 4-byte boundary
            const uint32_t d = ((const uint32_t *) tile)[a/4];
            const float dv = __half2float(__ushort_as_half((unsigned short) __byte_perm(d, 0, (a & 2) ? 0x4432 : 0x4410)));
            const uint32_t * q = (const uint32_t *) (tile + ((a + 2) & ~3));
            const uint32_t sel = (a & 2) ? 0x3210 : 0x5432;
            float s[N] = {0.f};
#pragma unroll
            for (int k = 0; k < Q8_QK/4; k++) {
                const uint32_t u = __byte_perm(q[k], q[k + 1], sel) ^ 0x80808080u;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float w = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650 | j)) - 8388736.0f;
#pragma unroll
                    for (int n = 0; n < N; n++) {
                        s[n] = fmaf(w, xv[n][4*k + j], s[n]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < N; n++) {
                acc[r][n] = fmaf(dv, s[n], acc[r][n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int row = row0 + g*R + r;
#pragma unroll
        for (int n = 0; n < N; n++) {
            float v = acc[r][n];
#pragma unroll
            for (int o = C/2; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, o, C);
            }
            if (c == 0 && row < nrows) y[row + n*ys] = v;
        }
    }
}

// mvq8 / mvq8s shapes measured on M10 at m = 64..62080, k = 512..14336; mvq8s is faster from about 8192 rows or 8192 columns
constexpr int Q8_NW = 2, Q8_R = 4;
constexpr int Q8S_RT = 32, Q8S_C = 8, Q8S_R = 4, Q8S_MIN_ROWS = 8192, Q8S_MIN_NB = 256;

// calls f with std::integral_constant<int, n> for n = 1 .. MAX_N columns
template <typename F>
static inline void dispatch_n(int n, F && f) {
    switch (n) {
        case 1:  f(std::integral_constant<int, 1>{}); break;
        case 2:  f(std::integral_constant<int, 2>{}); break;
        case 3:  f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, 4>{}); break;
    }
}

// n columns of x and y: floats from one column to the next
struct col_strides { int n; int64_t x, y; };

// Q8_0 x fp32: ncols a multiple of 32, x and its columns 16-byte aligned, rows 2-byte aligned, at most MAX_N columns
static inline void launch_q8_0(const void * W, const float * x, float * y, int nrows, int ncols, int64_t row_stride, col_strides cs,
                               cudaStream_t stream) {
    const int nb = ncols / Q8_QK;
    const uint8_t * w = (const uint8_t *) W;
    const bool staged = (nrows >= Q8S_MIN_ROWS || nb >= Q8S_MIN_NB) && nb % Q8S_C == 0 && (uintptr_t) W % 16 == 0 && row_stride % 16 == 0;
    // hyper-connection shapes: 8192 x 256 has too few blocks per row for two warps, 260 x 8192 too few rows for the tiles
    const bool narrow = nrows >= Q8S_MIN_ROWS && nb <= 8;
    const bool flat   = nrows <= 512 && nb >= Q8S_MIN_NB;
    dispatch_n(cs.n, [&](auto nc) {
        constexpr int N = decltype(nc)::value;
        if (narrow || flat) {
            mvq8<1, Q8_R, N><<<(nrows + Q8_R - 1) / Q8_R, dim3(32, 1), 0, stream>>>(w, x, y, nrows, nb, row_stride, cs.x, cs.y);
        } else if (staged) {
            mvq8s<Q8S_RT, Q8S_C, Q8S_R, N><<<(nrows + Q8S_RT - 1) / Q8S_RT, Q8S_C*Q8S_RT/Q8S_R, 0, stream>>>(w, x, y, nrows, nb, row_stride, cs.x, cs.y);
        } else {
            mvq8<Q8_NW, Q8_R, N><<<(nrows + Q8_R - 1) / Q8_R, dim3(32, Q8_NW), 0, stream>>>(w, x, y, nrows, nb, row_stride, cs.x, cs.y);
        }
    });
}

// shapes that launch_q8_0 does with mvq8
static inline bool q8_0_small(int nrows, int ncols) {
    return nrows < Q8S_MIN_ROWS && ncols / Q8_QK < Q8S_MIN_NB;
}

// y = silu(Wg x) * (W x), W and Wg of the same shape and row stride. Same requirements as launch_q8_0, only mvq8 shapes.
static inline void launch_q8_0_glu(const void * W, const void * Wg, const float * x, float * y, int nrows, int ncols, int64_t row_stride,
                                   col_strides cs, cudaStream_t stream) {
    dispatch_n(cs.n, [&](auto nc) {
        mvq8_glu<Q8_NW, Q8_R, decltype(nc)::value><<<(nrows + Q8_R - 1) / Q8_R, dim3(32, Q8_NW), 0, stream>>>(
            (const uint8_t *) W, (const uint8_t *) Wg, x, y, nrows, ncols / Q8_QK, row_stride, cs.x, cs.y);
    });
}

// y_j = W_j x for n <= Q8_MULTI matrices with ncols columns, Q8_0 or float (wt[j] as in q8_multi). The Q8_0 ones are bit-identical to
// launch_q8_0, only mvq8 shapes. nx columns of x, xs and ys[j] floats apart.
static inline void launch_q8_0_multi(int n, const void * const * W, const int * wt, float * const * y, const int * nrows,
                                     const int64_t * row_stride, const float * x, int ncols, int nx, int64_t xs, const int64_t * ys, cudaStream_t stream) {
    q8_multi m = {};
    m.blk[0] = 0;
    for (int j = 0; j < Q8_MULTI; j++) {
        if (j < n) {
            m.W[j] = (const uint8_t *) W[j];
            m.y[j] = y[j];
            m.nrows[j] = nrows[j];
            m.row_stride[j] = row_stride[j];
            m.ys[j] = ys[j];
            m.wt[j] = wt[j];
        }
        m.blk[j + 1] = m.blk[j] + (j < n ? (nrows[j] + Q8_R - 1) / Q8_R : 0);
    }
    dispatch_n(nx, [&](auto nc) {
        mvq8_multi<Q8_NW, Q8_R, decltype(nc)::value><<<m.blk[n], dim3(32, Q8_NW), 0, stream>>>(m, x, ncols, xs);
    });
}

// y = W x for float weights (wt: 0 = F32, 1 = F16, 2 = BF16): ncols a multiple of 8, W rows, x and its columns 16-byte aligned
static inline void launch_f(int wt, const void * W, const float * x, float * y, int nrows, int ncols, int64_t row_stride, col_strides cs,
                            cudaStream_t stream) {
    const dim3 grid((nrows + Q8_R - 1) / Q8_R), block(32, Q8_NW);
    dispatch_n(cs.n, [&](auto nc) {
        constexpr int N = decltype(nc)::value;
        switch (wt) {
            case 0: mvf<0, Q8_NW, Q8_R, N><<<grid, block, 0, stream>>>(W, x, y, nrows, ncols, row_stride, cs.x, cs.y); break;
            case 1: mvf<1, Q8_NW, Q8_R, N><<<grid, block, 0, stream>>>(W, x, y, nrows, ncols, row_stride, cs.x, cs.y); break;
            default: mvf<2, Q8_NW, Q8_R, N><<<grid, block, 0, stream>>>(W, x, y, nrows, ncols, row_stride, cs.x, cs.y); break;
        }
    });
}

}  // namespace mmv_nodp4a
