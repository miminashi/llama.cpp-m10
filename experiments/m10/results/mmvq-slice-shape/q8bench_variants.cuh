// variants for q8bench.cu
#include <string>
#include "mmv-nodp4a.cuh"

template <int NW, int RPB>
static void launch_ref(const void * w, const void * y, float * d, int m, int k, cudaStream_t st = 0) {
    mmvq_ref<NW, RPB><<<(m + RPB - 1)/RPB, dim3(32, NW), 0, st>>>(w, y, d, k, k/32, m);
}

// floor: read the weight bytes with 16-byte loads, no math
template <int NT>
static __global__ void readonly_k(const uint4 * __restrict__ w, size_t n16, float * d) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x*NT + threadIdx.x; i < n16; i += (size_t) gridDim.x*NT) {
        const uint4 v = __ldg(w + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) d[0] = acc;
}
static void launch_read(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    const size_t n16 = (size_t) m*(k/32)*34/16;
    readonly_k<128><<<std::min<size_t>(160, (n16 + 127)/128), 128, 0, st>>>((const uint4 *) w, n16, d);
}
static void launch_read2(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    const size_t n16 = (size_t) m*(k/32)*34/16;
    readonly_k<128><<<(n16 + 127)/128, 128, 0, st>>>((const uint4 *) w, n16, d);
}
static __global__ void empty_k(float * d) { if (threadIdx.x == 1000) d[0] = 0; }
static void launch_empty(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    empty_k<<<5, 32, 0, st>>>(d);
}

// same math as quantize_q8_1 in quantize.cu (one column)
static __global__ void quant_k(const float * __restrict__ x, block_q8_1 * __restrict__ y, int k) {
    const int i0 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= k) return;
    const float xi = x[i0];
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);
    y[i0/QK8_1].qs[i0%QK8_1] = q;
    if (i0 % QK8_1 > 0) return;
    y[i0/QK8_1].ds = make_half2(d, sum);
}
static float * g_x = nullptr;
static float * g_x0 = nullptr;
static bool g_fresh = false;
// producer of x before each product (as rms_norm in a model): x is rewritten, so it is not in L1 when read
static __global__ void copy_k(const float * a, float * b, int n) { const int i = blockIdx.x*blockDim.x + threadIdx.x; if (i < n) b[i] = a[i]; }
static block_q8_1 * g_y2 = nullptr;
static void launch_quant_ref(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    quant_k<<<(k + 255)/256, 256, 0, st>>>(g_x, g_y2, k);
    mmvq_ref<2, 4><<<(m + 3)/4, dim3(32, 2), 0, st>>>(w, g_y2, d, k, k/32, m);
}

// fp32 x: Q8_0 rows staged to shared memory with 16-byte loads, thread (cb, rg) does block cb of R rows
template <int RT, int C, int R>
static __global__ void __launch_bounds__(C*RT/R) q8f(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
        int nrows, int nb, int64_t row_stride) {
    constexpr int NT = C*RT/R;
    constexpr int ROWB = C*34;            // bytes of a row in the tile
    constexpr int NV = RT*ROWB/16;        // uint4 per tile
    constexpr int PT = (NV + NT - 1)/NT;  // uint4 per thread
    __shared__ __align__(16) uint8_t tile[RT*ROWB + 16];
    const int t = threadIdx.x;
    const int cb = t % C, rg = t / C;
    const int row0 = blockIdx.x*RT;
    uint4 pre[PT];
    auto load = [&](int c0) {
#pragma unroll
        for (int j = 0; j < PT; j++) {
            const int idx = t + NT*j;
            if (NV % NT == 0 || idx < NV) {
                const int r = idx / (ROWB/16), o = idx % (ROWB/16);
                const int row = min(row0 + r, nrows - 1);
                pre[j] = __ldg((const uint4 *) (W + row*row_stride + c0*34) + o);
            }
        }
    };
    float acc[R] = {0.f};
    load(0);
    for (int c0 = 0; c0 < nb; c0 += C) {
#pragma unroll
        for (int j = 0; j < PT; j++) {
            const int idx = t + NT*j;
            if (NV % NT == 0 || idx < NV) ((uint4 *) tile)[idx] = pre[j];
        }
        __syncthreads();
        if (c0 + C < nb) load(c0 + C);
        float xr[32];
        const float4 * xp = (const float4 *) (x + (c0 + cb)*32);
#pragma unroll
        for (int i = 0; i < 8; i++) { const float4 v = __ldg(xp + i); xr[4*i] = v.x; xr[4*i+1] = v.y; xr[4*i+2] = v.z; xr[4*i+3] = v.w; }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int a = (rg*R + r)*ROWB + cb*34;  // even
            const uint32_t * w32 = (const uint32_t *) (tile + (a & ~3));
            const uint32_t sel = (a & 2) ? 0x5432 : 0x3210;
            const uint32_t w0 = w32[0];
            const float d = __half2float(__ushort_as_half((unsigned short) __byte_perm(w0, 0, (a & 2) ? 0x4432 : 0x4410)));
            float s = 0.f;
            // quants start 2 bytes after a: words i of the quants = bytes a+2+4i
            const uint32_t sel2 = (a & 2) ? 0x3210 : 0x5432;
            const uint32_t * q32 = (const uint32_t *) (tile + ((a + 2) & ~3));
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t qw = (__byte_perm(q32[i], q32[i+1], sel2)) ^ 0x80808080u;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float f = __uint_as_float(__byte_perm(qw, 0x4B000000u, 0x7650 | k)) - 8388736.0f;
                    s = fmaf(f, xr[4*i + k], s);
                }
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = acc[r];
#pragma unroll
        for (int o = C/2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, C);
        const int row = row0 + rg*R + r;
        if (cb == 0 && row < nrows) y[row] = v;
    }
}
template <int RT, int C, int R>
static void launch_q8f(const void * w, const void * yq, float * d, int m, int k, cudaStream_t st) {
    q8f<RT, C, R><<<(m + RT - 1)/RT, C*RT/R, 0, st>>>((const uint8_t *) w, g_x, d, m, k/32, (int64_t) k/32*34);
}

// naive fp32 reference: one thread per row
static __global__ void q8_naive(const uint8_t * W, const float * x, float * y, int nrows, int nb, int64_t rs) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= nrows) return;
    double acc = 0;
    for (int b = 0; b < nb; b++) {
        const block_q8_0 * blk = (const block_q8_0 *) (W + row*rs) + b;
        const float d = __half2float(blk->d);
        for (int j = 0; j < 32; j++) acc += (double) d * blk->qs[j] * x[32*b + j];
    }
    y[row] = acc;
}
static void launch_naive(const void * w, const void * yq, float * d, int m, int k, cudaStream_t st) {
    q8_naive<<<(m + 127)/128, 128, 0, st>>>((const uint8_t *) w, g_x, d, m, k/32, (int64_t) k/32*34);
}

// q8_1 y like mmvq: VDR ints of a block per thread, weights by 32-bit loads + byte_perm (rows of an even number of blocks)
template <int NW, int RPB, int VDR, int U>
__launch_bounds__(NW*32, 1)
static __global__ void q8v(const void * vx, const void * vy, float * dst, int ncols_x, int stride_row_x, int nrows) {
    constexpr int warp_size = 32, TPB = 8/VDR;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    const int nb = ncols_x / 32;
    constexpr int blocks_per_iter = NW*warp_size/TPB;
    float tmp[RPB] = {0.0f};
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const block_q8_0 * x0 = (const block_q8_0 *) vx + row0*stride_row_x;
    const int kqs = VDR*(tid % TPB);
#pragma unroll U
    for (int kbx = tid / TPB; kbx < nb; kbx += blocks_per_iter) {
        int u[VDR];
#pragma unroll
        for (int i = 0; i < VDR; i++) u[i] = get_int_b4(y[kbx].qs, kqs + i);
        const float d8 = __low2float(y[kbx].ds);
        const uint32_t mis = (kbx & 1) ? 0 : 2;  // quants of even blocks start 2 bytes past a 4-byte boundary
        const uint32_t sel = mis ? 0x5432 : 0x3210;
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            const block_q8_0 * b = x0 + i*stride_row_x + kbx;
            const uint32_t * w = (const uint32_t *) ((const uint8_t *) b->qs + 4*kqs - mis);
            uint32_t wv[VDR + 1];
#pragma unroll
            for (int j = 0; j < VDR; j++) wv[j] = __ldg(w + j);
            wv[VDR] = mis ? __ldg(w + VDR) : 0;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < VDR; j++) sumi = ggml_cuda_dp4a((int) __byte_perm(wv[j], wv[j+1], sel), u[j], sumi);
            tmp[i] += __half2float(b->d)*d8 * ((float) sumi);
        }
    }
    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][RPB][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y-1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < NW-1; ++l) tmp[i] += tmp_shared[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if (threadIdx.x == i && row0 + i < nrows) dst[row0 + i] = tmp[i];
    }
}
template <int NW, int RPB, int VDR, int U>
static void launch_q8v(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    q8v<NW, RPB, VDR, U><<<(m + RPB - 1)/RPB, dim3(32, NW), 0, st>>>(w, y, d, k, k/32, m);
}
// ref with an unrolled K loop
template <int NW, int RPB, int U>
__launch_bounds__(NW*32, 1)
static __global__ void mmvq_refu(const void * vx, const void * vy, float * dst, int ncols_x, int stride_row_x, int nrows) {
    constexpr int qk = QK8_0, qi = QI8_0, vdr = VDR_Q8_0_Q8_1_MMVQ, warp_size = 32;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NW*warp_size / qi;
    float tmp[RPB] = {0.0f};
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0*stride_row_x;
#pragma unroll U
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            tmp[i] += vec_dot_q8_0_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
        }
    }
    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][RPB][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y-1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < NW-1; ++l) tmp[i] += tmp_shared[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if (threadIdx.x == i && row0 + i < nrows) dst[row0 + i] = tmp[i];
    }
}
template <int NW, int RPB, int U>
static void launch_refu(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    mmvq_refu<NW, RPB, U><<<(m + RPB - 1)/RPB, dim3(32, NW), 0, st>>>(w, y, d, k, k/32, m);
}

// fp32 x with the mmvq thread mapping: thread does VDR ints (4*VDR weights) of a block for RPB rows
template <int NW, int RPB, int VDR, bool W32>
__launch_bounds__(NW*32, 1)
static __global__ void q8x(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ dst, int nb, int64_t rs, int nrows) {
    constexpr int warp_size = 32, TPB = 8/VDR;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    constexpr int blocks_per_iter = NW*warp_size/TPB;
    float tmp[RPB] = {0.0f};
    const int kqs = VDR*(tid % TPB);
    const uint8_t * w0 = W + row0*rs;
    for (int kbx = tid / TPB; kbx < nb; kbx += blocks_per_iter) {
        float xr[4*VDR];
        const float4 * xp = (const float4 *) (x + 32*kbx + 4*kqs);
#pragma unroll
        for (int i = 0; i < VDR; i++) { const float4 v = __ldg(xp + i); xr[4*i] = v.x; xr[4*i+1] = v.y; xr[4*i+2] = v.z; xr[4*i+3] = v.w; }
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            const uint8_t * b = w0 + i*rs + 34*kbx;
            uint32_t q[VDR];
            if constexpr (W32) {
                const uint32_t mis = (kbx & 1) ? 0 : 2;
                const uint32_t * w = (const uint32_t *) (b + 2 + 4*kqs - mis);
                uint32_t wv[VDR + 1];
#pragma unroll
                for (int j = 0; j < VDR; j++) wv[j] = __ldg(w + j);
                wv[VDR] = mis ? __ldg(w + VDR) : 0;
#pragma unroll
                for (int j = 0; j < VDR; j++) q[j] = __byte_perm(wv[j], wv[j+1], mis ? 0x5432 : 0x3210);
            } else {
#pragma unroll
                for (int j = 0; j < VDR; j++) q[j] = get_int_b2(b + 2, kqs + j);
            }
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < VDR; j++) {
                const uint32_t u = q[j] ^ 0x80808080u;
#pragma unroll
                for (int k = 0; k < 4; k++) s = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650 | k)) - 8388736.0f, xr[4*j + k], s);
            }
            tmp[i] = fmaf(__half2float(*(const half *) b), s, tmp[i]);
        }
    }
    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][RPB][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y-1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < NW-1; ++l) tmp[i] += tmp_shared[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if (threadIdx.x == i && row0 + i < nrows) dst[row0 + i] = tmp[i];
    }
}
// q8x with all loads of P consecutive iterations issued first
template <int NW, int RPB, int P>
__launch_bounds__(NW*32, 1)
static __global__ void q8xp(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ dst, int nb, int64_t rs, int nrows) {
    constexpr int warp_size = 32, VDR = 2, TPB = 4;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    constexpr int blocks_per_iter = NW*warp_size/TPB;
    float tmp[RPB] = {0.0f};
    const int kqs = VDR*(tid % TPB);
    const uint8_t * w0 = W + row0*rs;
    for (int kb0 = tid / TPB; kb0 < nb; kb0 += P*blocks_per_iter) {
        float4 xr[P][2];
        uint32_t q[P][RPB][2];
        half dd[P][RPB];
#pragma unroll
        for (int p = 0; p < P; p++) {
            const int kbx = min(kb0 + p*blocks_per_iter, nb - 1);
            const float4 * xp = (const float4 *) (x + 32*kbx + 4*kqs);
            xr[p][0] = __ldg(xp); xr[p][1] = __ldg(xp + 1);
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                const uint8_t * b = w0 + i*rs + 34*kbx;
                q[p][i][0] = get_int_b2(b + 2, kqs);
                q[p][i][1] = get_int_b2(b + 2, kqs + 1);
                dd[p][i] = *(const half *) b;
            }
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
            if (kb0 + p*blocks_per_iter >= nb) break;
            const float xf[8] = {xr[p][0].x, xr[p][0].y, xr[p][0].z, xr[p][0].w, xr[p][1].x, xr[p][1].y, xr[p][1].z, xr[p][1].w};
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < VDR; j++) {
                    const uint32_t u = q[p][i][j] ^ 0x80808080u;
#pragma unroll
                    for (int k = 0; k < 4; k++) s = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650 | k)) - 8388736.0f, xf[4*j + k], s);
                }
                tmp[i] = fmaf(__half2float(dd[p][i]), s, tmp[i]);
            }
        }
    }
    __shared__ float tmp_shared[NW-1 > 0 ? NW-1 : 1][RPB][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y-1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < NW-1; ++l) tmp[i] += tmp_shared[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if (threadIdx.x == i && row0 + i < nrows) dst[row0 + i] = tmp[i];
    }
}
template <int NW, int RPB, int P>
static void launch_q8xp(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    q8xp<NW, RPB, P><<<(m + RPB - 1)/RPB, dim3(32, NW), 0, st>>>((const uint8_t *) w, g_x, d, k/32, (int64_t) k/32*34, m);
}
template <int NW, int RPB, int VDR, bool W32>
static void launch_q8x(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    q8x<NW, RPB, VDR, W32><<<(m + RPB - 1)/RPB, dim3(32, NW), 0, st>>>((const uint8_t *) w, g_x, d, k/32, (int64_t) k/32*34, m);
}

static void launch_port(const void * w, const void * y, float * d, int m, int k, cudaStream_t st) {
    mmv_nodp4a::launch_q8_0(w, g_x, d, m, k, (int64_t) k/32*34, st);
}

typedef void (*launch_t)(const void *, const void *, float *, int, int, cudaStream_t);
struct variant { const char * name; launch_t f; };

static std::vector<variant> & variants() {
    static std::vector<variant> v = {
        {"ref_2x4", launch_ref<2, 4>},
        {"empty", launch_empty}, {"port", launch_port}, {"quant+ref_2x4", launch_quant_ref}, {"read_160blk", launch_read}, {"read_full", launch_read2},
        {"q8x_2x4_v2", launch_q8x<2, 4, 2, false>}, {"q8x_2x4_v2_w32", launch_q8x<2, 4, 2, true>}, {"q8x_1x4_v2", launch_q8x<1, 4, 2, false>},
        {"q8x_4x4_v2", launch_q8x<4, 4, 2, false>}, {"q8x_2x8_v2", launch_q8x<2, 8, 2, false>}, {"q8x_2x2_v2", launch_q8x<2, 2, 2, false>},
        {"q8x_2x4_v4", launch_q8x<2, 4, 4, false>}, {"q8x_4x4_v4", launch_q8x<4, 4, 4, false>}, {"q8x_4x4_v4_w32", launch_q8x<4, 4, 4, true>},
        {"q8x_2x4_v1", launch_q8x<2, 4, 1, false>}, {"q8x_1x4_v1", launch_q8x<1, 4, 1, false>}, {"q8x_4x2_v1", launch_q8x<4, 2, 1, false>},
        {"q8f_32_8_4", launch_q8f<32, 8, 4>}, {"q8xp_2x4_p2", launch_q8xp<2, 4, 2>}, {"q8xp_2x4_p4", launch_q8xp<2, 4, 4>}, {"q8xp_1x4_p2", launch_q8xp<1, 4, 2>}, {"q8xp_2x2_p2", launch_q8xp<2, 2, 2>}, {"q8xp_4x4_p2", launch_q8xp<4, 4, 2>}, {"q8xp_2x8_p2", launch_q8xp<2, 8, 2>}, {"q8f_16_8_2", launch_q8f<16, 8, 2>}, {"q8f_32_16_4", launch_q8f<32, 16, 4>},
        {"ref_1x1", launch_ref<1, 1>}, {"ref_1x2", launch_ref<1, 2>}, {"ref_1x4", launch_ref<1, 4>}, {"ref_1x8", launch_ref<1, 8>},
        {"ref_2x1", launch_ref<2, 1>}, {"ref_2x2", launch_ref<2, 2>}, {"ref_2x8", launch_ref<2, 8>},
        {"ref_4x1", launch_ref<4, 1>}, {"ref_4x2", launch_ref<4, 2>}, {"ref_4x4", launch_ref<4, 4>}, {"ref_4x8", launch_ref<4, 8>},
        {"ref_8x1", launch_ref<8, 1>}, {"ref_8x2", launch_ref<8, 2>}, {"ref_8x4", launch_ref<8, 4>},
    };
    return v;
}

static void run_variant_check(const char * name, const void * w, const void * y, float * d, int m, int k) {
    if (std::string(name) == "quant+ref_2x4") return;
    for (auto & v : variants()) if (std::string(v.name) == name) v.f(w, y, d, m, k, 0);
}

template <typename R>
static void run_variants(int mode, const uint8_t * W, const void * Y, float * D, int m, int k, size_t sz, int nrot, int iters, R report) {
    (void) mode;
    for (auto & v : variants()) {
        if (mode == 1 && std::string(v.name).rfind("ref_", 0) == 0 && std::string(v.name) != "ref_2x4") continue;
        if (std::string(v.name).rfind("read_160", 0) == 0) continue;
        if (mode == 2) {
            static const char * keep[] = {"ref_2x4", "quant+ref_2x4", "read_full", "empty", "port", "q8x_2x4_v2", "q8x_2x8_v2", "q8f_32_8_4", "q8xp_2x4_p2", "q8xp_2x4_p4", "q8xp_1x4_p2", "q8xp_2x2_p2", "q8xp_4x4_p2", "q8xp_2x8_p2"};
            bool ok = false;
            for (const char * n : keep) ok |= std::string(v.name) == n;
            if (!ok) continue;
        }
        const double us = time_us([&](int i, cudaStream_t st) {
            if (g_fresh) copy_k<<<(k + 255)/256, 256, 0, st>>>(g_x0, g_x, k);
            v.f(W + (i % nrot)*sz, Y, D, m, k, st);
        }, iters);
        report(v.name, us);
    }
}
