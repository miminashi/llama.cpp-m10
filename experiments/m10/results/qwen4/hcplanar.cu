// Q8_0 x fp32 kernels, blocks as stored and in the planar layout, at the hyper-connection shapes. usage: hcplanar ; one line per kernel shape: time per product in a CUDA graph
// nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cuda hcbench.cu -o hcplanar
#include "common.cuh"
#include "mmv-nodp4a.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace mmv_nodp4a;
constexpr int ROT = 16, CALLS = 160;
static uint8_t * W; static float * X, * Y;
static std::vector<float> ref;
template <typename F> static double run(F f) {
    cudaStream_t st; cudaStreamCreate(&st);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
    for (int i = 0; i < CALLS; i++) f(i % ROT, st);
    cudaStreamEndCapture(st, &g); cudaGraphInstantiate(&ge, g, 0);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<double> v;
    for (int r = 0; r < 12; r++) {
        cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); if (r > 1) v.push_back(1000.0*ms/CALLS);
    }
    std::sort(v.begin(), v.end()); cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    return v[v.size()/2];
}
static void report(const char * name, int m, int k, int n, double us, bool set_ref) {
    std::vector<float> y(m*n); cudaMemcpy(y.data(), Y, y.size()*4, cudaMemcpyDeviceToHost);
    if (set_ref) ref = y;
    double num = 0, den = 0; for (size_t i = 0; i < y.size(); i++) { num += pow(y[i] - ref[i], 2); den += pow(ref[i], 2); }
    printf("m=%d k=%d n=%d %-16s %7.1f us %5.1f GB/s nmse %.1e\n", m, k, n, name, us, (double) m*k/32*34/us/1000, num/den);
}
// planar: every 8 Q8_0 blocks (272 bytes) hold 8 scales, then the 256 quants, so all loads are 16-byte aligned
// S row sets of R rows per warp: S = 1 a step is 16 blocks of a row, S = 2 it is 8 blocks
template <int NW, int R, int S, int N>
static __global__ void __launch_bounds__(NW*32) mvp(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                    int nrows, int ng, int64_t rs, int64_t xs, int64_t ys) {
    const int l = threadIdx.x, w = threadIdx.x/32, p = l % 16;
    const int row0 = S == 2 ? (blockIdx.x*NW*2 + l/16)*R : blockIdx.x*R;
    const int g0 = S == 2 ? 0 : l/16, step = S == 2 ? 1 : 2*NW;
    const uint8_t * wr[R];
#pragma unroll
    for (int r = 0; r < R; r++) wr[r] = W + min(row0 + r, nrows - 1)*rs;
    float acc[R][N] = {{0.f}};
    for (int g = g0; g < ng; g += step) {
        float xv[N][16];
#pragma unroll
        for (int c = 0; c < N; c++) {
            const float4 * xp = (const float4 *) (x + c*xs + 256*g + 16*p);
#pragma unroll
            for (int k = 0; k < 4; k++) { const float4 v = __ldg(xp + k); xv[c][4*k] = v.x; xv[c][4*k+1] = v.y; xv[c][4*k+2] = v.z; xv[c][4*k+3] = v.w; }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t * b = wr[r] + 272*g;
            const uint4 q = __ldg((const uint4 *) (b + 16) + p);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *) b + p/2)));
#pragma unroll
            for (int c = 0; c < N; c++) {
                acc[r][c] = fmaf(d, q8_dot4(q.w, xv[c] + 12, q8_dot4(q.z, xv[c] + 8, q8_dot4(q.y, xv[c] + 4, q8_dot4(q.x, xv[c], 0.f)))), acc[r][c]);
            }
        }
    }
    __shared__ float red[NW > 1 ? NW - 1 : 1][R][N][32];
    if (S == 1 && NW > 1) {
        if (w > 0) {
#pragma unroll
            for (int r = 0; r < R; r++) for (int c = 0; c < N; c++) red[w - 1][r][c][l % 32] = acc[r][c];
        }
        __syncthreads();
        if (w > 0) return;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < N; c++) {
            if (S == 1) {
#pragma unroll
                for (int j = 0; j < NW - 1; j++) acc[r][c] += red[j][r][c][l];
            }
#pragma unroll
            for (int o = S == 2 ? 8 : 16; o > 0; o >>= 1) acc[r][c] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][c], o);
            if (p == 0 && (S == 2 || l == 0) && row0 + r < nrows) y[row0 + r + c*ys] = acc[r][c];
        }
    }
}
static uint8_t * P;
template <int NW, int R, int N> static void small(int m, int k, bool r = false) {
    const int64_t rs = (int64_t) k/32*34, sz = (m*rs + 255) & ~255LL;
    double us = run([&](int i, cudaStream_t st) { mvq8<NW, R, N><<<(m + R - 1)/R, dim3(32, NW), 0, st>>>(W + i*sz, X, Y, m, k/32, rs, k, m); });
    char s[64]; snprintf(s, 64, "mvq8<%d,%d>", NW, R); report(s, m, k, N, us, r);
}
template <int RT, int C, int R, int N> static void staged(int m, int k) {
    const int64_t rs = (int64_t) k/32*34, sz = (m*rs + 255) & ~255LL;
    double us = run([&](int i, cudaStream_t st) { mvq8s<RT, C, R, N><<<(m + RT - 1)/RT, C*RT/R, 0, st>>>(W + i*sz, X, Y, m, k/32, rs, k, m); });
    char s[64]; snprintf(s, 64, "mvq8s<%d,%d,%d>", RT, C, R); report(s, m, k, N, us, false);
}
template <int NW, int R, int S, int N> static void planar(int m, int k) {
    const int64_t rs = (int64_t) k/32*34, sz = (m*rs + 255) & ~255LL; const int RB = S == 2 ? 2*NW*R : R;
    double us = run([&](int i, cudaStream_t st) { mvp<NW, R, S, N><<<(m + RB - 1)/RB, NW*32, 0, st>>>(P + i*sz, X, Y, m, k/256, rs, k, m); });
    char s[64]; snprintf(s, 64, "planar<%d,%d,%d>", NW, R, S); report(s, m, k, N, us, false);
}
template <int N> static void all(int m, int k) {
    small<1, 4, N>(m, k, true); small<2, 4, N>(m, k);
    if (k == 256) { planar<1, 4, 2, N>(m, k); planar<1, 8, 2, N>(m, k); planar<2, 4, 2, N>(m, k); planar<2, 8, 2, N>(m, k); planar<4, 4, 2, N>(m, k); planar<4, 8, 2, N>(m, k); planar<1, 16, 2, N>(m, k); }
    planar<1, 4, 1, N>(m, k); planar<1, 8, 1, N>(m, k); planar<2, 4, 1, N>(m, k); planar<2, 8, 1, N>(m, k); planar<4, 4, 1, N>(m, k); planar<4, 8, 1, N>(m, k); planar<8, 4, 1, N>(m, k); planar<8, 8, 1, N>(m, k); planar<8, 2, 1, N>(m, k);
}
int main() {
    const size_t wn = (size_t) ROT*2400000; std::vector<uint8_t> h(wn);
    // every block has a scale in [2^-8, 2^-7): d is at the same offset in all rows (row strides are multiples of 34)
    for (size_t i = 0; i < wn; i++) h[i] = rand();
    std::vector<float> x(8192*3); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f;
    cudaMalloc(&W, wn); cudaMalloc(&P, wn); cudaMalloc(&X, x.size()*4); cudaMalloc(&Y, 8192*3*4);
    cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    for (auto s : {std::pair{260, 8192}, std::pair{8192, 256}, std::pair{1024, 2048}}) {
        const size_t sz = ((size_t) s.first*s.second/32*34 + 255) & ~(size_t) 255;
        for (int r = 0; r < ROT; r++) for (size_t i = 0; i + 34 <= sz; i += 34) h[r*sz + i + 1] = 0x1c;
        cudaMemcpy(W, h.data(), wn, cudaMemcpyHostToDevice);
        std::vector<uint8_t> hp(wn);
        for (int r = 0; r < ROT; r++) for (size_t i = 0; i + 272 <= sz; i += 272) for (int b = 0; b < 8; b++) {
            const uint8_t * s0 = &h[r*sz + i + 34*b]; uint8_t * d0 = &hp[r*sz + i];
            memcpy(d0 + 2*b, s0, 2); memcpy(d0 + 16 + 32*b, s0 + 2, 32);
        }
        cudaMemcpy(P, hp.data(), wn, cudaMemcpyHostToDevice);
        all<1>(s.first, s.second); all<3>(s.first, s.second);
    }
    printf("err %s\n", cudaGetErrorString(cudaGetLastError()));
}
