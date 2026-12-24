// Standalone timing of Q8_0 x Q8_1 mat-vec variants (n = 1) at slice shapes, weights rotate over > 16 MB copies.
// nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cuda q8bench.cu -o q8bench
#include "common.cuh"
#include "vecdotq.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>

// copy of mul_mat_vec_q (Q8_0, 1 column, no fusion) with NW warps x RPB rows per block
template <int NW, int RPB>
__launch_bounds__(NW*32, 1)
static __global__ void mmvq_ref(const void * vx, const void * vy, float * dst, int ncols_x, int stride_row_x, int nrows) {
    constexpr int qk = QK8_0, qi = QI8_0, vdr = VDR_Q8_0_Q8_1_MMVQ, warp_size = 32;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NW*warp_size / qi;
    float tmp[RPB] = {0.0f};
    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0*stride_row_x;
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

template <typename F>
static double time_us(F f, int iters);
#include "q8bench_variants.cuh"

static bool g_use_graph = false;

// mean time per call of f(i) when n calls are replayed from one CUDA graph (as llama.cpp does in decode)
template <typename F>
static double time_graph_us(F f, int n) {
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
    for (int i = 0; i < n; i++) f(i, st);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 3; i++) cudaGraphLaunch(ge, st);
    double best = 1e30;
    for (int rep = 0; rep < 7; rep++) {
        cudaEventRecord(e0, st);
        cudaGraphLaunch(ge, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, 1000.0 * ms / n);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    return best;
}

template <typename F>
static double time_us(F f, int iters) {
    if (g_use_graph) {
        return time_graph_us(f, iters);
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 10; i++) f(i, 0);
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        cudaEventRecord(e0);
        for (int i = 0; i < iters; i++) f(i, 0);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, 1000.0 * ms / iters);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const int mode  = argc > 2 ? atoi(argv[2]) : 0;
    g_use_graph = argc > 3 && atoi(argv[3]) != 0;
    const size_t wmax = (size_t) 1 << 30;
    uint8_t * W; cudaMalloc(&W, wmax);
    {
        std::vector<uint8_t> h(wmax);
        srand(1);
        for (size_t i = 0; i < wmax; i++) h[i] = rand();
        // valid fp16 scales: every 34-byte block gets d in [2^-8, 2^-7)
        for (size_t i = 0; i + 34 <= wmax; i += 34) { h[i] = rand(); h[i+1] = 0x1c; }
        cudaMemcpy(W, h.data(), wmax, cudaMemcpyHostToDevice);
    }
    const int kmax = 16384;
    std::vector<block_q8_1> hy(kmax/32);
    for (auto & b : hy) { b.ds = make_half2(__float2half(0.01f), __float2half(0.0f)); for (int j = 0; j < 32; j++) b.qs[j] = rand(); }
    block_q8_1 * Y; cudaMalloc(&Y, hy.size()*sizeof(block_q8_1));
    cudaMemcpy(Y, hy.data(), hy.size()*sizeof(block_q8_1), cudaMemcpyHostToDevice);
    {
        std::vector<float> hx(kmax);
        for (auto & v : hx) v = (rand() / (float) RAND_MAX - 0.5f);
        cudaMalloc(&g_x, kmax*sizeof(float));
        cudaMemcpy(g_x, hx.data(), kmax*sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&g_x0, kmax*sizeof(float));
        cudaMemcpy(g_x0, hx.data(), kmax*sizeof(float), cudaMemcpyHostToDevice);
        g_fresh = getenv("Q8B_FRESH") != nullptr;
        cudaMalloc(&g_y2, kmax/32*sizeof(block_q8_1));
    }
    float * D;  cudaMalloc(&D,  70000*sizeof(float));
    float * D0; cudaMalloc(&D0, 70000*sizeof(float));

    struct shape { int m, k; };
    std::vector<shape> shapes = {{64, 2048}, {256, 2048}, {512, 2048}, {1024, 2048}, {2048, 512}, {2048, 2048}, {4096, 2048}, {31040, 2048}, {8192, 2048}, {16384, 2048}, {62080, 2048}, {2048, 4096}, {4096, 14336}, {14336, 4096}, {1024, 512}};
    for (auto s : shapes) {
        const int nb = s.k / 32;
        const size_t sz = ((size_t) s.m * nb * 34 + 255) & ~(size_t) 255;
        const int nrot = (int) std::max<size_t>(1, std::min<size_t>(((size_t) 32 << 20) / sz + 1, wmax / sz));
        const double gb = (double) s.m * nb * 34;
        auto ref = [&](uint8_t * w, float * d) {
            mmvq_ref<2, 4><<<(s.m + 3)/4, dim3(32, 2)>>>(w, Y, d, s.k, nb, s.m);
        };
        ref(W, D0);
        std::vector<float> h0r(s.m), h1(s.m);
        cudaMemcpy(h0r.data(), D0, s.m*sizeof(float), cudaMemcpyDeviceToHost);
        std::vector<float> h0f(s.m);
        launch_naive(W, Y, D0, s.m, s.k, 0);
        cudaMemcpy(h0f.data(), D0, s.m*sizeof(float), cudaMemcpyDeviceToHost);
        auto report = [&](const char * name, double us) {
            const std::vector<float> & h0 = std::string(name).rfind("q8f", 0) == 0 || std::string(name).rfind("q8x", 0) == 0 || std::string(name) == "port" ? h0f : h0r;
            cudaMemset(D, 0, s.m*sizeof(float));
            cudaDeviceSynchronize();
            run_variant_check(name, W, Y, D, s.m, s.k);
            cudaMemcpy(h1.data(), D, s.m*sizeof(float), cudaMemcpyDeviceToHost);
            int nexact = 0; double maxrel = 0;
            for (int i = 0; i < s.m; i++) { nexact += h0[i] == h1[i]; maxrel = std::max(maxrel, (double) fabsf(h0[i]-h1[i]) / (fabsf(h0[i]) + 1e-3)); }
            printf("m=%-5d k=%-5d %-24s %8.2f us %6.1f GB/s exact %d/%d maxrel %.1e\n", s.m, s.k, name, us, gb/us/1000, nexact, s.m, maxrel);
        };
        run_variants(mode, W, Y, D, s.m, s.k, sz, nrot, iters, report);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); return 1; }
    }
    return 0;
}
