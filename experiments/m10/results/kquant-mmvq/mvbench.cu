// Standalone timing of mmv-nodp4a kernels with random weights.
// nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/src/ggml-cuda mvbench.cu -o mvbench  (-DMVB_NO_MVG for kernels without mvg)
// usage: mvbench [iters] [1: sweep mv/mv_xs rows and warps, 2: sweep mvg] ; prints us and weight GB/s per case.
// The weights rotate over copies of > 16 MB so that they come from DRAM, not L2, as in a model.
#ifdef MMVH
#include MMVH
#else
#include "mmv-nodp4a.cuh"
#endif
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

static const int    BYTES[3] = {144, 176, 210};
static const double BPW[3]   = {4.5, 5.5, 6.5625};
static const char * NAME[3]  = {"q4_K", "q5_K", "q6_K"};

template <typename F>
static double time_us(F f, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 10; i++) f(i);
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        cudaEventRecord(e0);
        for (int i = 0; i < iters; i++) f(i);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, 1000.0 * ms / iters);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best;
}

// sweep rows per warp R (compile time) and warps per block (run time) of mv / mv_xs
template <typename T, int R>
static void sweep(int t, const uint8_t * W, const float * x, float * y, int m, int k, int iters, size_t wmax) {
    const int nb = k / 256;
    const int64_t rs = (int64_t) nb * T::bytes;
    const size_t sz = ((size_t) m * rs + 255) & ~(size_t) 255;
    const int nrot = (int) std::max<size_t>(1, std::min<size_t>(((size_t) 16 << 20) / sz + 1, wmax / sz));
    const size_t xs_bytes = (size_t) nb * mmv_nodp4a::XSB * sizeof(float);
    const bool xs = xs_bytes <= mmv_nodp4a::XS_MAX_BYTES;
    for (int wp : {1, 2, 4, 8}) {
        if (!xs && wp > 4) continue;
        const dim3 block(32, wp), grid((m + wp*R - 1) / (wp*R));
        const double us = time_us([&](int i) {
            if (xs) mmv_nodp4a::mv_xs<T, R><<<grid, block, xs_bytes>>>(W + (i % nrot) * sz, x, y, m, nb, rs);
            else    mmv_nodp4a::mv<T, R><<<grid, block>>>(W + (i % nrot) * sz, x, y, m, nb, rs);
        }, iters);
        printf("sweep %s m=%-5d k=%-6d R=%d WP=%d %9.2f us %6.1f GB/s\n", NAME[t], m, k, R, wp, us, (double) m * k * BPW[t] / 8 / us / 1000);
    }
}

#ifndef MVB_NO_MVG
template <typename T, int RG, int MINB = 1>
static void sweepg(int t, const uint8_t * W, const float * x, float * y, int m, int k, int iters, size_t wmax) {
    const int nb = k / 256;
    const int64_t rs = (int64_t) nb * T::bytes;
    const size_t sz = ((size_t) m * rs + 255) & ~(size_t) 255;
    const int nrot = (int) std::max<size_t>(1, std::min<size_t>(((size_t) 16 << 20) / sz + 1, wmax / sz));
    for (int wp : {1, 2, 4, 8}) {
        const dim3 block(32, wp), grid((m + wp*4*RG - 1) / (wp*4*RG));
        const double us = time_us([&](int i) {
            mmv_nodp4a::mvg<T, RG, MINB><<<grid, block>>>(W + (i % nrot) * sz, x, y, m, nb, rs);
        }, iters);
        printf("sweepg %s m=%-5d k=%-6d RG=%d/%d WP=%d %9.2f us %6.1f GB/s\n", NAME[t], m, k, RG, MINB, wp, us, (double) m * k * BPW[t] / 8 / us / 1000);
    }
}

#endif

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const bool do_sweep = argc > 2 && atoi(argv[2]) != 0;
    struct shape { int m, k; };
    const shape shapes[] = {{4096, 14336}, {256, 2048}, {512, 2048}, {1024, 2048}, {2048, 2048}, {4096, 2048}};
    const size_t wmax = (size_t) 256 * 2048 * 512 / 256 * 210 + ((size_t) 64 << 20);
    uint8_t * W; float * x; float * y; int32_t * ids;
    cudaMalloc(&W, wmax);
    cudaMalloc(&x, 14336 * sizeof(float) * 8);
    cudaMalloc(&y, 4096 * sizeof(float) * 8);
    cudaMalloc(&ids, 8 * sizeof(int32_t));
    {
        std::vector<uint8_t> h(wmax);
        for (size_t i = 0; i < wmax; i++) h[i] = rand() & 0x3B;  // keeps halves finite
        cudaMemcpy(W, h.data(), wmax, cudaMemcpyHostToDevice);
        std::vector<float> hx(14336 * 8);
        for (auto & v : hx) v = (rand() / (float) RAND_MAX) - 0.5f;
        cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
        int32_t hid[8] = {3, 17, 42, 99, 128, 200, 250, 7};
        cudaMemcpy(ids, hid, sizeof(hid), cudaMemcpyHostToDevice);
    }
#ifndef MVB_NO_MVG
    if (argc > 2 && atoi(argv[2]) == 2) {
        for (const shape & s : shapes) {
            sweepg<mmv_nodp4a::q4_K, 1>(0, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q4_K, 2>(0, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q4_K, 4>(0, W, x, y, s.m, s.k, iters, wmax);
            sweepg<mmv_nodp4a::q5_K, 1>(1, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q5_K, 2>(1, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q5_K, 4>(1, W, x, y, s.m, s.k, iters, wmax);
            sweepg<mmv_nodp4a::q6_K, 1>(2, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q6_K, 2>(2, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q6_K, 4>(2, W, x, y, s.m, s.k, iters, wmax);
            sweepg<mmv_nodp4a::q4_K, 2, 3>(0, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q5_K, 2, 3>(1, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q6_K, 2, 3>(2, W, x, y, s.m, s.k, iters, wmax);
            sweepg<mmv_nodp4a::q4_K, 4, 2>(0, W, x, y, s.m, s.k, iters, wmax); sweepg<mmv_nodp4a::q5_K, 4, 2>(1, W, x, y, s.m, s.k, iters, wmax);
        }
        return 0;
    }
#endif
    if (argc > 2 && atoi(argv[2]) == 3) {
        // dump y of a few shapes for comparison between builds
        const shape cs[] = {{64, 2048}, {4096, 2048}, {1, 2048}};
        for (int t = 0; t < 3; t++) {
            for (const shape & s : cs) {
                const int64_t rs = (int64_t) s.k / 256 * BYTES[t];
                mmv_nodp4a::launch(t, W, x, y, s.m, s.k, rs, 0);
                std::vector<float> hy(s.m);
                cudaMemcpy(hy.data(), y, s.m * sizeof(float), cudaMemcpyDeviceToHost);
                for (int i = 0; i < s.m; i++) printf("%s %d %d %d %.9g\n", NAME[t], s.m, s.k, i, hy[i]);
            }
        }
        return 0;
    }
    if (do_sweep) {
        for (const shape & s : shapes) {
            sweep<mmv_nodp4a::q4_K, 2>(0, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q4_K, 4>(0, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q4_K, 8>(0, W, x, y, s.m, s.k, iters, wmax);
            sweep<mmv_nodp4a::q5_K, 2>(1, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q5_K, 4>(1, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q5_K, 8>(1, W, x, y, s.m, s.k, iters, wmax);
            sweep<mmv_nodp4a::q6_K, 2>(2, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q6_K, 4>(2, W, x, y, s.m, s.k, iters, wmax); sweep<mmv_nodp4a::q6_K, 8>(2, W, x, y, s.m, s.k, iters, wmax);
        }
        return 0;
    }
    for (int t = 0; t < 3; t++) {
        for (const shape & s : shapes) {
            const int64_t rs = (int64_t) s.k / 256 * BYTES[t];
            // rotate over copies so that the weights do not stay in L2 (2 MB)
            const size_t sz = ((size_t) s.m * rs + 255) & ~(size_t) 255;
            const int nrot = (int) std::max<size_t>(1, ((size_t) 16 << 20) / sz + 1);
            const double us = time_us([&](int i) { mmv_nodp4a::launch(t, W + (i % nrot) * sz, x, y, s.m, s.k, rs, 0); }, iters);
            printf("%s m=%-5d k=%-6d %9.2f us %6.1f GB/s\n", NAME[t], s.m, s.k, us, (double) s.m * s.k * BPW[t] / 8 / us / 1000);
        }
        // experts: 256 experts, 8 used, one token
        const shape es[] = {{512, 2048}, {2048, 512}};
        for (const shape & s : es) {
            const int64_t rs = (int64_t) s.k / 256 * BYTES[t];
            const int64_t est = rs * s.m;
            bool ok = true;
            const double us = time_us([&](int) { ok = mmv_nodp4a::launch_ids(t, W, x, y, ids, s.m, s.k, rs, est, 8, 1, 0, s.m, 0); }, iters);
            printf("ID %s m=%-5d k=%-6d %9.2f us %6.1f GB/s%s\n", NAME[t], s.m, s.k, us, 8.0 * s.m * s.k * BPW[t] / 8 / us / 1000, ok ? "" : " (not supported)");
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) printf("error: %s\n", cudaGetErrorString(err));
    return 0;
}
