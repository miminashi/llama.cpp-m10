// Q8_0 x fp32 kernels at the hyper-connection shapes. usage: hcbench ; one line per kernel shape: time per product in a CUDA graph
// nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cuda hcbench.cu -o hcbench
#include "common.cuh"
#include "mmv-nodp4a.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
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
template <int N> static void all(int m, int k) {
    small<2, 4, N>(m, k, true); small<1, 4, N>(m, k); small<4, 4, N>(m, k); small<8, 4, N>(m, k); small<2, 2, N>(m, k); small<4, 2, N>(m, k); small<8, 2, N>(m, k); small<8, 1, N>(m, k);
    staged<32, 8, 4, N>(m, k); staged<16, 8, 4, N>(m, k); staged<16, 8, 2, N>(m, k); staged<16, 8, 1, N>(m, k); staged<8, 8, 2, N>(m, k); staged<8, 8, 1, N>(m, k);
    staged<32, 8, 2, N>(m, k); staged<16, 16, 4, N>(m, k); staged<16, 16, 2, N>(m, k); staged<8, 16, 2, N>(m, k); staged<8, 16, 1, N>(m, k); staged<8, 32, 2, N>(m, k); staged<4, 32, 1, N>(m, k);
}
int main() {
    const size_t wn = (size_t) ROT*2400000; std::vector<uint8_t> h(wn);
    // every block has a scale in [2^-8, 2^-7): d is at the same offset in all rows (row strides are multiples of 34)
    for (size_t i = 0; i < wn; i++) h[i] = rand();
    std::vector<float> x(8192*3); for (auto & v : x) v = rand()/(float) RAND_MAX - 0.5f;
    cudaMalloc(&W, wn); cudaMalloc(&X, x.size()*4); cudaMalloc(&Y, 8192*3*4);
    cudaMemcpy(X, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    for (auto s : {std::pair{260, 8192}, std::pair{8192, 256}}) {
        const size_t sz = ((size_t) s.first*s.second/32*34 + 255) & ~(size_t) 255;
        for (int r = 0; r < ROT; r++) for (size_t i = 0; i + 34 <= sz; i += 34) h[r*sz + i + 1] = 0x1c;
        cudaMemcpy(W, h.data(), wn, cudaMemcpyHostToDevice);
        all<1>(s.first, s.second); all<3>(s.first, s.second);
    }
    printf("err %s\n", cudaGetErrorString(cudaGetLastError()));
}
