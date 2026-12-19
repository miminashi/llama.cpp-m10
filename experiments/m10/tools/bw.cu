#include <cstdio>
#include <cuda_runtime.h>
// read-only bandwidth: each thread sums uint4 loads, grid-stride
__global__ void rd(const uint4 * __restrict__ p, size_t n, unsigned * out) {
    unsigned s = 0;
    for (size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x*blockDim.x) {
        uint4 v = __ldg(p + i); s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345678) out[0] = s;
}
int main() {
    const size_t bytes = 512ull << 20, n = bytes / 16;
    uint4 * p; unsigned * o; cudaMalloc(&p, bytes); cudaMalloc(&o, 4); cudaMemset(p, 1, bytes);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int blocks_list[] = {5, 10, 20, 40, 80, 160, 640}; int threads_list[] = {128, 256, 512, 1024};
    for (int t : threads_list) for (int bl : blocks_list) {
        rd<<<bl, t>>>(p, n, o); cudaEventRecord(a);
        for (int r = 0; r < 5; r++) rd<<<bl, t>>>(p, n, o);
        cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
        printf("threads %4d blocks %4d: %.1f GB/s\n", t, bl, 5.0*bytes/(ms*1e6));
    }
    cudaMemcpy(p, p + n/2, bytes/2, cudaMemcpyDeviceToDevice); cudaEventRecord(a);
    for (int r = 0; r < 5; r++) cudaMemcpy(p, p + n/2, bytes/2, cudaMemcpyDeviceToDevice);
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
    printf("memcpy d2d (read+write): %.1f GB/s total traffic\n", 5.0*bytes/(ms*1e6));
}
