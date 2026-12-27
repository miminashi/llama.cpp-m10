// microbench: flat allreduce (every GPU reads all parts) vs two-phase flat (each GPU sums one segment, all read the sums)
// usage: rs_ar [iters] ; prints us per allreduce, checks that all GPUs have the expected sum
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
static const int MAXE = 65536, MAXB = 16, S = 16;

static __device__ void wait_all(int * f, int n, int token) {
    if (threadIdx.x < n) {
        int k = 0;
        while (*(volatile int *) (f + threadIdx.x*S) != token) { if (++k > (1 << 22)) { break; } }
    }
}

static __global__ void old_k(float * data, float * host, int * flags, int n, int rank, int count, int token) {
    const int par = token & 1, chunk = (count + gridDim.x - 1)/gridDim.x, i0 = blockIdx.x*chunk, i1 = min(count, i0 + chunk);
    volatile float * slots = host + (size_t) par*n*MAXE;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) { slots[(size_t) rank*MAXE + i] = data[i]; }
    __threadfence_system(); __syncthreads();
    int * f = flags + (par*MAXB + blockIdx.x)*n*S;
    if (threadIdx.x == 0) { *(volatile int *) (f + rank*S) = token; __threadfence_system(); }
    wait_all(f, n, token);
    __syncthreads(); __threadfence_system();
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float s = 0; for (int g = 0; g < n; ++g) { s += slots[(size_t) g*MAXE + i]; } data[i] = s;
    }
}

static __device__ __forceinline__ float4 rd(const float4 * p) { // volatile read, not cached
    float4 v; asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ void wr(float4 * p, float4 v) {
    asm volatile("st.volatile.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

static __global__ void rs_k(float4 * data, float4 * host, float4 * host_sum, int * flags, int n, int rank, int count4, int token) {
    extern __shared__ float4 sh[];
    const int D = blockDim.x, tid = threadIdx.x, par = token & 1;
    const int chunk = ((count4 + gridDim.x - 1)/gridDim.x + 7) & ~7, i0 = min(count4, (int) blockIdx.x*chunk), i1 = min(count4, i0 + chunk);
    const int seg = ((i1 - i0 + n - 1)/n + 7) & ~7; // whole 128 byte lines
    const int s0 = min(i1, i0 + rank*seg), ns = min(i1, s0 + seg) - s0;
    float4 * slots = host + (size_t) par*n*MAXE/4;
    float4 * sum = host_sum + (size_t) par*MAXE/4;
    for (int i = i0 + tid; i < i1; i += D) { wr(slots + (size_t) rank*MAXE/4 + i, data[i]); }
    __threadfence_system(); __syncthreads();
    int * f = flags + (par*MAXB + blockIdx.x)*n*S;
    int * f2 = f + 2*MAXB*n*S;
    if (tid == 0) { *(volatile int *) (f + rank*S) = token; __threadfence_system(); }
    wait_all(f, n, token);
    __syncthreads(); __threadfence_system();
    for (int i = tid; i < ns*n; i += D) { sh[i] = rd(slots + (size_t) (i/ns)*MAXE/4 + s0 + i%ns); }
    __syncthreads();
    for (int i = tid; i < ns; i += D) {
        float4 s = sh[i];
        for (int g = 1; g < n; ++g) { const float4 v = sh[g*ns + i]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
        wr(sum + s0 + i, s);
    }
    __threadfence_system(); __syncthreads();
    if (tid == 0) { *(volatile int *) (f2 + rank*S) = token; __threadfence_system(); }
    wait_all(f2, n, token);
    __syncthreads(); __threadfence_system();
    for (int i = i0 + tid; i < i1; i += D) { data[i] = rd(sum + i); }
}

static __global__ void fill_k(float * d, int rank, int count, int it) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += blockDim.x*gridDim.x) { d[i] = (float) ((i*7 + rank*13 + it) & 1023); }
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 1000;
    int n; CK(cudaGetDeviceCount(&n));
    float * host, * hsum; int * flags;
    const size_t fb = (size_t) 4*MAXB*n*S*sizeof(int);
    CK(cudaHostAlloc(&host, (size_t) 2*n*MAXE*4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&hsum, (size_t) 2*MAXE*4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&flags, fb, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(flags, 0, fb);
    std::vector<float *> d(n); std::vector<cudaStream_t> st(n);
    for (int g = 0; g < n; ++g) { CK(cudaSetDevice(g)); CK(cudaMalloc(&d[g], MAXE*4)); CK(cudaStreamCreateWithFlags(&st[g], cudaStreamNonBlocking)); }
    int token = 0;
    struct cfg { int rs, nb, D; };
    const cfg cfgs[] = {{0,1,256},{0,4,256},{1,1,256},{1,2,256},{1,4,256},{1,8,256},{1,4,128},{1,8,128},{1,16,128}};
    printf("%8s", "floats"); for (auto & c : cfgs) { printf(" %s_b%d_t%d", c.rs ? "rs" : "flat", c.nb, c.D); } printf("\n");
    for (int count : {2048, 4096, 6144, 8192, 16384, 32768, 65536}) {
        printf("%8d", count);
        for (auto & c : cfgs) {
            const size_t shm = c.rs ? (size_t) ((count/4/c.nb + 7 + n*8 + 8) + n*8)*16 : 0;
            if (shm > 40000) { printf(" %11s", "-"); continue; }
            auto run = [&](int it) {
                for (int i = 0; i < it; ++i) {
                    ++token;
                    for (int g = 0; g < n; ++g) {
                        cudaSetDevice(g);
                        if (c.rs) { rs_k<<<c.nb, c.D, shm, st[g]>>>((float4 *) d[g], (float4 *) host, (float4 *) hsum, flags, n, g, count/4, token); }
                        else      { old_k<<<c.nb, c.D, 0, st[g]>>>(d[g], host, flags, n, g, count, token); }
                    }
                    CK(cudaGetLastError());
                }
                for (int g = 0; g < n; ++g) { CK(cudaStreamSynchronize(st[g])); }
            };
            bool ok = true;
            for (int t = 0; t < 3; ++t) {
                for (int g = 0; g < n; ++g) { cudaSetDevice(g); fill_k<<<64, 128, 0, st[g]>>>(d[g], g, count, t*31); }
                run(1);
                std::vector<float> h(count);
                for (int g = 0; g < n; ++g) {
                    cudaSetDevice(g); CK(cudaMemcpy(h.data(), d[g], count*4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < count; ++i) { float e = 0; for (int r = 0; r < n; ++r) { e += (float) ((i*7 + r*13 + t*31) & 1023); } ok &= h[i] == e; }
                }
            }
            for (int g = 0; g < n; ++g) { cudaSetDevice(g); CK(cudaMemset(d[g], 0, count*4)); }
            run(20);
            auto t0 = std::chrono::steady_clock::now(); run(iters);
            printf(" %8.1f%s", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/iters, ok ? " ok" : " NG"); fflush(stdout);
        }
        printf("\n");
    }
}
