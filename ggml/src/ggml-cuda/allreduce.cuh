#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);


// Flat AllReduce for small F32 tensors across N GPUs: every GPU writes its part to pinned host memory,
// waits in the kernel for the others, then sums all parts in rank order (same result on all GPUs).
struct ggml_cuda_ar_flat;

// Returns nullptr on failure. max_bytes is the largest tensor (bytes) handled by the flat path.
ggml_cuda_ar_flat * ggml_cuda_ar_flat_init(const int * devices, size_t n_devices, size_t max_bytes);

void ggml_cuda_ar_flat_free(ggml_cuda_ar_flat * flat);

// Largest number of rows for ggml_cuda_ar_flat_fattn_combine.
constexpr int GGML_CUDA_AR_FATTN_MAX_ROWS = 64;

// Attention over K/V parts on several GPUs (replicas: the ranks with the same rank % (n_devices/n_replicas)).
// parts/meta: n_parts partial results (numerators, (max, denominator)) per row of this GPU, a row is one head of one query.
// The GPUs exchange (max, denominator), dst gets the share of this GPU: the sum over the replicas is the attention result.
void ggml_cuda_ar_flat_fattn_combine(
    ggml_cuda_ar_flat * flat, int rank, int n_replicas, const float * parts, const float2 * meta, float * dst,
    int n_parts, int D, int n_rows, cudaStream_t stream);

// Returns false without enqueuing anything if the tensors are not supported (caller uses another path).
bool ggml_cuda_ar_flat_allreduce(
    ggml_cuda_ar_flat     * flat,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);
