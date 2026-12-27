#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// MUL_MAT_ID on GPUs without __dp4a with the global expert ids of src[2], also with an expert split. Returns false if
// the path is not taken.
bool ggml_cuda_mul_mat_id_vec_nodp4a(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// GPUs without __dp4a, F32/F16/BF16 MUL_MAT of 1-4 vectors with 16-byte loads (returns false if not supported)
bool ggml_cuda_mul_mat_vec_f_nodp4a(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// GPUs without __dp4a, Q8_0 MUL_MAT of 1-4 vectors with mvq8 shapes (and float ones): several of them with the same
// src1 in one launch, or Q8_0 gate and up with SWIGLU (returns false if not supported)
#define GGML_CUDA_Q8_0_MULTI 4
bool ggml_cuda_mul_mat_vec_q8_0_nodp4a_ok(const ggml_tensor * mm);
void ggml_cuda_mul_mat_vec_q8_0_nodp4a_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mm, int n);
bool ggml_cuda_mul_mat_vec_q8_0_glu_nodp4a(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
