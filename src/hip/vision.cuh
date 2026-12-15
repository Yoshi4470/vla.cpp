// HIP kernels for the opt-in pi0.5 SigLIP path. Included in the ggml HIP dispatcher.
#include <hip/hip_bfloat16.h>
#include "ggml-cuda/unary.cuh"

static __global__ void vla_ffn_bias_gelu(const hip_bfloat16 * x, const float * bias,
                                         hip_bfloat16 * y, int64_t n, int64_t width) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hip_bfloat16(ggml_cuda_op_gelu_single(float(x[i]) + bias[i % width]));
}
static bool vla_ffn_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op == GGML_OP_MUL_MAT && strcmp(dst->name, "VLA_HIP_FFN_FC1") == 0) {
        const ggml_tensor * w = dst->src[0];
        const ggml_tensor * x = dst->src[1];
        GGML_ASSERT(w->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16);
        GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst));
        GGML_ASSERT(w->ne[2] == 1 && w->ne[3] == 1);
        const float a = 1.0f, b = 0.0f;
        const int batches = x->ne[2] * x->ne[3];
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
            w->ne[1], x->ne[1], w->ne[0], &a, w->data, CUDA_R_16BF, w->ne[0], 0,
            x->data, CUDA_R_16BF, x->ne[0], x->ne[0]*x->ne[1], &b,
            dst->data, CUDA_R_16BF, dst->ne[0], dst->ne[0]*dst->ne[1], batches,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return true;
    }
    if (dst->op == GGML_OP_UNARY && strcmp(dst->name, "VLA_HIP_FFN_GELU") == 0) {
        const ggml_tensor * x = dst->src[0];
        const ggml_tensor * bias = dst->src[1];
        GGML_ASSERT(x->type == GGML_TYPE_BF16 && bias->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16);
        GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(bias) && ggml_is_contiguous(dst));
        GGML_ASSERT(ggml_nelements(bias) == x->ne[0]);
        int64_t n = ggml_nelements(dst);
        vla_ffn_bias_gelu<<<(n+255)/256, 256, 0, ctx.stream()>>>(
            (const hip_bfloat16 *) x->data, (const float *) bias->data,
            (hip_bfloat16 *) dst->data, n, x->ne[0]);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    return false;
}

// Same reduction and block size as ggml norm_f32<1024>, with affine output.
static __global__ void vla_layernorm_affine(const float * x, const float * weight, const float * bias,
                                             float * dst, int ncols, float eps) {
    x += (int64_t) blockIdx.x * ncols;
    dst += (int64_t) blockIdx.x * ncols;
    float2 mean_var = make_float2(0.0f, 0.0f);
    for (int col = threadIdx.x; col < ncols; col += 1024) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce<block_reduce_method::SUM, 1024>(mean_var, s_sum2);
    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);
    for (int col = threadIdx.x; col < ncols; col += 1024) {
        #pragma clang fp contract(off)
        const float normalized = (x[col] - mean) * inv_std;
        const float scaled = normalized * weight[col];
        dst[col] = scaled + bias[col];
    }
}
static bool vla_layernorm_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_NORM || strcmp(dst->name, "VLA_HIP_LN_AFFINE") != 0) return false;
    const ggml_tensor * x = dst->src[0], * weight = dst->src[1], * bias = dst->src[2];
    GGML_ASSERT(x && weight && bias && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(weight) && ggml_is_contiguous(bias) && ggml_is_contiguous(dst));
    GGML_ASSERT(x->ne[0] == 1152 && ggml_nelements(weight) == 1152 && ggml_nelements(bias) == 1152);
    float eps; memcpy(&eps, dst->op_params, sizeof(eps));
    const int64_t rows = ggml_nelements(x) / x->ne[0];
    vla_layernorm_affine<<<rows, 1024, 32 * sizeof(float2), ctx.stream()>>>(
        (const float *) x->data, (const float *) weight->data, (const float *) bias->data,
        (float *) dst->data, (int) x->ne[0], eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// V is a strided [tokens, head_dim, heads, views] view into unbiased QKV.
static __global__ void vla_v_bias_transpose(const float * src, const float * bias, float * dst,
                                           int tokens, int dim, int heads, int64_t row_stride,
                                           int64_t view_stride) {
    __shared__ float tile[32][33];
    const int width = dim * heads, c0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    const int v = blockIdx.z;
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        int t = t0 + k, c = c0 + threadIdx.x;
        if (t < tokens && c < width)
            tile[k][threadIdx.x] = src[(int64_t)v*view_stride + (int64_t)t*row_stride + c] + bias[c];
    }
    __syncthreads();
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        int c = c0 + k, t = t0 + threadIdx.x;
        if (t < tokens && c < width)
            dst[((int64_t)v*width + c)*tokens + t] = tile[threadIdx.x][k];
    }
}
static bool vla_v_bias_transpose_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op != GGML_OP_CONT || strcmp(dst->name, "VLA_HIP_V_BIAS_TRANSPOSE") != 0) return false;
    const ggml_tensor * src = dst->src[0], * bias = dst->src[1];
    GGML_ASSERT(src && bias && src->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->ne[0] == 256 && src->ne[1] == 72 && src->ne[2] == 16 && src->nb[1] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(bias) && ggml_nelements(bias) == 1152);
    const int tokens = src->ne[0], dim = src->ne[1], heads = src->ne[2];
    dim3 threads(32, 8), blocks((dim*heads+31)/32, (tokens+31)/32, src->ne[3]);
    vla_v_bias_transpose<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) src->data, (const float *) bias->data, (float *) dst->data,
        tokens, dim, heads, src->nb[0]/sizeof(float), src->nb[3]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool vla_hip_vision_node(const ggml_tensor * node) {
    return strncmp(node->name, "VLA_HIP_", 8) == 0;
}

static bool vla_hip_vision_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return vla_hip_vision_node(dst) &&
           (vla_ffn_forward(ctx, dst) || vla_layernorm_forward(ctx, dst) ||
            vla_v_bias_transpose_forward(ctx, dst));
}
