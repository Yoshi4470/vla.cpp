#include <rocblas/rocblas.h>
#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

namespace {
// The original Tensile kernel ID from the installed gfx1151 rocBLAS catalog.
constexpr int gate_up_solution = -1162084610;
constexpr int gate_up_tokens = 32;
constexpr auto bf16 = rocblas_datatype_bf16_r;
std::once_flag initialize_once;
std::atomic<bool> announced{false};

bool running_on_gfx1151() {
    static thread_local const bool supported = [] {
        int device = 0;
        hipDeviceProp_t properties{};
        return hipGetDevice(&device) == hipSuccess &&
               hipGetDeviceProperties(&properties, device) == hipSuccess &&
               std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0 &&
               (properties.gcnArchName[7] == '\0' || properties.gcnArchName[7] == ':');
    }();
    return supported;
}

template<class Function>
Function next_symbol(const char *name) {
    auto address = dlsym(RTLD_NEXT, name);
    if (!address) {
        std::fprintf(stderr, "VLA_GEMM_ROUTE could not resolve %s\n", name);
        std::abort();
    }
    return reinterpret_cast<Function>(address);
}
}

extern "C" rocblas_status rocblas_create_handle(rocblas_handle *handle) {
    static const auto call_next = next_symbol<decltype(&rocblas_create_handle)>("rocblas_create_handle");
    auto status = call_next(handle);
    if (status == rocblas_status_success && running_on_gfx1151()) {
        std::call_once(initialize_once, [] { rocblas_initialize(); });
    }
    return status;
}

extern "C" rocblas_status rocblas_gemm_ex(
    rocblas_handle handle, rocblas_operation trans_a, rocblas_operation trans_b,
    rocblas_int m, rocblas_int n, rocblas_int k,
    const void *alpha, const void *a, rocblas_datatype a_type, rocblas_int lda,
    const void *b, rocblas_datatype b_type, rocblas_int ldb,
    const void *beta, const void *c, rocblas_datatype c_type, rocblas_int ldc,
    void *d, rocblas_datatype d_type, rocblas_int ldd,
    rocblas_datatype compute, rocblas_gemm_algo algorithm, int32_t solution, uint32_t flags) {
    static const auto call_next = next_symbol<decltype(&rocblas_gemm_ex)>("rocblas_gemm_ex");

    if (m == 4096 && n == gate_up_tokens && k == 1024 &&
        trans_a == rocblas_operation_transpose && trans_b == rocblas_operation_none &&
        lda == k && ldb == k && ldc == m && ldd == m &&
        a_type == bf16 && b_type == bf16 && c_type == bf16 && d_type == bf16 &&
        compute == rocblas_datatype_f32_r &&
        algorithm == rocblas_gemm_algo_standard && solution == 0 && flags == 0 && running_on_gfx1151()) {
        auto status = call_next(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda,
                                b, b_type, ldb, beta, c, c_type, ldc, d, d_type, ldd,
                                compute, rocblas_gemm_algo_solution_index, gate_up_solution, flags);
        if (status != rocblas_status_invalid_value && status != rocblas_status_not_implemented) {
            if (status == rocblas_status_success && !announced.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "VLA_GEMM_ROUTE active M=4096 N=%d K=1024 solution=%d\n",
                             gate_up_tokens, gate_up_solution);
            }
            return status;
        }
    }

    return call_next(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda,
                     b, b_type, ldb, beta, c, c_type, ldc, d, d_type, ldd,
                     compute, algorithm, solution, flags);
}
