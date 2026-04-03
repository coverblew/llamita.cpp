#pragma once

#include <cuda_runtime.h>
#include <cuda.h>
#include <cublas_v2.h>
// cuda_bf16.h not available in CUDA 10.2 - full stub
struct __nv_bfloat16 {
    unsigned short x;
    __host__ __device__ __nv_bfloat16() : x(0) {}
    __host__ __device__ __nv_bfloat16(float f) { 
        unsigned int tmp;
        memcpy(&tmp, &f, sizeof(float));
        x = (unsigned short)(tmp >> 16);
    }
    __host__ __device__ operator float() const {
        unsigned int tmp = ((unsigned int)x) << 16;
        float f;
        memcpy(&f, &tmp, sizeof(float));
        return f;
    }
};
typedef __nv_bfloat16 nv_bfloat16;
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
typedef __nv_bfloat162 nv_bfloat162;
__host__ __device__ inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
__host__ __device__ inline float __bfloat162float(__nv_bfloat16 h) { return (float)h; }
#include <cuda_fp16.h>

#if CUDART_VERSION >= 12050
#include <cuda_fp8.h>
#endif // CUDART_VERSION >= 12050

#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif // CUDART_VERSION >= 12080

#if CUDART_VERSION < 11020
#define CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED
#define CUBLAS_TF32_TENSOR_OP_MATH CUBLAS_TENSOR_OP_MATH
#define CUBLAS_COMPUTE_16F CUDA_R_16F
#define CUBLAS_COMPUTE_32F CUDA_R_32F
#define cublasComputeType_t cudaDataType_t
#endif // CUDART_VERSION < 11020
