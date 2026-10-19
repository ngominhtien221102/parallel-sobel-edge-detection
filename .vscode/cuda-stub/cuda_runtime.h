// cuda_runtime.h - FILE GIA, CHI DE VS Code (IntelliSense) doc hieu code CUDA tren may KHONG cai CUDA.
// KHONG duoc dung khi bien dich: tren Google Colab, nvcc dung cuda_runtime.h that cua CUDA Toolkit.
// Chi khai bao dung nhung gi src/sobel_cuda.cu su dung.
#pragma once
#include <stddef.h>

#ifndef __CUDACC__
#define __CUDACC__
#endif

#define __host__   __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

struct uint3 { unsigned int x, y, z; };
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};

// Bien co san trong moi thread GPU
extern const uint3 threadIdx;
extern const uint3 blockIdx;
extern const dim3 blockDim;
extern const dim3 gridDim;
__device__ void __syncthreads();

// Cac ham CUDA Runtime API dung trong project
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUstream_st *cudaStream_t;

const char *cudaGetErrorString(cudaError_t error);
cudaError_t cudaGetLastError();
cudaError_t cudaMalloc(void **ptr, size_t size);
template <class T> cudaError_t cudaMalloc(T **ptr, size_t size) { return cudaMalloc((void **) ptr, size); }
cudaError_t cudaFree(void *ptr);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaEventCreate(cudaEvent_t *event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);

// Can cho cu phap goi kernel kernel<<<grid, block>>>(...)
extern "C" cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t sharedMem = 0, cudaStream_t stream = 0);
extern "C" unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t sharedMem = 0, cudaStream_t stream = 0);
