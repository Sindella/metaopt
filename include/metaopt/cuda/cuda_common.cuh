#pragma once
/// @file cuda_common.cuh
/// @brief CUDA RAII wrappers, error handling, and device helpers

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace metaopt::cuda {

// error checking 

#define METAOPT_CUDA_CHECK(call)                                              \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            throw std::runtime_error(                                         \
                std::string("CUDA error at ") + __FILE__ + ":" +              \
                std::to_string(__LINE__) + " — " +                            \
                cudaGetErrorString(err));                                      \
        }                                                                     \
    } while (0)

// RAII device memory 

template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;

    explicit DeviceArray(std::size_t count)
        : size_(count)
    {
        METAOPT_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    }

    ~DeviceArray() {
        if (ptr_) cudaFree(ptr_);
    }

    // Move only
    DeviceArray(DeviceArray&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_ = nullptr; o.size_ = 0;
    }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        if (this != &o) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = o.ptr_; size_ = o.size_;
            o.ptr_ = nullptr; o.size_ = 0;
        }
        return *this;
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T*          get()       noexcept { return ptr_; }
    const T*    get() const noexcept { return ptr_; }
    std::size_t size()const noexcept { return size_; }

    void copy_to_host(T* dst, std::size_t count) const {
        METAOPT_CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T),
                                      cudaMemcpyDeviceToHost));
    }

    void copy_from_host(const T* src, std::size_t count) {
        METAOPT_CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T),
                                      cudaMemcpyHostToDevice));
    }

    void zero() {
        METAOPT_CUDA_CHECK(cudaMemset(ptr_, 0, size_ * sizeof(T)));
    }

private:
    T*          ptr_  = nullptr;
    std::size_t size_ = 0;
};

// cuRAND state initialization kernel 

__global__ void init_curand_states(curandState* states, int count,
                                   unsigned long long seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
        curand_init(seed, tid, 0, &states[tid]);
}

// launch config helper 

struct LaunchConfig {
    dim3 blocks;
    dim3 threads;

    static LaunchConfig for_n(int n, int block_size = 256) {
        return { {(unsigned)(n + block_size - 1) / block_size},
                 {(unsigned)block_size} };
    }
};

// device-side min-reduction (finds index of best fitness) 

__device__ inline int atomic_argmin(const double* fitness, int n) {
    // Simple serial scan — called from a single thread after evaluation.
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (fitness[i] < fitness[best])
            best = i;
    return best;
}

// device info query 

inline std::string device_name(int dev = 0) {
    cudaDeviceProp prop;
    METAOPT_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    return prop.name;
}

inline int sm_count(int dev = 0) {
    cudaDeviceProp prop;
    METAOPT_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    return prop.multiProcessorCount;
}

} // namespace metaopt::cuda
