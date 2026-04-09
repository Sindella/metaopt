#pragma once
/// @file cuda_pso.cuh
/// @brief fully GPU-resident Particle Swarm Optimization

/// all particle positions, velocities, and personal bests live in device memory
/// the global best is maintained on device and only read back at trace intervals and at completion

#include "cuda_common.cuh"
#include <chrono>
#include <vector>
#include <limits>
#include <cstdio>

namespace metaopt::cuda {

// configuration

struct CudaPSOConfig {
    int      swarm_size       = 1024;
    int      dims             = 10;
    int      max_iterations   = 1000;
    double   w                = 0.729;    // inertia weight
    double   c1               = 1.49445;  // cognitive coefficient
    double   c2               = 1.49445;  // social coefficient
    double   v_clamp          = 1.0;
    unsigned long long seed   = 42;
    bool     verbose          = false;
};

struct CudaPSOResult {
    std::vector<double> best_solution;
    double              best_fitness  = std::numeric_limits<double>::infinity();
    std::size_t         evaluations   = 0;
    double              elapsed_ms    = 0.0;
    std::string         device_name;

    struct Trace { int iter; double best; double mean; double ms; };
    std::vector<Trace>  trace;
};

//  kernels

/// initialize particle positions and velocities randomly within bounds
template <typename CudaProblem>
__global__ void kernel_pso_init(
    double* __restrict__ pos,
    double* __restrict__ vel,
    double* __restrict__ pbest_pos,
    double* __restrict__ pbest_fit,
    curandState* __restrict__ rng_states,
    int n, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);
    curandState local_rng = rng_states[tid];

    double* p = pos + tid * dims;
    double* v = vel + tid * dims;
    double* pb = pbest_pos + tid * dims;

    for (int d = 0; d < dims; ++d) {
        p[d] = lo + curand_uniform_double(&local_rng) * (hi - lo);
        v[d] = (curand_uniform_double(&local_rng) - 0.5) * 2.0;
        pb[d] = p[d];
    }

    pbest_fit[tid] = 1e308;  // will be set on first eval
    rng_states[tid] = local_rng;
}

/// evaluate fitness for all particles
template <typename CudaProblem>
__global__ void kernel_pso_evaluate(
    const double* __restrict__ pos,
    double* __restrict__ fitness,
    int n, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    fitness[tid] = CudaProblem::evaluate(pos + tid * dims, dims);
}

/// update personal bests
__global__ void kernel_pso_update_pbest(
    const double* __restrict__ pos,
    const double* __restrict__ fitness,
    double* __restrict__ pbest_pos,
    double* __restrict__ pbest_fit,
    int n, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    if (fitness[tid] < pbest_fit[tid]) {
        pbest_fit[tid] = fitness[tid];
        const double* p = pos + tid * dims;
        double* pb = pbest_pos + tid * dims;
        for (int d = 0; d < dims; ++d)
            pb[d] = p[d];
    }
}

/// update velocities and positions using global best
template <typename CudaProblem>
__global__ void kernel_pso_move(
    double* __restrict__ pos,
    double* __restrict__ vel,
    const double* __restrict__ pbest_pos,
    const double* __restrict__ gbest_pos,
    curandState* __restrict__ rng_states,
    int n, int dims,
    double w, double c1, double c2, double v_clamp
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);
    curandState local_rng = rng_states[tid];

    double* p = pos + tid * dims;
    double* v_arr = vel + tid * dims;
    const double* pb = pbest_pos + tid * dims;

    for (int d = 0; d < dims; ++d) {
        double r1 = curand_uniform_double(&local_rng);
        double r2 = curand_uniform_double(&local_rng);

        v_arr[d] = w * v_arr[d]
                 + c1 * r1 * (pb[d] - p[d])
                 + c2 * r2 * (gbest_pos[d] - p[d]);

        // Clamp velocity
        if (v_arr[d] >  v_clamp) v_arr[d] =  v_clamp;
        if (v_arr[d] < -v_clamp) v_arr[d] = -v_clamp;

        p[d] += v_arr[d];

        // Clamp position
        if (p[d] < lo) p[d] = lo;
        if (p[d] > hi) p[d] = hi;
    }

    rng_states[tid] = local_rng;
}

//  host-side orchestrator

template <typename CudaProblem>
class CudaPSO {
public:
    explicit CudaPSO(CudaPSOConfig cfg = {}) : cfg_(cfg) {}

    CudaPSOResult run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const int N = cfg_.swarm_size;
        const int D = cfg_.dims;

        CudaPSOResult result;
        result.device_name = device_name();

        // allocate
        DeviceArray<double>      d_pos(N * D);
        DeviceArray<double>      d_vel(N * D);
        DeviceArray<double>      d_fitness(N);
        DeviceArray<double>      d_pbest_pos(N * D);
        DeviceArray<double>      d_pbest_fit(N);
        DeviceArray<double>      d_gbest_pos(D);
        DeviceArray<curandState> d_rng(N);

        auto lc = LaunchConfig::for_n(N);

        // init RNG 
        init_curand_states<<<lc.blocks, lc.threads>>>(
            d_rng.get(), N, cfg_.seed);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        // init particles 
        kernel_pso_init<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pos.get(), d_vel.get(), d_pbest_pos.get(), d_pbest_fit.get(),
            d_rng.get(), N, D);

        // initial evaluation 
        kernel_pso_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pos.get(), d_fitness.get(), N, D);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        // update personal bests from initial eval
        kernel_pso_update_pbest<<<lc.blocks, lc.threads>>>(
            d_pos.get(), d_fitness.get(), d_pbest_pos.get(), d_pbest_fit.get(),
            N, D);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        result.evaluations += N;

        // find initial global best on host
        std::vector<double> h_pbest_fit(N);
        d_pbest_fit.copy_to_host(h_pbest_fit.data(), N);

        int gbest_idx = 0;
        for (int i = 1; i < N; ++i)
            if (h_pbest_fit[i] < h_pbest_fit[gbest_idx]) gbest_idx = i;

        result.best_fitness = h_pbest_fit[gbest_idx];
        result.best_solution.resize(D);

        // copy global best position to device buffer
        METAOPT_CUDA_CHECK(cudaMemcpy(
            d_gbest_pos.get(),
            d_pbest_pos.get() + gbest_idx * D,
            D * sizeof(double),
            cudaMemcpyDeviceToDevice));

        d_gbest_pos.copy_to_host(result.best_solution.data(), D);

        // main iteration loop 
        for (int iter = 0; iter < cfg_.max_iterations; ++iter) {
            // Move particles
            kernel_pso_move<CudaProblem><<<lc.blocks, lc.threads>>>(
                d_pos.get(), d_vel.get(), d_pbest_pos.get(), d_gbest_pos.get(),
                d_rng.get(), N, D,
                cfg_.w, cfg_.c1, cfg_.c2, cfg_.v_clamp);

            // evaluate
            kernel_pso_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
                d_pos.get(), d_fitness.get(), N, D);

            // update personal bests
            kernel_pso_update_pbest<<<lc.blocks, lc.threads>>>(
                d_pos.get(), d_fitness.get(),
                d_pbest_pos.get(), d_pbest_fit.get(),
                N, D);

            METAOPT_CUDA_CHECK(cudaDeviceSynchronize());
            result.evaluations += N;

            // update global best periodically (reduce transfer overhead)
            if (iter % 5 == 0 || iter == cfg_.max_iterations - 1) {
                d_pbest_fit.copy_to_host(h_pbest_fit.data(), N);

                int new_gbest = 0;
                double sum = h_pbest_fit[0];
                for (int i = 1; i < N; ++i) {
                    sum += h_pbest_fit[i];
                    if (h_pbest_fit[i] < h_pbest_fit[new_gbest])
                        new_gbest = i;
                }

                if (h_pbest_fit[new_gbest] < result.best_fitness) {
                    result.best_fitness = h_pbest_fit[new_gbest];
                    METAOPT_CUDA_CHECK(cudaMemcpy(
                        d_gbest_pos.get(),
                        d_pbest_pos.get() + new_gbest * D,
                        D * sizeof(double),
                        cudaMemcpyDeviceToDevice));
                    d_gbest_pos.copy_to_host(result.best_solution.data(), D);
                }

                auto now = Clock::now();
                double ms = std::chrono::duration<double, std::milli>(now - t0).count();
                result.trace.push_back({iter, result.best_fitness, sum / N, ms});

                if (cfg_.verbose && iter % 50 == 0)
                    std::printf("  [CUDA PSO] iter %4d | best %.6f | %.1f ms\n",
                                iter, result.best_fitness, ms);
            }
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    CudaPSOConfig cfg_;
};

} // namespace metaopt::cuda
