#pragma once
/// @file cuda_de.cuh
/// @brief GPU-resident Differential Evolution (DE/rand/1/bin)
/// DE is particularly well-suited for GPU because trial vector generation is independent per individual and involves only simple arithmetic

#include "cuda_common.cuh"
#include <chrono>
#include <vector>
#include <limits>
#include <cstdio>

namespace metaopt::cuda {

struct CudaDEConfig {
    int      population_size  = 1024;
    int      dims             = 10;
    int      max_generations  = 500;
    double   F                = 0.8;
    double   CR               = 0.9;
    unsigned long long seed   = 42;
    bool     verbose          = false;
};

struct CudaDEResult {
    std::vector<double> best_solution;
    double              best_fitness = std::numeric_limits<double>::infinity();
    std::size_t         evaluations  = 0;
    double              elapsed_ms   = 0.0;
    std::string         device_name;

    struct Trace { int gen; double best; double mean; double ms; };
    std::vector<Trace>  trace;
};

//  kernels (defined before the orchestrator class that calls them)

// initialize population with random values within bounds
template <typename CudaProblem>
__global__ void kernel_de_init(
    double* __restrict__ pop,
    curandState* __restrict__ rng_states,
    int pop_size, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);
    double* ind = pop + tid * dims;
    for (int d = 0; d < dims; ++d)
        ind[d] = lo + curand_uniform_double(&rng_states[tid]) * (hi - lo);
}

// evaluate fitness one thread per individual
template <typename CudaProblem>
__global__ void kernel_de_evaluate(
    const double* __restrict__ pop,
    double* __restrict__ fitness,
    int pop_size, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;
    fitness[tid] = CudaProblem::evaluate(pop + tid * dims, dims);
}

// generate trial vectors: DE/rand/1/bin mutation + binomial crossover
template <typename CudaProblem>
__global__ void kernel_de_trial(
    const double* __restrict__ pop,
    double* __restrict__ trial,
    curandState* __restrict__ rng_states,
    int pop_size, int dims,
    double F, double CR
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;

    curandState local_rng = rng_states[tid];

    // pick 3 distinct individuals != tid
    int r1, r2, r3;
    do { r1 = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size; } while (r1 == tid);
    do { r2 = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size; } while (r2 == tid || r2 == r1);
    do { r3 = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size; } while (r3 == tid || r3 == r1 || r3 == r2);

    int j_rand = (int)(curand_uniform_double(&local_rng) * dims) % dims;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);

    const double* target = pop + tid * dims;
    const double* xr1 = pop + r1 * dims;
    const double* xr2 = pop + r2 * dims;
    const double* xr3 = pop + r3 * dims;
    double* child = trial + tid * dims;

    for (int j = 0; j < dims; ++j) {
        if (curand_uniform_double(&local_rng) < CR || j == j_rand) {
            double v = xr1[j] + F * (xr2[j] - xr3[j]);
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            child[j] = v;
        } else {
            child[j] = target[j];
        }
    }

    rng_states[tid] = local_rng;
}

/// greedy selection: replace target with trial if trial is at least as good
__global__ void kernel_de_select(
    double* __restrict__ pop,
    double* __restrict__ fitness,
    const double* __restrict__ trial,
    const double* __restrict__ trial_fitness,
    int pop_size, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;

    if (trial_fitness[tid] <= fitness[tid]) {
        fitness[tid] = trial_fitness[tid];
        double* dst = pop + tid * dims;
        const double* src = trial + tid * dims;
        for (int j = 0; j < dims; ++j)
            dst[j] = src[j];
    }
}

//  host-side orchestrator

template <typename CudaProblem>
class CudaDE {
public:
    explicit CudaDE(CudaDEConfig cfg = {}) : cfg_(cfg) {}

    CudaDEResult run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const int N = cfg_.population_size;
        const int D = cfg_.dims;

        CudaDEResult result;
        result.device_name = device_name();

        // allocate 
        DeviceArray<double>      d_pop(N * D);
        DeviceArray<double>      d_trial(N * D);
        DeviceArray<double>      d_fitness(N);
        DeviceArray<double>      d_trial_fitness(N);
        DeviceArray<curandState> d_rng(N);

        auto lc = LaunchConfig::for_n(N);

        // init RNG + population 
        init_curand_states<<<lc.blocks, lc.threads>>>(
            d_rng.get(), N, cfg_.seed);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        kernel_de_init<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pop.get(), d_rng.get(), N, D);

        // initial evaluation 
        kernel_de_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pop.get(), d_fitness.get(), N, D);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());
        result.evaluations += N;

        std::vector<double> h_fitness(N);

        // main loop 
        for (int gen = 0; gen < cfg_.max_generations; ++gen) {
            // 1. Generate trial vectors
            kernel_de_trial<CudaProblem><<<lc.blocks, lc.threads>>>(
                d_pop.get(), d_trial.get(), d_rng.get(),
                N, D, cfg_.F, cfg_.CR);

            // 2. evaluate trial vectors
            kernel_de_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
                d_trial.get(), d_trial_fitness.get(), N, D);

            // 3. greedy selection
            kernel_de_select<<<lc.blocks, lc.threads>>>(
                d_pop.get(), d_fitness.get(),
                d_trial.get(), d_trial_fitness.get(),
                N, D);

            METAOPT_CUDA_CHECK(cudaDeviceSynchronize());
            result.evaluations += N;

            // trace 
            if (gen % 10 == 0 || gen == cfg_.max_generations - 1) {
                d_fitness.copy_to_host(h_fitness.data(), N);

                double best_f = h_fitness[0];
                int best_idx = 0;
                double sum = 0.0;
                for (int i = 0; i < N; ++i) {
                    sum += h_fitness[i];
                    if (h_fitness[i] < best_f) {
                        best_f = h_fitness[i];
                        best_idx = i;
                    }
                }

                if (best_f < result.best_fitness) {
                    result.best_fitness = best_f;
                    result.best_solution.resize(D);
                    METAOPT_CUDA_CHECK(cudaMemcpy(
                        result.best_solution.data(),
                        d_pop.get() + best_idx * D,
                        D * sizeof(double),
                        cudaMemcpyDeviceToHost));
                }

                auto now = Clock::now();
                double ms = std::chrono::duration<double, std::milli>(now - t0).count();
                result.trace.push_back({gen, result.best_fitness, sum / N, ms});

                if (cfg_.verbose && gen % 50 == 0)
                    std::printf("  [CUDA DE] gen %4d | best %.6f | %.1f ms\n",
                                gen, result.best_fitness, ms);
            }
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    CudaDEConfig cfg_;
};

} // namespace metaopt::cuda
