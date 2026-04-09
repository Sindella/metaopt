#pragma once
/// @file cuda_ga.cuh
/// @brief fully GPU-resident Genetic Algorithm

/// the entire population lives in device memory. Initialization, evaluation, selection, crossover, 
/// and mutation all run as CUDA kernels. The host only orchestrates kernel launches and reads back the final result

/// template parameter CudaProblem must expose:
///   static __device__ double evaluate(const double* x, int dims);
///   static __host__ __device__ void get_bounds(double& lo, double& hi);

/// usage:
///   CudaGAConfig cfg{.population_size=2048, .dims=20, .max_generations=1000};
///   CudaGA<CudaRastrigin> ga(cfg);
///   auto result = ga.run();

#include "cuda_common.cuh"
#include <chrono>
#include <vector>
#include <limits>
#include <cstdio>

namespace metaopt::cuda {

// configuration 

struct CudaGAConfig {
    int      population_size  = 1024;
    int      dims             = 10;
    int      max_generations  = 500;
    int      elite_count      = 2;
    double   mutation_rate    = 0.1;
    double   mutation_sigma   = 0.2;
    double   crossover_rate   = 0.8;
    int      tournament_size  = 3;
    unsigned long long seed   = 42;
    bool     verbose          = false;
};

// result 

struct CudaGAResult {
    std::vector<double> best_solution;
    double              best_fitness  = std::numeric_limits<double>::infinity();
    std::size_t         evaluations   = 0;
    double              elapsed_ms    = 0.0;
    std::string         device_name;
    int                 sm_count      = 0;

    struct Trace { int gen; double best; double mean; double ms; };
    std::vector<Trace>  trace;
};

//  CUDA Kernels

/// initialize population with random values within bounds
template <typename CudaProblem>
__global__ void kernel_init_population(
    double* __restrict__ pop,
    curandState* __restrict__ rng_states,
    int pop_size, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);

    double* individual = pop + tid * dims;
    for (int d = 0; d < dims; ++d)
        individual[d] = lo + curand_uniform_double(&rng_states[tid]) * (hi - lo);
}

/// evaluate fitness for every individual — one thread per individual
template <typename CudaProblem>
__global__ void kernel_evaluate(
    const double* __restrict__ pop,
    double* __restrict__ fitness,
    int pop_size, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pop_size) return;
    fitness[tid] = CudaProblem::evaluate(pop + tid * dims, dims);
}

/// tournament selection + uniform crossover + Gaussian mutation
/// each thread produces one child in next_pop
template <typename CudaProblem>
__global__ void kernel_breed(
    const double* __restrict__ pop,
    const double* __restrict__ fitness,
    double* __restrict__ next_pop,
    curandState* __restrict__ rng_states,
    int pop_size, int dims,
    int breed_count,
    int tournament_size,
    double crossover_rate,
    double mutation_rate,
    double mutation_sigma
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= breed_count) return;

    curandState local_rng = rng_states[tid];

    // tournament selection - parent 1 
    int p1 = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size;
    for (int t = 1; t < tournament_size; ++t) {
        int cand = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size;
        if (fitness[cand] < fitness[p1]) p1 = cand;
    }

    // tournament selection - parent 2 
    int p2 = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size;
    for (int t = 1; t < tournament_size; ++t) {
        int cand = (int)(curand_uniform_double(&local_rng) * pop_size) % pop_size;
        if (fitness[cand] < fitness[p2]) p2 = cand;
    }

    const double* parent1 = pop + p1 * dims;
    const double* parent2 = pop + p2 * dims;
    double* child = next_pop + tid * dims;

    double lo, hi;
    CudaProblem::get_bounds(lo, hi);

    // crossover
    bool do_cross = curand_uniform_double(&local_rng) < crossover_rate;
    for (int d = 0; d < dims; ++d) {
        if (do_cross)
            child[d] = curand_uniform_double(&local_rng) < 0.5 ? parent1[d] : parent2[d];
        else
            child[d] = parent1[d];
    }

    // mutation
    for (int d = 0; d < dims; ++d) {
        if (curand_uniform_double(&local_rng) < mutation_rate) {
            child[d] += curand_normal_double(&local_rng) * mutation_sigma;
            // clamp to bounds
            if (child[d] < lo) child[d] = lo;
            if (child[d] > hi) child[d] = hi;
        }
    }

    rng_states[tid] = local_rng;
}

/// copy elite individuals from sorted indices into next population
__global__ void kernel_copy_elites(
    const double* __restrict__ pop,
    double* __restrict__ next_pop,
    const int* __restrict__ elite_indices,
    int elite_count, int dims
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= elite_count) return;

    int src = elite_indices[tid];
    const double* from = pop + src * dims;
    double* to = next_pop + tid * dims;
    for (int d = 0; d < dims; ++d)
        to[d] = from[d];
}

/// find the top-k indices by fitness (simple serial — k is tiny)
__global__ void kernel_find_elites(
    const double* __restrict__ fitness,
    int* __restrict__ elite_indices,
    int pop_size, int elite_count
) {
    // single-thread kernel — elite_count is typically 2-10
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    for (int e = 0; e < elite_count; ++e) {
        int best = -1;
        double best_fit = 1e308;
        for (int i = 0; i < pop_size; ++i) {
            // skip if already selected
            bool skip = false;
            for (int j = 0; j < e; ++j)
                if (elite_indices[j] == i) { skip = true; break; }
            if (!skip && fitness[i] < best_fit) {
                best_fit = fitness[i];
                best = i;
            }
        }
        elite_indices[e] = best;
    }
}

/// parallel reduction to compute fitness sum (for mean calculation)
__global__ void kernel_sum_fitness(
    const double* __restrict__ fitness,
    double* __restrict__ partial_sums,
    int n
) {
    extern __shared__ double sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (gid < n) ? fitness[gid] : 0.0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) partial_sums[blockIdx.x] = sdata[0];
}

//  host-side orchestrator

template <typename CudaProblem>
class CudaGA {
public:
    explicit CudaGA(CudaGAConfig cfg = {}) : cfg_(cfg) {}

    CudaGAResult run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const int N    = cfg_.population_size;
        const int D    = cfg_.dims;
        const int ELITES = cfg_.elite_count;

        CudaGAResult result;
        result.device_name = device_name();
        result.sm_count    = metaopt::cuda::sm_count();

        // allocate device memory
        DeviceArray<double>     d_pop(N * D);
        DeviceArray<double>     d_next_pop(N * D);
        DeviceArray<double>     d_fitness(N);
        DeviceArray<curandState> d_rng(N);
        DeviceArray<int>        d_elite_idx(ELITES);

        auto lc = LaunchConfig::for_n(N);

        // partial sums buffer for mean fitness
        int num_blocks_sum = (N + 255) / 256;
        DeviceArray<double> d_partial_sums(num_blocks_sum);
        std::vector<double> h_partial_sums(num_blocks_sum);

        // initialize RNG states on device 
        init_curand_states<<<lc.blocks, lc.threads>>>(
            d_rng.get(), N, cfg_.seed);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        // initialize population on device
        kernel_init_population<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pop.get(), d_rng.get(), N, D);

        // initial evaluation 
        kernel_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
            d_pop.get(), d_fitness.get(), N, D);
        METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

        result.evaluations += N;

        // host buffers for reading back best
        std::vector<double> h_fitness(N);
        std::vector<double> h_best(D);

        // main generational loop 
        for (int gen = 0; gen < cfg_.max_generations; ++gen) {

            // find elite indices (single-thread kernel, fast for small k)
            kernel_find_elites<<<1, 1>>>(
                d_fitness.get(), d_elite_idx.get(), N, ELITES);

            // copy elites into next_pop[0..ELITES-1]
            auto lc_e = LaunchConfig::for_n(ELITES);
            kernel_copy_elites<<<lc_e.blocks, lc_e.threads>>>(
                d_pop.get(), d_next_pop.get(), d_elite_idx.get(), ELITES, D);

            // breed remaining N - ELITES children starting at offset ELITES
            int breed_count = N - ELITES;
            auto lc_b = LaunchConfig::for_n(breed_count);
            kernel_breed<CudaProblem><<<lc_b.blocks, lc_b.threads>>>(
                d_pop.get(), d_fitness.get(),
                d_next_pop.get() + ELITES * D,  // write after elites
                d_rng.get() + ELITES,            // offset RNG states too
                N, D,                            // full pop for tournament selection
                breed_count,                     // number of children to produce
                cfg_.tournament_size,
                cfg_.crossover_rate,
                cfg_.mutation_rate,
                cfg_.mutation_sigma);

            // evaluate new population
            kernel_evaluate<CudaProblem><<<lc.blocks, lc.threads>>>(
                d_next_pop.get(), d_fitness.get(), N, D);
            METAOPT_CUDA_CHECK(cudaDeviceSynchronize());

            result.evaluations += N;

            // swap populations (device pointers)
            std::swap(d_pop, d_next_pop);

            // trace (every 10 gens or last gen to reduce transfer overhead)
            if (gen % 10 == 0 || gen == cfg_.max_generations - 1) {
                // read fitness to host to find best & compute mean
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
                    // read best individual
                    METAOPT_CUDA_CHECK(cudaMemcpy(
                        h_best.data(),
                        d_pop.get() + best_idx * D,
                        D * sizeof(double),
                        cudaMemcpyDeviceToHost));
                    result.best_solution = h_best;
                }

                auto now = Clock::now();
                double ms = std::chrono::duration<double, std::milli>(now - t0).count();
                result.trace.push_back({gen, result.best_fitness,
                                        sum / N, ms});

                if (cfg_.verbose && gen % 50 == 0)
                    std::printf("  [CUDA GA] gen %4d | best %.6f | mean %.6f | %.1f ms\n",
                                gen, result.best_fitness, sum / N, ms);
            }
        }

        // final best readback 
        d_fitness.copy_to_host(h_fitness.data(), N);
        int best_idx = 0;
        for (int i = 1; i < N; ++i)
            if (h_fitness[i] < h_fitness[best_idx]) best_idx = i;

        if (h_fitness[best_idx] < result.best_fitness) {
            result.best_fitness = h_fitness[best_idx];
            METAOPT_CUDA_CHECK(cudaMemcpy(
                h_best.data(),
                d_pop.get() + best_idx * D,
                D * sizeof(double),
                cudaMemcpyDeviceToHost));
            result.best_solution = h_best;
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    CudaGAConfig cfg_;
};

} // namespace metaopt::cuda
