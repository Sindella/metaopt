/// @file cuda_benchmark.cu
/// @brief GPU-only benchmark of CUDA GA, PSO, and DE on standard test functions


#include <metaopt/cuda/cuda_ga.cuh>
#include <metaopt/cuda/cuda_pso.cuh>
#include <metaopt/cuda/cuda_de.cuh>
#include <metaopt/cuda/cuda_benchmarks.cuh>

#include <cstdio>
#include <string>

using namespace metaopt::cuda;
using namespace metaopt::cuda::problems;

// benchmark runners 

template <typename CudaProb>
void bench_cuda_ga(const char* name, int dims, int pop_size, int gens) {
    CudaGAConfig cfg{};
    cfg.population_size = pop_size;
    cfg.dims = dims;
    cfg.max_generations = gens;
    cfg.seed = 42;

    CudaGA<CudaProb> ga(cfg);
    auto r = ga.run();
    std::printf("  CUDA-GA   %-12s  pop=%5d  fitness=%12.6f  evals=%8zu  time=%8.2f ms\n",
                name, pop_size, r.best_fitness, r.evaluations, r.elapsed_ms);
}

template <typename CudaProb>
void bench_cuda_pso(const char* name, int dims, int swarm_size, int iters) {
    CudaPSOConfig cfg{};
    cfg.swarm_size = swarm_size;
    cfg.dims = dims;
    cfg.max_iterations = iters;
    cfg.seed = 42;

    CudaPSO<CudaProb> pso(cfg);
    auto r = pso.run();
    std::printf("  CUDA-PSO  %-12s  pop=%5d  fitness=%12.6f  evals=%8zu  time=%8.2f ms\n",
                name, swarm_size, r.best_fitness, r.evaluations, r.elapsed_ms);
}

template <typename CudaProb>
void bench_cuda_de(const char* name, int dims, int pop_size, int gens) {
    CudaDEConfig cfg{};
    cfg.population_size = pop_size;
    cfg.dims = dims;
    cfg.max_generations = gens;
    cfg.seed = 42;

    CudaDE<CudaProb> de(cfg);
    auto r = de.run();
    std::printf("  CUDA-DE   %-12s  pop=%5d  fitness=%12.6f  evals=%8zu  time=%8.2f ms\n",
                name, pop_size, r.best_fitness, r.evaluations, r.elapsed_ms);
}

// main

int main() {
    try {
        std::printf("================================================================\n");
        std::printf("  metaopt CUDA Benchmark\n");
        std::printf("  Device: %s\n", device_name().c_str());
        std::printf("  SMs:    %d\n", sm_count());
        std::printf("================================================================\n");

        constexpr int D = 20;
        constexpr int GENS = 500;

        // small population (GPU overhead visible)
        std::printf("\n--- Small population (128) ---\n");
        bench_cuda_ga <CudaRastrigin> ("Rastrigin",  D, 128, GENS);
        bench_cuda_ga <CudaRosenbrock>("Rosenbrock", D, 128, GENS);
        bench_cuda_ga <CudaAckley>    ("Ackley",     D, 128, GENS);
        bench_cuda_pso<CudaRastrigin> ("Rastrigin",  D, 128, GENS);
        bench_cuda_pso<CudaAckley>    ("Ackley",     D, 128, GENS);
        bench_cuda_de <CudaRastrigin> ("Rastrigin",  D, 128, GENS);
        bench_cuda_de <CudaAckley>    ("Ackley",     D, 128, GENS);

        // large population (GPU advantage)
        std::printf("\n--- Large population (4096) ---\n");
        bench_cuda_ga <CudaRastrigin> ("Rastrigin",  D, 4096, GENS);
        bench_cuda_ga <CudaRosenbrock>("Rosenbrock", D, 4096, GENS);
        bench_cuda_ga <CudaAckley>    ("Ackley",     D, 4096, GENS);
        bench_cuda_ga <CudaSchwefel>  ("Schwefel",   D, 4096, GENS);
        bench_cuda_pso<CudaRastrigin> ("Rastrigin",  D, 4096, GENS);
        bench_cuda_pso<CudaAckley>    ("Ackley",     D, 4096, GENS);
        bench_cuda_de <CudaRastrigin> ("Rastrigin",  D, 4096, GENS);
        bench_cuda_de <CudaRosenbrock>("Rosenbrock", D, 4096, GENS);
        bench_cuda_de <CudaAckley>    ("Ackley",     D, 4096, GENS);

        // very large population (GPU scaling) 
        std::printf("\n--- Very large population (16384) ---\n");
        bench_cuda_ga <CudaRastrigin> ("Rastrigin",  D, 16384, GENS);
        bench_cuda_ga <CudaAckley>    ("Ackley",     D, 16384, GENS);
        bench_cuda_de <CudaRastrigin> ("Rastrigin",  D, 16384, GENS);
        bench_cuda_de <CudaAckley>    ("Ackley",     D, 16384, GENS);

        std::printf("\n================================================================\n");
        std::printf("  Compare with CPU: run_benchmarks.exe (uses pop=100)\n");
        std::printf("  GPU advantage grows with population size.\n");
        std::printf("================================================================\n");

    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA error: %s\n", e.what());
        return 1;
    }

    return 0;
}
