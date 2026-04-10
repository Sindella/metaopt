# Cuvolver-MetaOPT

A header-only C++20 meta-heuristic optimization library with OpenMP and CUDA backends.

Built from scratch as a portfolio project, not because the world needs another optimization library, but because building one forces you to think carefully about template design, GPU computing, and API ergonomics in modern C++.

---

## Why This Project Exists

The algorithms themselves (Genetic Algorithms, Particle Swarm, Simulated Annealing, Differential Evolution) are well-understood, so I wasn't going to get stuck on the math. The real engineering challenge is in the design: how do you build a library that's generic enough to handle any optimization problem, fast enough to be useful on both CPU and GPU, and clean enough that someone else can read it?

That's the kind of problem that shows up in real work, and that's why I chose it.

## Why Two Backends

The CPU path uses C++20 concepts and OpenMP, the right tool when your population is small and your fitness function is cheap. But meta-heuristics are embarrassingly parallel: every individual in a population can be evaluated independently. That makes them a textbook GPU workload.

The CUDA backend keeps the entire population resident in device memory. Initialization, evaluation, selection, crossover, mutation, everything runs as GPU kernels. The host only orchestrates kernel launches and reads back the final result. This means:

- No per-generation host-to-device data transfer (the main bottleneck in naive GPU ports)
- cuRAND provides per-thread RNG states directly on device
- Population sizes of 4096+ become practical, which improves solution quality on hard problems

The GPU advantage scales with population size and fitness function cost. For the simple test functions in this repo, you start seeing speedups around pop_size=2048. For expensive fitness functions (neural network evaluation, physics simulation), the crossover point is much lower.

## Why C++20 Concepts Instead of Virtual Interfaces

The first design decision was how to define what a "problem" is. The traditional OOP approach would be an abstract base class with virtual `evaluate()` and `random_solution()` methods. I went with C++20 concepts instead, and here's why:

Performance. Virtual dispatch means an indirect function call on every single fitness evaluation. In a GA with 100 individuals over 500 generations, that's 50,000 evaluations minimum, and with OpenMP, you want those calls to inline and vectorize. Concepts give you static polymorphism with zero overhead.

Ergonomics. With concepts, users don't need to inherit from anything. They just write a struct that happens to have the right shape, and the compiler checks it at instantiation time. The error messages from `static_assert(Problem<MyThing>)` are dramatically better than template substitution failures.

Composability. Template parameters for `Mutator`, `Crossover`, and `Neighbor` let users swap operators without touching the algorithm. You can mix and match independently, your custom crossover works with the default mutator, or vice versa.

The tradeoff is that you can't store heterogeneous optimizers in a container or swap algorithms at runtime. For a library like this, that's fine. You know at compile time which algorithm you're running.

## Architecture

```
include/metaopt/
├── core.hpp                        # Concepts, types, fitness helpers
├── algorithms/
│   ├── genetic_algorithm.hpp       # CPU GA: elitism + tournament selection
│   ├── particle_swarm.hpp          # CPU PSO: global-best topology
│   ├── simulated_annealing.hpp     # CPU SA: geometric cooling schedule
│   └── differential_evolution.hpp  # CPU DE: DE/rand/1/bin
├── problems/
│   └── benchmarks.hpp              # Rastrigin, Rosenbrock, Ackley, Schwefel
└── cuda/
    ├── cuda_common.cuh             # RAII device memory, error handling
    ├── cuda_ga.cuh                 # GPU-resident GA (all kernels on device)
    ├── cuda_pso.cuh                # GPU-resident PSO
    ├── cuda_de.cuh                 # GPU-resident DE
    └── cuda_benchmarks.cuh         # __device__ test functions
```

Problem definition is decoupled from algorithm logic, which is decoupled from result reporting. The CPU and CUDA paths use parallel abstractions, CPU problems satisfy a C++20 concept, CUDA problems expose `__device__` static methods, but both feed into the same result types and trace format.

### Defining a CPU Problem

```cpp
struct MyProblem {
    using solution_type = std::vector<double>;
    static constexpr metaopt::Goal goal = metaopt::Goal::Minimize;

    double evaluate(const solution_type& x) const { /* your objective */ }
    solution_type random_solution(std::mt19937& rng) const { /* initial guess */ }
};
static_assert(metaopt::Problem<MyProblem>);
```

### Defining a CUDA Problem

```cpp
struct MyCudaProblem {
    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = -5.0; hi = 5.0;
    }

    static __device__ double evaluate(const double* x, int dims) {
        double sum = 0.0;
        for (int i = 0; i < dims; ++i)
            sum += x[i] * x[i];
        return sum;
    }
};
```

The CUDA problem uses raw pointers and dimension counts instead of `std::vector` because device code can't allocate heap memory. This isn't a limitation, it's the right interface for GPU computation.

## Algorithms

### Genetic Algorithm (CPU + CUDA)

Population-based search with tournament selection, configurable elitism, and pluggable crossover/mutation operators.

```cpp
// CPU
metaopt::problems::Rastrigin prob(10);
metaopt::GAConfig cfg{.population_size=100, .max_generations=500};
metaopt::GeneticAlgorithm ga(prob, cfg);
auto result = ga.run();

// CUDA -- same algorithm, GPU-resident population
metaopt::cuda::CudaGAConfig cfg{.population_size=4096, .dims=10, .max_generations=500};
metaopt::cuda::CudaGA<metaopt::cuda::problems::CudaRastrigin> ga(cfg);
auto result = ga.run();
```

### Particle Swarm Optimization (CPU + CUDA)

Global-best topology with Clerc's constriction coefficients. Requires bounded search space.

```cpp
// CPU
metaopt::problems::Ackley prob(10);
metaopt::PSOConfig cfg{.swarm_size=60, .max_iterations=500};
metaopt::ParticleSwarm pso(prob, cfg);
auto result = pso.run();

// CUDA
metaopt::cuda::CudaPSOConfig cfg{.swarm_size=4096, .dims=10, .max_iterations=500};
metaopt::cuda::CudaPSO<metaopt::cuda::problems::CudaAckley> pso(cfg);
auto result = pso.run();
```

### Differential Evolution (CPU + CUDA)

DE/rand/1/bin with binomial crossover. Often the strongest performer on continuous problems because it uses vector differences between population members for mutation, giving it a self-adaptive step size — large steps early when the population is spread out, small steps as it converges.

```cpp
// CPU
metaopt::problems::Rosenbrock prob(10);
metaopt::DEConfig cfg{.population_size=100, .max_generations=500};
metaopt::DifferentialEvolution de(prob, cfg);
auto result = de.run();

// CUDA
metaopt::cuda::CudaDEConfig cfg{.population_size=4096, .dims=10, .max_generations=500};
metaopt::cuda::CudaDE<metaopt::cuda::problems::CudaRosenbrock> de(cfg);
auto result = de.run();
```

### Simulated Annealing (CPU only)

Single-point search with geometric cooling. Inherently sequential, so no GPU version, but it fills a different niche than the population methods.

```cpp
metaopt::problems::Rosenbrock prob(10);
metaopt::SAConfig cfg{.initial_temp=100.0, .cooling_rate=0.999};
metaopt::SimulatedAnnealing sa(prob, cfg);
auto result = sa.run();
```

## Benchmark Results

### CPU benchmarks (10D, seed=42)

| Algorithm | Rastrigin | Rosenbrock | Ackley   | Schwefel |
|-----------|-----------|------------|----------|----------|
| GA        | 12.41     | 8.49       | 0.15     | **236.88** |
| PSO       | 15.92     | **1.16**   | **0.00** | 2462.20  |
| SA        | 30.36     | 12.09      | 8.69     | 1875.50  |
| DE        | 32.91     | **5.60**   | **0.02** | 904.45   |

No single algorithm dominates. PSO excels on smooth landscapes (solved Ackley to machine precision). DE is the strongest on Rosenbrock's narrow valley. GA handles Schwefel's deceptive multimodal surface best. This is exactly why you want multiple solvers.

### CUDA benchmarks

Run `cuda_benchmark` on a machine with a compatible GPU:

```bash
.\build\benchmarks\Release\cuda_benchmark.exe   # Windows
./build/benchmarks/cuda_benchmark               # Linux
```

The benchmark tests GA, PSO, and DE at population sizes 128, 4096, and 16384 on 20-dimensional problems, showing how GPU throughput scales with population size.

## Neuroevolution

### CPU Example (`examples/neuroevolution.cpp`)

Evolves a small feed-forward network (2->4->1, 17 weights) to solve XOR using the CPU GA.

```
=== Neuroevolution XOR ===
Best MSE : 0.000000
Predictions:
  0 XOR 0 = 0.000000  (expected 0)
  0 XOR 1 = 1.000000  (expected 1)
  1 XOR 0 = 1.000000  (expected 1)
  1 XOR 1 = 0.000000  (expected 0)
```

### CUDA Example (`examples/cuda_neuroevolution.cu`)

Same concept, but the entire evolutionary loop runs on the GPU, including the neural network forward pass inside the fitness function. Uses a larger network (2->8->1, 33 weights) and a population of 2048. This is the same pattern used in NEAT and other neuroevolution methods, you'd scale it to larger networks and harder tasks (CartPole, LunarLander) by swapping the fitness function.

## Building

### CPU only (no CUDA required)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMETAOPT_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build
```

### With CUDA

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build

# Linux:
./build/benchmarks/run_benchmarks
./build/benchmarks/cuda_benchmark
./build/examples/cuda_neuroevolution

# Windows (MSVC):
.\build\benchmarks\Release\run_benchmarks.exe
.\build\benchmarks\Release\cuda_benchmark.exe
.\build\examples\Release\cuda_neuroevolution.exe
```

CMake auto-detects your CUDA toolkit. The CUDA targets compile independently of the CPU targets, if your machine has nvcc but no compatible GPU at runtime, the CPU targets still build and run normally.

> Note on GPU drivers: The CUDA executables require a GPU driver version that matches or exceeds the CUDA toolkit version used at compile time. If you see `CUDA driver version is insufficient for CUDA runtime version` at runtime, update your GPU driver. The compiled code is correct, it's purely a driver compatibility issue.

### Dependencies

- A C++20 compiler (GCC 11+, Clang 14+, MSVC 19.30+)
- CMake 3.18+
- Google Test (fetched automatically)
- OpenMP (optional, detected automatically)
- CUDA Toolkit 11.0+ (optional, detected automatically)

## CUDA Design Decisions

A few notes on how the GPU backend is structured, since these are the kinds of decisions that matter in practice:

RAII device memory. The `DeviceArray<T>` wrapper in `cuda_common.cuh` handles allocation/deallocation with move semantics. No raw `cudaMalloc`/`cudaFree` in algorithm code, leaks are structurally impossible.

Per-thread cuRAND states. Each thread in the population gets its own `curandState`, initialized once at startup. This avoids serialization on RNG access and produces statistically independent sequences across threads.

Minimal host-to-device transfers. Convergence trace is sampled every N generations rather than every generation. The global best is updated on device; the host only reads it at trace points. This keeps the GPU busy instead of stalling on PCIe transfers.

Elitism as a separate kernel. Rather than complicating the breed kernel with elite-preservation logic, elites are copied in a tiny separate kernel launch. Cleaner code, negligible overhead (elite count is typically 2-10).

DE on GPU. Differential Evolution maps especially well to CUDA because trial vector generation is independent per individual with no data dependencies between threads — no sorting, no tournament trees, just arithmetic on three random population members per thread.

Separate compilation paths. CUDA files (`.cu`) only include CUDA headers. CPU files (`.cpp`) include C++20 concept headers. The two never mix in the same translation unit because nvcc supports C++17 but not C++20 concepts. This is enforced by the project structure, not by discipline.

## Tests

13 tests covering concept satisfaction, known optima, convergence behavior, and evaluation counting across all four CPU algorithms:

```
100% tests passed, 0 tests failed out of 13
```

## License

MIT
