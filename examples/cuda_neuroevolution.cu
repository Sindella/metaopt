/// @file cuda_neuroevolution.cu
/// @brief evolve neural network weights on GPU using CUDA GA

#include <metaopt/cuda/cuda_ga.cuh>
#include <metaopt/cuda/cuda_common.cuh>
#include <cstdio>
#include <cmath>
#include <vector>

// network architecture constants 

constexpr int NET_IN   = 2;
constexpr int NET_HID  = 8;
constexpr int NET_OUT  = 1;
constexpr int GENOME_SIZE = NET_HID * NET_IN + NET_HID + NET_OUT * NET_HID + NET_OUT; // = 16 + 8 + 8 + 1 = 33

//  CUDA problem: XOR Neuroevolution 

struct CudaXORNeuro {
    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = -3.0;
        hi =  3.0;
    }

    /// forward pass of the neural network on device
    /// genome layout: [w_ih (IN*HID), b_h (HID), w_ho (HID*OUT), b_o (OUT)]
    static __device__ double forward(const double* g, double x0, double x1) {
        // hidden layer tanh activation
        double h[NET_HID];
        for (int j = 0; j < NET_HID; ++j) {
            h[j] = g[j * NET_IN + 0] * x0
                 + g[j * NET_IN + 1] * x1
                 + g[NET_HID * NET_IN + j];  // bias
            h[j] = tanh(h[j]);
        }

        // output layer sigmoid activation
        int offset = NET_HID * NET_IN + NET_HID;
        double o = 0.0;
        for (int j = 0; j < NET_HID; ++j)
            o += g[offset + j] * h[j];
        o += g[offset + NET_HID];  // output bias

        return 1.0 / (1.0 + exp(-o));  // sigmoid
    }

    /// fitness = mean squared error on XOR truth table
    /// lower is better, this is a minimization problem
    static __device__ double evaluate(const double* genome, int dims) {
        // XOR training data
        const double inputs[4][2] = {{0,0}, {0,1}, {1,0}, {1,1}};
        const double targets[4]   = { 0,     1,     1,     0   };

        double mse = 0.0;
        for (int i = 0; i < 4; ++i) {
            double pred = forward(genome, inputs[i][0], inputs[i][1]);
            double err = pred - targets[i];
            mse += err * err;
        }
        return mse / 4.0;
    }
};

//  host-side forward pass (for printing predictions) 

double host_forward(const double* g, double x0, double x1) {
    double h[NET_HID];
    for (int j = 0; j < NET_HID; ++j) {
        h[j] = g[j * NET_IN + 0] * x0
             + g[j * NET_IN + 1] * x1
             + g[NET_HID * NET_IN + j];
        h[j] = std::tanh(h[j]);
    }

    int offset = NET_HID * NET_IN + NET_HID;
    double o = 0.0;
    for (int j = 0; j < NET_HID; ++j)
        o += g[offset + j] * h[j];
    o += g[offset + NET_HID];

    return 1.0 / (1.0 + std::exp(-o));
}

// main 

int main() {
    try {
        // validate GPU 
        int device_count = 0;
        cudaGetDeviceCount(&device_count);
        if (device_count == 0) {
            std::fprintf(stderr, "Error: No CUDA-capable GPU found.\n");
            return 1;
        }

        std::printf("================================================================\n");
        std::printf("  CUDA Neuroevolution -- XOR Network Training\n");
        std::printf("  Network: %d -> %d (tanh) -> %d (sigmoid)\n",
                    NET_IN, NET_HID, NET_OUT);
        std::printf("  Genome:  %d parameters\n", GENOME_SIZE);
        std::printf("  Device:  %s\n", metaopt::cuda::device_name().c_str());
        std::printf("================================================================\n\n");

        // configure GA 
        metaopt::cuda::CudaGAConfig cfg{};
        cfg.population_size = 2048;
        cfg.dims            = GENOME_SIZE;
        cfg.max_generations = 500;
        cfg.elite_count     = 4;
        cfg.mutation_rate   = 0.3;
        cfg.mutation_sigma  = 0.4;
        cfg.crossover_rate  = 0.7;
        cfg.tournament_size = 4;
        cfg.seed            = 123;
        cfg.verbose         = true;

        // run evolution 
        metaopt::cuda::CudaGA<CudaXORNeuro> ga(cfg);
        auto result = ga.run();

        // results 
        std::printf("\n== Results ===================================================\n");
        std::printf("  Best MSE      : %.8f\n", result.best_fitness);
        std::printf("  Evaluations   : %zu\n",  result.evaluations);
        std::printf("  Time          : %.2f ms\n", result.elapsed_ms);
        std::printf("  Population    : %d (on GPU)\n", cfg.population_size);

        // predictions 
        if (result.best_solution.empty()) {
            std::fprintf(stderr, "Error: No solution found.\n");
            return 1;
        }

        std::printf("\n  Predictions:\n");
        const double* w = result.best_solution.data();
        bool all_correct = true;
        for (int a = 0; a <= 1; ++a) {
            for (int b = 0; b <= 1; ++b) {
                double pred = host_forward(w, a, b);
                int expected = a ^ b;
                bool correct = (pred > 0.5) == (expected == 1);
                if (!correct) all_correct = false;
                std::printf("    %d XOR %d = %.6f  (expected %d) %s\n",
                            a, b, pred, expected,
                            correct ? "[OK]" : "[FAIL]");
            }
        }

        std::printf("\n  Status: %s\n",
                    all_correct ? "ALL CORRECT"
                                : "SOME INCORRECT - try more generations");

        // convergence summary 
        if (!result.trace.empty()) {
            std::printf("\n  Convergence trace (sampled):\n");
            std::printf("  %6s  %12s  %12s  %10s\n", "Gen", "Best", "Mean", "Time(ms)");
            for (const auto& t : result.trace) {
                if (t.gen % 50 == 0 || t.gen == cfg.max_generations - 1)
                    std::printf("  %6d  %12.8f  %12.6f  %10.2f\n",
                                t.gen, t.best, t.mean, t.ms);
            }
        }

        return all_correct ? 0 : 1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
