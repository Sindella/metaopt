/// @file neuroevolution.cpp
/// @brief Evolve a tiny feed-forward neural network to solve XOR, demonstrating how to define a custom Problem for metaopt's GA

/// Network: 2 inputs → 4 hidden (tanh) → 1 output (sigmoid)
/// Genome:  flat vector<double> of all weights + biases  (4*2 + 4 + 1*4 + 1 = 17)

#include <metaopt.hpp>
#include <cmath>
#include <iostream>
#include <iomanip>

//  tiny NN helpers 

static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct TinyNet {
    static constexpr int IN = 2, HID = 4, OUT = 1;
    static constexpr int GENOME_SIZE = HID * IN + HID + OUT * HID + OUT; // 17

    /// decode genome → weights, run forward pass, return output
    static double forward(const std::vector<double>& g,
                          double x0, double x1) {
        int idx = 0;
        // hidden layer
        double h[HID];
        for (int j = 0; j < HID; ++j) {
            h[j] = g[idx++] * x0 + g[idx++] * x1;
            h[j] += g[HID * IN + j]; // bias
            h[j] = std::tanh(h[j]);
        }
        idx = HID * IN + HID;
        // output
        double o = 0.0;
        for (int j = 0; j < HID; ++j)
            o += g[idx++] * h[j];
        o += g[idx]; // bias
        return sigmoid(o);
    }
};

//  XOR problem definition 

struct XORProblem {
    using solution_type = std::vector<double>;
    static constexpr metaopt::Goal goal = metaopt::Goal::Minimize;

    double evaluate(const solution_type& genome) const {
        static const double data[][3] = {
            {0,0,0}, {0,1,1}, {1,0,1}, {1,1,0}
        };
        double mse = 0.0;
        for (auto& d : data) {
            double pred = TinyNet::forward(genome, d[0], d[1]);
            double err = pred - d[2];
            mse += err * err;
        }
        return mse / 4.0;
    }

    solution_type random_solution(std::mt19937& rng) const {
        std::uniform_real_distribution<double> dist(-2.0, 2.0);
        solution_type s(TinyNet::GENOME_SIZE);
        for (auto& x : s) x = dist(rng);
        return s;
    }
};

// main 

int main() {
    static_assert(metaopt::Problem<XORProblem>);

    XORProblem prob;
    metaopt::GAConfig cfg {
        .population_size = 200,
        .max_generations = 800,
        .elite_count     = 4,
        .mutation_rate   = 0.3,
        .crossover_rate  = 0.7,
        .tournament_size = 4,
        .seed            = 123,
    };
    metaopt::GaussianMutator mut{.sigma = 0.4};

    metaopt::GeneticAlgorithm ga(prob, cfg, mut);
    auto result = ga.run();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== Neuroevolution XOR ===\n"
              << "Best MSE : " << result.best_fitness << "\n"
              << "Evals    : " << result.evaluations  << "\n"
              << "Time     : " << result.elapsed_ms   << " ms\n\n";

    std::cout << "Predictions:\n";
    for (int a = 0; a <= 1; ++a)
        for (int b = 0; b <= 1; ++b)
            std::cout << "  " << a << " XOR " << b << " = "
                      << TinyNet::forward(result.best_solution, a, b)
                      << "  (expected " << (a^b) << ")\n";
}
