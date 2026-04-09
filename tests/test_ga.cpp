#include <gtest/gtest.h>
#include <metaopt.hpp>

using namespace metaopt;
using namespace metaopt::problems;

TEST(GA, MinimizesRastrigin2D) {
    Rastrigin prob(2);
    GAConfig cfg{.population_size=80, .max_generations=300, .seed=42};
    GeneticAlgorithm ga(prob, cfg);
    auto res = ga.run();
    EXPECT_LT(res.best_fitness, 20.0);  // convergence varies by platform/RNG
}

TEST(GA, ProducesTrace) {
    Rastrigin prob(2);
    GAConfig cfg{.population_size=20, .max_generations=10, .seed=1};
    GeneticAlgorithm ga(prob, cfg);
    auto res = ga.run();
    EXPECT_EQ(res.trace.size(), 10u);
    // fitness should be non-increasing (best)
    for (std::size_t i = 1; i < res.trace.size(); ++i)
        EXPECT_LE(res.trace[i].best_fitness, res.trace[i-1].best_fitness + 1e-12);
}
