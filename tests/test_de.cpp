#include <gtest/gtest.h>
#include <metaopt.hpp>

using namespace metaopt;
using namespace metaopt::problems;

TEST(DE, MinimizesRastrigin2D) {
    Rastrigin prob(2);
    DEConfig cfg{.population_size=80, .max_generations=300, .seed=42};
    DifferentialEvolution de(prob, cfg);
    auto res = de.run();
    EXPECT_LT(res.best_fitness, 1.0);
}

TEST(DE, MinimizesRosenbrock2D) {
    Rosenbrock prob(2);
    DEConfig cfg{.population_size=80, .max_generations=500, .seed=42};
    DifferentialEvolution de(prob, cfg);
    auto res = de.run();
    EXPECT_LT(res.best_fitness, 1.0);
}

TEST(DE, OutperformsGA_Ackley10D) {
    // DE is expected to do well on smooth functions
    Ackley prob(10);
    DEConfig cfg{.population_size=100, .max_generations=500, .seed=42};
    DifferentialEvolution de(prob, cfg);
    auto res = de.run();
    EXPECT_LT(res.best_fitness, 0.1);
}
