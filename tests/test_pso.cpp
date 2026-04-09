#include <gtest/gtest.h>
#include <metaopt.hpp>

using namespace metaopt;
using namespace metaopt::problems;

TEST(PSO, MinimizesAckley2D) {
    Ackley prob(2);
    PSOConfig cfg{.swarm_size=40, .max_iterations=200, .seed=42};
    ParticleSwarm pso(prob, cfg);
    auto res = pso.run();
    EXPECT_LT(res.best_fitness, 0.5);
}

TEST(PSO, MinimizesRosenbrock2D) {
    Rosenbrock prob(2);
    PSOConfig cfg{.swarm_size=60, .max_iterations=500, .v_clamp=2.0, .seed=42};
    ParticleSwarm pso(prob, cfg);
    auto res = pso.run();
    EXPECT_LT(res.best_fitness, 1.0);
}
