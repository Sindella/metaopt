#include <gtest/gtest.h>
#include <metaopt.hpp>

using namespace metaopt;
using namespace metaopt::problems;

TEST(SA, MinimizesRastrigin2D) {
    Rastrigin prob(2);
    SAConfig cfg{.initial_temp=50.0, .cooling_rate=0.999, .steps_per_temp=20,
                 .max_evaluations=100'000, .seed=42};
    SimulatedAnnealing sa(prob, cfg);
    auto res = sa.run();
    EXPECT_LT(res.best_fitness, 2.0);
}

TEST(SA, TracksEvaluations) {
    Ackley prob(2);
    SAConfig cfg{.max_evaluations=1000, .seed=1};
    SimulatedAnnealing sa(prob, cfg);
    auto res = sa.run();
    EXPECT_LE(res.evaluations, 1001u);
    EXPECT_GT(res.evaluations, 0u);
}
