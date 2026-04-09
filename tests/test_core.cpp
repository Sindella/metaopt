#include <gtest/gtest.h>
#include <metaopt.hpp>

using namespace metaopt;
using namespace metaopt::problems;

TEST(Core, RastriginSatisfiesProblemConcept) {
    static_assert(Problem<Rastrigin>);
    static_assert(Problem<Rosenbrock>);
    static_assert(Problem<Ackley>);
    static_assert(Problem<Schwefel>);
}

TEST(Core, IsBetter) {
    EXPECT_TRUE(is_better(1.0, 2.0, Goal::Minimize));
    EXPECT_FALSE(is_better(2.0, 1.0, Goal::Minimize));
    EXPECT_TRUE(is_better(2.0, 1.0, Goal::Maximize));
}

TEST(Core, RastriginOptimum) {
    Rastrigin r(5);
    std::vector<double> origin(5, 0.0);
    EXPECT_NEAR(r.evaluate(origin), 0.0, 1e-12);
}

TEST(Core, RosenbrockOptimum) {
    Rosenbrock r(5);
    std::vector<double> ones(5, 1.0);
    EXPECT_NEAR(r.evaluate(ones), 0.0, 1e-12);
}
