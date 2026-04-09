#pragma once
/// @file core.hpp
/// @brief foundational types, concepts, and result structures for metaopt

#include <cstddef>
#include <chrono>
#include <concepts>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace metaopt {

// optimization direction 

enum class Goal { Minimize, Maximize };

// result of a single evaluation 

template <typename Solution>
struct Evaluation {
    Solution solution;
    double  fitness;
};

// convergence trace point 

struct TracePoint {
    std::size_t generation;
    double      best_fitness;
    double      mean_fitness;
    double      elapsed_ms;
};

// full optimization result 

template <typename Solution>
struct OptResult {
    Solution                best_solution;
    double                  best_fitness = std::numeric_limits<double>::infinity();
    std::size_t             evaluations  = 0;
    double                  elapsed_ms   = 0.0;
    std::vector<TracePoint> trace;
};

template <typename P>
concept Problem = requires(const P& p, std::mt19937& rng) {
    typename P::solution_type;
    { P::goal } -> std::convertible_to<Goal>;
    { p.evaluate(std::declval<const typename P::solution_type&>()) } -> std::convertible_to<double>;
    { p.random_solution(rng) } -> std::same_as<typename P::solution_type>;
};

// concept: mutator 
/// optional customization point for GA / SA — mutate a solution in-place

template <typename M, typename Sol>
concept Mutator = requires(M& m, Sol& s, std::mt19937& rng) {
    { m(s, rng) } -> std::same_as<void>;
};

// concept: crossover 

template <typename C, typename Sol>
concept Crossover = requires(C& c, const Sol& a, const Sol& b, std::mt19937& rng) {
    { c(a, b, rng) } -> std::same_as<Sol>;
};

// fitness comparison helper 

constexpr bool is_better(double a, double b, Goal g) noexcept {
    return g == Goal::Minimize ? a < b : a > b;
}

constexpr double worst_fitness(Goal g) noexcept {
    return g == Goal::Minimize
        ?  std::numeric_limits<double>::infinity()
        : -std::numeric_limits<double>::infinity();
}

// thread-local RNG helper 

inline std::mt19937& thread_rng() {
    thread_local std::mt19937 rng{std::random_device{}()};
    return rng;
}

} // namespace metaopt
