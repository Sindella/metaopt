#pragma once
/// @file simulated_annealing.hpp
/// @brief simulated Annealing with pluggable neighbor / cooling schedule.

#include "metaopt/core.hpp"
#include <cmath>

namespace metaopt {

struct SAConfig {
    double      initial_temp     = 100.0;
    double      final_temp       = 1e-6;
    double      cooling_rate     = 0.995;   // geometric: T *= cooling_rate
    std::size_t steps_per_temp   = 50;
    std::size_t max_evaluations  = 500'000;
    unsigned    seed             = 0;
};

/// default neighbor: gaussian perturbation (requires vector<double>).
struct GaussianNeighbor {
    double sigma = 0.3;
    std::vector<double> operator()(const std::vector<double>& s, std::mt19937& rng) const {
        std::normal_distribution<double> dist(0.0, sigma);
        auto n = s;
        for (auto& x : n) x += dist(rng);
        return n;
    }
};

template <
    Problem Prob,
    typename Neighbor = GaussianNeighbor
>
class SimulatedAnnealing {
public:
    using Sol = typename Prob::solution_type;

    SimulatedAnnealing(const Prob& prob, SAConfig cfg = {}, Neighbor nbr = {})
        : prob_(prob), cfg_(cfg), nbr_(std::move(nbr))
    {
        rng_.seed(cfg_.seed ? cfg_.seed : std::random_device{}());
    }

    OptResult<Sol> run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        OptResult<Sol> result;
        result.best_fitness = worst_fitness(Prob::goal);

        Sol current = prob_.random_solution(rng_);
        double current_fit = prob_.evaluate(current);
        result.evaluations = 1;

        result.best_solution = current;
        result.best_fitness  = current_fit;

        double T = cfg_.initial_temp;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::size_t gen = 0;

        while (T > cfg_.final_temp && result.evaluations < cfg_.max_evaluations) {
            for (std::size_t step = 0; step < cfg_.steps_per_temp; ++step) {
                Sol neighbor = nbr_(current, rng_);
                double nbr_fit = prob_.evaluate(neighbor);
                ++result.evaluations;

                double delta = Prob::goal == Goal::Minimize
                    ? nbr_fit - current_fit
                    : current_fit - nbr_fit;

                if (delta < 0.0 || u01(rng_) < std::exp(-delta / T)) {
                    current     = std::move(neighbor);
                    current_fit = nbr_fit;
                }

                if (is_better(current_fit, result.best_fitness, Prob::goal)) {
                    result.best_solution = current;
                    result.best_fitness  = current_fit;
                }
            }

            auto now = Clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            result.trace.push_back({gen++, result.best_fitness, current_fit, ms});
            T *= cfg_.cooling_rate;
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    Prob       prob_;
    SAConfig   cfg_;
    Neighbor   nbr_;
    std::mt19937 rng_;
};

} // namespace metaopt
