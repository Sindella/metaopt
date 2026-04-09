#pragma once
/// @file differential_evolution.hpp
/// @brief differential Evolution (DE/rand/1/bin) with OpenMP-parallel evaluation
///
/// DE is often the strongest performer on continuous optimization problems
/// unlike GA, it uses vector differences between population members to drive mutation, which gives it a self-adaptive step size property, 
/// large steps early when the population is spread out, small steps late as it converges

#include "metaopt/core.hpp"
#include <algorithm>
#include <cmath>

namespace metaopt {

struct DEConfig {
    std::size_t population_size  = 100;
    std::size_t max_generations  = 500;
    double      F                = 0.8;    // differential weight (mutation scale)
    double      CR               = 0.9;    // crossover probability
    unsigned    seed             = 0;
};

/// requires solution_type = vector<double> and bounds()
template <typename Prob>
    requires Problem<Prob> &&
             requires(const Prob& p) {
                 { p.bounds() } -> std::same_as<
                     std::vector<std::pair<double,double>> const&>;
             }
class DifferentialEvolution {
public:
    using Sol = std::vector<double>;

    DifferentialEvolution(const Prob& prob, DEConfig cfg = {})
        : prob_(prob), cfg_(cfg)
    {
        rng_.seed(cfg_.seed ? cfg_.seed : std::random_device{}());
    }

    OptResult<Sol> run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const auto& bounds = prob_.bounds();
        const std::size_t D = bounds.size();
        const std::size_t NP = cfg_.population_size;

        OptResult<Sol> result;
        result.best_fitness = worst_fitness(Prob::goal);

        //  initialize population 
        std::vector<Sol> pop(NP);
        std::vector<double> fitness(NP);

        for (std::size_t i = 0; i < NP; ++i)
            pop[i] = prob_.random_solution(rng_);

        // evaluate initial population
        {
            const int np = static_cast<int>(NP);
            #ifdef METAOPT_USE_OPENMP
            #pragma omp parallel for schedule(dynamic)
            #endif
            for (int i = 0; i < np; ++i)
                fitness[i] = prob_.evaluate(pop[i]);
        }
        result.evaluations += NP;

        // find initial best
        for (std::size_t i = 0; i < NP; ++i) {
            if (is_better(fitness[i], result.best_fitness, Prob::goal)) {
                result.best_fitness = fitness[i];
                result.best_solution = pop[i];
            }
        }

        // main generational loop 
        std::vector<Sol> trial_pop(NP);
        std::vector<double> trial_fitness(NP);

        for (std::size_t gen = 0; gen < cfg_.max_generations; ++gen) {
            // generate trial vectors
            std::uniform_int_distribution<std::size_t> idx_dist(0, NP - 1);
            std::uniform_int_distribution<std::size_t> dim_dist(0, D - 1);
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            for (std::size_t i = 0; i < NP; ++i) {
                // pick 3 distinct individuals != i
                std::size_t r1, r2, r3;
                do { r1 = idx_dist(rng_); } while (r1 == i);
                do { r2 = idx_dist(rng_); } while (r2 == i || r2 == r1);
                do { r3 = idx_dist(rng_); } while (r3 == i || r3 == r1 || r3 == r2);

                // DE/rand/1/bin
                std::size_t j_rand = dim_dist(rng_);
                trial_pop[i].resize(D);

                for (std::size_t j = 0; j < D; ++j) {
                    if (u01(rng_) < cfg_.CR || j == j_rand) {
                        // mutant vector: x_r1 + F * (x_r2 - x_r3)
                        double v = pop[r1][j] + cfg_.F * (pop[r2][j] - pop[r3][j]);
                        // clamp to bounds
                        v = std::clamp(v, bounds[j].first, bounds[j].second);
                        trial_pop[i][j] = v;
                    } else {
                        trial_pop[i][j] = pop[i][j];
                    }
                }
            }

            // evaluate trial population in parallel
            {
                const int np = static_cast<int>(NP);
                #ifdef METAOPT_USE_OPENMP
                #pragma omp parallel for schedule(dynamic)
                #endif
                for (int i = 0; i < np; ++i)
                    trial_fitness[i] = prob_.evaluate(trial_pop[i]);
            }
            result.evaluations += NP;

            // greedy selection: keep trial if it's at least as good
            double sum = 0.0;
            for (std::size_t i = 0; i < NP; ++i) {
                if (is_better(trial_fitness[i], fitness[i], Prob::goal) ||
                    trial_fitness[i] == fitness[i]) {
                    pop[i] = std::move(trial_pop[i]);
                    fitness[i] = trial_fitness[i];
                }
                sum += fitness[i];

                if (is_better(fitness[i], result.best_fitness, Prob::goal)) {
                    result.best_fitness = fitness[i];
                    result.best_solution = pop[i];
                }
            }

            auto now = Clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            result.trace.push_back({gen, result.best_fitness,
                                    sum / static_cast<double>(NP), ms});
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    Prob       prob_;
    DEConfig   cfg_;
    std::mt19937 rng_;
};

} // namespace metaopt
