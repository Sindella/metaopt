#pragma once
/// @file genetic_algorithm.hpp
/// @brief fully-templated Genetic Algorithm with OpenMP-parallel evaluation

#include "metaopt/core.hpp"
#include <algorithm>
#include <numeric>

namespace metaopt {

// GA configuration 

struct GAConfig {
    std::size_t population_size  = 100;
    std::size_t max_generations  = 500;
    std::size_t elite_count      = 2;
    double      mutation_rate    = 0.1;
    double      crossover_rate   = 0.8;
    std::size_t tournament_size  = 3;
    unsigned    seed             = 0; // 0 = random
};

// default operators for vector<double> 

struct GaussianMutator {
    double sigma = 0.1;
    void operator()(std::vector<double>& s, std::mt19937& rng) const {
        std::normal_distribution<double> dist(0.0, sigma);
        for (auto& x : s) x += dist(rng);
    }
};

struct UniformCrossover {
    std::vector<double> operator()(
        const std::vector<double>& a,
        const std::vector<double>& b,
        std::mt19937& rng
    ) const {
        std::vector<double> child(a.size());
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        for (std::size_t i = 0; i < a.size(); ++i)
            child[i] = coin(rng) < 0.5 ? a[i] : b[i];
        return child;
    }
};

// GA engine 

template <
    Problem   Prob,
    Mutator<typename Prob::solution_type>   Mut  = GaussianMutator,
    Crossover<typename Prob::solution_type> Cross = UniformCrossover
>
class GeneticAlgorithm {
public:
    using Sol = typename Prob::solution_type;

    GeneticAlgorithm(const Prob& prob, GAConfig cfg = {},
                     Mut mut = {}, Cross cross = {})
        : prob_(prob), cfg_(cfg), mut_(std::move(mut)), cross_(std::move(cross))
    {
        rng_.seed(cfg_.seed ? cfg_.seed : std::random_device{}());
    }

    OptResult<Sol> run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        OptResult<Sol> result;
        result.best_fitness = worst_fitness(Prob::goal);

        // initialize population
        std::vector<Evaluation<Sol>> pop(cfg_.population_size);
        for (auto& ind : pop)
            ind.solution = prob_.random_solution(rng_);

        evaluate_population(pop);
        result.evaluations += pop.size();
        sort_population(pop);
        update_best(result, pop[0]);

        for (std::size_t gen = 0; gen < cfg_.max_generations; ++gen) {
            std::vector<Evaluation<Sol>> next;
            next.reserve(cfg_.population_size);

            // elitism
            for (std::size_t i = 0; i < cfg_.elite_count && i < pop.size(); ++i)
                next.push_back(pop[i]);

            // breed
            std::uniform_real_distribution<double> coin(0.0, 1.0);
            while (next.size() < cfg_.population_size) {
                auto& p1 = tournament_select(pop);
                auto& p2 = tournament_select(pop);

                Sol child = coin(rng_) < cfg_.crossover_rate
                    ? cross_(p1.solution, p2.solution, rng_)
                    : p1.solution;

                if (coin(rng_) < cfg_.mutation_rate)
                    mut_(child, rng_);

                next.push_back({std::move(child), 0.0});
            }

            evaluate_population(next);
            result.evaluations += next.size();
            sort_population(next);
            update_best(result, next[0]);
            pop = std::move(next);

            auto now = Clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            double mean = 0.0;
            for (auto& e : pop) mean += e.fitness;
            mean /= static_cast<double>(pop.size());
            result.trace.push_back({gen, result.best_fitness, mean, ms});
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    void evaluate_population(std::vector<Evaluation<Sol>>& pop) {
        const auto pop_sz = static_cast<int>(pop.size());
        #ifdef METAOPT_USE_OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int i = 0; i < pop_sz; ++i)
            pop[i].fitness = prob_.evaluate(pop[i].solution);
    }

    void sort_population(std::vector<Evaluation<Sol>>& pop) {
        if constexpr (Prob::goal == Goal::Minimize)
            std::sort(pop.begin(), pop.end(),
                      [](auto& a, auto& b){ return a.fitness < b.fitness; });
        else
            std::sort(pop.begin(), pop.end(),
                      [](auto& a, auto& b){ return a.fitness > b.fitness; });
    }

    const Evaluation<Sol>& tournament_select(const std::vector<Evaluation<Sol>>& pop) {
        std::uniform_int_distribution<std::size_t> dist(0, pop.size() - 1);
        std::size_t best = dist(rng_);
        for (std::size_t t = 1; t < cfg_.tournament_size; ++t) {
            std::size_t idx = dist(rng_);
            if (is_better(pop[idx].fitness, pop[best].fitness, Prob::goal))
                best = idx;
        }
        return pop[best];
    }

    void update_best(OptResult<Sol>& result, const Evaluation<Sol>& candidate) {
        if (is_better(candidate.fitness, result.best_fitness, Prob::goal)) {
            result.best_fitness = candidate.fitness;
            result.best_solution = candidate.solution;
        }
    }

    Prob       prob_;
    GAConfig   cfg_;
    Mut        mut_;
    Cross      cross_;
    std::mt19937 rng_;
};

} // namespace metaopt
