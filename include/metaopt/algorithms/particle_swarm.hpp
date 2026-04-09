#pragma once
/// @file particle_swarm.hpp
/// @brief Particle Swarm Optimization with configurable topology.

#include "metaopt/core.hpp"
#include <algorithm>

namespace metaopt {

struct PSOConfig {
    std::size_t swarm_size       = 50;
    std::size_t max_iterations   = 1000;
    double      w                = 0.729;   // inertia
    double      c1               = 1.49445; // cognitive
    double      c2               = 1.49445; // social
    double      v_clamp          = 1.0;     // max velocity magnitude per dim
    unsigned    seed             = 0;
};

/// requires solution_type = vector<double> and bounds().
template <typename Prob>
    requires Problem<Prob> &&
             requires(const Prob& p) {
                 { p.bounds() } -> std::same_as<
                     std::vector<std::pair<double,double>> const&>;
             }
class ParticleSwarm {
public:
    using Sol = std::vector<double>;

    ParticleSwarm(const Prob& prob, PSOConfig cfg = {})
        : prob_(prob), cfg_(cfg)
    {
        rng_.seed(cfg_.seed ? cfg_.seed : std::random_device{}());
    }

    OptResult<Sol> run() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        const auto& bounds = prob_.bounds();
        const std::size_t D = bounds.size();

        OptResult<Sol> result;
        result.best_fitness = worst_fitness(Prob::goal);

        // initialize particles
        struct Particle { Sol pos, vel, pbest_pos; double pbest_fit; };
        std::vector<Particle> swarm(cfg_.swarm_size);

        std::uniform_real_distribution<double> u01(0.0, 1.0);

        for (auto& p : swarm) {
            p.pos.resize(D);
            p.vel.resize(D);
            for (std::size_t d = 0; d < D; ++d) {
                double lo = bounds[d].first, hi = bounds[d].second;
                p.pos[d] = lo + u01(rng_) * (hi - lo);
                p.vel[d] = (u01(rng_) - 0.5) * 2.0 * cfg_.v_clamp;
            }
            p.pbest_pos = p.pos;
            p.pbest_fit = worst_fitness(Prob::goal);
        }

        const auto swarm_sz = static_cast<int>(swarm.size());
        // evaluate initial
        #ifdef METAOPT_USE_OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int i = 0; i < swarm_sz; ++i) {
            double f = prob_.evaluate(swarm[i].pos);
            swarm[i].pbest_fit = f;
        }
        result.evaluations += swarm.size();

        for (auto& p : swarm) {
            if (is_better(p.pbest_fit, result.best_fitness, Prob::goal)) {
                result.best_fitness = p.pbest_fit;
                result.best_solution = p.pbest_pos;
            }
        }

        // main loop
        for (std::size_t iter = 0; iter < cfg_.max_iterations; ++iter) {
            for (auto& p : swarm) {
                for (std::size_t d = 0; d < D; ++d) {
                    double r1 = u01(rng_), r2 = u01(rng_);
                    p.vel[d] = cfg_.w * p.vel[d]
                             + cfg_.c1 * r1 * (p.pbest_pos[d] - p.pos[d])
                             + cfg_.c2 * r2 * (result.best_solution[d] - p.pos[d]);
                    p.vel[d] = std::clamp(p.vel[d], -cfg_.v_clamp, cfg_.v_clamp);
                    p.pos[d] += p.vel[d];
                    p.pos[d] = std::clamp(p.pos[d], bounds[d].first, bounds[d].second);
                }
            }

            #ifdef METAOPT_USE_OPENMP
            #pragma omp parallel for schedule(dynamic)
            #endif
            for (int i = 0; i < swarm_sz; ++i) {
                double f = prob_.evaluate(swarm[i].pos);
                if (is_better(f, swarm[i].pbest_fit, Prob::goal)) {
                    swarm[i].pbest_fit = f;
                    swarm[i].pbest_pos = swarm[i].pos;
                }
            }
            result.evaluations += swarm.size();

            for (auto& p : swarm) {
                if (is_better(p.pbest_fit, result.best_fitness, Prob::goal)) {
                    result.best_fitness = p.pbest_fit;
                    result.best_solution = p.pbest_pos;
                }
            }

            auto now = Clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            double mean = 0.0;
            for (auto& p : swarm) mean += p.pbest_fit;
            mean /= static_cast<double>(swarm.size());
            result.trace.push_back({iter, result.best_fitness, mean, ms});
        }

        auto now = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
        return result;
    }

private:
    Prob       prob_;
    PSOConfig  cfg_;
    std::mt19937 rng_;
};

} // namespace metaopt
