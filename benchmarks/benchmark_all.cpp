#include <metaopt.hpp>
#include <iostream>
#include <iomanip>
#include <string>

using namespace metaopt;
using namespace metaopt::problems;

template <Problem Prob>
void bench_ga(const std::string& name, Prob prob) {
    GAConfig cfg{.population_size=100, .max_generations=500, .seed=42};
    GeneticAlgorithm ga(prob, cfg, GaussianMutator{.sigma=0.2});
    auto res = ga.run();
    std::cout << "GA," << name << "," << res.best_fitness
              << "," << res.evaluations << "," << res.elapsed_ms << "\n";
}

template <typename Prob>
    requires Problem<Prob> && requires(const Prob& p) { p.bounds(); }
void bench_pso(const std::string& name, Prob prob) {
    PSOConfig cfg{.swarm_size=60, .max_iterations=500, .seed=42};
    ParticleSwarm pso(prob, cfg);
    auto res = pso.run();
    std::cout << "PSO," << name << "," << res.best_fitness
              << "," << res.evaluations << "," << res.elapsed_ms << "\n";
}

template <Problem Prob>
void bench_sa(const std::string& name, Prob prob) {
    SAConfig cfg{.initial_temp=100.0, .cooling_rate=0.999,
                 .steps_per_temp=30, .max_evaluations=200'000, .seed=42};
    SimulatedAnnealing sa(prob, cfg);
    auto res = sa.run();
    std::cout << "SA," << name << "," << res.best_fitness
              << "," << res.evaluations << "," << res.elapsed_ms << "\n";
}

template <typename Prob>
    requires Problem<Prob> && requires(const Prob& p) { p.bounds(); }
void bench_de(const std::string& name, Prob prob) {
    DEConfig cfg{.population_size=100, .max_generations=500, .seed=42};
    DifferentialEvolution de(prob, cfg);
    auto res = de.run();
    std::cout << "DE," << name << "," << res.best_fitness
              << "," << res.evaluations << "," << res.elapsed_ms << "\n";
}

int main() {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "algorithm,problem,best_fitness,evaluations,elapsed_ms\n";

    constexpr std::size_t D = 10;
    bench_ga ("Rastrigin",  Rastrigin(D));   bench_pso("Rastrigin",  Rastrigin(D));   bench_sa("Rastrigin",  Rastrigin(D));   bench_de("Rastrigin",  Rastrigin(D));
    bench_ga ("Rosenbrock", Rosenbrock(D));  bench_pso("Rosenbrock", Rosenbrock(D));  bench_sa("Rosenbrock", Rosenbrock(D));  bench_de("Rosenbrock", Rosenbrock(D));
    bench_ga ("Ackley",     Ackley(D));      bench_pso("Ackley",     Ackley(D));      bench_sa("Ackley",     Ackley(D));      bench_de("Ackley",     Ackley(D));
    bench_ga ("Schwefel",   Schwefel(D));    bench_pso("Schwefel",   Schwefel(D));    bench_sa("Schwefel",   Schwefel(D));    bench_de("Schwefel",   Schwefel(D));
}
