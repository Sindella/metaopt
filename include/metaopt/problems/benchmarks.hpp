#pragma once
/// @file benchmarks.hpp
/// @brief standard test functions: Rastrigin, Rosenbrock, Ackley, Schwefel

#include "metaopt/core.hpp"
#include <cmath>
#include <numbers>

namespace metaopt::problems {

/// continuous bounded problem base — provides bounds() and random_solution()
class ContinuousProblem {
public:
    using solution_type = std::vector<double>;
    static constexpr Goal goal = Goal::Minimize;

    ContinuousProblem(std::size_t dims, double lo, double hi)
        : bounds_(dims, {lo, hi}) {}

    const std::vector<std::pair<double,double>>& bounds() const { return bounds_; }

    solution_type random_solution(std::mt19937& rng) const {
        solution_type s(bounds_.size());
        for (std::size_t i = 0; i < bounds_.size(); ++i) {
            std::uniform_real_distribution<double> d(bounds_[i].first, bounds_[i].second);
            s[i] = d(rng);
        }
        return s;
    }

protected:
    std::vector<std::pair<double,double>> bounds_;
};

// rastrigin  f* = 0 at origin 

class Rastrigin : public ContinuousProblem {
public:
    explicit Rastrigin(std::size_t dims = 10)
        : ContinuousProblem(dims, -5.12, 5.12) {}

    double evaluate(const solution_type& x) const {
        constexpr double A = 10.0;
        double sum = A * static_cast<double>(x.size());
        for (auto xi : x)
            sum += xi * xi - A * std::cos(2.0 * std::numbers::pi * xi);
        return sum;
    }
};

// rosenbrock  f* = 0 at (1,1,...,1)

class Rosenbrock : public ContinuousProblem {
public:
    explicit Rosenbrock(std::size_t dims = 10)
        : ContinuousProblem(dims, -5.0, 10.0) {}

    double evaluate(const solution_type& x) const {
        double sum = 0.0;
        for (std::size_t i = 0; i + 1 < x.size(); ++i) {
            double a = x[i+1] - x[i] * x[i];
            double b = 1.0 - x[i];
            sum += 100.0 * a * a + b * b;
        }
        return sum;
    }
};

// ackley  f* = 0 at origin 

class Ackley : public ContinuousProblem {
public:
    explicit Ackley(std::size_t dims = 10)
        : ContinuousProblem(dims, -5.0, 5.0) {}

    double evaluate(const solution_type& x) const {
        double n = static_cast<double>(x.size());
        double sum_sq = 0.0, sum_cos = 0.0;
        for (auto xi : x) {
            sum_sq  += xi * xi;
            sum_cos += std::cos(2.0 * std::numbers::pi * xi);
        }
        return -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / n))
               - std::exp(sum_cos / n) + 20.0 + std::numbers::e;
    }
};

// schwefel  f* = 0 at (420.9687,...) 

class Schwefel : public ContinuousProblem {
public:
    explicit Schwefel(std::size_t dims = 10)
        : ContinuousProblem(dims, -500.0, 500.0) {}

    double evaluate(const solution_type& x) const {
        double n = static_cast<double>(x.size());
        double sum = 0.0;
        for (auto xi : x)
            sum += xi * std::sin(std::sqrt(std::abs(xi)));
        return 418.9829 * n - sum;
    }
};

} // namespace metaopt::problems
