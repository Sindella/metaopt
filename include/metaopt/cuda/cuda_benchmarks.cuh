#pragma once
/// @file cuda_benchmarks.cuh
/// @brief device-side implementations of standard test functions
///
/// each problem struct exposes:
///   __device__ static double evaluate(const double* x, int dims)
///   static void get_bounds(double& lo, double& hi)

#include <cmath>

namespace metaopt::cuda::problems {

// rastrigin  f* = 0 at origin 

struct CudaRastrigin {
    static constexpr double LO = -5.12, HI = 5.12;

    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = LO; hi = HI;
    }

    static __device__ double evaluate(const double* x, int dims) {
        constexpr double A  = 10.0;
        constexpr double PI = 3.14159265358979323846;
        double sum = A * dims;
        for (int i = 0; i < dims; ++i)
            sum += x[i] * x[i] - A * cos(2.0 * PI * x[i]);
        return sum;
    }
};

// rosenbrock  f* = 0 at (1,...,1)

struct CudaRosenbrock {
    static constexpr double LO = -5.0, HI = 10.0;

    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = LO; hi = HI;
    }

    static __device__ double evaluate(const double* x, int dims) {
        double sum = 0.0;
        for (int i = 0; i < dims - 1; ++i) {
            double a = x[i + 1] - x[i] * x[i];
            double b = 1.0 - x[i];
            sum += 100.0 * a * a + b * b;
        }
        return sum;
    }
};

// ackley  f* = 0 at origin 

struct CudaAckley {
    static constexpr double LO = -5.0, HI = 5.0;

    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = LO; hi = HI;
    }

    static __device__ double evaluate(const double* x, int dims) {
        constexpr double PI = 3.14159265358979323846;
        constexpr double E  = 2.71828182845904523536;
        double sum_sq = 0.0, sum_cos = 0.0;
        for (int i = 0; i < dims; ++i) {
            sum_sq  += x[i] * x[i];
            sum_cos += cos(2.0 * PI * x[i]);
        }
        double n = (double)dims;
        return -20.0 * exp(-0.2 * sqrt(sum_sq / n))
               - exp(sum_cos / n) + 20.0 + E;
    }
};

// schwefel  f* ≈ 0 at (420.9687,...) 

struct CudaSchwefel {
    static constexpr double LO = -500.0, HI = 500.0;

    static __host__ __device__ void get_bounds(double& lo, double& hi) {
        lo = LO; hi = HI;
    }

    static __device__ double evaluate(const double* x, int dims) {
        double n = (double)dims;
        double sum = 0.0;
        for (int i = 0; i < dims; ++i)
            sum += x[i] * sin(sqrt(fabs(x[i])));
        return 418.9829 * n - sum;
    }
};

} // namespace metaopt::cuda::problems
