#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "solver.h"
#include <chrono>
#include <string>
#ifdef USE_CUDA
#include "gpu_grid.h"
#elif defined(USE_MPI)
#include "mpi_solver.h"
typedef LocalGrid Mesh;
#else
typedef Grid Mesh;
#endif

inline double now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Options {
    int m, n, steps, limit;
    bool profile, zero, reject;
    std::string prefix;
};

struct Times {
    double total, init, grid, solve, setup, loop, check, cleanup, finalize;
    double grid_kernel, initial, stencil, update, rollback, direction, residual, reduction;
    double pack, exchange, allreduce, h2d, d2h;
    double input_copy, output_copy, halo_upload, halo_download, sums_copy;
    unsigned long long bytes, available;
    int allowed_cpus;
    std::string device;
};

Result benchmark(Mesh &g, const Options &opt, Times &t);
#ifdef USE_CUDA
void select_gpu(int rank, int processes, Times &t);
void finish_gpu();
#endif

#endif
