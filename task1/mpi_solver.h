#ifndef MPI_SOLVER_H
#define MPI_SOLVER_H

#include "solver.h"
#include "partition.h"
#include <mpi.h>
#include <cstdint>

struct MpiBuffer {
    std::vector<double> data;
    std::size_t offset, stride;

    void allocate(const std::vector<double> &b, int first, int count) {
        const std::size_t page = 65536/sizeof(double);
        const std::size_t shift = 128/sizeof(double);
        stride = (b.size()+page-1)/page*page + shift;
        data.resize(page + (count-1)*stride + b.size());
        std::uintptr_t diff = reinterpret_cast<std::uintptr_t>(b.data())
                            - reinterpret_cast<std::uintptr_t>(data.data());
        offset = (diff/sizeof(double) + first*shift)%page;
    }

    double *start(int i) { return data.data()+offset+i*stride; }
};

struct MpiWork {
    MpiBuffer buffer;
    double *w, *trial, *r, *p, *ap, *z;
    explicit MpiWork(const std::vector<double> &b);
    MpiWork(const MpiWork &) = delete;
    MpiWork &operator=(const MpiWork &) = delete;
};

struct LocalGrid {
    int M, N, rank, processes, px, py, cx, cy;
    int nx, ny, x0, y0, size;
    int left, right, down, up;
    double hx, hy, eps;
    Range xr, yr;
    MPI_Comm comm;
    MPI_Datatype column;
#if defined(TASK1_LAYOUT) || defined(TASK1_NATIVE)
    std::vector<double> theta, q, diag, inv_diag, b;
#else
    std::vector<double> theta, q, b;
    MpiBuffer coefficients_buffer;
    double *diag, *inv_diag;
#endif
    std::vector<double> halo_left, halo_right, halo_down, halo_up;

    LocalGrid(int m, int n, MPI_Comm world);
    ~LocalGrid();
    LocalGrid(const LocalGrid &) = delete;
    LocalGrid &operator=(const LocalGrid &) = delete;
};

void apply_A(LocalGrid &g, const std::vector<double> &v, std::vector<double> &out);
double dot(const LocalGrid &g, const std::vector<double> &a,
           const std::vector<double> &b);
Result solve(LocalGrid &g, double delta, int max_iter = 0);
std::vector<double> gather_solution(const LocalGrid &g, const std::vector<double> &v,
                                    std::vector<int> &layout, bool field = true);

#endif
