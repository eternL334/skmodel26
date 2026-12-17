#ifndef GPU_GRID_H
#define GPU_GRID_H

#include "partition.h"
#include <mpi.h>
#include <algorithm>
#include <vector>

struct Mesh {
    int M, N, rank, processes, px, nx, ny, x0, y0, size;
    double hx, hy;
    MPI_Comm comm;

    Mesh(int m, int n, MPI_Comm world) : M(m), N(n), hx(5.0/m), hy(5.0/n), comm(world) {
        MPI_Comm_size(comm,&processes);
        MPI_Comm_rank(comm,&rank);
        Partition part = choose_partition(M,N,processes);
        px = part.px;
        Range x = split_axis(M,px,rank%px);
        Range y = split_axis(N,part.py,rank/px);
        x0 = x.first;
        y0 = y.first;
        nx = x.count;
        ny = y.count;
        size = nx*ny;
    }

    void gather(std::vector<double> &local, std::vector<double> &field) const {
        if (processes == 1) {
            field.swap(local);
            return;
        }
        if (rank == 1) {
            MPI_Send(local.data(),size,MPI_DOUBLE,0,20,comm);
            return;
        }
        int stride = M-1;
        field.resize(stride*(N-1));
        for (int j = 0; j < ny; ++j)
            std::copy_n(local.data()+j*nx,nx,field.data()+j*stride);
        if (px == 1) {
            MPI_Recv(field.data()+size,stride*(N-1-ny),MPI_DOUBLE,1,20,comm,MPI_STATUS_IGNORE);
        } else {
            MPI_Datatype right;
            MPI_Type_vector(ny,stride-nx,stride,MPI_DOUBLE,&right);
            MPI_Type_commit(&right);
            MPI_Recv(field.data()+nx,1,right,1,20,comm,MPI_STATUS_IGNORE);
            MPI_Type_free(&right);
        }
    }
};

#endif
