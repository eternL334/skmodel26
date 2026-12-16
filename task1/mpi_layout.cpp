#include "mpi_solver.h"
#include "mpi_profile.h"
#include "mpi_layout.h"
#include "placement.h"
#include <cmath>
#include <iomanip>
#include <iostream>

template<class Mesh>
void measure(Mesh &g, int rank, int nx, int ny, int steps, const std::string &prefix) {
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    Result r = solve(g,1e-8,steps);
    double seconds = MPI_Wtime()-start;
    const MpiProfile &t = mpi_profile();
    int it = static_cast<int>(r.history.size());
    if (r.restarts || !std::isfinite(r.relative_residual) || it == 0 ||
        (steps ? (it != steps || r.converged) : (!r.converged || r.relative_residual >= 1e-8)))
        throw std::runtime_error("Unexpected PCG result");

    std::ostringstream name;
    name << prefix << "_rank" << rank << ".txt";
    std::ofstream out(name.str().c_str());
    out << "rank nx ny iterations converged step residual solve_s loop_s stencil_s update_s "
        << "direction_s exchange_x_s exchange_y_s allreduce_s"
        << " b_mod inv_mod w_mod trial_mod p_mod r_mod z_mod ap_mod";
    out << '\n' << std::setprecision(17)
        << rank << ' ' << nx << ' ' << ny << ' ' << it << ' ' << r.converged
        << ' ' << r.history.back().step << ' ' << r.relative_residual
        << ' ' << seconds << ' ' << t.loop << ' ' << t.stencil << ' ' << t.vectors
        << ' ' << work_layout().direction
        << ' ' << t.exchange_x << ' ' << t.exchange_y << ' ' << t.allreduce;
    for (unsigned offset : work_layout().offsets) out << ' ' << offset;
    out << '\n';
    out.close();
    if (!out) throw std::runtime_error("Cannot write profile");
    if (steps) {
        std::ofstream field((name.str()+".bin").c_str(),std::ios::binary);
        field.write(reinterpret_cast<const char*>(r.w.data()),r.w.size()*sizeof(double));
        field.close();
        if (!field) throw std::runtime_error("Cannot write test field");
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc,&argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        if (argc != 5) throw std::invalid_argument("Expected mode M N prefix");
        std::string mode = argv[1];
        int m = std::atoi(argv[2]), n = std::atoi(argv[3]);
        bool full = mode == "seq" || mode == "mpi";
#ifdef TASK1_PADDED
        if (mode != "padded" && mode != "shifted") throw std::invalid_argument("Invalid layout");
        work_layout().step = mode == "shifted" ? 16 : 0;
#else
        if (!full && mode != "native") throw std::invalid_argument("Invalid reference");
#endif
        if (size != (full ? 1 : 4)) throw std::invalid_argument("Wrong number of MPI processes");
        measure_team(rank);
        if (mode == "seq") {
            Grid g(m,n);
            measure(g,rank,m-1,n-1,0,argv[4]);
        } else {
            LocalGrid g(m,n,MPI_COMM_WORLD);
            measure(g,rank,g.nx,g.ny,full ? 0 : 100,argv[4]);
        }
    } catch (const std::exception &e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
