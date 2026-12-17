#include "benchmark.h"
#include "placement.h"
#include "history.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <unistd.h>

#if defined(_OPENMP) && defined(__linux__)
int bind_threads() {
    omp_set_dynamic(0);
    cpu_set_t mask;
    if (sched_getaffinity(0,sizeof(mask),&mask))
        throw std::runtime_error("Cannot read allowed CPUs");
    std::vector<int> cpus;
    std::set<std::pair<int,int> > cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu,&mask)) continue;
        std::ostringstream path;
        path << "/sys/devices/system/cpu/cpu" << cpu << "/topology/";
        int socket, core;
        std::ifstream package((path.str()+"physical_package_id").c_str());
        std::ifstream id((path.str()+"core_id").c_str());
        if (!(package >> socket) || !(id >> core))
            throw std::runtime_error("Cannot read core topology");
#ifdef USE_MPI
        cores.insert(std::make_pair(socket,core));
        cpus.push_back(cpu);
#else
        if (cores.insert(std::make_pair(socket,core)).second) cpus.push_back(cpu);
#endif
    }
#ifdef USE_MPI
    if (cores.size() != 1) throw std::runtime_error("Expected one core per hybrid rank");
#else
    if (cpus.size() < (size_t)omp_get_max_threads())
        throw std::runtime_error("Insufficient CPUs for OpenMP");
#endif
    int failed = 0;
#pragma omp parallel reduction(+:failed)
    {
        cpu_set_t pin;
        CPU_ZERO(&pin);
        CPU_SET(cpus[omp_get_thread_num()%cpus.size()],&pin);
        if (sched_setaffinity(0,sizeof(pin),&pin)) ++failed;
    }
    if (failed) throw std::runtime_error("Cannot bind OpenMP threads");
    return static_cast<int>(cpus.size());
}
#endif

int integer(const char *text) {
    std::istringstream input(text);
    int x;
    char extra;
    if (!(input >> x) || (input >> extra) || x < 1)
        throw std::invalid_argument("Expected a positive integer");
    return x;
}

struct Run {
    Options opt;
    bool check, field;
};

Run parse(int argc, char **argv) {
    if (argc < 4)
        throw std::invalid_argument("Usage: solver M N prefix [--steps K | --limit K] [--profile] [--field] [--check]");
    Run job = {};
    Options &o = job.opt;
    o.m = integer(argv[1]);
    o.n = integer(argv[2]);
    o.prefix = argv[3];
    long long n = (long long)(o.m-1)*(o.n-1);
    if (!n || n > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid grid size");
    for (int i = 4; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--profile") o.profile = true;
        else if (flag == "--check") job.check = true;
        else if (flag == "--field") job.field = true;
        else if (flag == "--zero") o.zero = true;
        else if (flag == "--reject") o.reject = true;
        else if (flag == "--steps" && i+1 < argc) o.steps = integer(argv[++i]);
        else if (flag == "--limit" && i+1 < argc) o.limit = integer(argv[++i]);
        else throw std::invalid_argument("Invalid option: "+flag);
    }
    if ((o.steps && o.limit) || o.steps > n || o.limit > n)
        throw std::invalid_argument("Invalid iteration count");
    if (o.zero && o.reject) throw std::invalid_argument("Conflicting tests");
    if ((o.zero || o.reject) && !job.check) throw std::invalid_argument("Tests require --check");
    if (o.reject && o.limit != 2) throw std::invalid_argument("Use --reject with --limit 2");
    if (!o.limit) o.limit = static_cast<int>(n);
    return job;
}

void validate(const Result &r, const Options &o) {
    if (!std::isfinite(r.residual) || !std::isfinite(r.relative_residual))
        throw std::runtime_error("Invalid true residual");
    double energy = 0;
    for (size_t i = 0; i < r.history.size(); ++i) {
        const Iteration &row = r.history[i];
        double tol = 128*std::numeric_limits<double>::epsilon()
                   * (1+std::abs(energy)+std::abs(row.energy));
        if (!std::isfinite(row.step) || !std::isfinite(row.residual) ||
            !std::isfinite(row.energy) || (!row.restart && row.energy > energy+tol))
            throw std::runtime_error("Invalid iteration history");
        energy = row.energy;
    }
    if (o.zero && (!r.converged || !r.history.empty() || r.residual != 0))
        throw std::runtime_error("Zero RHS test failed");
    if (o.reject && (r.restarts != 1 || r.history.size() != 2 ||
                     !r.history.back().restart || r.converged))
        throw std::runtime_error("Rollback test failed");
}

double compare(const Options &o, const Result &r, const std::vector<double> &w) {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    Grid g(o.m,o.n);
    if (o.zero) std::fill(g.b.begin(),g.b.end(),0);
    int limit = o.reject ? 1 : (o.steps ? o.steps : o.limit);
    Result ref = solve(g,o.steps ? std::numeric_limits<double>::min() : 1e-8,limit);
    if (w.size() != ref.w.size() || ref.converged != r.converged)
        throw std::runtime_error("Wrong field size or convergence status");
    double error = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        if (!std::isfinite(w[i])) throw std::runtime_error("Non-finite field");
        error = std::max(error,std::abs(w[i]-ref.w[i]));
    }
    if (!(error < 1e-6)) throw std::runtime_error("Difference from CPU exceeds tolerance");
    std::vector<double> aw;
    apply_A(g,w,aw);
    for (int k = 0; k < g.size; ++k) aw[k] = g.b[k]-aw[k];
    double norm = std::sqrt(dot(g,aw,aw));
    double tol = 1e-8*(1+norm) + 1e-14*std::sqrt(dot(g,g.b,g.b));
    if (!(std::abs(norm-r.residual) <= tol))
        throw std::runtime_error("True residual check failed");
    return error;
}

void write_times(const Options &o, const Result &r, const Times &t, int rank, int p,
                 int threads, int nx, int ny, double difference) {
    std::ostringstream name;
    name << o.prefix << "_rank" << rank << ".txt";
    std::ofstream out(name.str().c_str());
    char host[256] = {};
    if (gethostname(host,sizeof(host)-1)) throw std::runtime_error("Cannot get hostname");
    out << std::setprecision(17)
        << "host " << host << "\nrank " << rank << "\nprocesses " << p
        << "\nthreads " << threads << "\nM " << o.m << "\nN " << o.n
        << "\nnx " << nx << "\nny " << ny << "\nprofile " << o.profile
        << "\nmode " << (o.steps ? "fixed" : "solve") << "\nsteps " << o.steps
        << "\niterations " << r.history.size() << "\nconverged " << r.converged
        << "\nrestarts " << r.restarts << "\ntrue_residual " << r.residual
        << "\nrelative_residual " << r.relative_residual
        << "\nstep_norm " << (r.history.empty() ? 0 : r.history.back().step)
        << "\ndevice " << (t.device.empty() ? "-" : t.device)
        << "\nallocated_bytes " << t.bytes << "\nfree_bytes " << t.available
        << "\ntotal " << t.total << "\ninit " << t.init << "\ngrid " << t.grid
        << "\nsolve " << t.solve << "\ncleanup " << t.cleanup << "\nfinalize " << t.finalize << '\n';
    if (t.allowed_cpus) out << "allowed_cpus " << t.allowed_cpus << '\n';
    if (difference >= 0) out << "max_error " << difference << '\n';
    if (o.profile) {
        out << "grid_kernel " << t.grid_kernel << '\n';
        out << "setup " << t.setup << "\nloop " << t.loop << "\ncheck " << t.check
            << "\ninitial " << t.initial << "\nstencil " << t.stencil
            << "\nupdate " << t.update << "\nrollback " << t.rollback
            << "\ndirection " << t.direction << "\nresidual " << t.residual
            << "\nreduction " << t.reduction << "\npack " << t.pack
            << "\nexchange " << t.exchange << "\nallreduce " << t.allreduce
            << "\nh2d " << t.h2d << "\nd2h " << t.d2h
            << "\ninput_copy " << t.input_copy << "\noutput_copy " << t.output_copy
            << "\nhalo_upload " << t.halo_upload << "\nhalo_download " << t.halo_download
            << "\nsums_copy " << t.sums_copy << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Cannot write times");
}

int main(int argc, char **argv) {
    double start = now();
    int rank = 0, processes = 1;
#ifdef USE_MPI
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    bool active = true;
#endif
    try {
        Run job = parse(argc,argv);
        Options &o = job.opt;
        Times times = {};
#ifdef USE_MPI
        if (provided < MPI_THREAD_FUNNELED) throw std::runtime_error("MPI thread support");
#endif
#if defined(_OPENMP) && defined(__linux__)
        if (std::getenv("TASK1_PLACEMENT")) times.allowed_cpus = bind_threads();
#endif
        int threads = measure_team(rank);
#ifdef USE_CUDA
        select_gpu(rank,processes,times);
#endif
        times.init = now()-start;
        int nx,ny;
        double cleanup_start, difference = -1;
        Result result;
        std::vector<double> field;
        {
            double grid_start = now();
#ifdef USE_MPI
            Mesh g(o.m,o.n,MPI_COMM_WORLD);
            nx = g.nx;
            ny = g.ny;
#else
            Mesh g(o.m,o.n);
            nx = o.m-1;
            ny = o.n-1;
#endif
#ifndef USE_CUDA
            if (o.zero) std::fill(g.b.begin(),g.b.end(),0);
#endif
            times.grid = now()-grid_start;
#ifdef USE_CUDA
            result = benchmark(g,o,times);
#else
#ifdef USE_MPI
            MPI_Barrier(g.comm);
#endif
            double begin = now();
            result = benchmark(g,o,times);
            times.solve = now()-begin;
#endif
            validate(result,o);
            if (job.field || job.check) {
#ifdef USE_CUDA
                g.gather(result.w,field);
#elif defined(USE_MPI)
                std::vector<int> layout;
                field = gather_solution(g,result.w,layout);
#else
                field.swap(result.w);
#endif
                if (rank == 0 && job.check) difference = compare(o,result,field);
            }
            cleanup_start = now();
            std::vector<double>().swap(result.w);
        }
        times.cleanup = now()-cleanup_start;
        double finish = now();
#ifdef USE_MPI
        MPI_Finalize();
        active = false;
#endif
#ifdef USE_CUDA
        finish_gpu();
#endif
        times.finalize = now()-finish;
        times.total = now()-start;
        write_times(o,result,times,rank,processes,threads,nx,ny,difference);
        if (rank == 0) {
            save_history(result,o.prefix);
            if (job.field) {
                std::ofstream out((o.prefix+"_field.bin").c_str(),std::ios::binary);
                out.write(reinterpret_cast<const char*>(field.data()),field.size()*sizeof(double));
                out.close();
                if (!out) throw std::runtime_error("Cannot write solution");
            }
            std::cout << o.m << 'x' << o.n << " iterations " << result.history.size()
                      << " solve " << times.solve << " residual " << result.relative_residual;
            if (job.check) std::cout << " max_error " << difference;
            std::cout << '\n';
        }
        if (o.steps) return result.history.size() == (size_t)o.steps ? 0 : 2;
        if (job.check && o.limit < (o.m-1)*(o.n-1))
            return !result.converged && result.history.size() == (size_t)o.limit ? 0 : 2;
        return result.converged ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
#ifdef USE_MPI
        if (active) MPI_Abort(MPI_COMM_WORLD,1);
#endif
        return 1;
    }
}
