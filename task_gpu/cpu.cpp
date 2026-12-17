#include "iteration.h"
#include "pcg.h"
#include <algorithm>

#if defined(USE_MPI) && !defined(TASK1_NATIVE)
struct CpuWork : MpiWork {
#else
struct CpuWork {
    std::vector<double> w, trial, r, p, ap, z;
#endif
    Mesh &g;
    Times &t;
    int nx, ny;
    double cx, cy, sums[4];
    TeamSums team;

    CpuWork(Mesh &mesh, Times &times)
#if defined(USE_MPI) && !defined(TASK1_NATIVE)
        : MpiWork(mesh.b),
#else
        : w(mesh.size), trial(mesh.size), r(mesh.b), p(mesh.size), ap(mesh.size), z(mesh.size),
#endif
          g(mesh), t(times), cx(1/(g.hx*g.hx)), cy(1/(g.hy*g.hy)) {
#ifdef USE_MPI
        nx = g.nx;
        ny = g.ny;
#else
        nx = g.M-1;
        ny = g.N-1;
#endif
    }

    template<class F>
    void once(F f) const { primary(f); }

    void sum(double *values, int count) const {
#ifdef USE_MPI
        double start = now();
        MPI_Allreduce(MPI_IN_PLACE,values,count,MPI_DOUBLE,MPI_SUM,g.comm);
        t.allreduce += now() - start;
#else
        (void)values;
        (void)count;
#endif
    }

    template<int N>
    void finish(KahanSum (&part)[N], double start, double &phase) {
        primary([&] { phase += now()-start; });
        double begin = now(), previous = t.allreduce;
        team.finish(*this,part,[&](const double *v) {
            std::copy(v,v+N,sums);
            t.reduction += now()-begin-(t.allreduce-previous);
        });
    }

    template<class Vector>
    void exchange(const Vector &v) {
#ifdef USE_MPI
        primary([&] {
            double start = now();
            MPI_Sendrecv(&v[0],1,g.column,g.left,10,g.halo_right.data(),ny,
                         MPI_DOUBLE,g.right,10,g.comm,MPI_STATUS_IGNORE);
            MPI_Sendrecv(&v[0]+nx-1,1,g.column,g.right,11,g.halo_left.data(),ny,
                         MPI_DOUBLE,g.left,11,g.comm,MPI_STATUS_IGNORE);
            MPI_Sendrecv(&v[0],nx,MPI_DOUBLE,g.down,12,g.halo_up.data(),nx,
                         MPI_DOUBLE,g.up,12,g.comm,MPI_STATUS_IGNORE);
            MPI_Sendrecv(&v[0]+g.size-nx,nx,MPI_DOUBLE,g.up,13,g.halo_down.data(),nx,
                         MPI_DOUBLE,g.down,13,g.comm,MPI_STATUS_IGNORE);
            t.exchange += now()-start;
        });
#else
        (void)v;
#endif
    }

    template<class Vector>
    double value(const Vector &v, int i, int j) const {
        int k = j*nx+i;
        double s = g.diag[k]*v[k];
#ifdef USE_MPI
        s -= cx*(i == 0 ? g.halo_left[j] : v[k-1]);
        s -= cx*(i+1 == nx ? g.halo_right[j] : v[k+1]);
        s -= cy*(j == 0 ? g.halo_down[i] : v[k-nx]);
        s -= cy*(j+1 == ny ? g.halo_up[i] : v[k+nx]);
#else
        if (i > 0) s -= cx*v[k-1];
        if (i+1 < nx) s -= cx*v[k+1];
        if (j > 0) s -= cy*v[k-nx];
        if (j+1 < ny) s -= cy*v[k+nx];
#endif
        return s;
    }

    void init() {
        double start = now();
        KahanSum part[2];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int k = 0; k < g.size; ++k) {
            p[k] = r[k]*g.inv_diag[k];
            part[0].add(r[k]*p[k]);
            part[1].add(r[k]*r[k]);
        }
        finish(part,start,t.initial);
    }

    void apply() {
        exchange(p);
        double start = now();
        KahanSum part[2];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int k = j*nx+i;
                ap[k] = value(p,i,j);
                part[0].add(p[k]*ap[k]);
                part[1].add(p[k]*p[k]);
            }
        }
        finish(part,start,t.stencil);
    }

    void advance(double alpha, bool rollback) {
        if (rollback) exchange(w);
        double start = now();
        KahanSum part[4];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int k = j*nx+i;
                double x = w[k];
                if (rollback) {
                    r[k] = g.b[k] - value(w,i,j);
                } else {
                    x += alpha*p[k];
                    trial[k] = x;
                    r[k] -= alpha*ap[k];
                }
                z[k] = r[k]*g.inv_diag[k];
                part[0].add(g.b[k]*x);
                part[1].add(r[k]*x);
                part[2].add(r[k]*r[k]);
                part[3].add(r[k]*z[k]);
            }
        }
        finish(part,start,rollback ? t.rollback : t.update);
    }

    void accept() { std::swap(w,trial); }

    void change_direction(double beta, bool restart) {
        double start = now();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int k = 0; k < g.size; ++k)
            p[k] = restart ? z[k] : z[k]+beta*p[k];
        primary([&] { t.direction += now()-start; });
    }

    void verify() {
        exchange(w);
        double start = now();
        KahanSum part[1];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                double d = g.b[j*nx+i] - value(w,i,j);
                part[0].add(d*d);
            }
        }
        finish(part,start,t.residual);
    }

    void download(std::vector<double> &out) {
#if defined(USE_MPI) && !defined(TASK1_NATIVE)
        out.assign(w,w+g.size);
#else
        out.swap(w);
#endif
    }
};

Result benchmark(Mesh &g, const Options &opt, Times &t) {
    if (!opt.profile && !opt.reject) {
        double delta = opt.steps ? std::numeric_limits<double>::min() : 1e-8;
        return solve(g,delta,opt.steps ? opt.steps : opt.limit);
    }
    double start = now();
    CpuWork work(g,t);
    t.setup = now()-start;
    return iterate(work,opt,t);
}
