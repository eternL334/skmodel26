#ifndef ITERATION_H
#define ITERATION_H

#include "benchmark.h"
#include <cmath>
#include <limits>
#include <stdexcept>

template<class F>
void primary(F f) {
#ifdef _OPENMP
#pragma omp master
#endif
    { f(); }
#ifdef _OPENMP
#pragma omp barrier
#endif
}

template<class Work>
Result iterate(Work &a, const Options &opt, Times &t) {
    Result result = {};
    const int max_iter = opt.steps ? opt.steps : opt.limit;
    const double cell = a.g.hx*a.g.hy;
    double bnorm = 0, rho = 0, step = 0, alpha = 0, beta = 0, energy = 0;
    double loop_start = 0, check_start = 0;
    bool restart = false;
    const char *error = 0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        a.init();
        primary([&] {
            rho = a.sums[0]*cell;
            bnorm = std::sqrt(a.sums[1]*cell);
            result.converged = bnorm == 0;
            loop_start = now();
        });
        for (int it = 0; it < max_iter && !result.converged && !error; ++it) {
            a.apply();
            primary([&] {
                double den = a.sums[0]*cell;
                if (!(den > 0) || !(rho > 0) || !std::isfinite(den) || !std::isfinite(rho)) {
                    error = "PCG breakdown";
                    return;
                }
                alpha = rho/den;
                step = std::abs(alpha)*std::sqrt(a.sums[1]*cell);
            });
            if (error) break;
            for (int pass = 0; pass < 2; ++pass) {
                bool rollback = pass == 1;
                a.advance(alpha,rollback);
                primary([&] {
                    double next = -0.5*(a.sums[0]*cell + a.sums[1]*cell);
                    double rr = a.sums[2]*cell;
                    double new_rho = a.sums[3]*cell;
                    if (!std::isfinite(next) || !std::isfinite(step) || !std::isfinite(rr)
                        || rr < 0 || !std::isfinite(new_rho)) {
                        error = "Non-finite PCG result";
                        return;
                    }
                    if (!rollback) {
                        double tol = 128*std::numeric_limits<double>::epsilon()
                                   * (1 + std::abs(energy) + std::abs(next));
                        restart = next > energy + tol || (opt.reject && it == 1);
                        if (restart) {
                            ++result.restarts;
                            return;
                        }
                        a.accept();
                    }
                    energy = next;
                    result.history.push_back(Iteration{step,std::sqrt(rr),energy,restart});
                    result.converged = rr == 0 || (!opt.steps && !restart && step < 1e-8);
                    beta = restart ? 0 : new_rho/rho;
                    rho = new_rho;
                });
                if (error || !restart) break;
            }
            if (error || result.converged || it+1 == max_iter) break;
            a.change_direction(beta,restart);
        }
        primary([&] {
            check_start = now();
            t.loop = check_start - loop_start;
        });
        if (!error) {
            a.verify();
            primary([&] {
                result.residual = std::sqrt(a.sums[0]*cell);
                result.relative_residual = bnorm == 0 ? result.residual : result.residual/bnorm;
                t.check = now() - check_start;
            });
        }
    }
    if (error) throw std::runtime_error(error);
    a.download(result.w);
    return result;
}

#endif
