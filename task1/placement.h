#ifndef PLACEMENT_H
#define PLACEMENT_H

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

inline int measure_team(int rank) {
    int threads = 1;
#ifdef _OPENMP
    omp_set_dynamic(0);
    threads = omp_get_max_threads();
#endif
    const char *prefix = std::getenv("TASK1_PLACEMENT");
    bool record = prefix && *prefix;
    std::vector<std::string> rows(record ? threads : 0);
#ifdef __linux__
    char host[256] = {};
    if (record && gethostname(host,sizeof(host)-1) != 0)
        throw std::runtime_error("cannot read hostname");
    const char *pin = std::getenv("TASK1_PIN_CPU");
    bool lowest = pin && std::string(pin) == "lowest";
    int target = -1;
    if (pin && threads != 1) throw std::runtime_error("control run requires one thread");
    if (pin && !lowest && std::string(pin) != "first") {
        char *end;
        long id = std::strtol(pin,&end,10);
        if (end == pin || *end || id < 0 || id >= CPU_SETSIZE)
            throw std::runtime_error("invalid control CPU");
        target = static_cast<int>(id);
    }
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp single
        threads = omp_get_num_threads();
#endif
#ifdef __linux__
        if (record) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            cpu_set_t mask;
            bool ok = sched_getaffinity(0,sizeof(mask),&mask) == 0;
            if (pin && ok) {
                int cpu = target < 0 ? sched_getcpu() : target;
                if (lowest) {
                    cpu = 0;
                    while (cpu < CPU_SETSIZE && !CPU_ISSET(cpu,&mask)) ++cpu;
                }
                ok = cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu,&mask);
                if (ok) {
                    CPU_ZERO(&mask);
                    CPU_SET(cpu,&mask);
                    ok = sched_setaffinity(0,sizeof(mask),&mask) == 0
                      && sched_getaffinity(0,sizeof(mask),&mask) == 0;
                }
            }
            int cpu = sched_getcpu();
            if (ok && cpu >= 0) {
                std::ostringstream line;
                line << host << ' ' << rank << ' ' << thread << ' ' << cpu << ' ';
                bool first = true;
                for (int i = 0; i < CPU_SETSIZE; ++i) {
                    if (!CPU_ISSET(i,&mask)) continue;
                    if (!first) line << ',';
                    first = false;
                    line << i;
                }
                if (lowest) {
                    std::ostringstream path;
                    path << "/sys/devices/system/cpu/cpu" << cpu << "/topology/";
                    std::ifstream socket_file((path.str()+"physical_package_id").c_str());
                    std::ifstream core_file((path.str()+"core_id").c_str());
                    int socket, core;
                    if (socket_file >> socket && core_file >> core)
                        line << ' ' << socket << ' ' << core;
                    else
                        ok = false;
                }
                if (ok) rows[thread] = line.str();
            }
        }
#endif
    }
    if (record) {
        std::ostringstream name;
        name << prefix << "_rank" << rank << "_placement.txt";
        std::ofstream file(name.str().c_str());
        file << "host rank thread cpu allowed_cpus";
#ifdef __linux__
        if (lowest) file << " socket core";
#endif
        file << '\n';
        for (int t = 0; t < threads; ++t) {
            if (rows[t].empty()) throw std::runtime_error("cannot read or set Linux thread affinity");
            file << rows[t] << '\n';
        }
        file.close();
        if (!file) throw std::runtime_error("cannot write thread placement");
    }
    return threads;
}

#endif
