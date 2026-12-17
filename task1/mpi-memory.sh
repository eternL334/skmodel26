#!/bin/bash
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=1
args=(-J mpi_memory -q short -W 00:25 -n 1 -R 'span[hosts=1] affinity[core(1)]')
if [[ $# == 1 && $1 == --dry-run ]]; then
    printf '%q ' bsub "${args[@]}"
    printf '\n'
    exit 0
fi
if [[ $# == 1 && $1 == --job ]]; then
    : "${LSB_JOBID:?}"
    cd "$(dirname "$0")"
    finish() {
        local status=$?
        echo "$status" > status.txt
        tar -czf mpi-memory.tar.gz ./*.tsv ./*.txt probe.cpp probe.sh
        echo "Archive: $PWD/mpi-memory.tar.gz"
    }
    trap finish EXIT
    touch runs.tsv summary.tsv spacing.tsv
    { hostname; date; getconf PAGESIZE; g++ --version; lscpu -p=CPU,CORE,SOCKET,NODE; } > environment.txt
    /polusfs/lsf/openmp/launchOpenMP.py /usr/bin/env OMP_NUM_THREADS=1 "$PWD/probe" 2>&1 | tee console.txt
    exit 0
fi
if [[ $# == 0 ]]; then
    command -v bsub >/dev/null
    test -x /polusfs/lsf/openmp/launchOpenMP.py
elif [[ $# != 1 || $1 != --check ]]; then
    echo "Usage: bash mpi-memory.sh [--dry-run|--check]" >&2
    exit 1
fi
mkdir -p results
d=$(mktemp -d "$PWD/results/mpi-memory_XXXXXXXX")
cp "$0" "$d/probe.sh"
cd "$d"
echo "Directory: $PWD"
cat > probe.cpp <<'CPP'
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

using namespace std;
typedef chrono::steady_clock Clock;
const size_t unit = 65536;
const int modes = 5, repeats = 5;

int pin() {
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0,sizeof(mask),&mask)) throw runtime_error("affinity");
    int c = 0;
    while (c < CPU_SETSIZE && !CPU_ISSET(c,&mask)) ++c;
    if (c == CPU_SETSIZE) throw runtime_error("empty mask");
    CPU_ZERO(&mask);
    CPU_SET(c,&mask);
    if (sched_setaffinity(0,sizeof(mask),&mask) || sched_getcpu() != c)
        throw runtime_error("cannot pin CPU");
    return c;
#else
    return -1;
#endif
}

struct Sum {
    double value, correction;
    Sum() : value(0), correction(0) {}
    void add(double term) {
        double y = term-correction, t = value+y;
        correction = (t-value)-y;
        value = t;
    }
};

typedef array<double*,8> Arrays;
typedef array<double,4> Result;

__attribute__((noinline))
Result update(const Arrays &a, int nx, int ny, double alpha) {
    double *inv=a[0], *b=a[1], *w=a[2], *trial=a[3];
    double *r=a[4], *p=a[5], *ap=a[6], *z=a[7];
    Sum s[4];
    for (int j=0; j<ny; ++j)
        for (int i=0; i<nx; ++i) {
            int k=j*nx+i;
            double x=w[k]+alpha*p[k];
            trial[k]=x;
            r[k]-=alpha*ap[k];
            z[k]=r[k]*inv[k];
            s[0].add(b[k]*x);
            s[1].add(r[k]*x);
            s[2].add(r[k]*r[k]);
            s[3].add(r[k]*z[k]);
        }
    return Result{{s[0].value,s[1].value,s[2].value,s[3].value}};
}

struct Block {
    int x,y,first,target;
};

void run(Block b, double *base, size_t capacity, ofstream &data, ofstream &spacing,
         ofstream &summary, bool check) {
    const int n=b.x*b.y, steps=check ? 2 : max(3,6000000/n);
    const size_t gap[modes]={0,b.first*unit,(b.first+1)*unit,(b.first+2)*unit,b.target*unit+128};
    vector<double> native[8];
    for (int k=0;k<8;++k) native[k].resize(n);
    Arrays cases[modes];
    for (int m=0;m<modes;++m) {
        if (m && (gap[m]<n*sizeof(double) || 7*gap[m]/sizeof(double)+n>capacity))
            throw runtime_error("invalid spacing");
        for (int k=0;k<8;++k) {
            double *v=m ? base+(7-k)*gap[m]/sizeof(double) : native[k].data();
            cases[m][k]=v;
            intptr_t delta=intptr_t(v)-intptr_t(cases[m][0]);
            spacing<<b.x<<'\t'<<b.y<<'\t'<<gap[m]<<'\t'<<k<<'\t'<<delta<<'\t'
                   <<uintptr_t(v)%unit<<'\t'<<uintptr_t(v)%(8*unit)<<'\n';
        }
    }
    vector<double> times[modes];
    vector<Result> ref;
    for (int pass=0;pass<repeats;++pass) {
        for (int slot=0;slot<modes;++slot) {
            int m=(pass+2*slot)%modes;
            Arrays a=cases[m];
            for (int k=0;k<8;++k)
                for (int i=0;i<n;++i)
                    a[k][i]=(k+1)*0.125+(i%251)*0.0009765625;
            vector<Result> sums(steps+1);
            sums[0]=update(a,b.x,b.y,0.0625);
            swap(a[2],a[3]);
            Clock::time_point start=Clock::now();
            for (int it=1;it<=steps;++it) {
                sums[it]=update(a,b.x,b.y,0.0625);
                swap(a[2],a[3]);
            }
            double seconds=chrono::duration<double>(Clock::now()-start).count();
            if (ref.empty()) ref=sums;
            if (ref!=sums || !(seconds>0)) throw runtime_error("different sums or timer error");
            for (int i=0;i<n;++i) {
                double d=(i%251)*0.0009765625;
                double x=(0.375+d)+(steps+1)*0.0625*(0.75+d);
                double r=(0.625+d)-(steps+1)*0.0625*(0.875+d);
                if (a[2][i]!=x || a[4][i]!=r || a[7][i]!=r*(0.125+d))
                    throw runtime_error("different vector");
            }
            double ns=seconds*1e9/n/steps;
            times[m].push_back(ns);
            data<<b.x<<'\t'<<b.y<<'\t'<<pass+1<<'\t'<<slot+1<<'\t'<<gap[m]
                <<'\t'<<steps<<'\t'<<seconds<<'\t'<<ns<<endl;
        }
    }
    for (int m=0;m<modes;++m) {
        vector<double> t=times[m];
        sort(t.begin(),t.end());
        summary<<b.x<<'\t'<<b.y<<'\t'<<gap[m]<<'\t'<<t.front()<<'\t'<<t[2]<<'\t'<<t.back()<<endl;
        cout<<b.x<<"x"<<b.y<<"  ";
        if (!m) cout<<"native";
        else cout<<gap[m]/unit<<"*64KiB+"<<gap[m]%unit;
        cout<<"  "<<t[2]<<" ns/point"<<endl;
    }
}

int main(int argc, char **) {
    try {
        bool check=argc>1;
        int cpu=pin();
        cout<<"CPU "<<cpu<<" page_bytes "<<sysconf(_SC_PAGESIZE)<<endl;
        ofstream data("runs.tsv"), spacing("spacing.tsv"), summary("summary.tsv");
        data<<setprecision(15)<<"nx\tny\trun\torder\tgap_bytes_0_native\tsteps\tseconds\tns_per_point\n";
        spacing<<"nx\tny\tgap_bytes_0_native\tarray_index\tdelta_from_inv\tmod_64K\tmod_512K\n";
        summary<<setprecision(8)<<"nx\tny\tgap_bytes_0_native\tmin_ns\tmedian_ns\tmax_ns\n";
        cout<<fixed<<setprecision(3);
        vector<Block> blocks={{200,300,8,8},{400,480,24,24},{800,960,94,96},
            {2880,3456,1215,1216},{2879,3456,1215,1216},
            {2880,3455,1215,1216},{2879,3455,1215,1216}};
        if (check) blocks={{128,64,1,1},{127,64,1,2},{200,300,8,8}};
        size_t cap=8*(blocks.back().first+3)*unit/sizeof(double);
        vector<double> buffer(cap+unit/sizeof(double)+2);
        double *base=buffer.data()+((unit-uintptr_t(buffer.data())%unit)%unit)/sizeof(double)+2;
        for (Block b:blocks) run(b,base,cap,data,spacing,summary,check);
        data.close(); spacing.close(); summary.close();
        if (!data || !spacing || !summary) throw runtime_error("write error");
        cout<<"Verified vectors and four sums"<<endl;
    } catch (const exception &e) {
        cerr<<e.what()<<endl;
        return 1;
    }
}
CPP
g++ -O2 -std=c++11 -Wall -Wextra -pedantic probe.cpp -o probe
if [[ $# == 1 ]]; then
    ./probe check
    exit
fi
bsub "${args[@]}" -oo "$d/job.out" -eo "$d/job.err" /bin/bash "$d/probe.sh" --job | tee submitted.txt
