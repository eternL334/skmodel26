#include "iteration.h"
#include "kernels.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstring>
#include <sstream>

static void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}

void select_gpu(int rank, int processes, Times &t) {
    if (processes > 2) throw std::runtime_error("Use one or two MPI ranks");
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
    int size;
    MPI_Comm_size(local,&size);
    MPI_Comm_free(&local);
    if (size != processes) throw std::runtime_error("All GPUs must be on one host");

    int count;
    check(cudaGetDeviceCount(&count),"GPU count");
    if (count < 1) throw std::runtime_error("No GPU visible to MPI rank");
    int id = count == 1 ? 0 : rank;
    char bus[32] = {}, ids[2][32] = {};
    check(cudaDeviceGetPCIBusId(bus,sizeof(bus),id),"GPU PCI address");
    MPI_Allgather(bus,sizeof(bus),MPI_CHAR,ids,sizeof(bus),MPI_CHAR,MPI_COMM_WORLD);
    if (processes == 2 && std::strcmp(ids[0],ids[1]) == 0)
        throw std::runtime_error("Two ranks selected the same GPU");
    check(cudaSetDevice(id),"Select GPU");
    check(cudaFree(0),"Initialize CUDA");
    t.device = bus;
}

void finish_gpu() {
    check(cudaDeviceReset(),"Reset CUDA");
}

struct GpuWork {
    Mesh &g;
    Times &t;
    bool profile;
    Field f;
    int blocks, length, peer;
    double *memory, *send, *receive, *host, *sums;
    Partial *partial, *scratch;
    cudaEvent_t start, stop;

    GpuWork(Mesh &mesh, Times &times, bool measure)
        : g(mesh), t(times), profile(measure), f(), blocks(0), length(0),
          peer(MPI_PROC_NULL), memory(0), send(0), receive(0), host(0), sums(0),
          partial(0), scratch(0), start(0), stop(0) {}

    ~GpuWork() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (memory) cudaFree(memory);
        if (partial) cudaFree(partial);
        if (host) cudaFreeHost(host);
    }

    void begin() {
        if (profile) check(cudaEventRecord(start),"Record start");
    }

    void end(double &time) {
        if (!profile) return;
        check(cudaEventRecord(stop),"Record stop");
        check(cudaEventSynchronize(stop),"Wait for GPU");
        float ms;
        check(cudaEventElapsedTime(&ms,start,stop),"CUDA timer");
        time += ms*0.001;
    }

    void upload(double *dst, const double *src, size_t count, double &time) {
        begin();
        check(cudaMemcpy(dst,src,count*sizeof(double),cudaMemcpyHostToDevice),"Upload");
        end(time);
    }

    void read(double *dst, const void *src, size_t count, double &time) {
        begin();
        check(cudaMemcpy(dst,src,count*sizeof(double),cudaMemcpyDeviceToHost),"Download");
        end(time);
    }

    void allocate() {
        f.size = g.size;
        f.nx = g.nx;
        f.ny = g.ny;
        f.cx = 1/(g.hx*g.hx);
        f.cy = 1/(g.hy*g.hy);
        blocks = std::min(max_blocks,1+(g.size-1)/block_size);
        if (g.processes == 2) {
            length = g.px == 2 ? g.ny : g.nx;
            peer = 1-g.rank;
        }
        size_t n = g.size;
        size_t bytes = (9*n+2*length)*sizeof(double);
        int warps = blocks*block_size/32;
        size_t buffer = 2*warps*sizeof(Partial);
        size_t free_bytes, total_bytes;
        check(cudaMemGetInfo(&free_bytes,&total_bytes),"Free GPU memory");
        t.bytes = bytes+buffer;
        t.available = free_bytes;
        if (t.bytes > t.available) {
            std::ostringstream msg;
            msg << "GPU " << t.device << " needs " << t.bytes
                << " bytes, available " << free_bytes;
            throw std::runtime_error(msg.str());
        }
        check(cudaMalloc((void**)&memory,bytes),"Allocate PCG vectors");
        check(cudaMalloc((void**)&partial,buffer),"Allocate reduction buffers");
        check(cudaMallocHost((void**)&host,(2*length+4)*sizeof(double)),"Pinned staging buffer");
        if (profile) {
            check(cudaEventCreate(&start),"Create timer");
            check(cudaEventCreate(&stop),"Create timer");
        }
        f.diag = memory;
        f.inv = memory+n;
        f.b = memory+2*n;
        f.w = memory+3*n;
        f.trial = memory+4*n;
        f.r = memory+5*n;
        f.p = memory+6*n;
        f.ap = memory+7*n;
        f.z = memory+8*n;
        send = memory+9*n;
        receive = send+length;
        if (g.x0 > 1) f.left = receive;
        if (g.x0+g.nx < g.M) f.right = receive;
        if (g.y0 > 1) f.down = receive;
        if (g.y0+g.ny < g.N) f.up = receive;
        scratch = partial+warps;
        sums = host+2*length;
    }

    void build_grid(bool zero) {
        begin();
        launch_grid(f,blocks,g.M,g.N,g.x0,g.y0,g.hx,g.hy,zero);
        check(cudaGetLastError(),"Grid kernel");
        end(t.grid_kernel);
        if (!profile) check(cudaDeviceSynchronize(),"Build grid");
    }

    void exchange(const double *v) {
        if (!length) return;
        const double *edge = v;
        if (g.px == 2) {
            begin();
            launch_column(v+(f.right ? g.nx-1 : 0),send,g.nx,g.ny);
            check(cudaGetLastError(),"Pack column");
            end(t.pack);
            edge = send;
        } else if (f.up) {
            edge = v+(g.size-g.nx);
        }
        read(host,edge,length,t.halo_download);
        double time = profile ? now() : 0;
        MPI_Sendrecv(host,length,MPI_DOUBLE,peer,10,host+length,length,MPI_DOUBLE,
                     peer,10,g.comm,MPI_STATUS_IGNORE);
        if (profile) t.exchange += now()-time;
        upload(receive,host+length,length,t.halo_upload);
    }

    void step(Operation op, double alpha, int count, double &time) {
        begin();
        launch_step(op,f,blocks,alpha,partial);
        check(cudaGetLastError(),"PCG kernel");
        end(time);
        Partial *input = partial, *output = scratch;
        int rows = blocks*block_size/32;
        while (rows > 1) {
            begin();
            launch_reduce(input,rows,output);
            check(cudaGetLastError(),"Reduction kernel");
            end(t.reduction);
            rows = (rows+31)/32;
            std::swap(input,output);
        }
        read(sums,input,count,t.sums_copy);
        if (g.processes > 1) {
            double start_time = profile ? now() : 0;
            MPI_Allreduce(MPI_IN_PLACE,sums,count,MPI_DOUBLE,MPI_SUM,g.comm);
            if (profile) t.allreduce += now()-start_time;
        }
    }

    void init() { step(Initial,0,2,t.initial); }

    void apply() {
        exchange(f.p);
        step(Apply,0,2,t.stencil);
    }

    void advance(double alpha, bool rollback) {
        if (rollback) {
            exchange(f.w);
            step(Rollback,0,4,t.rollback);
        } else {
            step(Update,alpha,4,t.update);
        }
    }

    void accept() { std::swap(f.w,f.trial); }

    void change_direction(double beta, bool restart) {
        begin();
        launch_direction(f,blocks,beta,restart);
        check(cudaGetLastError(),"Direction kernel");
        end(t.direction);
    }

    void verify() {
        exchange(f.w);
        step(Residual,0,1,t.residual);
    }

    void download(std::vector<double> &w) {
        w.resize(g.size);
        read(w.data(),f.w,g.size,t.output_copy);
        t.h2d = t.halo_upload;
        t.d2h = t.output_copy+t.halo_download+t.sums_copy;
    }
};

Result benchmark(Mesh &g, const Options &opt, Times &t) {
    Result result;
    double start = now();
    {
        GpuWork work(g,t,opt.profile);
        work.allocate();
        t.setup = now()-start;
        start = now();
        work.build_grid(opt.zero);
        t.grid += now()-start;
        MPI_Barrier(g.comm);
        start = now();
        result = iterate(work,opt,t);
    }
    t.solve = (now()-start)+t.setup;
    return result;
}
