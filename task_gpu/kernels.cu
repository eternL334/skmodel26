#include <cuda_runtime.h>
#include "kernels.h"

__device__ double strip(double a, double b, double l, double r) {
    double wl = fmax(0.0,fmin(b,3-l/3)-a);
    double wr = fmax(0.0,fmin(b,3-r/3)-a);
    return (wl+wr)*(r-l)/2;
}

__device__ double cell_area_gpu(double x, double y, double hx, double hy) {
    double a = fmax(0.0,x-hx/2), b = fmin(3.0,x+hx/2);
    double c = fmax(0.0,y-hy/2), d = fmin(3.0,y+hy/2);
    if (a >= b || c >= d) return 0;
    double l = fmax(c,fmin(d,3*(3-b)));
    double r = fmax(c,fmin(d,3*(3-a)));
    return strip(a,b,c,l)+strip(a,b,l,r)+strip(a,b,r,d);
}

__global__ void grid_kernel(Field f, int m, int n, int x0, int y0,
                            double hx, double hy, bool zero) {
    double h = fmax(hx,hy), eps = h*h;
    for (unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
         k < (unsigned)f.size; k += blockDim.x*gridDim.x) {
        int i = x0+k%f.nx, j = y0+k/f.nx;
        double x = fma((double)i,hx,-1.0), y = fma((double)j,hy,-1.0);
        double area = cell_area_gpu(x,y,hx,hy);
        double theta = fmax(0.0,fmin(1.0,area/(hx*hy)));
        double q = (1-theta)/(eps*eps);
        double diag = 2*f.cx+2*f.cy+q;
        double b = theta+q*sin(x+y);
        if (i == 1) b += f.cx*sin(-1+y);
        if (i == m-1) b += f.cx*sin(fma((double)m,hx,-1.0)+y);
        if (j == 1) b += f.cy*sin(x-1);
        if (j == n-1) b += f.cy*sin(x+fma((double)n,hy,-1.0));
        f.diag[k] = diag;
        f.inv[k] = 1/diag;
        f.b[k] = zero ? 0 : b;
    }
}

void launch_grid(Field f, int blocks, int m, int n, int x0, int y0,
                 double hx, double hy, bool zero) {
    grid_kernel<<<blocks,block_size>>>(f,m,n,x0,y0,hx,hy,zero);
}

__device__ double stencil(const Field &f, const double *v, int k) {
    int j = k/f.nx;
    int i = k-j*f.nx;
    double s = f.diag[k]*v[k];
    if (i > 0) s -= f.cx*v[k-1];
    else if (f.left) s -= f.cx*f.left[j];
    if (i+1 < f.nx) s -= f.cx*v[k+1];
    else if (f.right) s -= f.cx*f.right[j];
    if (j > 0) s -= f.cy*v[k-f.nx];
    else if (f.down) s -= f.cy*f.down[i];
    if (j+1 < f.ny) s -= f.cy*v[k+f.nx];
    else if (f.up) s -= f.cy*f.up[i];
    return s;
}

__device__ void add(double &sum, double &correction, double term) {
    double y = term-correction;
    double next = sum+y;
    correction = (next-sum)-y;
    sum = next;
}

__device__ void store_sum(Partial s, Partial *out) {
    for (int d = 16; d > 0; d /= 2) {
        for (int i = 0; i < 4; ++i)
            s.value[i] += __shfl_down_sync(0xffffffffu,s.value[i],d);
    }
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (threadIdx.x%32 == 0) out[index/32] = s;
}

template<Operation op>
__global__ void step_kernel(Field f, double alpha, Partial *out) {
    Partial s = {}, c = {};
    for (unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
         k < (unsigned)f.size; k += blockDim.x*gridDim.x) {
        if (op == Initial) {
            double b = f.b[k];
            f.w[k] = 0;
            f.r[k] = b;
            f.p[k] = b*f.inv[k];
            add(s.value[0],c.value[0],b*f.p[k]);
            add(s.value[1],c.value[1],b*b);
        } else if (op == Apply) {
            double ap = stencil(f,f.p,k);
            f.ap[k] = ap;
            add(s.value[0],c.value[0],f.p[k]*ap);
            add(s.value[1],c.value[1],f.p[k]*f.p[k]);
        } else if (op == Residual) {
            double d = f.b[k]-stencil(f,f.w,k);
            add(s.value[0],c.value[0],d*d);
        } else {
            double x = f.w[k], r;
            if (op == Rollback) {
                r = f.b[k]-stencil(f,f.w,k);
            } else {
                x += alpha*f.p[k];
                f.trial[k] = x;
                r = f.r[k]-alpha*f.ap[k];
            }
            double z = r*f.inv[k];
            f.r[k] = r;
            f.z[k] = z;
            add(s.value[0],c.value[0],f.b[k]*x);
            add(s.value[1],c.value[1],r*x);
            add(s.value[2],c.value[2],r*r);
            add(s.value[3],c.value[3],r*z);
        }
    }
    store_sum(s,out);
}

__global__ void reduce_kernel(const Partial *in, int count, Partial *out) {
    int k = blockIdx.x*blockDim.x+threadIdx.x;
    Partial s = {};
    if (k < count) s = in[k];
    store_sum(s,out);
}

__global__ void direction_kernel(Field f, double beta, bool restart) {
    for (unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
         k < (unsigned)f.size; k += blockDim.x*gridDim.x)
        f.p[k] = restart ? f.z[k] : f.z[k]+beta*f.p[k];
}

__global__ void column_kernel(const double *v, double *out, int nx, int ny) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j < ny) out[j] = v[j*nx];
}

void launch_step(Operation op, Field f, int blocks, double alpha, Partial *out) {
    switch (op) {
        case Initial: step_kernel<Initial><<<blocks,block_size>>>(f,alpha,out); break;
        case Apply: step_kernel<Apply><<<blocks,block_size>>>(f,alpha,out); break;
        case Update: step_kernel<Update><<<blocks,block_size>>>(f,alpha,out); break;
        case Rollback: step_kernel<Rollback><<<blocks,block_size>>>(f,alpha,out); break;
        case Residual: step_kernel<Residual><<<blocks,block_size>>>(f,alpha,out); break;
    }
}

void launch_reduce(const Partial *in, int count, Partial *out) {
    reduce_kernel<<<(count+block_size-1)/block_size,block_size>>>(in,count,out);
}

void launch_direction(Field f, int blocks, double beta, bool restart) {
    direction_kernel<<<blocks,block_size>>>(f,beta,restart);
}

void launch_column(const double *v, double *out, int nx, int ny) {
    column_kernel<<<(ny+block_size-1)/block_size,block_size>>>(v,out,nx,ny);
}
