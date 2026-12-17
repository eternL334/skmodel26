#ifndef KERNELS_H
#define KERNELS_H

struct Field {
    int size, nx, ny;
    double cx, cy;
    double *diag, *inv, *b, *w, *trial, *r, *p, *ap, *z;
    double *left, *right, *down, *up;
};

struct Partial {
    double value[4];
};

enum Operation { Initial, Apply, Update, Rollback, Residual };

const int block_size = 256;
const int max_blocks = 1024;

void launch_grid(Field f, int blocks, int m, int n, int x0, int y0,
                 double hx, double hy, bool zero);
void launch_step(Operation op, Field f, int blocks, double alpha, Partial *out);
void launch_reduce(const Partial *in, int count, Partial *out);
void launch_direction(Field f, int blocks, double beta, bool restart);
void launch_column(const double *v, double *out, int nx, int ny);

#endif
