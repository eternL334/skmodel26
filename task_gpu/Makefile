ARCH = sm_60
HOST_COMP = mpicc
CXX = g++
MPICXX = mpicxx
NVCC = nvcc
export OMPI_CC = gcc
export OMPI_CXX = $(CXX)
CUDA_HOME ?= $(shell dirname "$$(dirname "$$(readlink -f "$$(command -v $(NVCC))")")")
BASE = $(if $(wildcard common/solver.h),common,../task1)
FLAGS = -O2 -std=c++11 -Wall -Wextra -pedantic -I$(BASE)
MPI_FLAGS = -DUSE_MPI -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1
COMMON = main.cpp $(BASE)/solver.cpp
MPI_SRC = $(BASE)/mpi_solver.cpp $(BASE)/partition.cpp
HEADERS = benchmark.h iteration.h $(addprefix $(BASE)/,pcg.h solver.h history.h \
          mpi_solver.h partition.h placement.h mpi_profile.h) Makefile
GPU_DIR = build/$(ARCH)

.PHONY: all cpu mpi gpu check-arch clean
all: cpu mpi gpu
cpu: build/poisson_seq build/poisson_omp
mpi: build/poisson_mpi build/poisson_hybrid
gpu: $(GPU_DIR)/poisson_cuda

build $(GPU_DIR):
	mkdir -p $@

build/poisson_seq: $(COMMON) cpu.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) $(COMMON) cpu.cpp -o $@

build/poisson_omp: $(COMMON) cpu.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -fopenmp $(COMMON) cpu.cpp -o $@

build/poisson_mpi-native build/poisson_hybrid-native: MPI_FLAGS += -DTASK1_NATIVE

build/poisson_mpi build/poisson_mpi-native: $(COMMON) $(MPI_SRC) cpu.cpp $(HEADERS) | build
	$(MPICXX) $(FLAGS) $(MPI_FLAGS) $(COMMON) $(MPI_SRC) cpu.cpp -o $@

build/poisson_hybrid build/poisson_hybrid-native: $(COMMON) $(MPI_SRC) cpu.cpp $(HEADERS) | build
	$(MPICXX) $(FLAGS) $(MPI_FLAGS) -fopenmp $(COMMON) $(MPI_SRC) cpu.cpp -o $@

$(GPU_DIR)/kernels.o: kernels.cu kernels.h Makefile | $(GPU_DIR)
	$(NVCC) -O2 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -c kernels.cu -o $@

$(GPU_DIR)/poisson_cuda: $(COMMON) $(BASE)/partition.cpp gpu.cpp gpu_grid.h kernels.h $(HEADERS) $(GPU_DIR)/kernels.o
	$(MPICXX) $(FLAGS) $(MPI_FLAGS) -DUSE_CUDA -I$(CUDA_HOME)/include \
	    $(COMMON) $(BASE)/partition.cpp gpu.cpp $(GPU_DIR)/kernels.o \
	    -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -o $@

check-arch:
	$(MAKE) gpu ARCH=sm_35
	$(MAKE) gpu ARCH=sm_60

.PHONY: compare
compare: mpi build/poisson_mpi-native build/poisson_hybrid-native

clean:
	rm -f build/poisson_mpi-native build/poisson_hybrid-native
	rm -f build/poisson_seq build/poisson_omp build/poisson_mpi build/poisson_hybrid
	rm -f build/sm_*/kernels.o build/sm_*/poisson_cuda
