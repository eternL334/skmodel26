CXX = g++
MPICXX = mpicxx
export OMPI_CXX = $(CXX)
CXXFLAGS = -O2 -std=c++11 -Wall -Wextra -pedantic
MPIEXEC = mpiexec

.PHONY: all seq omp mpi mpi-profile mpi-control mpi-layout hybrid test test-omp test-mpi test-hybrid clean

all: seq omp mpi hybrid

seq: build/poisson_seq
omp: build/poisson_omp
mpi: build/poisson_mpi
mpi-profile: build/poisson_mpi-profile
hybrid: build/poisson_hybrid

mpi-layout: seq build/poisson_mpi-native build/poisson_mpi-layout build/poisson_mpi-padded

LAYOUT_SRC = mpi_layout.cpp mpi_solver.cpp partition.cpp solver.cpp
build/poisson_mpi-padded: LAYOUT_FLAGS = -DTASK1_PADDED
build/poisson_mpi-layout build/poisson_mpi-padded: $(LAYOUT_SRC) mpi_layout.h mpi_solver.h partition.h solver.h pcg.h mpi_profile.h placement.h Makefile | build
	$(MPICXX) $(CXXFLAGS) -DTASK1_MPI_PROFILE -DTASK1_LAYOUT $(LAYOUT_FLAGS) $(LAYOUT_SRC) -o $@

mpi-control: seq build/poisson_mpi-native build/poisson_mpi-native-profile
	mkdir -p build/mpi-old
	git show 81930848:task1/mpi_solver.cpp > build/mpi-old/mpi_solver.cpp
	git show 81930848:task1/mpi_solver.h > build/mpi-old/mpi_solver.h
	cp mpi_main.cpp build/mpi-old/
	$(MPICXX) $(CXXFLAGS) -I. build/mpi-old/mpi_main.cpp build/mpi-old/mpi_solver.cpp partition.cpp solver.cpp -o build/poisson_mpi-old
	$(MPICXX) $(CXXFLAGS) -I. -DTASK1_MPI_PROFILE build/mpi-old/mpi_main.cpp build/mpi-old/mpi_solver.cpp partition.cpp solver.cpp -o build/poisson_mpi-old-profile

build:
	mkdir -p build

build/poisson_seq: main.cpp solver.cpp solver.h pcg.h mpi_profile.h history.h placement.h | build
	$(CXX) $(CXXFLAGS) main.cpp solver.cpp -o $@

build/poisson_omp: main.cpp solver.cpp solver.h pcg.h mpi_profile.h history.h placement.h | build
	$(CXX) $(CXXFLAGS) -fopenmp main.cpp solver.cpp -o $@

build/poisson_mpi-native build/poisson_hybrid-native build/poisson_mpi-native-profile: CXXFLAGS += -DTASK1_NATIVE

build/poisson_mpi build/poisson_mpi-native: mpi_main.cpp mpi_solver.cpp mpi_solver.h partition.cpp partition.h solver.cpp solver.h pcg.h mpi_profile.h history.h placement.h Makefile | build
	$(MPICXX) $(CXXFLAGS) mpi_main.cpp mpi_solver.cpp partition.cpp solver.cpp -o $@

build/poisson_mpi-profile build/poisson_mpi-native-profile: mpi_main.cpp mpi_solver.cpp mpi_solver.h partition.cpp partition.h solver.cpp solver.h pcg.h mpi_profile.h history.h placement.h Makefile | build
	$(MPICXX) $(CXXFLAGS) -DTASK1_MPI_PROFILE mpi_main.cpp mpi_solver.cpp partition.cpp solver.cpp -o $@

build/poisson_hybrid build/poisson_hybrid-native: mpi_main.cpp mpi_solver.cpp mpi_solver.h partition.cpp partition.h solver.cpp solver.h pcg.h mpi_profile.h history.h placement.h Makefile | build
	$(MPICXX) $(CXXFLAGS) -fopenmp mpi_main.cpp mpi_solver.cpp partition.cpp solver.cpp -o $@

build/tests: tests.cpp solver.cpp solver.h pcg.h mpi_profile.h | build
	$(CXX) $(CXXFLAGS) tests.cpp solver.cpp -o $@

build/tests_omp: tests.cpp solver.cpp solver.h pcg.h mpi_profile.h | build
	$(CXX) $(CXXFLAGS) -fopenmp tests.cpp solver.cpp -o $@

build/tests_mpi: mpi_tests.cpp mpi_solver.cpp mpi_solver.h partition.cpp partition.h solver.cpp solver.h pcg.h mpi_profile.h Makefile | build
	$(MPICXX) $(CXXFLAGS) mpi_tests.cpp mpi_solver.cpp partition.cpp solver.cpp -o $@

build/tests_hybrid: mpi_tests.cpp mpi_solver.cpp mpi_solver.h partition.cpp partition.h solver.cpp solver.h pcg.h mpi_profile.h Makefile | build
	$(MPICXX) $(CXXFLAGS) -fopenmp mpi_tests.cpp mpi_solver.cpp partition.cpp solver.cpp -o $@

test: build/tests
	./build/tests

test-omp: build/tests_omp
	OMP_NUM_THREADS=1 ./build/tests_omp
	OMP_NUM_THREADS=4 ./build/tests_omp
	OMP_NUM_THREADS=16 ./build/tests_omp

test-mpi: build/tests_mpi
	$(MPIEXEC) -n 1 ./build/tests_mpi
	$(MPIEXEC) -n 2 ./build/tests_mpi
	$(MPIEXEC) -n 4 ./build/tests_mpi

test-hybrid: build/tests_hybrid
	OMP_NUM_THREADS=4 $(MPIEXEC) -n 1 ./build/tests_hybrid
	OMP_NUM_THREADS=4 $(MPIEXEC) -n 2 ./build/tests_hybrid

.PHONY: compare
compare: mpi hybrid build/poisson_mpi-native build/poisson_hybrid-native

clean:
	rm -f build/poisson_mpi-native build/poisson_mpi-native-profile build/poisson_hybrid-native
	rm -f build/poisson_mpi-layout build/poisson_mpi-padded
	rm -f build/poisson_mpi-old build/poisson_mpi-old-profile build/mpi-old/mpi_main.cpp build/mpi-old/mpi_solver.cpp build/mpi-old/mpi_solver.h
	rm -f build/poisson_seq build/poisson_omp build/poisson_mpi build/poisson_mpi-profile build/poisson_hybrid build/tests build/tests_omp build/tests_mpi build/tests_hybrid
