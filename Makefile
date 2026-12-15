#-------------------------------------------------------------------------------
# gbperftest/Makefile
#-------------------------------------------------------------------------------

#-------------------------------------------------------------------------------

JOBS ?= 8

F = -DSUITESPARSE_USE_FORTRAN=OFF

default: library

library:
	( cd build && cmake $(F) $(CMAKE_OPTIONS) .. && cmake --build . --config Release -j${JOBS} )

# compile with -g for debugging
debug:
	( cd build && cmake $(F) $(CMAKE_OPTIONS) -DCMAKE_BUILD_TYPE=Debug .. && cmake --build . --config Release -j${JOBS} )

all: library

# remove all files not in the distribution
clean: distclean

purge: distclean

distclean:
	- $(RM) -rf build/* Config/*.tmp

# quick tests with small matrices
test: library
	# gbperf_build: m n nvals seed
	./build/gbperf_build 1000 2000 10000 2
	./build/gbperf_build 1000 1000 10000 2
	# gbperf_malloc: nbig nmalloc ntrials
	./build/gbperf_malloc 1000 10 1000
	# gbperf_select: m n nvals
	./build/gbperf_select 1000 1000 10000
	# gbperf_transpose: m n nvals
	./build/gbperf_transpose 1000 1000 10000
	# gbperf_trianglecount: matrixmarketfile.mtx
	./build/gbperf_trianglecount matrices/karate.mtx
	# gbperf_ewise: m n nvals
	./build/gbperf_ewise 1000 1000 10000
	./build/gbperf_ewise 100 100 100 10000 10000
	./build/gbperf_ewise 100 100 10000 100 10000

etest: library
	# gbperf_ewise: m n nvals
	valgrind ./build/gbperf_ewise 20 20 200

# performance tests
perf: library
	# gbperf_transpose: m n nvals
	./build/gbperf_transpose 1000000 1000000 1000000000
	# gbperf_build: m n nvals seed
	./build/gbperf_build 1000000 1000000 700000000 1

perf1: library
	./build/gbperf_build 1000000 1000000 500000000 1

ew: library
	  ./build/gbperf_ewise 1000000 1000000 500000000
	# ./build/gbperf_ewise  100000 100000  100000000

ew3: library
	# test with tiny nvals(A), large nvals(B) and nvals(M)
	  ./build/gbperf_ewise 1000000 1000000    100000 500000000 500000000
	# test with tiny nvals(B), large nvals(A) and nvals(M)
	  ./build/gbperf_ewise 1000000 1000000 500000000    100000 500000000

ew2: library
	# ./build/gbperf_ewise 1000000 1000000 500000000
	valgrind --leak-check=full --show-leak-kinds=all ./build/gbperf_ewise 1000 1000 30000

sel: library
	# ./build/gbperf_ewise 1000000 1000000 500000000 1
	./build/gbperf_select 100000 100000 500000000

tri:
	# gbperf_trianglecount: matrixmarketfile.mtx
	./build/gbperf_trianglecount /raid/GAP/GAP-road/GAP-road.grb
	./build/gbperf_trianglecount /raid/GAP/GAP-kron/GAP-kron.grb

just: library
	./build/gbperf_build 100 100 20 2

quick: library
	./build/gbperf_build 1000 1000 10000 2

bug: library
	./build/gbperf_build 1000000 1000000 8000000 1

