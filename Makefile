# Makefile - each program is a single source file + 2 headers in include/
#
#   make        -> sobel_seq, sobel_mpi, resize, compare   (WSL / Linux)
#   make clean  -> remove the bin/ folder

CFLAGS = -O2 -Wall -Iinclude
HEADERS = include/sobel.h include/image_io.h

all: bin/sobel_seq bin/sobel_mpi bin/resize bin/compare

bin/sobel_seq: src/sobel_seq.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) src/sobel_seq.c -o bin/sobel_seq -lm

bin/sobel_mpi: src/sobel_mpi.c $(HEADERS)
	mkdir -p bin
	mpicc $(CFLAGS) src/sobel_mpi.c -o bin/sobel_mpi -lm

bin/resize: tools/resize.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) tools/resize.c -o bin/resize

bin/compare: tools/compare.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) tools/compare.c -o bin/compare

clean:
	rm -rf bin

.PHONY: all clean
