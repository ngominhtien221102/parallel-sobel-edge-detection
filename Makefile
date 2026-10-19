# Makefile - moi chuong trinh chi la 1 file nguon + 2 header trong include/
#
#   make        -> sobel_seq, sobel_mpi, resize, compare   (tren may: WSL / Linux)
#   make cpu    -> sobel_seq, resize, compare               (khong can MPI)
#   make cuda   -> sobel_cuda                                  (tren Google Colab)
#   make clean  -> xoa thu muc bin/

CFLAGS = -O2 -Wall -Iinclude
HEADERS = include/sobel.h include/image_io.h

all: bin/sobel_seq bin/sobel_mpi bin/resize bin/compare
cpu: bin/sobel_seq bin/resize bin/compare
cuda: bin/sobel_cuda

bin/sobel_seq: src/sobel_seq.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) src/sobel_seq.c -o bin/sobel_seq -lm

bin/sobel_mpi: src/sobel_mpi.c $(HEADERS)
	mkdir -p bin
	mpicc $(CFLAGS) src/sobel_mpi.c -o bin/sobel_mpi -lm

bin/sobel_cuda: src/sobel_cuda.cu $(HEADERS)
	mkdir -p bin
	nvcc -O2 -arch=native -Iinclude src/sobel_cuda.cu -o bin/sobel_cuda

bin/resize: tools/resize.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) tools/resize.c -o bin/resize

bin/compare: tools/compare.c $(HEADERS)
	mkdir -p bin
	gcc $(CFLAGS) tools/compare.c -o bin/compare

clean:
	rm -rf bin

.PHONY: all cpu cuda clean
