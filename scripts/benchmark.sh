#!/bin/bash
# benchmark.sh - Measure Sequential + MPI on a personal machine (WSL), write results to results/benchmark.csv
# Input image: the cat image images/cat.pgm, scaled up/down to several sizes.
#
# Usage:  bash scripts/benchmark.sh
# Change the configuration (optional):  SIZES="1024 8192" PROCS="1 2 4 8" bash scripts/benchmark.sh

SIZES=${SIZES:-"1024 2048 4096 8192"}   # size of the square N x N images
PROCS=${PROCS:-"1 2 4 6 8 12"}          # number of MPI processes
REPEATS=10                              # number of iterations to average
CSV=results/benchmark.csv

cd "$(dirname "$0")/.."       # go to the project root
make all || exit 1
mkdir -p tmp results           # tmp/: temporary benchmark images, deleted at the end
echo "version,procs,width,height,total_ms,compute_ms,comm_ms,correct" > $CSV

# ---- 1) Strong scaling: keep the image size fixed, increase the number of processes ----
for N in $SIZES; do
    ./bin/resize images/cat.pgm $N $N tmp/cat_$N.pgm

    # Sequential: run and take the CSV line
    ./bin/sobel_seq tmp/cat_$N.pgm tmp/seq_$N.pgm $REPEATS > tmp/log.txt
    echo "$(grep CSV tmp/log.txt | cut -d, -f2-),1" | tee -a $CSV

    for P in $PROCS; do
        mpirun --oversubscribe -np $P ./bin/sobel_mpi tmp/cat_$N.pgm tmp/mpi_$N.pgm $REPEATS > tmp/log.txt
        # correct = 1 if the MPI image is identical to the sequential image
        if ./bin/compare tmp/seq_$N.pgm tmp/mpi_$N.pgm > /dev/null; then OK=1; else OK=0; fi
        echo "$(grep CSV tmp/log.txt | cut -d, -f2-),$OK" | tee -a $CSV
    done
done

# ---- 2) Weak scaling: each process always handles 2048 x 1024 pixels -> image is 1024 * P rows tall ----
for P in $PROCS; do
    H=$((1024 * P))
    ./bin/resize images/cat.pgm 2048 $H tmp/weak_$H.pgm
    ./bin/sobel_seq tmp/weak_$H.pgm tmp/weak_seq.pgm 1 > /dev/null
    mpirun --oversubscribe -np $P ./bin/sobel_mpi tmp/weak_$H.pgm tmp/weak_mpi.pgm $REPEATS > tmp/log.txt
    if ./bin/compare tmp/weak_seq.pgm tmp/weak_mpi.pgm > /dev/null; then OK=1; else OK=0; fi
    # rename "mpi" to "mpi_weak" to tell it apart from strong scaling
    echo "$(grep CSV tmp/log.txt | cut -d, -f2- | sed 's/^mpi,/mpi_weak,/'),$OK" | tee -a $CSV
done

rm -rf tmp                      # clean up temporary images, the results are in the CSV file
echo "Xong! Phan tich ket qua:  python3 scripts/analyze.py $CSV"
