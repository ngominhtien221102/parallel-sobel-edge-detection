#!/bin/bash
# benchmark_cpu.sh - Do Sequential + MPI tren may ca nhan (WSL), ghi ket qua vao results/cpu.csv
# Anh dau vao: anh meo images/cat.pgm, duoc phong to/thu nho ra nhieu kich thuoc.
#
# Cach dung:  bash scripts/benchmark_cpu.sh
# Doi cau hinh (tuy chon):  SIZES="1024 8192" PROCS="1 2 4 8" bash scripts/benchmark_cpu.sh

SIZES=${SIZES:-"1024 2048 4096 8192"}   # kich thuoc anh vuong N x N
PROCS=${PROCS:-"1 2 4 6 8 12"}          # so process MPI
REPEATS=10                              # so lan lap de lay thoi gian trung binh
CSV=results/cpu.csv

cd "$(dirname "$0")/.."       # chuyen ve thu muc goc cua project
make all || exit 1
mkdir -p tmp results           # tmp/: anh tam cua benchmark, xoa khi chay xong
echo "version,procs,width,height,total_ms,compute_ms,comm_ms,correct" > $CSV

# ---- 1) Strong scaling: giu nguyen kich thuoc anh, tang so process ----
for N in $SIZES; do
    ./bin/resize images/cat.pgm $N $N tmp/cat_$N.pgm

    # Sequential: chay va lay dong CSV
    ./bin/sobel_seq tmp/cat_$N.pgm tmp/seq_$N.pgm $REPEATS > tmp/log.txt
    echo "$(grep CSV tmp/log.txt | cut -d, -f2-),1" | tee -a $CSV

    for P in $PROCS; do
        mpirun --oversubscribe -np $P ./bin/sobel_mpi tmp/cat_$N.pgm tmp/mpi_$N.pgm $REPEATS > tmp/log.txt
        # correct = 1 neu anh MPI giong het anh tuan tu
        if ./bin/compare tmp/seq_$N.pgm tmp/mpi_$N.pgm > /dev/null; then OK=1; else OK=0; fi
        echo "$(grep CSV tmp/log.txt | cut -d, -f2-),$OK" | tee -a $CSV
    done
done

# ---- 2) Weak scaling: moi process luon xu ly 2048 x 1024 pixel -> anh cao 1024 * P hang ----
for P in $PROCS; do
    H=$((1024 * P))
    ./bin/resize images/cat.pgm 2048 $H tmp/weak_$H.pgm
    ./bin/sobel_seq tmp/weak_$H.pgm tmp/weak_seq.pgm 1 > /dev/null
    mpirun --oversubscribe -np $P ./bin/sobel_mpi tmp/weak_$H.pgm tmp/weak_mpi.pgm $REPEATS > tmp/log.txt
    if ./bin/compare tmp/weak_seq.pgm tmp/weak_mpi.pgm > /dev/null; then OK=1; else OK=0; fi
    # doi ten "mpi" thanh "mpi_weak" de phan biet voi strong scaling
    echo "$(grep CSV tmp/log.txt | cut -d, -f2- | sed 's/^mpi,/mpi_weak,/'),$OK" | tee -a $CSV
done

rm -rf tmp                      # don anh tam, ket qua da nam trong file CSV
echo "Xong! Phan tich ket qua:  python3 scripts/analyze.py $CSV"
