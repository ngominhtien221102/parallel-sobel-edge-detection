#!/bin/bash
# benchmark_gpu.sh - Do Sequential + CUDA tren Google Colab, ghi ket qua vao results/gpu.csv
# (Chay lai ban tuan tu tren Colab de Speedup cua GPU duoc so voi CPU cua cung 1 may)
# Anh dau vao: anh meo images/cat.pgm, duoc phong to/thu nho ra nhieu kich thuoc.
# Cach dung:  bash scripts/benchmark_gpu.sh

SIZES=${SIZES:-"1024 2048 4096 8192"}
REPEATS=10
CSV=results/gpu.csv

cd "$(dirname "$0")/.."
make cpu cuda || exit 1
mkdir -p tmp results           # tmp/: anh tam cua benchmark, xoa khi chay xong
echo "version,procs,width,height,total_ms,compute_ms,comm_ms,correct" > $CSV

for N in $SIZES; do
    ./bin/resize images/cat.pgm $N $N tmp/cat_$N.pgm

    # Sequential
    ./bin/sobel_seq tmp/cat_$N.pgm tmp/seq_$N.pgm $REPEATS > tmp/log.txt
    echo "$(grep CSV tmp/log.txt | cut -d, -f2-),1" | tee -a $CSV

    # CUDA: in ra 2 dong CSV (kernel naive va kernel shared)
    ./bin/sobel_cuda tmp/cat_$N.pgm tmp/cuda_$N.pgm $REPEATS > tmp/log.txt
    # correct = 1 neu anh CUDA giong het anh tuan tu VA 2 kernel cho cung ket qua
    OK=0
    if ./bin/compare tmp/seq_$N.pgm tmp/cuda_$N.pgm > /dev/null && \
       grep -q "Naive vs Shared: 0 pixel" tmp/log.txt; then OK=1; fi
    grep CSV tmp/log.txt | cut -d, -f2- | sed "s/$/,$OK/" | tee -a $CSV
done

rm -rf tmp                      # don anh tam, ket qua da nam trong file CSV
echo "Xong! Phan tich ket qua:  python3 scripts/analyze.py $CSV"
