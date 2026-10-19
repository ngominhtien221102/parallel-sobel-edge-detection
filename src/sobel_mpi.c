// sobel_mpi.c - Phien ban 2: Sobel SONG SONG voi MPI
//
// Bien dich:  mpicc -O2 -Iinclude src/sobel_mpi.c -o bin/sobel_mpi -lm
// Chay:       mpirun -np 4 ./bin/sobel_mpi input.pgm output.pgm [so_lan_lap]
//
// Y tuong (giong bai Heat1D_Boundary_MPI, nhung moi "diem" la 1 HANG anh):
//   Anh duoc chia thanh NP khoi hang. Moi process giu 'rows' hang cua minh + 2 hang ghost:
//        hang 0         <- ghost: hang cuoi cua process ben tren
//        hang 1..rows   <- du lieu cua process
//        hang rows+1    <- ghost: hang dau cua process ben duoi
//   Can 2 hang ghost vi Sobel o hang bien cua khoi phai doc hang ngay tren / ngay duoi.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "image_io.h"
#include "sobel.h"

int main(int argc, char *argv[]) {
    int NP, Rank;
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &NP);
    MPI_Comm_rank(MPI_COMM_WORLD, &Rank);

    if (argc < 3) {
        if (Rank == 0) printf("Cach dung: mpirun -np N %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Step 1: Rank 0 doc anh, roi gui kich thuoc anh cho tat ca process
    int W = 0, H = 0;
    unsigned char *img = NULL, *edge = NULL;
    if (Rank == 0) {
        img = read_pgm(argv[1], &W, &H);
        if (img == NULL) MPI_Abort(MPI_COMM_WORLD, 1);
        edge = (unsigned char *) malloc((size_t) W * H);
    }
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Step 2: Chia hang cho cac process.
    // Neu H khong chia het cho NP thi (H % NP) process dau tien nhan them 1 hang.
    int *counts = (int *) malloc(NP * sizeof(int));   // so byte moi process nhan
    int *displs = (int *) malloc(NP * sizeof(int));   // vi tri bat dau cua moi khoi trong anh
    int offset = 0;
    for (int p = 0; p < NP; p++) {
        int rows_p = H / NP + (p < H % NP ? 1 : 0);
        counts[p] = rows_p * W;
        displs[p] = offset;
        offset += counts[p];
    }
    int rows = counts[Rank] / W;   // so hang cua process nay

    unsigned char *local      = (unsigned char *) malloc((size_t) (rows + 2) * W);  // + 2 hang ghost
    unsigned char *local_edge = (unsigned char *) malloc((size_t) rows * W);

    // Process ben tren / ben duoi. MPI_PROC_NULL = khong co hang xom (Sendrecv se bo qua)
    int up   = (Rank == 0)      ? MPI_PROC_NULL : Rank - 1;
    int down = (Rank == NP - 1) ? MPI_PROC_NULL : Rank + 1;

    // Tong thoi gian (giay) cua tung pha, cong don qua cac lan lap
    double t_scatter = 0, t_halo = 0, t_compute = 0, t_gather = 0, t_total = 0;

    for (int r = 0; r <= repeats; r++) {   // r = 0 la lan chay thu (warm-up), khong tinh thoi gian
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        // Step 3: Phan phat cac khoi hang, ghi vao hang 1..rows cua bo dem local
        MPI_Scatterv(img, counts, displs, MPI_UNSIGNED_CHAR,
                     local + W, rows * W, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        // Step 4: Trao doi hang ghost voi process ben tren va ben duoi
        // (a) Gui hang dau cua minh len tren, nhan hang ghost duoi tu process ben duoi
        MPI_Sendrecv(local + 1 * W,          W, MPI_UNSIGNED_CHAR, up,   0,
                     local + (rows + 1) * W, W, MPI_UNSIGNED_CHAR, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // (b) Gui hang cuoi cua minh xuong duoi, nhan hang ghost tren tu process ben tren
        MPI_Sendrecv(local + rows * W, W, MPI_UNSIGNED_CHAR, down, 1,
                     local + 0 * W,    W, MPI_UNSIGNED_CHAR, up,   1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // O 2 dau anh khong co hang xom -> lap lai hang bien (giong ban tuan tu)
        if (Rank == 0)      memcpy(local, local + W, W);
        if (Rank == NP - 1) memcpy(local + (rows + 1) * W, local + rows * W, W);
        double t2 = MPI_Wtime();

        // Step 5: Moi process tinh Sobel cho cac hang cua minh (hang 1..rows)
        for (int y = 1; y <= rows; y++)
            for (int x = 0; x < W; x++)
                local_edge[(y - 1) * W + x] = sobel_pixel(local, W, rows + 2, x, y);
        double t3 = MPI_Wtime();

        // Step 6: Gom ket qua cua cac process ve Rank 0
        MPI_Gatherv(local_edge, rows * W, MPI_UNSIGNED_CHAR,
                    edge, counts, displs, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t4 = MPI_Wtime();

        // Thoi gian chung = thoi gian cua process CHAM NHAT -> lay MAX tren tat ca process
        double mine[5] = { t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0 };
        double slowest[5];
        MPI_Reduce(mine, slowest, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (r > 0) {
            t_scatter += slowest[0];
            t_halo    += slowest[1];
            t_compute += slowest[2];
            t_gather  += slowest[3];
            t_total   += slowest[4];
        }
    }

    if (Rank == 0) {
        // Doi sang ms va lay trung binh
        double k = 1000.0 / repeats;
        t_scatter *= k; t_halo *= k; t_compute *= k; t_gather *= k; t_total *= k;
        double overhead = t_total - t_compute;   // chi phi song song = Scatter + Halo + Gather

        printf("[MPI] Anh %dx%d, %d process: Scatter %.3f | Halo %.3f | Compute %.3f | Gather %.3f"
               " | Total %.3f ms\n", W, H, NP, t_scatter, t_halo, t_compute, t_gather, t_total);
        printf("CSV,mpi,%d,%d,%d,%.4f,%.4f,%.4f\n", NP, W, H, t_total, t_compute, overhead);
        write_pgm(argv[2], edge, W, H);
    }

    free(local);
    free(local_edge);
    free(counts);
    free(displs);
    free(img);
    free(edge);
    MPI_Finalize();
    return 0;
}
