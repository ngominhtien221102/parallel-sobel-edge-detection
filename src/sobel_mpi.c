// sobel_mpi.c - MPI version: several processes compute Sobel together, one strip of rows each.
//
// Build:  mpicc -O2 -Iinclude src/sobel_mpi.c -o bin/sobel_mpi -lm
// Run:    mpirun -np 4 ./bin/sobel_mpi input.pgm output.pgm [repeats]
//
// Same sobel_pixel() as the sequential version. The difference is that the image is split by ROWS.
// Each process keeps its own r rows, plus 2 ghost rows:
//
//   local[0]           top ghost    = last row of the process above
//   local[1 .. r]      rows owned by this process
//   local[r + 1]       bottom ghost = first row of the process below
//
// Two ghost rows are needed because the 3x3 window at a strip edge must read one row just above
// and one row just below. Those two rows belong to the neighbouring processes.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "image_io.h"
#include "sobel.h"

int main(int argc, char *argv[]) {
    int NP, Rank;
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &NP);    // NP   = total number of processes
    MPI_Comm_rank(MPI_COMM_WORLD, &Rank);  // Rank = index of this process, 0 .. NP-1

    // Stop if the input or output file is missing. Only rank 0 prints the usage.
    if (argc < 3) {
        if (Rank == 0) printf("Cach dung: mpirun -np N %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    // Number of timed iterations. Defaults to 5.
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Step 1 - Only rank 0 reads the image. The other ranks do not know W, H yet.
    int W = 0, H = 0;
    unsigned char *img = NULL, *edge = NULL;
    if (Rank == 0) {
        img = read_pgm(argv[1], &W, &H);
        if (img == NULL) MPI_Abort(MPI_COMM_WORLD, 1);
        edge = (unsigned char *) malloc((size_t) W * H);  // buffer for the merged result
    }
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);  // send the width to every rank
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);  // send the height to every rank

    // Step 2 - Split the rows. If H is not divisible, the first ranks get one extra row.
    // counts[p] = number of BYTES rank p receives. displs[p] = first byte of that strip in the full image.
    int *counts = (int *) malloc(NP * sizeof(int));
    int *displs = (int *) malloc(NP * sizeof(int));
    int offset = 0;
    for (int p = 0; p < NP; p++) {
        int rows_p = H / NP + (p < H % NP ? 1 : 0);
        counts[p] = rows_p * W;
        displs[p] = offset;
        offset += counts[p];
    }
    int rows = counts[Rank] / W;   // r: rows owned by this process

    // local has 2 extra ghost rows. local_edge only holds the rows this process computes, no ghosts.
    unsigned char *local      = (unsigned char *) malloc((size_t) (rows + 2) * W);
    unsigned char *local_edge = (unsigned char *) malloc((size_t) rows * W);

    // Neighbours above / below. MPI_PROC_NULL = nobody: a Sendrecv to it is skipped.
    int up   = (Rank == 0)      ? MPI_PROC_NULL : Rank - 1;
    int down = (Rank == NP - 1) ? MPI_PROC_NULL : Rank + 1;

    // Accumulated time (seconds) of the slowest rank over the iterations.
    double t_scatter = 0, t_halo = 0, t_compute = 0, t_gather = 0, t_total = 0;

    // r = 0 is a warm-up run and is not timed. Only iterations 1 .. repeats are counted.
    for (int r = 0; r <= repeats; r++) {
        MPI_Barrier(MPI_COMM_WORLD);   // all ranks start together
        double t0 = MPI_Wtime();

        // Step 3 - Split the image. Write into local starting at row 1 (row 0 is kept for the top ghost).
        MPI_Scatterv(img, counts, displs, MPI_UNSIGNED_CHAR,
                     local + W, rows * W, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        // Step 4 - Exchange ghost rows. Tags 0 and 1 keep the two directions apart.
        // (a) Send my first row to the process above, receive the bottom ghost from the process below.
        MPI_Sendrecv(local + 1 * W,          W, MPI_UNSIGNED_CHAR, up,   0,
                     local + (rows + 1) * W, W, MPI_UNSIGNED_CHAR, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // (b) Send my last row to the process below, receive the top ghost from the process above.
        MPI_Sendrecv(local + rows * W, W, MPI_UNSIGNED_CHAR, down, 1,
                     local + 0 * W,    W, MPI_UNSIGNED_CHAR, up,   1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // The two image borders have no neighbour: copy our own edge row into the ghost.
        // Same as get_pixel() in the sequential version: a missing cell uses the edge pixel.
        if (Rank == 0)      memcpy(local, local + W, W);
        if (Rank == NP - 1) memcpy(local + (rows + 1) * W, local + rows * W, W);
        double t2 = MPI_Wtime();

        // Step 5 - Compute Sobel for rows 1 .. rows of local.
        // The height passed to the function is rows+2 so it can read both ghosts.
        // The result goes into local_edge, so the row index there is y - 1.
        for (int y = 1; y <= rows; y++)
            for (int x = 0; x < W; x++)
                local_edge[(y - 1) * W + x] = sobel_pixel(local, W, rows + 2, x, y);
        double t3 = MPI_Wtime();

        // Step 6 - Gather local_edge from every rank into edge on rank 0.
        MPI_Gatherv(local_edge, rows * W, MPI_UNSIGNED_CHAR,
                    edge, counts, displs, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t4 = MPI_Wtime();

        // The time of a phase = the time of the slowest rank (MAX).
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
        // Convert seconds to milliseconds and divide by the number of timed iterations.
        double k = 1000.0 / repeats;
        t_scatter *= k; t_halo *= k; t_compute *= k; t_gather *= k; t_total *= k;
        double overhead = t_total - t_compute;   // Scatter + Halo + Gather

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
