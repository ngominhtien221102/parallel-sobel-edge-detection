// sobel_mpi.c — Bản MPI: nhiều process cùng tính Sobel, mỗi process một dải hàng.
//
// Biên dịch:  mpicc -O2 -Iinclude src/sobel_mpi.c -o bin/sobel_mpi -lm
// Chạy:       mpirun -np 4 ./bin/sobel_mpi input.pgm output.pgm [so_lan_lap]
//
// Cùng hàm sobel_pixel() với bản tuần tự. Khác ở chỗ ảnh bị cắt theo HÀNG.
// Mỗi process giữ r hàng của mình, cộng 2 hàng ghost:
//
//   local[0]           ghost trên  = hàng cuối của process phía trên
//   local[1 .. r]      hàng mình sở hữu
//   local[r + 1]       ghost dưới  = hàng đầu của process phía dưới
//
// Cần 2 hàng ghost vì ô 3x3 ở mép dải phải đọc một hàng ngay trên
// và một hàng ngay dưới. Hai hàng đó thuộc process bên cạnh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "image_io.h"
#include "sobel.h"

int main(int argc, char *argv[]) {
    int NP, Rank;
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &NP);    // NP   = tổng số process
    MPI_Comm_rank(MPI_COMM_WORLD, &Rank);  // Rank = số thứ tự của process này, 0 .. NP-1

    // Thiếu file vào hoặc file ra thì dừng. Chỉ rank 0 in hướng dẫn.
    if (argc < 3) {
        if (Rank == 0) printf("Cach dung: mpirun -np N %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    // Số lần lặp khi bấm giờ. Bỏ trống thì lấy 5.
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Bước 1 — Chỉ rank 0 đọc ảnh. Các rank khác chưa có W, H.
    int W = 0, H = 0;
    unsigned char *img = NULL, *edge = NULL;
    if (Rank == 0) {
        img = read_pgm(argv[1], &W, &H);
        if (img == NULL) MPI_Abort(MPI_COMM_WORLD, 1);
        edge = (unsigned char *) malloc((size_t) W * H);  // chỗ ghép ảnh kết quả
    }
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);  // gửi chiều rộng cho mọi rank
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);  // gửi chiều cao cho mọi rank

    // Bước 2 — Chia hàng. H không chia hết thì các rank đầu nhận thêm 1 hàng.
    // counts[p] = số BYTE rank p nhận. displs[p] = byte đầu của dải đó trong ảnh đầy đủ.
    int *counts = (int *) malloc(NP * sizeof(int));
    int *displs = (int *) malloc(NP * sizeof(int));
    int offset = 0;
    for (int p = 0; p < NP; p++) {
        int rows_p = H / NP + (p < H % NP ? 1 : 0);
        counts[p] = rows_p * W;
        displs[p] = offset;
        offset += counts[p];
    }
    int rows = counts[Rank] / W;   // r: số hàng của riêng process này

    // local có thêm 2 hàng ghost. local_edge chỉ chứa hàng mình tính, không chứa ghost.
    unsigned char *local      = (unsigned char *) malloc((size_t) (rows + 2) * W);
    unsigned char *local_edge = (unsigned char *) malloc((size_t) rows * W);

    // Hàng xóm trên / dưới. MPI_PROC_NULL = không có ai: Sendrecv tới đó sẽ bỏ qua.
    int up   = (Rank == 0)      ? MPI_PROC_NULL : Rank - 1;
    int down = (Rank == NP - 1) ? MPI_PROC_NULL : Rank + 1;

    // Cộng dồn thời gian (giây) của rank chậm nhất qua các lần lặp.
    double t_scatter = 0, t_halo = 0, t_compute = 0, t_gather = 0, t_total = 0;

    // r = 0 là lần chạy thử, không cộng vào thời gian. Các lần 1 .. repeats mới được tính.
    for (int r = 0; r <= repeats; r++) {
        MPI_Barrier(MPI_COMM_WORLD);   // mọi rank cùng xuất phát
        double t0 = MPI_Wtime();

        // Bước 3 — Cắt ảnh. Ghi vào local bắt đầu từ hàng 1 (chừa hàng 0 cho ghost trên).
        MPI_Scatterv(img, counts, displs, MPI_UNSIGNED_CHAR,
                     local + W, rows * W, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        // Bước 4 — Đổi hàng ghost. Tag 0 và tag 1 để hai chiều không lẫn nhau.
        // (a) Gửi hàng đầu của mình cho process trên, nhận ghost dưới từ process dưới.
        MPI_Sendrecv(local + 1 * W,          W, MPI_UNSIGNED_CHAR, up,   0,
                     local + (rows + 1) * W, W, MPI_UNSIGNED_CHAR, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // (b) Gửi hàng cuối của mình cho process dưới, nhận ghost trên từ process trên.
        MPI_Sendrecv(local + rows * W, W, MPI_UNSIGNED_CHAR, down, 1,
                     local + 0 * W,    W, MPI_UNSIGNED_CHAR, up,   1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // Hai đầu ảnh không có hàng xóm: chép hàng mép của chính mình vào ghost.
        // Giống get_pixel() của bản tuần tự, ô thiếu thì dùng pixel sát mép.
        if (Rank == 0)      memcpy(local, local + W, W);
        if (Rank == NP - 1) memcpy(local + (rows + 1) * W, local + rows * W, W);
        double t2 = MPI_Wtime();

        // Bước 5 — Tính Sobel cho hàng 1 .. rows trong local.
        // Chiều cao đưa vào hàm là rows+2 để nó đọc được cả hai ghost.
        // Kết quả ghi vào local_edge, nên chỉ số hàng là y - 1.
        for (int y = 1; y <= rows; y++)
            for (int x = 0; x < W; x++)
                local_edge[(y - 1) * W + x] = sobel_pixel(local, W, rows + 2, x, y);
        double t3 = MPI_Wtime();

        // Bước 6 — Ghép local_edge của mọi rank về mảng edge trên rank 0.
        MPI_Gatherv(local_edge, rows * W, MPI_UNSIGNED_CHAR,
                    edge, counts, displs, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        double t4 = MPI_Wtime();

        // Thời gian một pha = thời gian của rank chậm nhất (phép MAX).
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
        // Đổi giây sang mili giây và chia cho số lần đã bấm giờ.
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
