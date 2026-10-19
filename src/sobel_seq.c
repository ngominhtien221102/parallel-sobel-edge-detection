// sobel_seq.c — Bản tuần tự: MỘT tiến trình tính Sobel cho cả ảnh.
//
// Biên dịch:  gcc -O2 -Iinclude src/sobel_seq.c -o bin/sobel_seq -lm
// Chạy:       ./bin/sobel_seq input.pgm output.pgm [so_lan_lap]
//
// Đầu vào:  ảnh xám PGM (P5). Mỗi pixel là 1 byte, từ 0 đến 255.
// Đầu ra:   ảnh PGM cùng kích thước. Pixel càng sáng thì biên càng mạnh.
// Công thức nằm ở sobel_pixel() trong include/sobel.h:
// mỗi pixel ra chỉ nhìn ô 3x3 quanh nó, không cần pixel ra nào khác.
#define _POSIX_C_SOURCE 199309L   // để dùng clock_gettime() / CLOCK_MONOTONIC
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "image_io.h"
#include "sobel.h"

// Lấy thời điểm hiện tại, đơn vị mili giây.
// CLOCK_MONOTONIC chỉ tăng, không bị chỉnh giờ hệ thống làm nhảy số.
double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

// Tính ảnh biên. img không bị sửa. Kết quả ghi vào edge, cùng số pixel.
// y đi từ hàng trên xuống hàng dưới. Trong mỗi hàng, x đi từ trái sang phải.
void sobel_image(const unsigned char *img, unsigned char *edge, int W, int H) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            edge[y * W + x] = sobel_pixel(img, W, H, x, y);
}

int main(int argc, char *argv[]) {
    // Cần ít nhất: tên chương trình, file vào, file ra.
    if (argc < 3) {
        printf("Cach dung: %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        return 1;
    }
    // Số lần lặp khi bấm giờ. Bỏ trống thì lấy 5.
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Bước 1 — Đọc cả ảnh vào bộ nhớ. W, H được hàm đọc điền vào.
    int W, H;
    unsigned char *img = read_pgm(argv[1], &W, &H);
    if (img == NULL) return 1;
    unsigned char *edge = (unsigned char *) malloc((size_t) W * H);

    // Bước 2 — Tính biên.
    // Lần gọi đầu không bấm giờ: máy còn lạnh (cache, lần cấp phát đầu).
    sobel_image(img, edge, W, H);
    double start = now_ms();
    for (int r = 0; r < repeats; r++)
        sobel_image(img, edge, W, H);
    double t = (now_ms() - start) / repeats;   // trung bình một lần tính

    printf("[Sequential] Anh %dx%d: %.3f ms\n", W, H, t);
    // Dòng cho script benchmark. Bản tuần tự không gửi tin cho ai,
    // nên thời gian trao đổi (số cuối) là 0. Hai số ms bằng nhau:
    // tổng thời gian = thời gian tính.
    printf("CSV,seq,1,%d,%d,%.4f,%.4f,0\n", W, H, t, t);

    // Bước 3 — Ghi ảnh của lần tính cuối. Mọi lần tính cùng một kết quả.
    write_pgm(argv[2], edge, W, H);
    free(img);
    free(edge);
    return 0;
}
