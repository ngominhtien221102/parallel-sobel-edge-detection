// sobel_seq.c - Phien ban 1: Sobel TUAN TU tren CPU (lam moc de tinh Speedup)
//
// Bien dich:  gcc -O2 -Iinclude src/sobel_seq.c -o bin/sobel_seq -lm
// Chay:       ./bin/sobel_seq input.pgm output.pgm [so_lan_lap]
#define _POSIX_C_SOURCE 199309L   // de dung clock_gettime() / CLOCK_MONOTONIC (dong ho do thoi gian)
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "image_io.h"
#include "sobel.h"

// Thoi gian hien tai (ms)
double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

// Ap dung Sobel cho tung pixel cua anh
void sobel_image(const unsigned char *img, unsigned char *edge, int W, int H) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            edge[y * W + x] = sobel_pixel(img, W, H, x, y);
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Cach dung: %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        return 1;
    }
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Step 1: Doc anh
    int W, H;
    unsigned char *img = read_pgm(argv[1], &W, &H);
    if (img == NULL) return 1;
    unsigned char *edge = (unsigned char *) malloc((size_t) W * H);

    // Step 2: Chay thu 1 lan (warm-up), sau do do thoi gian trung binh cua 'repeats' lan
    sobel_image(img, edge, W, H);
    double start = now_ms();
    for (int r = 0; r < repeats; r++)
        sobel_image(img, edge, W, H);
    double t = (now_ms() - start) / repeats;

    printf("[Sequential] Anh %dx%d: %.3f ms\n", W, H, t);
    // Dong CSV de script benchmark doc: version,procs,width,height,total_ms,compute_ms,comm_ms
    printf("CSV,seq,1,%d,%d,%.4f,%.4f,0\n", W, H, t, t);

    // Step 3: Ghi ket qua
    write_pgm(argv[2], edge, W, H);
    free(img);
    free(edge);
    return 0;
}
