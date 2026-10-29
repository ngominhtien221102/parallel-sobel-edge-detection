// sobel_seq.c - Sequential version: ONE process computes Sobel for the whole image.
//
// Build:  gcc -O2 -Iinclude src/sobel_seq.c -o bin/sobel_seq -lm
// Run:    ./bin/sobel_seq input.pgm output.pgm [repeats]
//
// Input:  grayscale PGM image (P5). Each pixel is 1 byte, from 0 to 255.
// Output: PGM image of the same size. The brighter the pixel, the stronger the edge.
// The formula is in sobel_pixel() in include/sobel.h:
// each output pixel only looks at the 3x3 window around it, no other output pixel.
#define _POSIX_C_SOURCE 199309L   // for clock_gettime() / CLOCK_MONOTONIC
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "image_io.h"
#include "sobel.h"

// Current time in milliseconds.
// CLOCK_MONOTONIC only moves forward, system clock changes do not make it jump.
double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

// Compute the edge image. img is not modified. The result goes into edge, same pixel count.
// y goes from the top row to the bottom row. Within each row, x goes left to right.
void sobel_image(const unsigned char *img, unsigned char *edge, int W, int H) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            edge[y * W + x] = sobel_pixel(img, W, H, x, y);
}

int main(int argc, char *argv[]) {
    // Needs at least: program name, input file, output file.
    if (argc < 3) {
        printf("Cach dung: %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        return 1;
    }
    // Number of timed iterations. Defaults to 5.
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Step 1 - Read the whole image into memory. read_pgm fills in W and H.
    int W, H;
    unsigned char *img = read_pgm(argv[1], &W, &H);
    if (img == NULL) return 1;
    unsigned char *edge = (unsigned char *) malloc((size_t) W * H);

    // Step 2 - Compute the edges.
    // The first call is not timed: the machine is still cold (cache, first allocation).
    sobel_image(img, edge, W, H);
    double start = now_ms();
    for (int r = 0; r < repeats; r++)
        sobel_image(img, edge, W, H);
    double t = (now_ms() - start) / repeats;   // average time of one pass

    printf("[Sequential] Anh %dx%d: %.3f ms\n", W, H, t);
    // Line for the benchmark script. The sequential version sends no messages,
    // so the communication time (last number) is 0. The two ms values are equal:
    // total time = compute time.
    printf("CSV,seq,1,%d,%d,%.4f,%.4f,0\n", W, H, t, t);

    // Step 3 - Write the image of the last pass. Every pass gives the same result.
    write_pgm(argv[2], edge, W, H);
    free(img);
    free(edge);
    return 0;
}
