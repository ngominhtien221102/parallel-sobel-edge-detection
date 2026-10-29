// resize.c - Resize a PGM image (used to make the cat image in several sizes for the benchmark)
// Usage: ./bin/resize input.pgm new_width new_height output.pgm
//
// Nearest-neighbour method:
//   pixel (x, y) of the new image = pixel (x * W_old / W_new, y * H_old / H_new) of the old image
#include <stdio.h>
#include <stdlib.h>
#include "image_io.h"

int main(int argc, char *argv[]) {
    if (argc < 5) {
        printf("Cach dung: %s input.pgm width height output.pgm\n", argv[0]);
        return 1;
    }

    int W, H;
    unsigned char *img = read_pgm(argv[1], &W, &H);
    if (img == NULL) return 1;

    int newW = atoi(argv[2]), newH = atoi(argv[3]);
    unsigned char *out = (unsigned char *) malloc((size_t) newW * newH);

    for (int y = 0; y < newH; y++)
        for (int x = 0; x < newW; x++) {
            int srcX = (int) ((long) x * W / newW);
            int srcY = (int) ((long) y * H / newH);
            out[(size_t) y * newW + x] = img[(size_t) srcY * W + srcX];
        }

    write_pgm(argv[4], out, newW, newH);
    printf("Da tao %s (%dx%d)\n", argv[4], newW, newH);
    free(img);
    free(out);
    return 0;
}
