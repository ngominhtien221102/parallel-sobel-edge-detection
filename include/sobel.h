// sobel.h - Sobel algorithm, shared by both versions (Sequential and MPI)
//
//        | -1  0  +1 |            | -1  -2  -1 |
//   Gx = | -2  0  +2 |       Gy = |  0   0   0 |        G = sqrt(Gx^2 + Gy^2)
//        | -1  0  +1 |            | +1  +2  +1 |
#ifndef SOBEL_H
#define SOBEL_H

#include <math.h>

// Pixel value at (x, y). If (x, y) is outside the image, use the nearest edge pixel.
static inline int get_pixel(const unsigned char *img, int width, int height, int x, int y) {
    if (x < 0) x = 0;
    if (x >= width) x = width - 1;
    if (y < 0) y = 0;
    if (y >= height) y = height - 1;
    return img[y * width + x];
}

// Edge magnitude at pixel (x, y): multiply the 3x3 neighbourhood by the Gx and Gy masks
static inline unsigned char sobel_pixel(const unsigned char *img, int width, int height, int x, int y) {
    const int Gx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    const int Gy[3][3] = { {-1, -2, -1}, {0, 0, 0}, {1, 2, 1} };

    int gx = 0, gy = 0;
    for (int i = 0; i < 3; i++) {          // i: mask row
        for (int j = 0; j < 3; j++) {      // j: mask column
            int p = get_pixel(img, width, height, x + j - 1, y + i - 1);
            gx += Gx[i][j] * p;
            gy += Gy[i][j] * p;
        }
    }

    int g = (int) sqrtf((float) (gx * gx + gy * gy));
    if (g > 255) g = 255;
    return (unsigned char) g;
}

#endif
