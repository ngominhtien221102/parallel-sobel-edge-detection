// sobel.h - Thuat toan Sobel, dung chung cho ca 3 phien ban (Sequential, MPI, CUDA)
//
//        | -1  0  +1 |            | -1  -2  -1 |
//   Gx = | -2  0  +2 |       Gy = |  0   0   0 |        G = sqrt(Gx^2 + Gy^2)
//        | -1  0  +1 |            | +1  +2  +1 |
#ifndef SOBEL_H
#define SOBEL_H

#include <math.h>

// Khi bien dich bang nvcc, ham duoc dung ca tren CPU (host) lan GPU (device)
#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// Lay gia tri pixel (x, y). Neu (x, y) nam ngoai anh thi lay pixel bien gan nhat.
static inline HOST_DEVICE int get_pixel(const unsigned char *img, int width, int height, int x, int y) {
    if (x < 0) x = 0;
    if (x >= width) x = width - 1;
    if (y < 0) y = 0;
    if (y >= height) y = height - 1;
    return img[y * width + x];
}

// Tinh do lon bien tai pixel (x, y): nhan lan can 3x3 voi 2 mat na Gx, Gy
static inline HOST_DEVICE unsigned char sobel_pixel(const unsigned char *img, int width, int height,
                                                    int x, int y) {
    const int Gx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    const int Gy[3][3] = { {-1, -2, -1}, {0, 0, 0}, {1, 2, 1} };

    int gx = 0, gy = 0;
    for (int i = 0; i < 3; i++) {          // i: hang cua mat na
        for (int j = 0; j < 3; j++) {      // j: cot cua mat na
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
