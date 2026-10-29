// image_io.h - Read/write grayscale images in PGM format (P5)
//
// PGM file layout:   P5            <- image type: grayscale, binary
//                    width height  <- size
//                    255           <- maximum gray value
//                    [width*height bytes, one byte per pixel]
#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <stdio.h>
#include <stdlib.h>

// Read a PGM image -> array of width*height bytes (free it after use), NULL on error
static inline unsigned char *read_pgm(const char *path, int *width, int *height) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        printf("Loi: khong mo duoc file %s\n", path);
        return NULL;
    }

    int maxval;
    if (fscanf(f, "P5 %d %d %d", width, height, &maxval) != 3) {
        printf("Loi: %s khong phai anh PGM (P5)\n", path);
        fclose(f);
        return NULL;
    }
    fgetc(f);   // skip the newline right after the header

    size_t size = (size_t) (*width) * (*height);
    unsigned char *img = (unsigned char *) malloc(size);
    if (fread(img, 1, size, f) != size) {
        printf("Loi: file %s bi thieu du lieu\n", path);
        free(img);
        img = NULL;
    }
    fclose(f);
    return img;
}

// Write an image to a PGM file
static inline void write_pgm(const char *path, const unsigned char *img, int width, int height) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        printf("Loi: khong ghi duoc file %s\n", path);
        return;
    }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(img, 1, (size_t) width * height, f);
    fclose(f);
}

#endif
