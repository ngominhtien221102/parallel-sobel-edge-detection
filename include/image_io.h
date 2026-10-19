// image_io.h - Doc/ghi anh xam dinh dang PGM (P5)
//
// Cau truc file PGM:   P5            <- loai anh: anh xam, luu nhi phan
//                      width height  <- kich thuoc
//                      255           <- muc xam lon nhat
//                      [width*height byte, moi byte la 1 pixel]
#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <stdio.h>
#include <stdlib.h>

// Doc anh PGM -> tra ve mang width*height byte (nho free sau khi dung), NULL neu loi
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
    fgetc(f);   // bo ky tu xuong dong ngay sau header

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

// Ghi anh ra file PGM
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
