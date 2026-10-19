// compare.c - Kiem tra tinh dung: so sanh 2 anh PGM tung pixel
// Cach dung: ./bin/compare anh_chuan.pgm anh_can_kiem_tra.pgm
// Ket qua tra ve: 0 = giong het nhau, 1 = khac nhau
#include <stdio.h>
#include <stdlib.h>
#include "image_io.h"

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Cach dung: %s anh_chuan.pgm anh_can_kiem_tra.pgm\n", argv[0]);
        return 1;
    }

    int W1, H1, W2, H2;
    unsigned char *a = read_pgm(argv[1], &W1, &H1);
    unsigned char *b = read_pgm(argv[2], &W2, &H2);
    if (a == NULL || b == NULL || W1 != W2 || H1 != H2) {
        printf("KHAC: khong doc duoc anh hoac 2 anh khac kich thuoc\n");
        return 1;
    }

    // Dem so pixel khac nhau
    long total = (long) W1 * H1, diff = 0;
    for (long i = 0; i < total; i++)
        if (a[i] != b[i]) diff++;

    if (diff == 0) printf("KHOP 100%% (%ld pixel)\n", total);
    else           printf("KHAC: %ld / %ld pixel\n", diff, total);

    free(a);
    free(b);
    return (diff == 0) ? 0 : 1;
}
