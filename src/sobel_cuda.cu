// sobel_cuda.cu - Phien ban 3: Sobel SONG SONG tren GPU voi CUDA (chay tren Google Colab)
//
// Bien dich:  nvcc -O2 -arch=native -Iinclude src/sobel_cuda.cu -o bin/sobel_cuda
// Chay:       ./bin/sobel_cuda input.pgm output.pgm [so_lan_lap]
//
// Y tuong: moi THREAD tinh 1 PIXEL. Block 16x16 thread, grid gom du block de phu kin anh.
// Co 2 kernel de so sanh:
//   1) sobel_naive : doc 9 pixel lan can truc tiep tu global memory (bo nho chinh cua GPU)
//   2) sobel_shared: ca block nap truoc 1 vung anh vao shared memory (bo nho nhanh trong block),
//                    sau do moi thread doc lan can tu shared memory
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_io.h"
#include "sobel.h"

#define BLOCK 16            // moi block co 16 x 16 thread
#define TILE  (BLOCK + 2)   // vung anh can cho 1 block: 16x16 pixel + vien 1 pixel = 18x18

//=========================
// Kernel 1: doc truc tiep tu global memory
__global__ void sobel_naive(const unsigned char *in, unsigned char *out, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // cot cua pixel ma thread nay phu trach
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // hang
    if (x < W && y < H)
        out[y * W + x] = sobel_pixel(in, W, H, x, y);
}

//=========================
// Kernel 2: dung shared memory
__global__ void sobel_shared(const unsigned char *in, unsigned char *out, int W, int H) {
    __shared__ unsigned char tile[TILE][TILE];

    int bx = blockIdx.x * BLOCK;   // goc tren-trai cua block trong anh
    int by = blockIdx.y * BLOCK;
    int tx = threadIdx.x, ty = threadIdx.y;

    // B1: Nap vung 18x18 pixel tu global memory vao shared memory.
    //     Vung co 324 pixel ma block chi co 256 thread -> moi thread nap 1 hoac 2 pixel.
    for (int i = ty * BLOCK + tx; i < TILE * TILE; i += BLOCK * BLOCK) {
        int row = i / TILE, col = i % TILE;
        tile[row][col] = get_pixel(in, W, H, bx + col - 1, by + row - 1);
    }
    __syncthreads();   // doi tat ca thread trong block nap xong

    // B2: Tinh Sobel, doc lan can tu shared memory.
    //     Pixel cua thread (tx, ty) nam o vi tri (tx + 1, ty + 1) trong tile (do co vien 1 pixel).
    int x = bx + tx, y = by + ty;
    if (x < W && y < H)
        out[y * W + x] = sobel_pixel(&tile[0][0], TILE, TILE, tx + 1, ty + 1);
}

//=========================
// Chay 1 kernel 'repeats' lan, do thoi gian trung binh cua 3 buoc: CPU->GPU, kernel, GPU->CPU
void run_on_gpu(int use_shared, const unsigned char *img, unsigned char *edge,
                unsigned char *d_in, unsigned char *d_out, int W, int H, int repeats) {
    size_t bytes = (size_t) W * H;
    dim3 block(BLOCK, BLOCK);
    dim3 grid((W + BLOCK - 1) / BLOCK, (H + BLOCK - 1) / BLOCK);   // lam tron len de phu kin anh

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    float t_h2d = 0, t_kernel = 0, t_d2h = 0;

    for (int r = 0; r <= repeats; r++) {   // r = 0 la lan chay thu (warm-up), khong tinh thoi gian
        cudaEventRecord(e0);
        cudaMemcpy(d_in, img, bytes, cudaMemcpyHostToDevice);     // (1) copy anh CPU -> GPU
        cudaEventRecord(e1);
        if (use_shared) sobel_shared<<<grid, block>>>(d_in, d_out, W, H);   // (2) tinh tren GPU
        else            sobel_naive <<<grid, block>>>(d_in, d_out, W, H);
        cudaEventRecord(e2);
        cudaMemcpy(edge, d_out, bytes, cudaMemcpyDeviceToHost);   // (3) copy ket qua GPU -> CPU
        cudaEventRecord(e3);
        cudaEventSynchronize(e3);

        if (r > 0) {
            float ms;
            cudaEventElapsedTime(&ms, e0, e1); t_h2d    += ms / repeats;
            cudaEventElapsedTime(&ms, e1, e2); t_kernel += ms / repeats;
            cudaEventElapsedTime(&ms, e2, e3); t_d2h    += ms / repeats;
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Loi CUDA: %s\n", cudaGetErrorString(err));
        exit(1);
    }

    const char *name = use_shared ? "shared" : "naive";
    float t_total = t_h2d + t_kernel + t_d2h;
    printf("[CUDA %-6s] Anh %dx%d: H2D %.3f | Kernel %.3f | D2H %.3f | Total %.3f ms\n",
           name, W, H, t_h2d, t_kernel, t_d2h, t_total);
    // compute = thoi gian kernel, comm = thoi gian copy du lieu CPU <-> GPU
    printf("CSV,cuda_%s,1,%d,%d,%.4f,%.4f,%.4f\n", name, W, H, t_total, t_kernel, t_h2d + t_d2h);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
}

//=========================
int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Cach dung: %s input.pgm output.pgm [so_lan_lap]\n", argv[0]);
        return 1;
    }
    int repeats = (argc > 3) ? atoi(argv[3]) : 5;

    // Step 1: Doc anh tren CPU
    int W, H;
    unsigned char *img = read_pgm(argv[1], &W, &H);
    if (img == NULL) return 1;
    size_t bytes = (size_t) W * H;
    unsigned char *edge_naive  = (unsigned char *) malloc(bytes);
    unsigned char *edge_shared = (unsigned char *) malloc(bytes);

    // Step 2: Cap phat bo nho tren GPU
    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    // Step 3: Chay 2 kernel
    run_on_gpu(0, img, edge_naive,  d_in, d_out, W, H, repeats);
    run_on_gpu(1, img, edge_shared, d_in, d_out, W, H, repeats);

    // Step 4: Kiem tra 2 kernel cho cung ket qua, roi ghi anh (so voi ban tuan tu bang ./bin/compare)
    long diff = 0;
    for (size_t i = 0; i < bytes; i++)
        if (edge_naive[i] != edge_shared[i]) diff++;
    printf("Naive vs Shared: %ld pixel khac nhau\n", diff);
    write_pgm(argv[2], edge_shared, W, H);

    cudaFree(d_in);
    cudaFree(d_out);
    free(img);
    free(edge_naive);
    free(edge_shared);
    return 0;
}
