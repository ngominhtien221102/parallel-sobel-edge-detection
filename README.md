# Parallel Image Edge Detection Using MPI and CUDA
**Phát hiện biên ảnh song song sử dụng MPI và CUDA** – Môn Lập trình song song và phân tán, SoICT – HUST

| Phiên bản | File | Chạy ở đâu |
|---|---|---|
| 1. Sequential (C) | `src/sobel_seq.c` | Máy cá nhân (WSL Ubuntu) |
| 2. Parallel MPI (C + MPI) | `src/sobel_mpi.c` | Máy cá nhân (WSL Ubuntu, Open MPI) |
| 3. Parallel CUDA (CUDA C) | `src/sobel_cuda.cu` | Google Colab (GPU T4) |

Cả 3 phiên bản gọi **cùng một hàm `sobel_pixel()`** nên kết quả phải giống nhau từng pixel.

## 1. Cấu trúc thư mục

```
SobelEdgeDetection/
├── include/
│   ├── sobel.h          # thuật toán Sobel: get_pixel() + sobel_pixel() (dùng cho cả CPU và GPU)
│   └── image_io.h       # đọc/ghi ảnh PGM: read_pgm(), write_pgm()
├── src/
│   ├── sobel_seq.c      # Phiên bản 1: tuần tự
│   ├── sobel_mpi.c      # Phiên bản 2: MPI
│   └── sobel_cuda.cu    # Phiên bản 3: CUDA (kernel naive + kernel shared memory)
├── images/
│   ├── cat.jpg          # ảnh mèo gốc (Wikimedia Commons, file Cat03.jpg)
│   └── cat.pgm          # ảnh mèo dạng xám PGM - ảnh đầu vào của project
├── tools/
│   ├── resize.c         # phóng to / thu nhỏ ảnh để tạo nhiều kích thước cho benchmark
│   └── compare.c        # so sánh 2 ảnh từng pixel (kiểm tra tính đúng)
├── scripts/
│   ├── benchmark_cpu.sh # đo Sequential + MPI  -> results/cpu.csv
│   ├── benchmark_gpu.sh # đo Sequential + CUDA -> results/gpu.csv (trên Colab)
│   ├── analyze.py       # tính Speedup, Efficiency, Overhead, vẽ biểu đồ
│   └── convert.py       # đổi ảnh JPG/PNG <-> PGM
├── colab/Sobel_CUDA_Colab.ipynb   # notebook chạy CUDA trên Colab
└── Makefile
```

Mỗi chương trình chỉ là **1 file nguồn** + 2 header, ví dụ: `gcc -O2 -Iinclude src/sobel_seq.c -o bin/sobel_seq -lm`.

**Ảnh dùng định dạng PGM (P5)**: ảnh xám, gồm vài dòng header (`P5`, chiều rộng, chiều cao, `255`)
rồi đến dữ liệu thô, mỗi byte là 1 pixel. Đọc/ghi chỉ cần vài dòng C, không cần thư viện ngoài.
Muốn xem ảnh thì đổi sang PNG: `python scripts/convert.py output/cat_edge.pgm output/cat_edge.png`.

**Ảnh đầu vào**: ảnh mèo `images/cat.pgm` (1600×1598). Khi benchmark, `resize` phóng ảnh mèo lên
1024², 2048², 4096², 8192² (strong scaling) và 2048 × (1024·p) (weak scaling). Các ảnh này và ảnh kết quả
của benchmark chỉ là ảnh tạm, nằm trong `tmp/` và tự xóa khi benchmark chạy xong (kết quả lưu trong `results/*.csv`).
Nguồn ảnh: Wikimedia Commons, file `Cat03.jpg` – ghi nguồn khi đưa vào báo cáo.

## 2. Thuật toán Sobel

```
       | -1  0  +1 |          | -1  -2  -1 |
  Gx = | -2  0  +2 |     Gy = |  0   0   0 |      G = min(255, sqrt(Gx² + Gy²))
       | -1  0  +1 |          | +1  +2  +1 |
```

Trong `include/sobel.h`:
- `get_pixel(img, W, H, x, y)`: lấy pixel (x, y); nếu ra ngoài ảnh thì lấy pixel biên gần nhất.
- `sobel_pixel(img, W, H, x, y)`: duyệt lân cận 3×3, nhân với Gx và Gy, trả về độ lớn biên.

Mỗi pixel đầu ra chỉ phụ thuộc vào 3×3 pixel đầu vào xung quanh → các pixel **độc lập nhau**,
nên có thể chia cho nhiều process (MPI) hoặc nhiều thread (CUDA) tính đồng thời.

## 3. Thiết kế song song

### 3.1 MPI: chia ảnh theo hàng + trao đổi hàng ghost
Giống bài `Heat1D_Boundary_MPI`, nhưng mỗi "điểm" là một hàng ảnh.

```
        Ảnh H hàng                     Bộ đệm local của mỗi process
   ┌──────────────────┐ Rank 0      ┌──────────────────┐ hàng 0       : ghost (hàng cuối của process trên)
   ├──────────────────┤ Rank 1      ├──────────────────┤ hàng 1..rows : dữ liệu của process
   ├──────────────────┤ Rank 2      │                  │
   ├──────────────────┤ Rank 3      ├──────────────────┤ hàng rows+1  : ghost (hàng đầu của process dưới)
   └──────────────────┘             └──────────────────┘
```

| Bước | Lệnh MPI | Việc làm |
|---|---|---|
| 1 | `MPI_Bcast` | Rank 0 đọc ảnh, gửi kích thước cho mọi process |
| 2–3 | `MPI_Scatterv` | Chia khối hàng (H không chia hết cho P thì `H % P` process đầu nhận thêm 1 hàng) |
| 4 | `MPI_Sendrecv` | Trao đổi hàng ghost với process trên/dưới (`MPI_PROC_NULL` ở 2 đầu ảnh) |
| 5 | — | Mỗi process gọi `sobel_pixel()` cho các hàng của mình |
| 6 | `MPI_Gatherv` | Gom kết quả về Rank 0 |

Thời gian từng pha đo bằng `MPI_Wtime`, lấy **MAX** trên các process (process chậm nhất quyết định).

### 3.2 CUDA: mỗi thread tính 1 pixel
- Block 16×16 thread, grid `(⌈W/16⌉, ⌈H/16⌉)` block phủ kín ảnh.
- **`sobel_naive`**: mỗi thread gọi `sobel_pixel()` trực tiếp trên ảnh trong global memory.
- **`sobel_shared`**: cả block nạp trước vùng 18×18 pixel (16×16 + viền 1 pixel) vào **shared memory**,
  `__syncthreads()`, rồi mỗi thread gọi `sobel_pixel()` trên vùng đó → ít truy cập global memory hơn.
- Đo bằng `cudaEvent`: **H2D** (copy CPU→GPU) + **Kernel** + **D2H** (copy GPU→CPU).

## 4. Cách chạy

### 4.1 Sequential + MPI trên máy (WSL Ubuntu)

```bash
cd "/mnt/d/SOICT/Parallel Distributed Prog - Master 20261/Practice/SobelEdgeDetection"
make
mkdir -p output
./bin/sobel_seq images/cat.pgm output/cat_edge.pgm 10
mpirun -np 4 ./bin/sobel_mpi images/cat.pgm output/cat_mpi.pgm 10
./bin/compare output/cat_edge.pgm output/cat_mpi.pgm
```

Số `10` là số lần lặp để lấy thời gian trung bình. Chạy nhiều process hơn số nhân CPU thì thêm `--oversubscribe`.

Benchmark đầy đủ (ảnh 1024² → 8192², 1/2/4/6/8/12 process, cả weak scaling):

```bash
bash scripts/benchmark_cpu.sh
python3 scripts/analyze.py results/cpu.csv
```

Muốn chạy nhanh với ít cấu hình hơn (khoảng 2 phút):

```bash
SIZES="1024 8192" PROCS="1 2 4 8" bash scripts/benchmark_cpu.sh
```

### 4.2 CUDA trên Google Colab
1. Mở colab.research.google.com → **File → Upload notebook** → chọn `colab/Sobel_CUDA_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt các ô; ở ô "Tải mã nguồn" chọn file `SobelEdgeDetection.zip` (nén cả thư mục này).

## 5. Các chỉ số đánh giá

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Execution Time | T (ms), trung bình nhiều lần chạy | không tính đọc/ghi file |
| Speedup | S(p) = T_seq / T_par(p) | nhanh hơn bản tuần tự bao nhiêu lần |
| Efficiency | E(p) = S(p) / p | mức tận dụng p process (lý tưởng 100%) |
| Scalability | strong: ảnh cố định, tăng p; weak: E = T(1) / T(p), mỗi process xử lý cùng số pixel | khả năng mở rộng |
| Overhead | MPI: T_total − T_compute (Scatter + Halo + Gather); CUDA: thời gian copy CPU↔GPU | chi phí của việc song song hóa |
| Correctness | `compare`: số pixel khác so với bản tuần tự (phải bằng 0) | kết quả đúng |

## 6. Kết quả trên máy cá nhân (i7-10750H, 6 nhân / 12 luồng, WSL2)

Một lần chạy `benchmark_cpu.sh` với ảnh mèo (đầy đủ trong `results/cpu.csv`). Ảnh 8192×8192, T_seq = 1198 ms:

| p | T_mpi (ms) | Compute | Overhead | Speedup | Efficiency |
|---|---|---|---|---|---|
| 1 | 1193 | 1174 | 19 (2%) | 1.00× | 100% |
| 2 | 716 | 698 | 18 (3%) | 1.67× | 84% |
| 4 | 480 | 461 | 19 (4%) | 2.49× | 62% |
| 6 | 386 | 364 | 22 (6%) | 3.10× | 52% |
| 8 | 325 | 303 | 22 (7%) | 3.69× | 46% |
| 12 | 308 | 277 | 31 (10%) | **3.89×** | 32% |

Ảnh nhỏ 1024×1024 (T_seq = 18.8 ms): p=8 đạt 3.60×, nhưng p=12 chỉ còn **0.94×** (overhead 61%).

Weak scaling (mỗi process 2048×1024 pixel): E = 74% (p=2), 57% (p=4), 46% (p=6), 44% (p=8), 22% (p=12).
Tính đúng: **mọi cấu hình đều khớp 100%** với bản tuần tự (bản tuần tự cũng khớp 100% với một bản Sobel viết bằng numpy).

Nhận xét:
- **Speedup ≈ 3.7–3.9× ở 8–12 process** với ảnh lớn. Ảnh càng lớn thì tỉ lệ overhead càng nhỏ.
- **Overhead** (Scatter + Halo + Gather) chỉ 2–7% với ảnh lớn, vì Sobel tốn nhiều phép tính trên mỗi pixel.
  Với ảnh nhỏ và nhiều process, phần tính toán quá ít nên overhead chiếm phần lớn (61% ở 1024², p=12).
- **Phần tính toán không giảm tuyến tính** (p=6: 1174 → 364 ms, chỉ 3.2×): CPU laptop giảm xung Turbo khi
  nhiều nhân cùng chạy, các process chia sẻ cache L3 / băng thông RAM, và chạy trong máy ảo WSL2.
- **p = 12 > 6 nhân vật lý**: hyper-threading gần như không giúp thêm, và với ảnh nhỏ còn chậm hơn bản tuần tự.
- Laptop dao động khoảng ±10% giữa các lần đo → khi lấy số cho báo cáo nên cắm sạc, tắt ứng dụng khác
  và chạy benchmark 2–3 lần.
- Trên GPU (Colab), kernel rất nhanh; thời gian **copy CPU↔GPU chiếm phần lớn** → Speedup "chỉ kernel"
  cao hơn nhiều so với Speedup "tính cả copy" (xem `results/gpu.csv` sau khi chạy notebook).

## 7. Gợi ý bố cục báo cáo
1. Giới thiệu bài toán phát hiện biên, thuật toán Sobel.
2. Phân tích khả năng song song: phụ thuộc dữ liệu 3×3, vì sao cần hàng ghost.
3. Thiết kế 3 phiên bản (mục 3 + sơ đồ).
4. Môi trường thực nghiệm (CPU, GPU, phiên bản MPI/CUDA, kích thước ảnh).
5. Kết quả: bảng thời gian, biểu đồ Speedup/Efficiency, weak scaling, so sánh 2 kernel CUDA.
6. Đánh giá Overhead và tính đúng (0 pixel sai lệch).
7. Kết luận và hướng phát triển (chia khối 2D, chồng lấp truyền thông và tính toán, CUDA streams, MPI + CUDA).
