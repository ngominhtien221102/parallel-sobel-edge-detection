"""analyze.py - Doc file CSV benchmark, tinh Speedup / Efficiency / Overhead va in bang ket qua.

Cach dung:  python3 scripts/analyze.py results/cpu.csv     (Sequential + MPI)
            python3 scripts/analyze.py results/gpu.csv     (Sequential + CUDA, tren Colab)

Cong thuc:
    Speedup      S = T_seq / T_song_song
    Efficiency   E = S / p                  (p = so process MPI)
    Overhead       = T_total - T_compute    (MPI: Scatter + Halo + Gather, CUDA: copy CPU <-> GPU)
    Weak scaling E = T(1 process) / T(p process), moi process xu ly cung so pixel
Neu co thu vien matplotlib (Colab co san) thi ve them bieu do vao thu muc results/.
"""
import csv
import sys

csv_file = sys.argv[1] if len(sys.argv) > 1 else "results/cpu.csv"

# ---------- Doc CSV ----------
rows = []
for r in csv.DictReader(open(csv_file)):
    rows.append({
        "version": r["version"],
        "p": int(r["procs"]),
        "size": f"{r['width']}x{r['height']}",
        "total": float(r["total_ms"]),
        "compute": float(r["compute_ms"]),
        "comm": float(r["comm_ms"]),
        "correct": r["correct"] == "1",
    })

# Thoi gian tuan tu cua tung kich thuoc anh
t_seq = {r["size"]: r["total"] for r in rows if r["version"] == "seq"}

mpi = [r for r in rows if r["version"] == "mpi"]
weak = [r for r in rows if r["version"] == "mpi_weak"]
cuda = [r for r in rows if r["version"].startswith("cuda")]

# ---------- Tinh dung ----------
print("TINH DUNG:", "moi ket qua KHOP 100% voi ban tuan tu" if all(r["correct"] for r in rows)
      else "CO KET QUA SAI (xem cot correct trong file CSV)")

# ---------- MPI: strong scaling ----------
if mpi:
    print("\nMPI - STRONG SCALING (thoi gian tinh bang ms)")
    print("Anh          p   T_seq    T_mpi  Compute Overhead  Speedup  Efficiency")
    for r in mpi:
        r["speedup"] = t_seq[r["size"]] / r["total"]
        r["efficiency"] = r["speedup"] / r["p"] * 100
        overhead_pct = r["comm"] / r["total"] * 100
        print(f"{r['size']:<10} {r['p']:>3} {t_seq[r['size']]:>7.1f} {r['total']:>8.1f} {r['compute']:>8.1f}"
              f" {r['comm']:>5.1f} ({overhead_pct:2.0f}%) {r['speedup']:>6.2f}x {r['efficiency']:>9.1f}%")

# ---------- MPI: weak scaling ----------
if weak:
    print("\nMPI - WEAK SCALING (moi process xu ly 2048 x 1024 pixel)")
    for r in weak:
        r["efficiency"] = weak[0]["total"] / r["total"] * 100
        print(f"p = {r['p']:>2}   anh {r['size']:<11}  T = {r['total']:7.1f} ms   Efficiency = {r['efficiency']:5.1f}%")

# ---------- CUDA ----------
if cuda:
    print("\nCUDA - so voi ban tuan tu tren cung may (thoi gian tinh bang ms)")
    print("Anh        Kernel   T_seq   Kernel    Copy    Total  Speedup(kernel)  Speedup(tong)")
    for r in cuda:
        r["speedup_kernel"] = t_seq[r["size"]] / r["compute"]
        r["speedup"] = t_seq[r["size"]] / r["total"]
        print(f"{r['size']:<10} {r['version'][5:]:<6} {t_seq[r['size']]:>7.1f} {r['compute']:>8.2f}"
              f" {r['comm']:>7.2f} {r['total']:>8.2f} {r['speedup_kernel']:>12.1f}x {r['speedup']:>13.2f}x")

# ---------- Ve bieu do ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\n(Khong co matplotlib nen khong ve bieu do. Cai dat: pip install matplotlib)")
    sys.exit()

sizes = list(t_seq)

if mpi:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for size in sizes:
        data = [r for r in mpi if r["size"] == size]
        ax[0].plot([r["p"] for r in data], [r["speedup"] for r in data], "o-", label=size)
        ax[1].plot([r["p"] for r in data], [r["efficiency"] for r in data], "o-", label=size)
    procs = sorted({r["p"] for r in mpi})
    ax[0].plot(procs, procs, "k--", label="Ly tuong")
    ax[0].set(title="MPI Speedup", xlabel="So process", ylabel="Speedup")
    ax[1].set(title="MPI Efficiency", xlabel="So process", ylabel="Efficiency (%)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig("results/mpi_speedup.png", dpi=120)
    print("Da luu bieu do results/mpi_speedup.png")

if cuda:
    fig, a = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(["cuda_naive", "cuda_shared"]):
        data = [r for r in cuda if r["version"] == name]
        x = [j + 0.4 * i for j in range(len(data))]
        a.bar(x, [r["speedup_kernel"] for r in data], width=0.4, label=name)
    a.set_xticks([j + 0.2 for j in range(len(sizes))], sizes)
    a.set(title="CUDA Speedup (chi tinh kernel)", xlabel="Kich thuoc anh", ylabel="Speedup")
    a.grid(alpha=0.3, axis="y")
    a.legend()
    fig.tight_layout()
    fig.savefig("results/cuda_speedup.png", dpi=120)
    print("Da luu bieu do results/cuda_speedup.png")
