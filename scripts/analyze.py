"""analyze.py - Read the benchmark CSV, compute Speedup / Efficiency / Overhead and print the result tables.

Usage:  python3 scripts/analyze.py results/benchmark.csv

Formulas:
    Speedup      S = T_seq / T_parallel
    Efficiency   E = S / p                  (p = number of MPI processes)
    Overhead       = T_total - T_compute    (= Scatter + Halo + Gather)
    Weak scaling E = T(1 process) / T(p processes), every process handles the same number of pixels
If matplotlib is installed (pip install matplotlib), charts are also saved to results/.
"""
import csv
import sys

csv_file = sys.argv[1] if len(sys.argv) > 1 else "results/benchmark.csv"

# ---------- Read the CSV ----------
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

# Sequential time for each image size
t_seq = {r["size"]: r["total"] for r in rows if r["version"] == "seq"}

mpi = [r for r in rows if r["version"] == "mpi"]
weak = [r for r in rows if r["version"] == "mpi_weak"]

# ---------- Correctness ----------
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

# ---------- Charts ----------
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

