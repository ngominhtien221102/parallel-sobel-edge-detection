"""convert.py - Chuyen anh that (JPG/PNG...) sang PGM xam de dua vao chuong trinh, va nguoc lai.

Cach dung:  python scripts/convert.py anh.jpg data/anh.pgm       (anh mau -> PGM xam)
            python scripts/convert.py output/ket_qua.pgm kq.png   (PGM -> PNG de xem / chen bao cao)
Can thu vien Pillow:  pip install pillow
"""
import sys
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
Image.open(src).convert("L").save(dst)   # "L" = anh xam 8-bit
print(f"Da chuyen {src} -> {dst}")
