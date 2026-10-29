"""convert.py - Convert a real image (JPG/PNG...) to grayscale PGM for the programs, and back.

Usage:  python scripts/convert.py photo.jpg data/photo.pgm          (color image -> grayscale PGM)
        python scripts/convert.py output/result.pgm result.png      (PGM -> PNG to view / put in the report)
Requires Pillow:  pip install pillow
"""
import sys
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
Image.open(src).convert("L").save(dst)   # "L" = 8-bit grayscale
print(f"Da chuyen {src} -> {dst}")
