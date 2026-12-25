#!/usr/bin/env python3
"""Buat semua gambar logo GUI dan ikon aplikasi dari satu berkas logo (butuh Pillow dan numpy).
   python tools/pasang_logo.py axiro-studio/logo/axiro.png"""
import sys, pathlib
import numpy as np
from PIL import Image, ImageDraw
src = Image.open(sys.argv[1]).convert("RGB"); W, H = src.size
root = pathlib.Path(__file__).resolve().parent.parent / "axiro-studio"
def crop(x0, y0, x1, y1):
    c = src.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))); a = np.asarray(c); k = a.min(2) < 235
    ys, xs = np.where(k.any(1))[0], np.where(k.any(0))[0]; c = c.crop((xs[0], ys[0], xs[-1] + 1, ys[-1] + 1))
    return c.point(lambda v: 255 if v >= 248 else v)
mark, word = crop(0, 0, .322, 1), crop(.335, .12, 1, .6)
# pita menu: lambang + tulisan
h = 160; m = mark.resize((round(mark.width * h / mark.height), h), Image.LANCZOS); wh = 92; w = word.resize((round(word.width * wh / word.height), wh), Image.LANCZOS)
bar = Image.new("RGB", (m.width + 26 + w.width, h), "white"); bar.paste(m, (0, 0)); bar.paste(w, (m.width + 26, (h - wh) // 2)); bar.save(root / "ui/logo.png")
full = crop(0, 0, 1, 1); full.resize((1000, round(full.height * 1000 / full.width)), Image.LANCZOS).save(root / "ui/logo_full.png")
# ikon aplikasi
S = 1024; ic = Image.new("RGBA", (S, S), (0, 0, 0, 0)); ImageDraw.Draw(ic).rounded_rectangle((0, 0, S - 1, S - 1), 190, fill="white")
k = mark.resize((880, round(mark.height * 880 / mark.width)), Image.LANCZOS); ic.paste(k, ((S - 880) // 2, (S - k.height) // 2))
d = root / "src-tauri/icons"; ic.save(d / "icon.png")
for n, s in (("32x32", 32), ("128x128", 128), ("128x128@2x", 256)): ic.resize((s, s), Image.LANCZOS).save(d / f"{n}.png")
ic.save(d / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
