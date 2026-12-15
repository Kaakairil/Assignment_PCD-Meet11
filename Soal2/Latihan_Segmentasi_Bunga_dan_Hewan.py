"""Citra uji dan penyimpanan visualisasi untuk latihan bunga dan hewan."""

from pathlib import Path

import cv2
import numpy as np

from Latihan_Praktikum_Segmentasi_Citra_Digital import simpan_panel, simpan_png


FOLDER = Path(__file__).resolve().parent
CITRA_BUNGA = "citra_bunga.jpeg"
CITRA_HEWAN = "citra_hewan.jpeg"


def baca_citra(nama_file):
    # Baca dari folder skrip agar bisa dijalankan dari folder lain.
    path = FOLDER / nama_file
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    citra = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if citra is None:
        raise ValueError(f"Citra tidak dapat dibaca: {path}")
    return citra


def main():
    bunga = baca_citra(CITRA_BUNGA)
    hewan = baca_citra(CITRA_HEWAN)
    simpan_panel("latihan2_citra_uji.png", [
        ("Citra uji A - Bunga kembang sepatu", bunga),
        ("Citra uji B - Dua anak kucing", hewan),
    ])


if __name__ == "__main__":
    main()
