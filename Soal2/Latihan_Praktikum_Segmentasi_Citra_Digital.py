"""Utilitas visualisasi untuk latihan di folder Soal2."""

from pathlib import Path
from uuid import uuid4

import cv2
from matplotlib.figure import Figure
import numpy as np


FOLDER = Path(__file__).resolve().parent
FOLDER_HASIL = FOLDER / "hasil"


def tulis_gambar(path, gambar):
    berhasil, data = cv2.imencode(path.suffix, gambar)
    if not berhasil:
        raise OSError(f"Gagal menyimpan gambar {path}")

    sementara = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        sementara.write_bytes(data.tobytes())
        sementara.replace(path)
    finally:
        sementara.unlink(missing_ok=True)


def simpan_png(nama, gambar):
    FOLDER_HASIL.mkdir(exist_ok=True)
    tulis_gambar(FOLDER_HASIL / nama, gambar)


def simpan_panel(nama, panel, kolom=2):
    baris = (len(panel) + kolom - 1) // kolom
    fig = Figure(figsize=(kolom * 4.5, baris * 3.3), layout="constrained")
    axes = fig.subplots(baris, kolom, squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (judul, gambar) in zip(axes.flat, panel):
        if gambar.ndim == 2:
            ax.imshow(gambar, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        else:
            warna = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
            ax.imshow(warna, interpolation="nearest")
        ax.set_title(judul)

    FOLDER_HASIL.mkdir(exist_ok=True)
    path = FOLDER_HASIL / nama
    fig.savefig(path, dpi=150)
    print(f"Visualisasi tersimpan di {path}")

    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    gambar_panel = cv2.imdecode(data, cv2.IMREAD_COLOR)
    tinggi, lebar = gambar_panel.shape[:2]
    skala = min(1, 1100 / lebar, 700 / tinggi)
    judul_jendela = path.stem
    cv2.namedWindow(judul_jendela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(judul_jendela, round(lebar * skala), round(tinggi * skala))
    while cv2.waitKey(100) < 0 and cv2.getWindowProperty(judul_jendela, cv2.WND_PROP_VISIBLE) > 0:
        pass
    cv2.destroyAllWindows()
