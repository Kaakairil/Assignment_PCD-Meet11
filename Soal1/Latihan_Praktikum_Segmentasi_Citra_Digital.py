from pathlib import Path
from uuid import uuid4

import cv2
from matplotlib.figure import Figure
import numpy as np


FOLDER = Path(__file__).resolve().parent
CITRA_UJI = FOLDER / "citra_uji_segmentasi.png"
FOLDER_HASIL = FOLDER / "hasil"


def tulis_gambar(path, gambar):
    berhasil, data = cv2.imencode(path.suffix, gambar)
    if not berhasil:
        raise OSError(f"Gagal menyimpan gambar {path}")

    # Tugas lain hanya membaca berkas yang sudah selesai ditulis.
    sementara = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        sementara.write_bytes(data.tobytes())
        sementara.replace(path)
    finally:
        sementara.unlink(missing_ok=True)


def bangkitkan_citra_uji(nama_file=CITRA_UJI):
    tinggi, lebar = 400, 600

    # Latar belakang dengan gradien iluminasi horizontal (kiri gelap ke kanan terang)
    grad_x = np.linspace(30, 180, lebar, dtype=np.uint8)
    latar = np.tile(grad_x, (tinggi, 1))
    citra = cv2.merge([latar, latar, latar])

    # 1. Dua lingkaran saling bersentuhan di kiri atas (uji pemisahan objek)
    cv2.circle(citra, (130, 110), 45, (210, 210, 210), -1)
    cv2.circle(citra, (195, 110), 45, (210, 210, 210), -1)

    # 2. Kotak berwarna cyan/teal di kanan atas (uji segmentasi berbasis warna)
    cv2.rectangle(citra, (380, 60), (520, 170), (180, 160, 40), -1)

    # 3. Dua lingkaran redup di kiri bawah (uji ambang batas lokal/adaptif)
    cv2.circle(citra, (110, 300), 35, (95, 95, 95), -1)
    cv2.circle(citra, (210, 300), 35, (125, 125, 125), -1)

    # 4. Poligon merah bata di kanan bawah (uji deteksi tepi & pertumbuhan wilayah)
    titik_poligon = np.array([[420, 230], [510, 270], [480, 360], [370, 340], [350, 270]],
    np.int32)
    cv2.fillPoly(citra, [titik_poligon.reshape((-1, 1, 2))], (50, 60, 210))

    # Tambahkan derau Gaussian ringan agar menyerupai kondisi sensor kamera nyata
    rng = np.random.default_rng(42)
    derau = rng.normal(0, 8, citra.shape).astype(np.int16)
    citra_akhir = np.clip(citra.astype(np.int16) + derau, 0, 255).astype(np.uint8)
    tulis_gambar(Path(nama_file), citra_akhir)
    print(f"Berkas '{nama_file}' berhasil dibuat.")
    return citra_akhir


def baca_citra():
    try:
        data = CITRA_UJI.read_bytes()
    except FileNotFoundError:
        return bangkitkan_citra_uji()

    citra = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if citra is None:
        raise ValueError(f"Citra tidak dapat dibaca: {CITRA_UJI}")
    return citra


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

    # Tampilkan panel yang sama dengan PNG yang tersimpan.
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    gambar_panel = cv2.imdecode(data, cv2.IMREAD_COLOR)
    tinggi, lebar = gambar_panel.shape[:2]
    skala = min(1, 1100 / lebar, 700 / tinggi)
    judul_jendela = path.stem
    cv2.namedWindow(judul_jendela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(judul_jendela, round(lebar * skala), round(tinggi * skala))
    cv2.imshow(judul_jendela, gambar_panel)
    # Tunggu tombol keyboard atau klik X pada jendela.
    while cv2.waitKey(100) < 0 and cv2.getWindowProperty(judul_jendela, cv2.WND_PROP_VISIBLE) > 0:
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    bangkitkan_citra_uji()
