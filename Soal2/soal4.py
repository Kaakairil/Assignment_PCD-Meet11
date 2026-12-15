"""Soal 4 - Ambil siluet kedua anak kucing dengan GrabCut."""

import cv2
import numpy as np

import Latihan_Segmentasi_Bunga_dan_Hewan as latihan


def segmentasi_grabcut(citra):
    tinggi, lebar = citra.shape[:2]
    kotak = (
        round(0.08 * lebar), round(0.08 * tinggi),
        round(0.84 * lebar), round(0.88 * tinggi),
    )
    label = np.zeros((tinggi, lebar), dtype=np.uint8)
    model_latar = np.zeros((1, 65), dtype=np.float64)
    model_objek = np.zeros((1, 65), dtype=np.float64)
    cv2.setRNGSeed(42)
    cv2.grabCut(
        citra, label, kotak, model_latar, model_objek, 5, cv2.GC_INIT_WITH_RECT
    )

    objek = (label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD)
    mask_awal = np.where(objek, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_akhir = cv2.morphologyEx(mask_awal, cv2.MORPH_CLOSE, kernel)
    return kotak, mask_awal, mask_akhir


def main():
    citra = latihan.baca_citra(latihan.CITRA_HEWAN)
    kotak, mask_awal, mask = segmentasi_grabcut(citra)
    x, y, lebar_box, tinggi_box = kotak
    citra_kotak = citra.copy()
    cv2.rectangle(citra_kotak, (x, y), (x + lebar_box - 1, y + tinggi_box - 1), (0, 230, 0), 6)
    hasil = cv2.bitwise_and(citra, citra, mask=mask)

    latihan.simpan_png("latihan2_04_mask_kucing.png", mask)
    latihan.simpan_png("latihan2_04_siluet_kucing.png", hasil)
    jumlah_komponen, _ = cv2.connectedComponents(mask)
    print(f"Kotak awal (x, y, w, h) = {kotak}")
    print(f"Piksel foreground setelah closing = {cv2.countNonZero(mask)}")
    print(f"Jumlah komponen foreground = {jumlah_komponen - 1}")
    latihan.simpan_panel("latihan2_04_grabcut.png", [
        ("Kotak pembatas awal", citra_kotak),
        ("Topeng awal GrabCut (5 iterasi)", mask_awal),
        ("Topeng setelah closing", mask),
        ("Kedua anak kucing terisolasi", hasil),
    ])


if __name__ == "__main__":
    main()
