"""Soal 3. Kuantisasi empat warna dengan K-Means."""

import cv2
import numpy as np

import Latihan_Segmentasi_Bunga_dan_Hewan as latihan
from soal1 import segmentasi_hsv


def main():
    citra = latihan.baca_citra(latihan.CITRA_BUNGA)
    lab = cv2.cvtColor(citra.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    piksel = lab.reshape(-1, 3)
    print(f"Ukuran matriks N x 3 = {piksel.shape}")

    kriteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    cv2.setRNGSeed(42)
    _, label, pusat_lab = cv2.kmeans(
        piksel, 4, None, kriteria, 3, cv2.KMEANS_PP_CENTERS
    )
    label = label.reshape(citra.shape[:2])

    pusat_bgr = cv2.cvtColor(pusat_lab[:, None], cv2.COLOR_LAB2BGR)[:, 0]
    palet = np.rint(255 * np.clip(pusat_bgr, 0, 1)).astype(np.uint8)
    kuantisasi = palet[label]

    klaster_merah = np.argsort(pusat_lab[:, 1])[-2:]
    mask_kmeans = np.where(np.isin(label, klaster_merah), 255, 0).astype(np.uint8)
    _, _, mask_hsv = segmentasi_hsv(citra)
    irisan = cv2.countNonZero(cv2.bitwise_and(mask_kmeans, mask_hsv))
    gabungan = cv2.countNonZero(cv2.bitwise_or(mask_kmeans, mask_hsv))
    print(f"Kesesuaian topeng K-Means dan HSV (IoU) = {irisan / gabungan:.2%}")

    for nomor, pusat in enumerate(palet):
        jumlah_piksel = np.count_nonzero(label == nomor)
        print(f"Klaster {nomor}: RGB {pusat[::-1].tolist()}, {jumlah_piksel} piksel")

    latihan.simpan_png("latihan2_03_kuantisasi.png", kuantisasi)
    latihan.simpan_png("latihan2_03_mask_kelopak.png", mask_kmeans)
    latihan.simpan_panel("latihan2_03_kmeans.png", [
        ("Citra bunga asli", citra),
        ("Kuantisasi 4 klaster di CIELAB", kuantisasi),
        ("Kelopak dari dua klaster merah", mask_kmeans),
        ("Topeng kelopak metode HSV", mask_hsv),
    ])


if __name__ == "__main__":
    main()
