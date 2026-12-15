from importlib import import_module

import cv2
import numpy as np

latihan = import_module("Latihan_Praktikum_Segmentasi_Citra_Digital")


def main():
    citra = latihan.baca_citra()
    lab = cv2.cvtColor(citra.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

    bobot = np.array([1, 2.5, 2.5], dtype=np.float32)
    piksel = (lab.reshape(-1, 3) * bobot).astype(np.float32, copy=False)
    kriteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 75, 0.1)
    cv2.setRNGSeed(42)
    _, label, pusat = cv2.kmeans(
        piksel, 4, None, kriteria, 5, cv2.KMEANS_PP_CENTERS
    )
    label = label.reshape(citra.shape[:2])

    referensi_bgr = np.array([[[180, 160, 40]]], dtype=np.float32) / 255
    referensi_lab = cv2.cvtColor(referensi_bgr, cv2.COLOR_BGR2LAB)[0, 0]
    klaster_teal = np.argmin(np.linalg.norm(pusat - referensi_lab * bobot, axis=1))
    mask = np.where(label == klaster_teal, 255, 0).astype(np.uint8)

    pusat_lab = pusat / bobot
    pusat_bgr = cv2.cvtColor(pusat_lab[:, None, :], cv2.COLOR_LAB2BGR)[:, 0, :]
    palet = np.rint(pusat_bgr * 255).astype(np.uint8)
    kuantisasi = palet[label]
    hasil_teal = cv2.bitwise_and(citra, citra, mask=mask)

    latihan.simpan_png("04_mask_teal.png", mask)
    print(f"Pusat klaster teal dalam Lab = {pusat_lab[klaster_teal].round(2)}")
    print(f"Jumlah piksel klaster teal = {cv2.countNonZero(mask)}")
    latihan.simpan_panel("04_kmeans_warna.png", [
        ("Citra warna asli", citra),
        ("Hasil K-Means di CIELAB (K = 4)", kuantisasi),
        ("Topeng klaster teal", mask),
        ("Persegi panjang teal yang terisolasi", hasil_teal),
    ])


if __name__ == "__main__":
    main()
