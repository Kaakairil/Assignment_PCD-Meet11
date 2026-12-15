"""Soal 2 - Isolasi bunga dan daun dari kontur luar."""

import cv2
import numpy as np

import Latihan_Segmentasi_Bunga_dan_Hewan as latihan


def main():
    citra = latihan.baca_citra(latihan.CITRA_BUNGA)
    keabuan = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    halus = cv2.GaussianBlur(keabuan, (5, 5), 0)
    tepi = cv2.Canny(halus, 25, 85)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    tepi_daun = cv2.Canny(clahe.apply(halus), 25, 85)
    tepi_gabungan = cv2.bitwise_or(tepi, tepi_daun)

    kernel_dilasi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tepi_tebal = cv2.dilate(tepi_gabungan, kernel_dilasi)
    kernel_closing = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    tepi_tersambung = cv2.morphologyEx(tepi_tebal, cv2.MORPH_CLOSE, kernel_closing)

    kolom_dasar = np.flatnonzero(tepi_tersambung[-1])
    if kolom_dasar.size:
        tepi_tersambung[-1, kolom_dasar[0]:kolom_dasar[-1] + 1] = 255

    kontur, _ = cv2.findContours(tepi_tersambung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    terbesar = max(kontur, key=cv2.contourArea)
    mask = np.zeros_like(keabuan)
    cv2.drawContours(mask, [terbesar], -1, 255, cv2.FILLED)
    citra_kontur = citra.copy()
    cv2.drawContours(citra_kontur, [terbesar], -1, (0, 255, 255), 5)

    objek = cv2.bitwise_and(citra, citra, mask=mask)
    x, y, lebar, tinggi = cv2.boundingRect(terbesar)
    potongan = objek[y:y + tinggi, x:x + lebar]

    latihan.simpan_png("latihan2_02_mask_kontur.png", mask)
    latihan.simpan_png("latihan2_02_potongan_bunga_daun.png", potongan)
    print(f"Luas geometris kontur = {cv2.contourArea(terbesar):.2f} piksel persegi")
    print(f"Keliling kontur = {cv2.arcLength(terbesar, True):.2f} piksel")
    print(f"Jumlah piksel putih pada topeng = {cv2.countNonZero(mask)}")
    latihan.simpan_panel("latihan2_02_kontur.png", [
        ("Keabuan setelah Gaussian 5 x 5", halus),
        ("Canny (25, 85)", tepi),
        ("Tepi setelah penguatan, dilasi dan closing", tepi_tersambung),
        ("Kontur luar terbesar", citra_kontur),
        ("Topeng kontur terisi", mask),
        ("Potongan bunga dan daun", potongan),
    ], kolom=3)


if __name__ == "__main__":
    main()
