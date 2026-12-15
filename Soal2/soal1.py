"""Soal 1 - Isolasi kelopak merah dengan HSV."""

import cv2

import Latihan_Segmentasi_Bunga_dan_Hewan as latihan


def segmentasi_hsv(citra):
    hsv = cv2.cvtColor(citra, cv2.COLOR_BGR2HSV)

    merah_awal = cv2.inRange(hsv, (0, 85, 45), (10, 255, 255))
    merah_akhir = cv2.inRange(hsv, (160, 85, 45), (179, 255, 255))
    mask_awal = cv2.bitwise_or(merah_awal, merah_akhir)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_opening = cv2.morphologyEx(mask_awal, cv2.MORPH_OPEN, kernel)
    mask_akhir = cv2.morphologyEx(mask_opening, cv2.MORPH_CLOSE, kernel)
    return mask_awal, mask_opening, mask_akhir


def main():
    citra = latihan.baca_citra(latihan.CITRA_BUNGA)
    mask_awal, mask_opening, mask = segmentasi_hsv(citra)
    kelopak = cv2.bitwise_and(citra, citra, mask=mask)

    latihan.simpan_png("latihan2_01_mask_hsv.png", mask)
    latihan.simpan_png("latihan2_01_kelopak.png", kelopak)
    print(f"Piksel merah sebelum morfologi = {cv2.countNonZero(mask_awal)}")
    print(f"Piksel setelah opening = {cv2.countNonZero(mask_opening)}")
    print(f"Piksel setelah closing = {cv2.countNonZero(mask)}")
    latihan.simpan_panel("latihan2_01_hsv.png", [
        ("Citra bunga asli", citra),
        ("Topeng dua rentang merah", mask_awal),
        ("Topeng setelah opening", mask_opening),
        ("Topeng setelah closing", mask),
        ("Kelopak merah terisolasi", kelopak),
    ], kolom=3)


if __name__ == "__main__":
    main()
