from importlib import import_module

import cv2

latihan = import_module("Latihan_Praktikum_Segmentasi_Citra_Digital")


def main():
    keabuan = cv2.cvtColor(latihan.baca_citra(), cv2.COLOR_BGR2GRAY)
    halus = cv2.GaussianBlur(keabuan, (5, 5), 0)
    ambang, otsu = cv2.threshold(halus, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    adaptif = cv2.adaptiveThreshold(
        halus, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -10
    )

    latihan.simpan_png("01_mask_otsu.png", otsu)
    latihan.simpan_png("01_mask_adaptif.png", adaptif)
    print(f"Ambang global Otsu = {ambang:.0f}")
    latihan.simpan_panel("01_ambang_batas.png", [
        ("Citra keabuan", keabuan),
        ("Gaussian 5 x 5", halus),
        (f"Otsu (ambang {ambang:.0f})", otsu),
        ("Adaptive Gaussian (blok 51, C = −10)", adaptif),
    ])


if __name__ == "__main__":
    main()
