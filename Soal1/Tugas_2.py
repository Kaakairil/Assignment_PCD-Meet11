from importlib import import_module

import cv2
import numpy as np

latihan = import_module("Latihan_Praktikum_Segmentasi_Citra_Digital")


def main():
    citra = latihan.baca_citra()
    keabuan = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    halus = cv2.GaussianBlur(keabuan, (5, 5), 0)

    tepi = cv2.Canny(halus, 20, 50)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    tertutup = cv2.morphologyEx(tepi, cv2.MORPH_CLOSE, kernel)
    kontur, _ = cv2.findContours(tertutup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    kandidat = [k for k in kontur if cv2.pointPolygonTest(k, (430, 290), False) > 0]
    if not kandidat:
        raise ValueError("Kontur tertutup yang mengelilingi poligon tidak ditemukan.")
    poligon = max(kandidat, key=cv2.contourArea)
    mask = np.zeros_like(keabuan)
    cv2.drawContours(mask, [poligon], -1, 255, cv2.FILLED)
    visual_kontur = citra.copy()
    cv2.drawContours(visual_kontur, [poligon], -1, (60, 245, 250), 2)

    luas = cv2.contourArea(poligon)
    keliling = cv2.arcLength(poligon, True)
    latihan.simpan_png("02_mask_poligon.png", mask)
    print(f"Luas kontur = {luas:.2f} piksel persegi")
    print(f"Keliling kontur = {keliling:.2f} piksel")
    print(f"Jumlah piksel putih pada topeng = {cv2.countNonZero(mask)}")
    latihan.simpan_panel("02_tepi_dan_kontur.png", [
        ("Canny (20, 50)", tepi),
        ("Closing 5 × 5", tertutup),
        ("Topeng poligon terisi", mask),
        ("Kontur poligon pada citra asli", visual_kontur),
    ])


if __name__ == "__main__":
    main()
