from collections import deque
from importlib import import_module
import cv2
import numpy as np

latihan = import_module("Latihan_Praktikum_Segmentasi_Citra_Digital")

TETANGGA_8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)

def region_growing(keabuan, benih, toleransi):
    tinggi, lebar = keabuan.shape
    x_awal, y_awal = benih
    if not (0 <= x_awal < lebar and 0 <= y_awal < tinggi):
        raise ValueError("Titik benih berada di luar citra.")

    mask = np.zeros_like(keabuan, dtype=np.uint8)
    mask[y_awal, x_awal] = 255
    antrean = deque([(y_awal, x_awal)])
    jumlah_intensitas = int(keabuan[y_awal, x_awal])
    jumlah_piksel = 1

    while antrean:
        y, x = antrean.popleft()
        for dy, dx in TETANGGA_8:
            yt, xt = y + dy, x + dx
            if not (0 <= yt < tinggi and 0 <= xt < lebar) or mask[yt, xt]:
                continue

            intensitas = int(keabuan[yt, xt])
            rata_rata = jumlah_intensitas / jumlah_piksel
            if abs(intensitas - rata_rata) <= toleransi:
                mask[yt, xt] = 255
                antrean.append((yt, xt))
                jumlah_intensitas += intensitas
                jumlah_piksel += 1

    return mask, jumlah_intensitas / jumlah_piksel

def main():
    citra = latihan.baca_citra()
    keabuan = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    benih = (430, 290)
    mask, rata_rata = region_growing(keabuan, benih, toleransi=25)

    visual_benih = citra.copy()
    cv2.drawMarker(visual_benih, benih, (85, 255, 255), cv2.MARKER_CROSS, 17, 2)
    sorot = citra.copy()
    sorot[mask > 0] = (70, 220, 70)
    visual_wilayah = cv2.addWeighted(citra, 0.55, sorot, 0.45, 0)
    cv2.drawMarker(visual_wilayah, benih, (85, 255, 255), cv2.MARKER_CROSS, 17, 2)

    latihan.simpan_png("03_mask_region_growing.png", mask)
    print(f"Jumlah piksel wilayah tumbuh = {cv2.countNonZero(mask)}")
    print(f"Rata-rata intensitas akhir = {rata_rata:.2f}")
    latihan.simpan_panel("03_region_growing.png", [
        ("Citra dengan titik benih (430, 290)", visual_benih),
        ("Citra keabuan", keabuan),
        ("Topeng region growing (T = 25)", mask),
        ("Wilayah tumbuh ditandai hijau", visual_wilayah),
    ])


if __name__ == "__main__":
    main()

