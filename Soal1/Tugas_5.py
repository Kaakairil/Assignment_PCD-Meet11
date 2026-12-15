from importlib import import_module

import cv2
import numpy as np
from skimage.segmentation import watershed

latihan = import_module("Latihan_Praktikum_Segmentasi_Citra_Digital")


def main():
    citra = latihan.baca_citra()
    potongan = citra[40:181, 60:261]
    keabuan = cv2.cvtColor(potongan, cv2.COLOR_BGR2GRAY)
    halus = cv2.GaussianBlur(keabuan, (5, 5), 0)
    _, biner = cv2.threshold(halus, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    jarak = cv2.distanceTransform(biner, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    pasti_objek = np.where(jarak > 0.80 * jarak.max(), 255, 0).astype(np.uint8)
    jumlah_label, penanda_objek = cv2.connectedComponents(pasti_objek, connectivity=8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    area_kandidat = cv2.dilate(biner, kernel, iterations=2)
    tak_pasti = cv2.subtract(area_kandidat, pasti_objek)
    penanda = penanda_objek + 1 
    penanda[tak_pasti > 0] = 0
    label = watershed(-jarak, penanda, watershed_line=True)

    garis = (label == 0) & (biner > 0)
    garis_biner = np.where(garis, 255, 0).astype(np.uint8)
    hasil = potongan.copy()
    hasil[garis] = (0, 0, 255)
    jarak_warna = cv2.applyColorMap(
        cv2.normalize(jarak, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
        cv2.COLORMAP_VIRIDIS,
    )

    latihan.simpan_png("05_garis_pemisah.png", garis_biner)
    latihan.simpan_png("05_hasil_watershed.png", hasil)
    print(f"Jumlah penanda objek = {jumlah_label - 1}")
    print(f"Piksel garis pemisah = {cv2.countNonZero(garis_biner)}")
    for nomor in range(2, jumlah_label + 1):
        luas = np.count_nonzero((label == nomor) & (biner > 0))
        print(f"Luas objek {nomor - 1} = {luas} piksel")
    latihan.simpan_panel("05_watershed.png", [
        ("Potongan citra asli", potongan),
        ("Binerisasi Otsu", biner),
        ("Peta jarak Euclidean", jarak_warna),
        ("Penanda objek pasti (> 80% jarak maksimum)", pasti_objek),
        ("Wilayah tidak pasti", tak_pasti),
        ("Watershed dengan garis pemisah merah", hasil),
    ], kolom=3)


if __name__ == "__main__":
    main()
