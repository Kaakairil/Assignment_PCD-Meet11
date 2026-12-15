"""Soal 5 - Pisahkan dua anak kucing dengan Watershed."""

import cv2
import numpy as np

import Latihan_Segmentasi_Bunga_dan_Hewan as latihan
from soal4 import segmentasi_grabcut


def penanda_terbesar(jarak, sisi):
    puncak = np.max(jarak, where=sisi, initial=0)
    if puncak <= 0:
        raise ValueError("Tidak ada penanda objek pada salah satu sisi citra.")
    calon = ((jarak >= 0.45 * puncak) & sisi).astype(np.uint8)
    _, label, data, _ = cv2.connectedComponentsWithStats(calon)
    terbesar = 1 + np.argmax(data[1:, cv2.CC_STAT_AREA])
    return label == terbesar


def main():
    citra = latihan.baca_citra(latihan.CITRA_HEWAN)
    _, _, mask = segmentasi_grabcut(citra)
    objek = mask > 0
    jarak = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    lebar = mask.shape[1]
    kolom = np.arange(lebar)[None, :]

    kiri_pasti = penanda_terbesar(jarak, kolom < 0.478 * lebar)
    kanan_pasti = penanda_terbesar(jarak, kolom > 0.522 * lebar)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    area_dilasi = cv2.dilate(mask, kernel)

    penanda = np.zeros(mask.shape, dtype=np.int32)
    penanda[area_dilasi == 0] = 1
    penanda[kiri_pasti] = 2
    penanda[kanan_pasti] = 3
    tak_pasti = np.where(penanda == 0, 255, 0).astype(np.uint8)

    permukaan = cv2.GaussianBlur(citra, (13, 13), 0)
    permukaan[~objek] = (255, 0, 255)
    label = cv2.watershed(permukaan, penanda)
    mask_kiri = np.where((label == 2) & objek, 255, 0).astype(np.uint8)
    mask_kanan = np.where((label == 3) & objek, 255, 0).astype(np.uint8)

    tetangga = np.ones((3, 3), dtype=np.uint8)
    dekat_kiri = cv2.dilate(mask_kiri, tetangga) > 0
    dekat_kanan = cv2.dilate(mask_kanan, tetangga) > 0
    garis = (label == -1) & objek & dekat_kiri & dekat_kanan
    garis_tebal = cv2.dilate(garis.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    hasil = citra.copy()
    hasil[garis_tebal & objek] = (0, 0, 255)

    peta_jarak = cv2.normalize(jarak, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    peta_warna = cv2.applyColorMap(peta_jarak, cv2.COLORMAP_VIRIDIS)
    warna_penanda = np.zeros_like(citra)
    warna_penanda[kiri_pasti] = (255, 180, 35)
    warna_penanda[kanan_pasti] = (45, 200, 100)
    warna_label = np.zeros_like(citra)
    warna_label[mask_kiri > 0] = (255, 180, 35)
    warna_label[mask_kanan > 0] = (45, 200, 100)

    latihan.simpan_png("latihan2_05_mask_kucing_kiri.png", mask_kiri)
    latihan.simpan_png("latihan2_05_mask_kucing_kanan.png", mask_kanan)
    latihan.simpan_png("latihan2_05_garis_merah.png", hasil)
    print(f"Piksel kucing kiri = {cv2.countNonZero(mask_kiri)}")
    print(f"Piksel kucing kanan = {cv2.countNonZero(mask_kanan)}")
    print(f"Piksel garis pemisah sebelum penebalan = {np.count_nonzero(garis)}")
    latihan.simpan_panel("latihan2_05_watershed.png", [
        ("Topeng dari Soal 4", mask),
        ("Peta jarak Euclidean", peta_warna),
        ("Penanda kiri dan kanan", warna_penanda),
        ("Wilayah belum pasti", tak_pasti),
        ("Dua wilayah hasil Watershed", warna_label),
        ("Garis merah pemisah", hasil),
    ], kolom=3)


if __name__ == "__main__":
    main()
