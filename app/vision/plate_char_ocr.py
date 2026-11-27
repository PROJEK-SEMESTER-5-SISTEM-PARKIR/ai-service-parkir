"""Segmentasi karakter + OCR per karakter (port dari plat_pcv.ipynb).

Alur: plat (grayscale, sudah di-resize) -> tentukan polaritas -> segmentasi karakter
      -> OCR tiap karakter (voting banyak percobaan) -> susun sesuai pola plat Indonesia
      (huruf - angka - huruf).
"""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from app.vision.plate_ocr import _atur_tesseract

HURUF_KE_ANGKA = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
                  "S": "5", "G": "6", "T": "7", "B": "8", "A": "4"}
ANGKA_KE_HURUF = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G",
                  "7": "T", "8": "B", "4": "A"}
HURUF_SAJA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ANGKA_SAJA = "0123456789"
HURUF_MIRIP_M = {"M", "W", "N", "H", "K", "V", "Y"}


# ----------------------------------------------------------------------
# Segmentasi
# ----------------------------------------------------------------------
def teks_terang(plat):
    """True bila huruf lebih terang dari latar (plat hitam, huruf putih)."""
    t, _ = cv2.threshold(plat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.mean(plat > t)) < 0.5


def _pecah_lebar(mask, boxes):
    """Pecah kotak yang terlalu lebar (dua karakter bersentuhan) di lembah proyeksi kolom."""
    if len(boxes) < 2:
        return boxes
    med_h = float(np.median([b[3] for b in boxes]))
    out = []
    for (x, y, w, h) in boxes:
        if w <= 0.88 * med_h:
            out.append((x, y, w, h))
            continue
        kol = (mask[y:y + h, x:x + w] > 0).sum(axis=0).astype(float)
        a, b = int(0.25 * w), int(0.75 * w)
        if b <= a or not (kol > 0).any():
            out.append((x, y, w, h))
            continue
        potong = a + int(np.argmin(kol[a:b]))
        if kol[potong] > 0.4 * np.median(kol[kol > 0]):
            out.append((x, y, w, h))
            continue
        for (x0, x1) in ((x, x + potong), (x + potong + 1, x + w)):
            ys, xs = np.where(mask[y:y + h, x0:x1] > 0)
            if len(xs) == 0:
                continue
            out.append((x0 + int(xs.min()), y + int(ys.min()),
                        int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    return out


def _segmentasi(plat, terang):
    """Return (daftar_box urut kiri->kanan, mask). Dicoba 3 cara binarisasi."""
    H, W = plat.shape
    blur = cv2.GaussianBlur(plat, (3, 3), 0)
    blok = max(11, int(0.5 * H) // 2 * 2 + 1)
    mode = cv2.THRESH_BINARY if terang else cv2.THRESH_BINARY_INV
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(15, int(0.3 * H)) | 1,) * 2)
    rata = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT if terang else cv2.MORPH_BLACKHAT, kk)
    masks = [
        cv2.threshold(blur, 0, 255, mode + cv2.THRESH_OTSU)[1],
        cv2.threshold(rata, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, blok, 15),
    ]

    terbaik = ([], None)
    for mask in masks:
        mask = mask.copy()
        mask[:int(0.06 * H)] = 0
        mask[int(0.96 * H):] = 0
        mask[:, :int(0.015 * W)] = 0
        mask[:, int(0.985 * W):] = 0

        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        boxes = sorted(tuple(int(v) for v in s[:4]) for s in st[1:]
                       if 0.35 * H <= s[3] <= 0.90 * H
                       and 0.08 <= s[2] / s[3] <= 1.2
                       and s[0] > 0 and s[0] + s[2] < W
                       and s[4] >= 0.2 * s[2] * s[3])
        boxes = [b for b in boxes if not (b[2] / b[3] < 0.25 and b[3] >= 0.88 * H)]
        boxes = [b for b in boxes if not (b[2] / b[3] < 0.25
                                          and not 0.06 * W < b[0] + b[2] / 2 < 0.94 * W)]
        if not boxes:
            continue

        gabung = []
        for b in boxes:
            if gabung and b[0] - (gabung[-1][0] + gabung[-1][2]) < 0.03 * H:
                p = gabung[-1]
                x0, y0 = min(p[0], b[0]), min(p[1], b[1])
                x1, y1 = max(p[0] + p[2], b[0] + b[2]), max(p[1] + p[3], b[1] + b[3])
                if (x1 - x0) <= 0.9 * (y1 - y0):
                    gabung[-1] = (x0, y0, x1 - x0, y1 - y0)
                    continue
            gabung.append(b)
        boxes = _pecah_lebar(mask, gabung)
        if len(boxes) >= 4:
            mh = float(np.median([b[3] for b in boxes]))
            if boxes[-1][2] / boxes[-1][3] < 0.25 and boxes[-1][0] - (boxes[-2][0] + boxes[-2][2]) > 0.4 * mh:
                boxes = boxes[:-1]
            if boxes[0][2] / boxes[0][3] < 0.25 and boxes[1][0] - (boxes[0][0] + boxes[0][2]) > 0.4 * mh:
                boxes = boxes[1:]
        if not boxes:
            continue

        hmax = max(b[3] for b in boxes)
        boxes = [b for b in boxes if b[3] >= 0.75 * hmax]
        cy = np.median([b[1] + b[3] / 2 for b in boxes])
        boxes = sorted(b for b in boxes if abs(b[1] + b[3] / 2 - cy) <= 0.3 * hmax)
        if not boxes:
            continue

        tumpang = any(boxes[i + 1][0] < boxes[i][0] + 0.5 * boxes[i][2] for i in range(len(boxes) - 1)) \
            or any(boxes[i + 1][0] < boxes[i][0] + boxes[i][2] - 0.1 * boxes[i][2] for i in range(len(boxes) - 1))
        if tumpang:
            continue
        if 3 <= len(boxes) <= 9 and (not terbaik[0] or len(boxes) >= len(terbaik[0]) + 2):
            terbaik = (boxes, mask)
    return terbaik


def kutub_teks(plat):
    """Coba dua polaritas (huruf terang/gelap), pilih yang karakternya lebih banyak.
    Return (terang, boxes, mask)."""
    tebakan = teks_terang(plat)
    hasil = {t: _segmentasi(plat, t) for t in (tebakan, not tebakan)}
    a, b = hasil[tebakan], hasil[not tebakan]
    pilih = (not tebakan) if len(b[0]) > len(a[0]) else tebakan
    return pilih, hasil[pilih][0], hasil[pilih][1]


def segmentasi_karakter(plat):
    """Return (daftar_box, mask)."""
    _, boxes, mask = kutub_teks(plat)
    return boxes, mask


# ----------------------------------------------------------------------
# OCR per karakter
# ----------------------------------------------------------------------
def _ocr_teks(citra, whitelist, tinggi=60, psm=10):
    import pytesseract
    s = tinggi / citra.shape[0]
    c = cv2.resize(citra, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    c = cv2.copyMakeBorder(c, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    cfg = f"--oem 3 --psm {psm} -c tessedit_char_whitelist={whitelist}"
    return re.sub(r"[^A-Z0-9]", "", pytesseract.image_to_string(c, config=cfg).upper())


def _versi_glyph(gray, glyph_mask):
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnt, _ = cv2.findContours(255 - glyph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    terisi = np.zeros_like(glyph_mask)
    cv2.drawContours(terisi, cnt, -1, 255, -1)
    return [gray, glyph_mask, otsu, 255 - terisi]


def _siluet(glyph_mask):
    cnt, _ = cv2.findContours(glyph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    isi = np.zeros_like(glyph_mask)
    cv2.drawContours(isi, cnt, -1, 255, -1)
    return isi > 0


def _suara_angka(versi, cepat=False):
    suara = Counter()
    for idx, v in enumerate(versi):
        if cepat and idx not in (0, 1, 2):
            continue
        bobot = 2.0 if idx == 1 else 1.0
        for tinggi in ((60,) if cepat else (60, 100)):
            for psm in ((10,) if cepat else (10, 8)):
                t = _ocr_teks(v, ANGKA_SAJA, tinggi, psm)
                if t:
                    suara[t[0]] += bobot
    return suara


def _baca_huruf(versi, glyph_mask, cepat=False):
    """Return (huruf, rasio_suara)."""
    suara = Counter()
    for idx, v in enumerate(versi):
        if cepat and idx not in (0, 1, 2):
            continue
        bobot = 2.0 if idx == 1 else 1.0
        for tinggi, psms in (((60, (10,)),) if cepat else ((40, (10, 7)), (60, (10, 8)), (100, (10,)))):
            for psm in psms:
                t = _ocr_teks(v, HURUF_SAJA, tinggi, psm)
                for ch in t:
                    suara[ch] += bobot / len(t)
    if not suara:
        return "", 0.0
    total = sum(suara.values())

    top = suara.most_common(1)[0][0]
    if top in HURUF_MIRIP_M:
        s = _siluet(glyph_mask)
        h, w = s.shape
        kiri = s[int(0.7 * h):, :int(0.22 * w)].mean()
        kanan = s[int(0.7 * h):, int(0.78 * w):].mean()
        if kiri > 0.72 and kanan > 0.72:
            boleh, bawaan = {"M", "N", "H"}, "M"
        elif kiri > 0.72:
            # K dan N sama-sama punya batang kiri penuh. Bedanya: pada N batang kanan penuh
            # (tengah-kanan terisi), pada K bagian tengah-kanan kosong (lekukan antar lengan).
            tengah_kanan = s[int(0.35 * h):int(0.65 * h), int(0.78 * w):].mean()
            if tengah_kanan > 0.45:
                boleh, bawaan = {"N", "M", "H"}, "N"
            else:
                boleh, bawaan = {"K"}, "K"
        else:
            boleh, bawaan = {"W", "V", "Y"}, "W"
        sisa = Counter({k: v for k, v in suara.items() if k in boleh})
        if sisa:
            ch = sisa.most_common(1)[0][0]
            return ch, suara[ch] / total
        return bawaan, 0.3
    return top, suara[top] / total


def baca_per_karakter(plat, segmen=None, cepat=False):
    """OCR karakter demi karakter. `segmen` = (terang, boxes, mask) bila sudah dihitung.
    Return (teks, confidence 0..1); ('', 0.0) bila gagal."""
    _atur_tesseract()
    terang, boxes, mask = segmen if segmen is not None else kutub_teks(plat)
    n = len(boxes)
    if n < 3:
        return "", 0.0
    if terang:
        plat = 255 - plat

    def _baca_satu(box):
        x, y, w, h = box
        gray = plat[y:y + h, x:x + w]
        glyph_mask = 255 - mask[y:y + h, x:x + w]
        versi = _versi_glyph(gray, glyph_mask)
        if w / h < 0.25:
            return ("I", "1", 0.8, 0.8)
        hr, rh = _baca_huruf(versi, 255 - glyph_mask, cepat)
        angka = _suara_angka(versi, cepat)
        # mode cepat: karakter yang lemah/kosong dibaca ulang dengan voting lengkap
        if cepat:
            if not hr or rh < 0.8:
                hr, rh = _baca_huruf(versi, 255 - glyph_mask, False)
            if (angka and angka.most_common(1)[0][1] / sum(angka.values()) < 0.7) or (not angka and not hr):
                angka = _suara_angka(versi, False)
        if hr == "Q":      # Q hampir tidak dipakai di plat Indonesia; O bercoret mudah terbaca Q
            hr = "O"
        if angka:
            ag = angka.most_common(1)[0][0]
            ra = angka[ag] / sum(angka.values())
        else:
            ag, ra = "", 0.0
        return (hr, ag, rh, ra)

    # tiap panggilan Tesseract = proses terpisah, jadi karakter dibaca paralel (urutan tetap)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(boxes)))) as ex:
        baca = list(ex.map(_baca_satu, boxes))

    # garis ramping paling kiri = bingkai, bukan huruf
    if n >= 4 and boxes[0][2] / boxes[0][3] < 0.25:
        boxes, baca, n = boxes[1:], baca[1:], n - 1

    lebar_med = float(np.median([b[2] for b in boxes]))
    batas_celah = {i + 1 for i in range(n - 1)
                   if boxes[i + 1][0] - (boxes[i][0] + boxes[i][2]) > 0.6 * lebar_med}

    terbaik = None
    for a in (1, 2):
        for b in (1, 2, 3, 4):
            c = n - a - b
            if not 0 <= c <= 3:
                continue
            skor = 0.0
            for i, (hr, ag, _, _) in enumerate(baca):
                if i < a or i >= a + b:
                    skor += 1.0 if hr else (0.4 if ag in ANGKA_KE_HURUF else 0.0)
                else:
                    skor += 1.0 if ag else (0.4 if hr in HURUF_KE_ANGKA else 0.0)
            skor += 1.5 * len({a, a + b if c else None} & batas_celah)
            if terbaik is None or skor > terbaik[0]:
                terbaik = (skor, a, b, c)
    if terbaik is None:
        return "", 0.0

    _, a, b, c = terbaik
    out, confs = [], []
    for i, (hr, ag, rh, ra) in enumerate(baca):
        if i < a or i >= a + b:
            out.append(hr or ANGKA_KE_HURUF.get(ag, "") or "?")
            confs.append(rh if hr else 0.2)
        else:
            out.append(ag or HURUF_KE_ANGKA.get(hr, "") or "?")
            confs.append(ra if ag else 0.2)
    return "".join(out), float(np.mean(confs))
