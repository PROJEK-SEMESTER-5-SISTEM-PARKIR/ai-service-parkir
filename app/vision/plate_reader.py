"""Alur lengkap baca plat: lokasi -> preprocessing -> OCR -> evaluasi format/confidence.

Uji tanpa server (foto di data/plates, gambar tiap langkah disimpan di data/debug):
    python -m app.vision.plate_reader
"""
import cv2

from app.config import DEBUG_DIR, PLATE_EARLY_STOP, PLATE_LENGTH, PLATE_TEST_DIR
from app.intelligence import plate_rules
from app.vision import plate_char_ocr, plate_detector, plate_ocr, plate_preprocess

# Plat nomor Indonesia minimal 5 karakter. Baris masa berlaku (mis. "10 28") hanya 4 karakter
# dan kadang terbaca seolah plat valid (mis. "I02B"), jadi bacaan sependek itu dibuang.
MIN_KARAKTER_PLAT = max(5, PLATE_LENGTH[0])


def _gagal(pesan):
    return {"success": False, "plate_text": None, "plate_confidence": None, "plate_valid": False,
            "plate_candidates": [], "box": None, "message": pesan}


def read_plate(img, debug=None, fast=False):
    """Return dict: success, plate_text, plate_confidence, plate_valid, plate_candidates, box, message.

    fast=True: mode real-time (resize ke 640px, OCR 1 PSM x 3 varian).
               Lebih cepat ~8-10x, cukup untuk sistem parkir live.
    fast=False: mode akurasi tinggi (4 PSM x 8+ varian) untuk foto statis.

    Pada mode cepat, pencarian lokasi plat memakai citra yang diperkecil, tetapi crop yang
    dikirim ke OCR diambil ulang dari citra asli (resolusi penuh) agar goresan tipis
    (mis. diagonal huruf N) tidak hilang.
    """
    img_asli = img   # simpan citra resolusi penuh untuk crop OCR

    # Mode cepat: perkecil frame agar detektor tidak bekerja pada resolusi penuh
    scale = 1.0
    if fast:
        h, w = img.shape[:2]
        if w > 640:
            scale = 640.0 / w
            img = cv2.resize(img, (640, int(h * scale)))

    lokasi = plate_detector.find_plate_candidates(img, debug, img_hires=img_asli)
    if not lokasi:
        return _gagal("Lokasi plat tidak ditemukan.")

    semua = []
    for i, k in enumerate(lokasi):
        dbg = debug if i == 0 else None

        # Kembalikan koordinat box ke resolusi asli
        bx, by, bw, bh = k["box"]
        if scale != 1.0:
            bx = int(bx / scale); by = int(by / scale)
            bw = int(bw / scale); bh = int(bh / scale)
        box_asli = [bx, by, bw, bh]

        # Tahapan plat_pcv.ipynb: resize -> denoise -> CLAHE -> biner -> segmentasi -> OCR per karakter
        pcv = plate_preprocess.tahap_pcv(k["crop"], dbg)
        teks_pcv, conf_pcv = plate_char_ocr.baca_per_karakter(pcv["plat"], pcv["segmen"], cepat=fast)
        if dbg is not None:
            ocr_img = dbg["12_segmentasi"].copy()
            label = teks_pcv or "(tidak terbaca)"
            fs = max(0.8, ocr_img.shape[0] / 120.0)
            cv2.putText(ocr_img, label, (8, int(30 * fs)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (0, 0, 255), 2, cv2.LINE_AA)
            dbg["13_ocr"] = ocr_img

        hasil_k = []
        if teks_pcv:
            hasil_k.append({"text": teks_pcv, "confidence": conf_pcv,
                            "variant": "per-karakter", "box": box_asli})
        evaluasi_pcv = [e for e in plate_rules.evaluasi(hasil_k) if len(e["text"]) >= MIN_KARAKTER_PLAT]

        if evaluasi_pcv and evaluasi_pcv[0]["valid"]:
            evaluasi_k = evaluasi_pcv
        else:
            # Cadangan: baca satu baris dari banyak varian gambar (tanpa menulis gambar debug)
            varian = plate_preprocess.prepare_variants(k["crop"], None, fast=fast)
            for r in plate_ocr.read_variants(varian, fast=fast):
                r["box"] = box_asli
                hasil_k.append(r)
            evaluasi_k = [e for e in plate_rules.evaluasi(hasil_k) if len(e["text"]) >= MIN_KARAKTER_PLAT]
        semua.extend(evaluasi_k)
        if evaluasi_k and evaluasi_k[0]["valid"] and evaluasi_k[0]["confidence"] >= PLATE_EARLY_STOP:
            break

    unik = {}
    for item in semua:
        lama = unik.get(item["text"])
        if lama is None or item["confidence"] > lama["confidence"]:
            unik[item["text"]] = item
    kandidat = sorted(unik.values(), key=plate_rules.kunci_urut)
    if not kandidat:
        return _gagal("Plat ditemukan tetapi karakter tidak terbaca.")

    terbaik = kandidat[0]
    return {
        "success": terbaik["valid"],
        "plate_text": terbaik["text"],
        "plate_confidence": terbaik["confidence"],
        "plate_valid": terbaik["valid"],
        "plate_candidates": [{"text": k["text"], "confidence": k["confidence"], "valid": k["valid"]} for k in kandidat],
        "box": terbaik["box"],
        "message": "OK" if terbaik["valid"] else "Hasil OCR tidak memenuhi format atau confidence minimum.",
    }


def save_debug(debug, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for nama, img in debug.items():
        cv2.imwrite(str(folder / f"{nama}.png"), img)


def main():
    PLATE_TEST_DIR.mkdir(parents=True, exist_ok=True)
    berkas = sorted(p for p in PLATE_TEST_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not berkas:
        print(f"Tidak ada foto di {PLATE_TEST_DIR}. Taruh foto uji plat di folder itu.")
        return
    for p in berkas:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: gagal dibaca")
            continue
        debug = {}
        hasil = read_plate(img, debug)
        save_debug(debug, DEBUG_DIR / p.stem)
        print(f"{p.name}: {hasil['plate_text']} (conf {hasil['plate_confidence']}, valid {hasil['plate_valid']}) - {hasil['message']}")
        for k in hasil["plate_candidates"]:
            print(f"    kandidat: {k}")


if __name__ == "__main__":
    main()