# Kebocoran Data dan Strategi Transfer Learning EfficientNet — Daun Kelapa Sawit

Repositori eksperimen untuk proposal tesis **"Pengaruh Kebocoran Data dan Strategi Transfer Learning terhadap Kinerja EfficientNet pada Klasifikasi Citra Daun Kelapa Sawit Sehat dan Sakit"** (versi utama: `proposal/Proposal Tesis - Kebocoran Data dan Strategi Transfer Learning EfficientNet.docx`).

Desain: 3 skenario pembagian (S1 per citra, S2 per foto asal, S3 per komponen karton) × 3 strategi (FE, PFT, FFT) × 2 backbone (EfficientNet-B0, B2) × 3 seed (42, 123, 2026) = **54 model**, dievaluasi pada uji internal tiap skenario dan pada *holdout* H (karton7 + Karton 15).

Analisis mendalam, temuan kritis, dan daftar revisi proposal: **`docs/ANALISIS_MENDALAM.md`**.
Kode dan dokumen desain lama (12 eksperimen, MobileNetV2, class weight): `legacy/v1_2026-11-22/`.

## Dataset

- *Image Dataset of Oil Palm Leaf Diseases*, Mendeley Data V1, DOI <https://doi.org/10.17632/cp65skff89.1>, CC BY 4.0
- Arsip: `data/raw/cp65skff89_v1.zip`, SHA-256 `60255F274E1A6663FEC698599CB580B2C6EF4186D9F0A68A5085EF0D7B6E806B`
- Ekstrak ke `data/extracted/Image Dataset of Oil Palm Leaf Diseases/` (tidak ikut repositori)

## Environment

TensorFlow 2.20 butuh Python ≤ 3.13. TensorFlow ≥ 2.11 tidak punya dukungan GPU native di Windows; pilih CPU Windows, WSL2 + CUDA, atau Colab/Kaggle.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Langkah 1–3 dan pengujian kontrak tidak butuh TensorFlow maupun berkas citra.

## Alur kerja

```powershell
# 1. Manifest studi: photo_id terkoreksi, komponen karton, tanggal pengambilan, peran (development/holdout)
python src/study_manifest.py
# 2. Split S1/S2/S3 untuk seed 42, 123, 2026 + penyamaan data latih + cek manipulasi (LE-foto, LE-karton)
python src/make_splits.py
# 3. Uji kontrak (tanpa TensorFlow)
python -m unittest discover -s tests -v
# 4. Probe shortcut: metadata saja; tambah --with-images setelah dataset diekstrak
python src/shortcut_probe.py --with-images
# 5. Smoke test TensorFlow: jumlah parameter latih vs Tabel 3.8 + satu langkah gradien
python src/smoke_test.py
# 6. Uji rantai lengkap FE -> PFT/FFT -> prediksi, tanpa unduh bobot ImageNet
python src/run_matrix.py --execute --run-prefix smoke_ --seeds 42 --scenarios S3 --backbones EfficientNetB0 --extra --max-epochs 1 --steps-per-epoch 2 --no-imagenet
# 7. Ukur waktu satu run nyata sebelum menjadwalkan 54 run
python src/train.py --scenario S3 --backbone EfficientNetB2 --seed 42 --strategy FE
# 8. Matriks penuh (bisa dilanjutkan; run selesai dilewati)
python src/run_matrix.py            # rencana + status
python src/run_matrix.py --execute
# 9. Analisis H1–H3 setelah ke-54 run selesai (holdout H terkunci sampai saat itu)
python src/analyze_results.py
```

## Artefak

| Berkas | Isi |
|---|---|
| `data/manifest_final.csv` | Hasil audit (1.583 citra, SHA-256, pHash). Kolom `split` = split beku lama, tidak dipakai lagi |
| `data/study_manifest.csv` (+ `.meta.json`) | `photo_id` terkoreksi, `component_id`, `capture_date`, `role` |
| `data/audit/photo_merge_review.csv` | 5 pasangan pHash 7–10 untuk ditinjau visual |
| `data/splits/seed{seed}_{S1,S2,S3}.csv`, `summary.json` | Split per seed, ukuran, LE-foto/LE-karton/LE-sesi, hasil cek manipulasi |
| `runs/<skenario>_<B0/B2>_s<seed>_<strategi>/` | `run.json`, `history.csv`, `best.weights.h5`, `selection.json`, `predictions_{validation,test,holdout}.csv` |
| `reports/` | `results_runs.csv`, `results_configs.csv`, `hypothesis_tests.json`, `results_summary.md`, `shortcut_probe.json` |

## Batas klaim

Label `Sakit` adalah label sumber dataset, bukan diagnosis patogen. Kelas Sehat dan Sakit difoto pada tanggal berbeda, dan *holdout* H berasal dari sesi yang sama dengan data pengembangan. Karena itu, H mengukur generalisasi antarkarton, bukan antarsesi atau antarlokasi.
