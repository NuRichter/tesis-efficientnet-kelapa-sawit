# QA bahan penelitian

Dibuat 2026-12-09 09:40:08 oleh `scripts/qa_materials.py` (48.7 s, Python 3.13.17).

Ringkasan: **108 PASS, 4 WARN, 0 FAIL**.

## A. Arsip dataset

| Status | Cek | Detail |
|---|---|---|
| PASS | archive exists | C:\Users\NuRichter\Documents\Thesis Akbar\data\raw\cp65skff89_v1.zip |
| PASS | archive size | 137,334,296 bytes (proposal: 137,334,296) |
| PASS | archive SHA-256 | 60255f274e1a6663fec698599cb580b2c6ef4186d9f0a68a5085ef0d7b6e806b |
| PASS | CRC of every member | all CRC-32 valid |
| PASS | no unsafe member paths | 0 unsafe |
| PASS | single top folder | {'Image Dataset of Oil Palm Leaf Diseases': 1583} |
| PASS | member count / types | 1583 files, suffixes {'.jpg': 1583} |

## B. Citra hasil ekstrak

| Status | Cek | Detail |
|---|---|---|
| PASS | dataset root exists | C:\Users\NuRichter\Documents\Thesis Akbar\data\extracted\Image Dataset of Oil Palm Leaf Diseases |
| PASS | path set == manifest | 1583 on disk, 0 missing, 0 extra |
| PASS | nothing else in data/extracted | 1583 files under data/extracted |
| PASS | file size == manifest | 1583/1583 |
| PASS | SHA-256 == manifest | 1583/1583 |
| PASS | Pillow verify+decode | 1583/1583 |
| PASS | width/height == manifest | 1583/1583 |
| PASS | mode RGB | 1583/1583 |
| PASS | pHash recomputed == manifest | 1583/1583 |
| PASS | EXIF orientation neutral | none rotated |
| PASS | TensorFlow decode_jpeg (pipeline decoder) | 1583/1583 |

## C. Manifest, split, dan manipulasi kebocoran

| Status | Cek | Detail |
|---|---|---|
| PASS | manifest_final.csv hash == study_manifest.meta | b63b4449db8396c36dc681d9038387ea3d55a32abba7dbf5aa1f2947ca66dc31 |
| PASS | study_manifest.csv hash == splits/summary.json | f2c313ed826b951caea5e561dcdba502d5ba0adab54570a910273e72202614af |
| PASS | image counts | 1583 = {'diseased': 899, 'healthy': 684} |
| PASS | holdout H = karton7 + Karton 15 | {('development', 'diseased'): 791, ('holdout', 'diseased'): 108, ('development', 'healthy'): 580, ('holdout', 'healthy'): 104} |
| PASS | holdout groups == configs/data.yaml | ['diseased::karton7 (108)', 'healthy::Karton 15 (104 Daun)'] |
| PASS | holdout isolated by photo_id | 0 shared |
| PASS | holdout isolated by component_id | 0 shared |
| PASS | holdout isolated by source_group_id | 0 shared |
| PASS | no photo spans both labels | 0 photos |
| PASS | no exact duplicate images (SHA-256) | 0 duplicates |
| WARN | pHash 7-10 pairs reviewed | 5 pairs still 'pending' in data/audit/photo_merge_review.csv (visual review by the researcher) |
| PASS | seed42_S1 covers development once | 1371 rows {'validation': 206, 'train': 946, 'test': 205, 'unused': 14} |
| PASS | seed42_S1 file hash == summary | 09570d5c63b837df |
| PASS | seed42_S1 leakage manipulation holds | test LE-foto 84.88%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed42_S1 equalised train | {'diseased': 543, 'healthy': 403} |
| PASS | seed42_S1 pipeline loader | train=946 validation=206 test=205 holdout=212 |
| PASS | seed42_S2 covers development once | 1371 rows {'test': 201, 'train': 946, 'validation': 204, 'unused': 20} |
| PASS | seed42_S2 file hash == summary | 22ca6e5c1ef66c1b |
| PASS | seed42_S2 leakage manipulation holds | test LE-foto 0.0%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed42_S2 equalised train | {'diseased': 543, 'healthy': 403} |
| PASS | seed42_S2 pipeline loader | train=946 validation=204 test=201 holdout=212 |
| PASS | seed42_S3 covers development once | 1371 rows {'train': 946, 'validation': 258, 'test': 167} |
| PASS | seed42_S3 file hash == summary | 68d0e773f32003cc |
| PASS | seed42_S3 leakage manipulation holds | test LE-foto 0.0%, LE-karton 0.0%, LE-sesi 100.0% |
| PASS | seed42_S3 equalised train | {'diseased': 543, 'healthy': 403} |
| PASS | seed42_S3 pipeline loader | train=946 validation=258 test=167 holdout=212 |
| PASS | seed123_S1 covers development once | 1371 rows {'validation': 206, 'test': 205, 'train': 960} |
| PASS | seed123_S1 file hash == summary | 0df120e388104490 |
| PASS | seed123_S1 leakage manipulation holds | test LE-foto 85.85%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed123_S1 equalised train | {'diseased': 554, 'healthy': 406} |
| PASS | seed123_S1 pipeline loader | train=960 validation=206 test=205 holdout=212 |
| PASS | seed123_S2 covers development once | 1371 rows {'train': 960, 'validation': 204, 'test': 205, 'unused': 2} |
| PASS | seed123_S2 file hash == summary | f069e2f9509ee84b |
| PASS | seed123_S2 leakage manipulation holds | test LE-foto 0.0%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed123_S2 equalised train | {'diseased': 554, 'healthy': 406} |
| PASS | seed123_S2 pipeline loader | train=960 validation=204 test=205 holdout=212 |
| PASS | seed123_S3 covers development once | 1371 rows {'train': 960, 'unused': 32, 'test': 187, 'validation': 192} |
| PASS | seed123_S3 file hash == summary | d29b9ff9999c4af7 |
| PASS | seed123_S3 leakage manipulation holds | test LE-foto 0.0%, LE-karton 0.0%, LE-sesi 100.0% |
| PASS | seed123_S3 equalised train | {'diseased': 554, 'healthy': 406} |
| PASS | seed123_S3 pipeline loader | train=960 validation=192 test=187 holdout=212 |
| PASS | seed2026_S1 covers development once | 1371 rows {'validation': 206, 'train': 935, 'test': 205, 'unused': 25} |
| PASS | seed2026_S1 file hash == summary | cd0832a85fc2b6d4 |
| PASS | seed2026_S1 leakage manipulation holds | test LE-foto 84.88%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed2026_S1 equalised train | {'diseased': 529, 'healthy': 406} |
| PASS | seed2026_S1 pipeline loader | train=935 validation=206 test=205 holdout=212 |
| PASS | seed2026_S2 covers development once | 1371 rows {'validation': 209, 'train': 935, 'test': 201, 'unused': 26} |
| PASS | seed2026_S2 file hash == summary | 644b01ae8576026e |
| PASS | seed2026_S2 leakage manipulation holds | test LE-foto 0.0%, LE-karton 100.0%, LE-sesi 100.0% |
| PASS | seed2026_S2 equalised train | {'diseased': 529, 'healthy': 406} |
| PASS | seed2026_S2 pipeline loader | train=935 validation=209 test=201 holdout=212 |
| PASS | seed2026_S3 covers development once | 1371 rows {'train': 935, 'test': 231, 'validation': 181, 'unused': 24} |
| PASS | seed2026_S3 file hash == summary | 30792e4cc311dc49 |
| PASS | seed2026_S3 leakage manipulation holds | test LE-foto 0.0%, LE-karton 0.0%, LE-sesi 100.0% |
| PASS | seed2026_S3 equalised train | {'diseased': 529, 'healthy': 406} |
| PASS | seed2026_S3 pipeline loader | train=935 validation=181 test=231 holdout=212 |

## D. Environment

| Status | Cek | Detail |
|---|---|---|
| PASS | Python 3.13 | 3.13.17 (C:\Users\NuRichter\Documents\Thesis Akbar\.venv\Scripts\python.exe) |
| PASS | running inside project .venv | C:\Users\NuRichter\Documents\Thesis Akbar\.venv |
| PASS | package ImageHash | 4.3.2 (requires <5,>=4.3) |
| PASS | package Pillow | 12.3.0 (requires <13,>=11.3) |
| PASS | package PyYAML | 6.0.4 (requires <7,>=6) |
| PASS | package matplotlib | 3.11.2 (requires <4,>=3.10) |
| PASS | package numpy | 2.5.5 (requires <3,>=2.0) |
| PASS | package scipy | 1.18.1 (requires <2,>=1.13) |
| PASS | package python-docx | 1.2.0 (requires <2,>=1.2) |
| PASS | package tensorflow-cpu | 2.20.0 (requires <2.21,>=2.20) |
| PASS | pip check | No broken requirements found. |
| PASS | TensorFlow / Keras | TF 2.20.0, Keras 3.16.0 |
| WARN | compute devices | ['CPU:0'] - CPU only: TensorFlow >= 2.11 has no native Windows GPU; the RTX GPU needs WSL2 + CUDA (see README Environment) |

## E. Bobot ImageNet dan model

| Status | Cek | Detail |
|---|---|---|
| PASS | EfficientNetB0 weight file | C:\Users\NuRichter\.keras\models\efficientnetb0_notop.h5 (16,705,208 bytes) |
| INFO | EfficientNetB0 weight SHA-256 | 0683edcf6151811fb3ddd6f098ac48df644d74592c4919a5acdee1c37554add2 |
| PASS | EfficientNetB0 FE trainable params | 2,562 (Table 3.8: 2,562) |
| PASS | EfficientNetB0 total params | 4,052,133 (Table 3.8: 4,052,133) |
| PASS | EfficientNetB0 PFT start layer present | block6a_expand_conv |
| PASS | EfficientNetB0 ImageNet weights actually loaded | stem_conv /w/ mean 0.3139 vs random 0.0708 |
| PASS | EfficientNetB0 deterministic inference | max diff 0.00e+00 |
| PASS | EfficientNetB0 PFT trainable params | 3,132,446 (Table 3.8: 3,132,446) |
| PASS | EfficientNetB0 FFT trainable params | 3,968,094 (Table 3.8: 3,968,094) |
| PASS | EfficientNetB2 weight file | C:\Users\NuRichter\.keras\models\efficientnetb2_notop.h5 (31,790,344 bytes) |
| INFO | EfficientNetB2 weight SHA-256 | a87b533a256616bb897dc35a2e87130e6892d16e75576eba828b11e7f6288b14 |
| PASS | EfficientNetB2 FE trainable params | 2,818 (Table 3.8: 2,818) |
| PASS | EfficientNetB2 total params | 7,771,387 (Table 3.8: 7,771,387) |
| PASS | EfficientNetB2 PFT start layer present | block6a_expand_conv |
| PASS | EfficientNetB2 ImageNet weights actually loaded | stem_conv /w/ mean 0.3009 vs random 0.0702 |
| PASS | EfficientNetB2 deterministic inference | max diff 0.00e+00 |
| PASS | EfficientNetB2 PFT trainable params | 6,243,356 (Table 3.8: 6,243,356) |
| PASS | EfficientNetB2 FFT trainable params | 7,636,244 (Table 3.8: 7,636,244) |

## F. Dokumentasi

| Status | Cek | Detail |
|---|---|---|
| PASS | README reference proposal/Proposal Tesis - Kebocoran Data dan Strategi Transfer Learning EfficientNet.docx | exists |
| WARN | README reference docs/ANALISIS_MENDALAM.md | MISSING |
| PASS | README reference legacy/v1_2026-11-22 | exists |
| PASS | README reference data/raw/cp65skff89_v1.zip | exists |
| PASS | README reference data/extracted/Image Dataset of Oil Palm Leaf Diseases | exists |
| PASS | README reference data/manifest_final.csv | exists |
| PASS | README reference data/study_manifest.csv | exists |
| PASS | README reference data/audit/photo_merge_review.csv | exists |
| WARN | root PRD matches v2 design (54 runs, no MobileNetV2) | PRD_Tesis_EfficientNet.md is still v1.2 (12 runs, MobileNetV2, weighted CE) |
