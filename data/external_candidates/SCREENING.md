# Screening dataset eksternal (9 Desember 2026)

Tujuan: mencari dataset citra daun kelapa sawit sehat dan sakit yang kompatibel untuk menambah data studi (target pengguna minimal 1.000 Sehat dan 1.000 Sakit).

Sumber yang ditelusuri: Mendeley Data (termasuk indeks lintas repositori), Zenodo, figshare, Hugging Face, Kaggle API, Roboflow Universe (diblokir untuk akses otomatis, unduhan butuh akun), serta jurnal data (Data in Brief, Scientific Data).

Kriteria kompatibel: spesies *Elaeis guineensis*, satuan citra daun atau anak daun, label dapat dipetakan ke Sehat dan Sakit, lisensi jelas, provenans terdokumentasi, bukan salinan dataset studi.

| Kandidat | Bukti | Keputusan |
|---|---|---|
| Mendeley cp65skff89 V1 | Dataset studi. Hanya versi 1 yang ada | Dipakai (data utama) |
| Kaggle herwisgultomskommkom/daun-kelapa-sawit | 1583 dari 1583 berkas identik path dan ukuran dengan cp65skff89 | Ditolak. Unggahan ulang. Bila digabung menjadi duplikat persis |
| Kaggle ramam1011/oil-palm-disease | 59 berkas identik dengan dataset kurma Al Madinah (husamalzain). Sampel 20 persen per kelas (323 berkas) secara visual adalah pelepah kurma. 16 berkas korup | Ditolak. Spesies salah |
| Kaggle kvitbio06kvitbio/oil-palm-leaves | 3410 berkas = 682 citra unik x 5 folder hara (B, K, Mg, N, P). Label kadar hara, bukan sehat atau sakit. Citra "normal" juga memuat lesi | Ditolak untuk digabung. Perlu pelabelan ulang ahli |
| Kaggle vivekgupta96/oil-palm | Berkas OPR_*.jpg sekitar 12 KB, bukan citra daun | Ditolak |
| Kaggle husamalzain, medokhaled, raghadfahad02, warcoder | Kurma (Arab Saudi dan lainnya) | Ditolak |
| Zenodo 7042459 | Hanya PDF artikel, tanpa citra | Ditolak |
| Mendeley s23jvbpnr3, nh7d23dgnw | Citra UAV tingkat pohon | Ditolak (bukan citra daun) |
| Roboflow (penyakit daun pada kelapa sawit, Daun Kelapa Sawit Original, dan lain-lain) | Tidak dapat diverifikasi otomatis. Butuh akun dan API key. Nama kelas (Fusarium Wilt, Rachis Blight) khas kurma | Belum diverifikasi |

Kesimpulan: tidak ada dataset publik lain yang memenuhi kriteria. Penambahan data berkualitas hanya mungkin melalui permintaan data kepada penulis studi (Hamdani dan Septiarini, Universitas Mulawarman; Ong dkk., UTHM) atau pengambilan citra lapangan sendiri.

Rincian: `screening_summary.json`, `*/sample_manifest.csv`, `*/contact_*.jpg`. Skrip: `scripts/screen_external_candidates.py`.
