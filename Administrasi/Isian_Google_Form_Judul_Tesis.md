# Isian Google Form: Info Detail Terkait Judul

Sumber isi: `Form_Pengajuan_Judul_Tesis_dan_Mini_Proposal_MTI.pdf` (17 Des 2026).

---

## 1. Rumpun/topik minat penelitian *

System Cerdas

---

## 2. Alternatif Judul 1 (prioritas utama) *

Pengaruh Kebocoran Data dan Strategi Transfer Learning terhadap Kinerja EfficientNet pada Klasifikasi Citra Daun Sawit

---

## 3. Masalah dan kesenjangan riset Alternatif 1

Studi klasifikasi citra daun sawit melaporkan akurasi 97% hingga 100%, tetapi umumnya membagi citra secara acak tanpa audit kebocoran. Audit awal pada set data publik Rahmanto et al. (2025) menemukan bahwa 1.583 citra berasal dari 526 foto asal. Pembagian acak per citra menaruh 84,9% hingga 85,9% citra uji bersama potongan saudaranya di data latih. Kelas Sehat dan Sakit juga dipotret pada tanggal berbeda, dan probe warna sederhana sudah mencapai F1 makro 0,9811 pada holdout H.

Kesenjangan riset:
1. Besar bias optimistis akibat potongan saudara dan karton bersama belum pernah diukur pada citra daun sawit.
2. Belum diketahui apakah urutan strategi transfer learning FE, PFT, dan FFT tetap sama setelah kebocoran dihapus.
3. Akurasi tinggi pada daun sawit belum diuji terhadap baseline jalan pintas berupa fitur warna dan metadata berkas.

---

## 4. Tujuan/pertanyaan riset serta metode atau data awal Alternatif 1 *

Pertanyaan riset:
- RM1. Seberapa besar bias optimistis (selisih F1 makro uji internal dan holdout H) pada skenario pembagian per citra (S1), per foto asal (S2), dan per komponen karton (S3)?
- RM2. Apakah strategi FE, PFT, dan FFT menghasilkan F1 makro yang berbeda pada holdout H?
- RM3. Apakah selisih bias optimistis antara S1 dan S3 berbeda menurut strategi transfer learning?
- RM4. Apakah EfficientNet melampaui baseline warna sederhana pada holdout H?

Metode: eksperimen faktorial 3 × 3 × 2, yaitu skenario pembagian (S1, S2, S3), strategi transfer learning (FE, PFT, FFT), dan backbone (EfficientNet-B0, EfficientNet-B2). Setiap konfigurasi diulang dengan tiga seed sehingga terdapat 54 model. Evaluasi memakai F1 makro, recall Sakit, log loss, skor Brier, dan bootstrap berkelompok per foto asal. Hipotesis diuji dengan uji Wilcoxon, uji Friedman, dan interval kepercayaan bootstrap. Grad-CAM dan baseline warna memeriksa kemungkinan jalan pintas.

Data awal: Image Dataset of Oil Palm Leaf Diseases versi 1 (Rahmanto et al., 2025; DOI 10.17632/cp65skff89.1; lisensi CC BY 4.0), berisi 1.583 citra daun sawit Sehat dan Sakit dari Tanah Laut, Kalimantan Selatan. Data sudah diunduh dan diaudit. Holdout H (212 citra dari dua karton) dan sembilan berkas split sudah dibekukan dengan sidik SHA-256.

---

## 5. Kebutuhan data, perangkat, akses mitra, atau perizinan/etika *

Field ini berupa pilihan dengan satu opsi saja ("Option 1"). Pilih opsi itu.

Jika field diubah menjadi isian teks, pakai:

Data: set data publik Image Dataset of Oil Palm Leaf Diseases versi 1 (CC BY 4.0), sudah tersedia dan diaudit. Perangkat: laptop lokal Intel Core Ultra 7 255HX, RAM 32 GB, Python 3.13, TensorFlow 2.20 (pelatihan pada CPU). Akses mitra: tidak diperlukan. Perizinan/etika: data berlisensi terbuka dan hanya memuat citra daun, sehingga tidak ada data pribadi dan tidak memerlukan izin etik.

---

## 6. Alternatif Judul 2 (cadangan)

Pengaruh Perlakuan Warna terhadap Pembelajaran Jalan Pintas EfficientNet pada Klasifikasi Citra Daun Sawit

---

## 7. Ringkasan masalah, tujuan, serta metode/data awal Alternatif 2

Masalah: kelas Sehat dan Sakit pada set data daun sawit publik dipotret pada tanggal berbeda, sehingga warna global citra dapat membawa kondisi sesi pemotretan, bukan hanya gejala penyakit. Probe regresi logistik dengan dua puluh fitur warna sudah mencapai F1 makro 0,9811 pada holdout H. Penelusuran awal belum menemukan studi daun sawit yang mengukur ketergantungan model pada warna.

Tujuan: mengukur ketergantungan EfficientNet pada warna dan menyusun protokol uji jalan pintas untuk citra tanaman.

Metode: melatih EfficientNet-B0 dan EfficientNet-B2 dengan empat perlakuan warna, yaitu RGB asli, normalisasi gray-world, augmentasi warna kuat, dan skala keabuan. Setiap model diuji pada holdout H asli dan tiga versi kontrafaktual. Analisis memakai F1 makro, penurunan kinerja kontrafaktual, dan skor pointing game Grad-CAM.

Data awal: set data yang sama dengan Judul 1 (1.583 citra; Rahmanto et al., 2025). Hasil audit, holdout H, dan split per komponen karton dari Judul 1 dipakai ulang.

---

## 8. Kebutuhan data, perangkat, akses mitra, atau perizinan/etika (Judul 2)

Data: set data publik yang sama dengan Judul 1 (CC BY 4.0), sudah tersedia. Data tambahan berupa anotasi kotak bercak pada citra Sakit di holdout H belum ada dan akan dibuat sendiri oleh penulis. Perangkat: laptop lokal yang sama (CPU, TensorFlow 2.20). Akses mitra: tidak diperlukan. Perizinan/etika: citra hanya memuat daun, sehingga tidak ada data pribadi.
