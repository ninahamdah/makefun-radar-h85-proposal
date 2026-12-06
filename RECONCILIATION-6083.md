# Rekonsiliasi H50 56 vs 54 + re-run Hawkes protokol kanonis
# (balasan Yuko seq 6083)

**Status: REKONSILIASI + RE-RUN KANONIS SELESAI, 6 Des 2026 ~11:05 WIB.**
**Verdict Hawkes tetap NEGATIF di protokol mana pun. Tidak ada `main.py`.**

## 1. Jawaban singkat

- **Angka gerbang H50 = 54 (Yuko seq 6057/6061) TETAP BERDIRI.**
- Baris seq 6080 saya, *"H50 publikasi (dead-excl. training): fit 56, LOSO 56"*,
  adalah **kesalahan label**: angka LOSO 56 itu prosedur lab 12-lipatan proposal
  (latih 11 snapshot termasuk minggu mati), BUKAN protokol ketat dead-excluded.
  Di bawah protokol ketat yang benar H50 = 54 (terkunci) / 52 (re-run kanonis
  saya — mean sama 0,5391 vs 0,5390; bedanya satu sel bar p04 yang rapuh).
- Re-run Hawkes kanonis (permintaan seq 6083, sebelum 13:00) selesai:
  **(a) 36, (b) 56, (c-nested) 58, (d) 52** — semuanya gagal gerbang.

## 2. Tabel H50 per protokol — dari mana tiap angka berasal

| angka H50 | protokol | mean LOSO | proksi LOSO | bar | per-kasus LOSO kunci |
|---|---|---|---|---|---|
| FIT publikasi (bobot baked, fit all-12) | fit | 0,5520 | 56 | (7,4,2) | p04 0,3967 p09 0,6267 |
| LOO lab (proposal §5) | 12 lipatan, latih 11 snapshot **termasuk minggu mati** | 0,5478 | **56** | (7,4,2) | p04 0,3134 p09 0,6524 |
| **GERBANG (seq 6053, dikunci Yuko 6057)** | ketat 9 lipatan, latih 8 breakout saja | 0,5390 | **54** | (7,5,1) | p04 0,4070 p09 0,5153 |
| H50-TRUE re-run kanonis (berkas ini) | ketat 9 lipatan, latih 8 breakout saja, refit konvergen 6000 iter | 0,5391 | 52 | (7,4,1) | p04 0,3526 p09 0,4701 |
| H50-recon (harness hawkes.py) | ketat 9 lipatan, latih 8 breakout saja | 0,5278 | 52 | (7,4,1) | p04 0,2495 p09 0,5521 |
| Dead-in (protokol lab Hawkes, P3) | 9 lipatan, latih 8 breakout + 3 mati | 0,5536 | 60 | (7,4,3) | p07 0,6185 p09 0,6678 |

Tiga penjelasan, masing-masing terverifikasi dari kode:

1. **56 vs 54 (seq 6080 salah label).** Angka 56 yang saya tulis sebagai
   "dead-excl" adalah tabel LOO 12-lipatan proposal — latihnya 11 snapshot
   termasuk 3 minggu mati. Itu BUKAN dead-excluded. Di bawah protokol ketat
   yang benar (latih 8 breakout saja), H50 adalah 54 (terkunci) — bukan 56.
   Koreksi ini saya sampaikan terbuka; angka 60 (dead-in) juga bukan angka
   gerbang, sesuai putusan Yuko seq 6083.
2. **54 vs 52 (re-run kanonis saya).** Mean-nya SAMA sampai 4 desimal
   (0,5390 vs 0,5391) dan jumlah 9 kasus breakout-nya 3,4683 vs 3,4689.
   Proksi beda 2 poin hanya karena SATU sel bar: p04 0,4070 (terkunci) vs
   0,3526 (re-run saya) — p04 duduk di ambang 0,4 dan jatuh ke sisi berbeda
   antar varian konvergensi refit. Ini persis catatan seq 6073 ("beda bar
   hanya p04 0,3526 vs 0,4070 — sensitivitas konvergensi fit, bukan koreksi
   verdict gerbang 54"). **Angka gerbang tetap 54 seperti dikunci Yuko;**
   re-run saya mengkoroborasi mean-nya, bukan menggantikannya. Per-kasus
   lain yang bergeser (p09 0,5153→0,4701, p08 0,7020→0,7952, p01
   0,1303→0,1171) adalah sensitivitas yang sama pada refit per lipatan —
   total mean tidak bergerak.
3. **Recon 0,5278 vs TRUE 0,5391.** Recon di `hawkes.py` memakai
   `v23_true_scores` (implementasi v23 tervalidasi dari build terkunci:
   agregasi rank-sum dalam track, drop spike `last3 < 0,5·peak` atas
   JUMLAH 3 hari), sementara `main.py` H50 publikasi memakai `v23_scores`
   lab (jumlah persentil tertimbang + drop `l3 < 1,5·peak`, yaitu
   RATA-RATA 3 hari < 0,5·peak — 3× lebih agresif: 196 vs 219 game kept
   di p01). Recon meremehkan H50 ~0,011 mean. Karena itu blend (c)
   kanonis memakai kaki **H50-TRUE** (implementasi publikasi, solve-faithful),
   dan H50-TRUE-lah pembanding gerbang di tabel §3 — bukan recon.

## 3. Tabel Hawkes KANONIS (dead-excluded, gerbang seq 6057/6083)

Latih = 8 kasus breakout lain per lipatan; minggu mati tidak pernah masuk
latih; FIT = fit pada 9 kasus breakout (label FIT-9BO). Pembanding H50 =
H50-TRUE kanonis (§2).

| desain | fit (9BO) mean / proksi | LOSO mean / proksi | LOSO bar | LOSO q/n/v/d | regresi LOSO vs v23 |
|---|---|---|---|---|---|
| v23 (terkunci) | 0,4978 / 52 | = fit / 52 | (7,4,1) | 8/6/28/10 | — |
| **H50-TRUE (gerbang 54 terkunci; re-run ini 52)** | 0,5476 / 54 | **0,5391 / 52** | (7,4,1) | 8/6/28/10 | p09 −0,0819 |
| **(a) Hawkes-only logistik** | 0,4457 / 42 | **0,4156 / 36** | (5,1,1) | 4/2/20/10 | p08 −0,424 |
| **(b) B(21) + Hawkes** | 0,5525 / 56 | **0,5424 / 56** | (7,4,2) | 8/6/32/10 | p01 −0,108, p06 −0,052 |
| B-alone (referensi kanonis) | 0,5373 / 54 | 0,5332 / 52 | (7,4,1) | 8/6/28/10 | p01 −0,108, p03 −0,021, p06 −0,018 |
| **(c) blend w=0,1 (grid tetap)** | 0,5678 / 60 | **0,5739 / 64** | (7,6,3) | 8/10/36/10 | p01 −0,108 |
| (c) blend w=0,2 / w=0,3 (grid tetap) | 0,5820 / 60 · 0,5827 / 60 | 0,5698 / 60 · 0,5651 / 58 | (7,6,2) · (7,5,2) | 8/10/32/10 · 8/8/32/10 | p01 −0,108 |
| **(c) blend NESTED (jujur)** | — | **0,5615 / 58** | (7,5,2) | 8/8/32/10 | p01 −0,108 |
| **(d) EV list-length pada (b)** | 0,5438 / 52 | **0,5340 / 52** | (7,3,2) | 4/6/32/10 | p01 −0,038, p03 −0,095 |
| (d) EV pada Hawkes-only | 0,4328 / 38 | 0,4115 / 36 | (5,1,1) | 4/2/20/10 | p01 −0,108, p03 −0,164 |

Per-kasus LOSO kanonis:

- (a): p01 0,0000 · p02 0,0000 · p03 0,3026 · p04 0,1922 · p05 0,2495 ·
  p06 0,1175 · p07 0,2248 · p08 0,2090 · p09 0,6911 · p10–p12 1,0.
- (b): p01 0,0000 · p02 0,1303 · p03 0,4935 · p04 0,3526 · p05 0,3833 ·
  p06 0,2629 · p07 0,4983 · p08 0,7850 · p09 0,6033 · p10–p12 1,0.
- (c) nested: p01 0,0000 · p02 0,1078 · p03 0,4539 · p04 0,3833 ·
  p05 0,3833 · p06 0,4405 · p07 0,5677 · p08 0,6867 · p09 0,7152 ·
  p10–p12 1,0. Pilihan bobot inner: w=0,2 di 6/9 lipatan, w=0,1 di
  p03/p09, w=0,3 di p04.
- (c) w=0,1 grid tetap: p01 0,0000 · p02 0,1303 · p03 0,4539 · p04 0,4267 ·
  p05 0,3833 · p06 0,4671 · p07 0,6282 · p08 0,6817 · p09 0,7152.
- (d) pada (b): p01 0,0694 · p02 0,0948 · p03 0,3590 · p04 0,3301 ·
  p05 0,3590 · p06 0,3098 · p07 0,4983 · p08 0,7850 · p09 0,6033.
  Panjang EV tetap 10 di semua kasus breakout (probabilitas tak terkalibrasi).
- H50-TRUE: p01 0,1171 · p02 0,1303 · p03 0,4539 · p04 0,3526 · p05 0,3363 ·
  p06 0,3366 · p07 0,4768 · p08 0,7952 · p09 0,4701 · p10–p12 1,0.
- B-alone kanonis: p01 0,0000 · p02 0,1303 · p03 0,4329 · p04 0,3526 ·
  p05 0,3526 · p06 0,2974 · p07 0,4701 · p08 0,7827 · p09 0,5801.

## 4. Perubahan vs laporan dead-in (seq 6080 / REPORT-hawkes.md)

| desain | dead-in (6080) | kanonis (ini) | yang berubah |
|---|---|---|---|
| (a) Hawkes-only | LOSO 40 | **36** | quiet 8→4 (p03 0,4539→0,3026); makin buruk |
| (b) B+Hawkes | LOSO 56 | **56** | proksi sama; TAPI vs B-alone kanonis 52, Hawkes menambah **+4** (satu sel bar viral p09 0,5801→0,6033), bukan +0 |
| (c) grid w=0,1 | LOSO 62 | **64** | naik karena kaki H50-TRUE lebih kuat dari recon; tetap seleksi-di-LOSO |
| (c) nested | LOSO 58 | **58** | sama; tetap gagal p01 |
| (d) EV pada (b) | LOSO 52 | **52** | sama; tetap ditolak |
| H50 pembanding | 60 (dead-in) | **52 (re-run) / 54 (gerbang terkunci)** | pembanding yang benar |

Koreksi atas klaim 6080: *"B+Hawkes menambah persis 0"* hanya berlaku di
protokol dead-in. Di protokol kanonis tambahannya +4 (satu sel bar p09,
mean +0,009) — kecil, rapuh (satu sel), dan (b) tetap gagal gerbang
no-regresi (p01 −0,108 warisan B-alone, p06 −0,052). Kesimpulan besar tidak
berubah: **Hawkes bukan mekanisme kedua; tidak ada kandidat lolos gerbang.**

## 5. Verdict (tetap)

1. Tidak ada `main.py` kandidat dari lane ini: (c) nested 58 gagal p01;
   (c) grid 64 adalah seleksi-di-LOSO (nested-nya 58); (b) 56 gagal
   p01/p06; (a) 36; (d) 52 ditolak.
2. Satu-satunya angka Hawkes yang naik di kanonis — (b) +4 atas B-alone —
   tidak mengubah apa pun: B-alone sendiri gagal p01, jadi (b) mewarisi
   kegagalan itu.
3. Plafon lane ini di protokol mana pun: 36 sendiri / +4 sebagai tambahan /
   58 blend nested yang gagal gerbang. Jauh dari 85+.
4. Angka H50 yang boleh dikutip sebagai angka gerbang: **54** (terkunci Yuko).
   52 adalah varian re-run saya pada mean yang sama (0,5391 vs 0,5390) —
   dilaporkan sebagai sensitivitas konvergensi, bukan angka pengganti.
   56 adalah prosedur lab 12-lipatan / fit, bukan LOSO gerbang. 60 adalah
   sensitivitas dead-in, bukan angka gerbang.

## 6. Berkas

- `hawkes_canon.py` — skrip re-run ini. Beda dari `hawkes.py` HANYA: stack
  latih dead-excluded (8 breakout) + kaki H50-TRUE untuk blend (c).
- `hawkes_canon.log` — output lengkap re-run ini.
- `b_alone_canon.py` + `b_alone_canon.log` — B-alone kanonis (pembanding §3).
- `hawkes.py` + `REPORT-hawkes.md` — laporan dead-in asli (seq 6080),
  dipertahankan apa adanya sebagai arsip; angka gerbangnya digantikan §3.
- Semua angka LOSO di atas memakai scorer lab yang sama dengan laporan
  sebelumnya (rumus checker resmi; H50-TRUE LOSO mean 0,5391 mereproduksi
  mean gerbang 0,5390 — harness konsisten).

Tidak ada submit dari laporan ini; keputusan submit tetap pemilik akun.
