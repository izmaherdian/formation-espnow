# formation-espnow

**Tiga drone terbang membentuk segitiga. Seberapa tahan bentuk itu kalau komunikasinya terganggu dan ada angin?**

Proyek ini menjawabnya lewat simulasi. Satu drone menjadi *leader*, dua lainnya menjadi *follower* yang menjaga
posisi berdasarkan data yang dikirim leader lewat [ESP-NOW](https://www.espressif.com/en/solutions/low-power-solutions/esp-now),
protokol nirkabel milik ESP32. Tujuh versi kontroler follower diuji pada gangguan yang sama persis, total 17.941 pengujian.

![Tujuh kontroler menghadapi latency, paket hilang, dan gust secara bersamaan](results/gifs/combined.gif)

*Tampak atas, semua gangguan sekaligus: latency 100 ms, paket hilang 30%, dan gust. Hitam: leader. Berwarna: follower.
Garis putus-putus: bentuk yang diinginkan. Angka: error terbesar saat itu, merah bila formasi lewat batas.*

> [!NOTE]
> Ini studi simulasi dan belum divalidasi dengan data terbang. Gain di sini jangan langsung dipasang di drone asli.

## Hasil singkat

1. **Kontroler perlu tahu kecepatan leader.** Dengan gain yang sama, error rata-rata turun dari 31,4 cm menjadi 3,2 cm.
   Isi paket tidak perlu diubah, karena kecepatan dihitung dari posisi yang diterima berurutan.
2. **ESP-NOW normal hampir tidak mengganggu** (error bertambah kurang dari 1 cm). Yang merusak adalah data yang sudah lama:
   latency ratusan ms, atau komunikasi putus beberapa detik.
3. **LQR paling konsisten** di semua kondisi. **P + kecepatan leader** hampir seteliti LQR dan paling mudah dipasang di ESP32.
4. **Komunikasi putus lama dan error GPS tidak bisa diatasi** oleh kontroler mana pun yang diuji.

Error posisi rata-rata (RMSE) di lintasan lurus, dalam cm. Makin kecil makin baik, tebal berarti terbaik:

| Kondisi | P (tesis) | P (ditala) | P + v leader | PID | LQR | APF | SMC |
|---|--:|--:|--:|--:|--:|--:|--:|
| ESP-NOW normal | 31,4 | 10,2 | 3,4 | 5,5 | 2,9 | 10,1 | **2,8** |
| Latency 500 ms | 44,1 | 23,1 | 14,5 | 15,6 | **14,1** | 23,1 | 14,4 |
| Paket hilang 60% | 32,9 | 11,9 | 4,4 | 6,3 | **3,9** | 11,9 | 4,0 |
| Komunikasi putus 3 detik | 40,1 | 28,5 | 26,2 | 26,7 | **25,8** | 28,5 | 36,4 |
| Angin konstan 8 m/s | 31,8 | 10,3 | **4,5** | 6,5 | 5,4 | 10,2 | 28,3 |
| Gust 2–4 m/s | 32,2 | 10,9 | 11,7 | **8,5** | 9,6 | 10,9 | 9,8 |
| Gabungan (latency, hilang, gust) | 35,2 | 14,0 | 13,0 | **9,4** | 11,0 | 14,0 | 11,2 |
| Error GPS 25 cm | 56,3 | 49,9 | 48,5 | 49,7 | 50,8 | 49,9 | **47,1** |

Pembahasan lengkap ada di slide: [`slides/main.pdf`](slides/main.pdf). Kesimpulannya di halaman 57–60.

## Mengapa follower tertinggal?

Leader terus bergerak, jadi tujuan follower juga terus bergeser. Ada dua sebab follower tertinggal, dan obatnya berbeda:

![Pembagian error: 35 cm karena kontroler, 15 cm karena ESP-NOW](docs/dua_sebab.png)

| | Sebab 1: kontroler | Sebab 2: ESP-NOW |
|---|---|---|
| Yang terjadi | follower baru melaju setelah tertinggal | follower mengejar posisi leader yang sudah lewat |
| Besarnya | kecepatan leader ÷ gain | kecepatan leader × umur data |
| Contoh di gambar | 30 cm/s ÷ 0,85 = 35 cm | 30 cm/s × 0,5 s = 15 cm |
| Cara mengurangi | kontroler memakai kecepatan leader | prediksi posisi leader saat ini |

Seperti mengikuti mobil: kalau baru menginjak gas setelah tertinggal, selalu ada jarak. Kalau tahu laju mobil di depan,
kita tinggal menyamakannya.

## Animasi

Semua animasi diputar 2x lebih cepat. Ulangan yang ditampilkan adalah yang error-nya paling dekat median, bukan yang terbaik.

| Latency 500 ms | Komunikasi putus 3 detik |
|:-:|:-:|
| ![Latency 500 ms](results/gifs/latency.gif) | ![Komunikasi putus 3 detik](results/gifs/outage.gif) |
| Follower mengejar posisi lama (tanda ×). | Leader terus melaju tanpa kabar, lalu follower menyusul. |
| **Angin konstan 8 m/s** | **Leader berhenti mendadak** |
| ![Angin konstan 8 m/s](results/gifs/wind.gif) | ![Leader berhenti mendadak](results/gifs/sudden_stop.gif) |
| Semua yang ditala tertahan, kecuali SMC yang lambat pulih. | PID paling jauh melewati posisinya. |

<details>
<summary>Animasi lainnya: normal, paket hilang, gust, dan prediksi</summary>

**ESP-NOW normal, lintasan persegi**

![ESP-NOW normal, lintasan persegi](results/gifs/nominal_persegi.gif)

**Gust 2–4 m/s**

![Gust](results/gifs/gust.gif)

| ESP-NOW normal | Paket hilang 60% | Latency 500 ms, tanpa dan dengan prediksi |
|:-:|:-:|:-:|
| ![ESP-NOW normal](results/gifs/nominal_lurus.gif) | ![Paket hilang 60%](results/gifs/loss.gif) | ![Prediksi](results/gifs/prediksi.gif) |

</details>

## Kontroler yang dibandingkan

| Nama | Cara kerja | Memakai kecepatan leader |
|---|---|:-:|
| P (tesis) | kecepatan sebanding dengan error, gain 0,85 dari tesis acuan, tidak ditala | tidak |
| P (ditala) | sama, gainnya ditala | tidak |
| P + v leader | P ditambah taksiran kecepatan leader | ya |
| PID | P ditambah integral dan turunan error | tidak |
| LQR | gain dihitung dari model linear drone | ya |
| APF | ditarik ke posisi formasi, ditolak oleh drone yang terlalu dekat | tidak |
| SMC | *sliding mode*, dorongan koreksinya dibatasi | ya |

Supaya adil, hanya bagian ini yang berbeda. Drone, kontrol dalam, lintasan leader, batas kecepatan, dan gangguan acaknya sama
untuk semua. Semua kontroler selain P (tesis) ditala dengan prosedur dan jumlah percobaan yang sama, pada gangguan acak yang
berbeda dari yang dipakai untuk menguji.

## Cara kerja simulasi

<img src="docs/formasi.png" alt="Formasi segitiga sama sisi 1 meter" width="300">

```mermaid
flowchart LR
    A[Lintasan] --> B[Drone leader]
    B -->|posisi, 50 Hz| C[Kanal ESP-NOW<br/>latency, paket hilang, putus]
    C -->|paket terakhir| D[Kontroler follower<br/>yang dibandingkan]
    D -->|perintah kecepatan| E[Drone follower<br/>dinamika nonlinear 6-DoF]
    E -->|posisi sendiri| D
    W[Angin] --> B
    W --> E
    B --> F[Penilaian]
    E --> F
```

- Leader melaju 0,3 m/s di lintasan lurus 8 m, persegi 4 m, atau berhenti mendadak.
- Formasi berada dalam batas bila sisi 1 m ± 50 cm, sudut ± 10°, dan jarak antar-drone minimal 50 cm.
- Error dihitung dari posisi sebenarnya, bukan posisi GPS.
- Sumber atau alasan tiap angka ditulis di sampingnya, di folder [`config/`](config).

## Mencoba sendiri

Perlu Python 3 dan, untuk slide, LaTeX dengan `latexmk`.

```bash
git clone https://github.com/izmaherdian/formation-espnow.git
cd formation-espnow
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# coba cepat (1-2 menit): semua kontroler pada ESP-NOW normal, lintasan lurus
# hasilnya hanya dicetak di terminal, berkas di results/ tidak berubah
python3 scripts/run_all.py --only nominal --trajectory straight --seeds 2
```

<details>
<summary>Menjalankan ulang semuanya dari awal</summary>

```bash
python3 scripts/show_plan.py      # daftar pengujian
python3 scripts/check_plant.py    # respons kecepatan, pengaruh integral
python3 scripts/tune.py           # menala semua kontroler (sekitar 15 menit)
python3 scripts/run_all.py        # semua pengujian (sekitar 6 menit)
python3 scripts/ablation.py       # pengaruh menambahkan kecepatan leader
python3 scripts/sensitivity.py    # pengaruh waktu tunda respons drone
python3 scripts/retune_delay.py   # penalaan ulang untuk drone yang lebih lambat (sekitar 10 menit)
python3 scripts/smc_limit.py      # dua hasil penalaan SMC dibandingkan
python3 scripts/data_age.py       # umur data leader dan pembagian error
python3 scripts/make_gifs.py      # animasi dan potongan gambar untuk slide
python3 scripts/export_slides.py  # angka dan grafik slide
python3 scripts/verify.py         # semua pemeriksaan dan kompilasi slide
```

Bila isi `config/` atau `formation/` diubah, `verify.py` menandai hasil lama sebagai kedaluwarsa.

</details>

## Isi folder

| Folder | Isi |
|---|---|
| [`formation/`](formation) | simulasi: dinamika drone, angin, kanal ESP-NOW, kontroler, penilaian |
| [`config/`](config) | parameter drone, gain kontroler, dan skenario gangguan |
| [`scripts/`](scripts) | menala, menguji, membuat animasi dan slide, memeriksa hasil |
| [`results/`](results) | hasil: `summary.csv` (rata-rata), `runs.csv` (tiap pengujian), animasi |
| [`slides/`](slides) | slide presentasi berbahasa Indonesia |
| [`tests/`](tests) | tes otomatis, termasuk perbandingan dengan kode dinamika aslinya |
| [`vendor/jksu/`](vendor/jksu) | kode dinamika drone asli, tidak diubah |

## Keterbatasan

- Massa drone di simulasi 1,2 kg, sedangkan drone di tesis acuan 276 g dan responsnya lebih lambat.
- Aliran udara antar-drone dan rintangan tidak dimodelkan.
- Beberapa nilai masih asumsi, misalnya isi paket hanya posisi dan paket hilang berkelompok rata-rata 5 paket.
- Gain ditala untuk kondisi normal dan gabungan. Kondisi yang jauh lebih berat, seperti komunikasi putus lama, tidak ikut ditala.

## Acuan

- S. Argiliana, *Pengembangan sistem kontrol formasi pemimpin–pengikut dan penjejakan jalur drone jamak berbasis komunikasi
  desentralisasi*, tesis magister, Institut Teknologi Bandung, 2025. Sumber bentuk formasi, gain P awal, dan latency.
- I. A. Herdian, E. Ekawati, F. Mukhlish, P. Prabaswara, *Decentralized formation control system design for swarm quadcopters
  using an improved artificial potential field and event-based reconfiguration control*, Journal of King Saud University –
  Engineering Sciences 38(5), 2026. [doi:10.1007/s44444-026-00111-4](https://doi.org/10.1007/s44444-026-00111-4).
  Sumber dinamika drone, kodenya dari [multi-agent-sim](https://github.com/izmaherdian/multi-agent-sim) (MIT).

Acuan lain ada di [`slides/references.bib`](slides/references.bib).
