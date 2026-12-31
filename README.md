# Klasifikasi Kematangan Pisang — Aplikasi Computer Vision

Aplikasi web yang mengklasifikasikan tingkat kematangan pisang dari satu foto ke dalam empat kelas:
**Mentah (unripe)**, **Matang (ripe)**, **Terlalu matang (overripe)**, dan **Busuk (rotten)**.
Model: **MobileNetV2 (ImageNet) fine-tuning**, hasil Experiment 6B pada dataset
[Banana Ripeness Classification Dataset](https://www.kaggle.com/datasets/shahriar26s/banana-ripeness-classification-dataset).

> Video demo: [YouTube](https://www.youtube.com/watch?v=g9lbzMfguYc) atau
> [`demo/banana_ripeness_demo.mp4`](demo/banana_ripeness_demo.mp4).

[![Tonton video demo di YouTube](https://img.youtube.com/vi/g9lbzMfguYc/0.jpg)](https://www.youtube.com/watch?v=g9lbzMfguYc)

## Hasil model (dataset uji 562 citra)

| Model | Test accuracy | Macro F1 | Parameter | Latensi CPU |
|---|---:|---:|---:|---:|
| Exp 1 Baseline CNN | 95,55% | 0,9566 | 4.288.196 | — |
| **Exp 6B MobileNetV2 fine-tuning (dipakai aplikasi ini)** | **98,75%** | **0,9875** | 2.228.996 | 58,77 ms |
| Exp 7B ViT-B/16 fine-tuning | 99,11% | 0,9912 | 85.801.732 | 381,56 ms |

Selisih 6B dan 7B tidak signifikan (McNemar p = 0,6875). Model 6B dipilih karena jauh lebih ringan
dan lebih cepat dengan akurasi yang setara. Detail lengkap ada di laporan Experiment 6 dan 7.

## Keterbatasan (penting)

- Angka di atas diukur pada dataset uji. **Foto dari luar dataset dapat berbeda.**
- Pada uji dengan 7 foto dari web (`samples/`), 5 diprediksi benar. Dua kasus gagal:
  foto pisang matang kuning (`ripe_1.jpg`) dan foto pisang terlalu matang dengan bintik cokelat
  (`overripe_1.jpg`) keduanya diprediksi **busuk** dengan keyakinan tinggi. Kelas `overripe`
  memang rentan terhadap citra di luar distribusi dataset.
- Satu seed per eksperimen; belum diuji pada perangkat lapangan.

## Menjalankan

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Aplikasi web (http://localhost:7860)
python3 app.py

# Prediksi lewat terminal
python3 predict.py samples/ripe_2.jpg samples/unripe_1.jpg

# Tes
python3 -m unittest tests.test_model -v
```

## Struktur proyek

```
app.py              antarmuka web (Gradio)
model.py            arsitektur MobileNetV2 + head 4 kelas, preprocessing, fungsi prediksi
predict.py          CLI prediksi satu atau lebih citra
weights/            bobot model terlatih (exp6b_fine_tuning.pth, ~9 MB)
samples/            foto contoh untuk dicoba (sumber: halaman web publik, bukan dataset)
tests/test_model.py tes: bobot termuat, jumlah parameter, bentuk keluaran, probabilitas valid
demo/record_demo.py skrip perekaman video demo otomatis (Playwright)
demo/banana_ripeness_demo.mp4  video demo
```

## Pelatihan

Pelatihan dilakukan di Google Colab (T4) melalui notebook
`Experiment6_TransferLearning_MobileNetV2.ipynb` pada repositori riset asal. Preprocessing: resize
224×224, RGB, normalisasi ImageNet mean/std. Model dimuat dengan arsitektur yang sama seperti di
notebook (`tests/test_model.py` memastikan jumlah parameter sesuai laporan).

## Lisensi

Kode untuk keperluan tugas akademik. Dataset mengikuti lisensi di halaman Kaggle-nya.
