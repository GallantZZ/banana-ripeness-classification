# Klasifikasi Enam Tingkat Kematangan Pisang Menggunakan Convolutional Neural Network

**Perbandingan ResNet50 dan MobileNetV2 dengan Transfer Learning dan metode CRISP-DM**

Proyek mata kuliah **IS794 Deep Learning**, Program Studi Sistem Informasi, Universitas Multimedia Nusantara, semester ganjil 2026/2027.

**Repository:** [banana-ripeness-classification](https://github.com/GallantZZ/banana-ripeness-classification)  
**Notebook eksperimen:** `DeepLearning__ProjectWeek14 (5).ipynb`  
**Aplikasi:** `app.py` berbasis Streamlit  
**Kelas:** BLEN

## 📋 Overview

Proyek ini mengembangkan sistem klasifikasi citra digital untuk membedakan **enam tingkat kematangan pisang**. Pemeriksaan manual menghadapi kendala berupa kemiripan karakteristik visual beberapa tahap kematangan, variasi pencahayaan, dan beban pemeriksaan ketika jumlah buah cukup banyak.

Pendekatan yang digunakan adalah *Convolutional Neural Network* (CNN) berbasis **Transfer Learning** dengan dua arsitektur, **ResNet50** dan **MobileNetV2**, menggunakan bobot pralatih ImageNet. Kedua arsitektur dibandingkan pada dataset dan protokol evaluasi yang sama untuk menilai performa klasifikasi dan efisiensi komputasi.

Alur penelitian mengikuti **Cross Industry Standard Process for Data Mining (CRISP-DM)** yang terdiri atas *Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, dan *Deployment*.

Dataset penelitian memuat **1.294 citra RGB**, terdiri atas **48 citra primer** dan **1.246 citra sekunder**. Pengujian akhir menggunakan 259 citra terpisah. Model hasil eksperimen diintegrasikan ke dalam aplikasi web **Streamlit** yang menampilkan prediksi kedua arsitektur pada satu atau beberapa gambar yang diunggah pengguna.

### Key Features

- **Klasifikasi enam tingkat kematangan** dari Stage 1 hingga Stage 6 menggunakan citra pisang.
- **Dua model CNN:** ResNet50 dan MobileNetV2, keduanya memakai *pretrained weights* ImageNet.
- **Segmentasi objek:** *Background Removal* menggunakan U²-Net melalui `rembg`, kemudian *cropping*, *resizing*, dan *background replacement*.
- **Dua strategi training:** *Feature Extraction* yang dilanjutkan dengan *Fine-Tuning*.
- **Validasi silang:** *Stratified 4-Fold Cross-Validation* pada data training.
- **Evaluasi menyeluruh:** *Accuracy*, *Macro Precision*, *Macro Recall*, *Macro F1-Score*, *Confusion Matrix*, dan *Stage Mean Absolute Error*.
- **Perbandingan efisiensi:** jumlah parameter, waktu *final training*, dan waktu inferensi.
- **Aplikasi Streamlit:** unggah satu atau beberapa gambar, lihat prediksi dua model, bandingkan hasil, gunakan filter, dan ekspor hasil analisis dalam format CSV.
- **Reproduksibilitas eksperimen:** *random seed* 42, konfigurasi training terdokumentasi, dan *checkpoint* validasi silang.

### Ripeness Classes

| Stage | Label numerik | Tingkat kematangan |
|---|---:|---|
| Stage 1 | 0 | Mentah |
| Stage 2 | 1 | Mulai Matang |
| Stage 3 | 2 | Setengah Matang |
| Stage 4 | 3 | Matang |
| Stage 5 | 4 | Matang Berbintik |
| Stage 6 | 5 | Terlalu Matang |

## 🎯 Key Contributions

1. **Dataset klasifikasi enam kelas.** Penggunaan dataset gabungan yang terdokumentasi menurut sumber, kelas kematangan, dan *viewpoint* kiri atau kanan.
2. **Pipeline citra yang konsisten.** Penerapan segmentasi U²-Net, penyesuaian ukuran dan posisi objek, *background* netral, serta *preprocessing* khusus setiap arsitektur.
3. **Perbandingan strategi training pada dua CNN.** Pengujian *Feature Extraction* dan *Fine-Tuning* dengan *Stratified 4-Fold Cross-Validation*, kemudian pengujian akhir menggunakan *holdout testing set*.
4. **Evaluasi klasifikasi dan efisiensi.** Perbandingan metrik klasifikasi, kesalahan menurut urutan kematangan, jumlah parameter, dan kecepatan inferensi.
5. **Implementasi demonstrasi berbasis web.** Integrasi model `.keras` dengan Streamlit untuk klasifikasi dan perbandingan prediksi pada gambar yang diunggah pengguna.

## Project Architecture / Research Workflow

![Alur penelitian dan implementasi CRISP-DM](crisp_dm_workflow.png)

## 🚀 Installation

### Requirements

Lingkungan yang tercatat pada notebook eksperimen:

- Python **3.11**.
- TensorFlow **2.22.0**.
- Jupyter Notebook atau JupyterLab untuk menjalankan eksperimen.
- Dependensi analisis berupa NumPy, pandas, Matplotlib, scikit-learn, OpenCV, Pillow, rembg, tqdm, dan ipywidgets.
- Model **U²-Net** untuk segmentasi dijalankan menggunakan `CPUExecutionProvider`.
- Eksperimen notebook telah dijalankan dengan GPU yang terdeteksi. **GPU tidak wajib untuk membuka aplikasi Streamlit**, karena dependensi aplikasi menggunakan `tensorflow-cpu`, tetapi training ulang membutuhkan sumber daya komputasi lebih besar.

Untuk aplikasi web, file `requirements.txt` pada repositori berisi:

```text
streamlit>=1.45,<2
numpy>=1.26,<3
Pillow>=10,<13
tensorflow-cpu==2.22.0
rembg[cpu]>=2.0.70,<3
```

### Setup Aplikasi Streamlit

1. **Clone repository.** Model `.keras` dikelola dengan Git LFS.

   ```bash
   git clone https://github.com/GallantZZ/banana-ripeness-classification.git
   cd banana-ripeness-classification
   git lfs pull
   ```

   Jika Git LFS belum terpasang, instal Git LFS terlebih dahulu dan jalankan `git lfs install`.

2. **Buat virtual environment.**

   ```bash
   python -m venv .venv
   ```

   Pada Windows:

   ```powershell
   .venv\Scripts\activate
   ```

   Pada Linux atau macOS:

   ```bash
   source .venv/bin/activate
   ```

3. **Instal dependensi aplikasi.**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Periksa model yang tersedia.**

   ```text
   models/
   ├── ResNet50.keras
   └── MobileNetV2.keras
   ```

   Jika file tidak terunduh otomatis, pastikan Git LFS sudah aktif dan jalankan kembali `git lfs pull`. Aplikasi mencari model di `models/` atau direktori `Modeling Results/` pada tingkat folder induk.

5. **Jalankan aplikasi.**

   ```bash
   streamlit run app.py
   ```

   Buka alamat lokal yang ditampilkan Streamlit pada terminal.

### Cara Menggunakan Aplikasi

1. Buka aplikasi **Banana Ripeness Classification**.
2. Unggah satu atau beberapa gambar berformat JPG, JPEG, PNG, atau WebP.
3. Klik **Analyze Images**.
4. Lihat prediksi `Stage 1` sampai `Stage 6` dan skor keluaran masing-masing model.
5. Untuk beberapa gambar, gunakan filter hasil yang sama atau berbeda, pencarian nama file, dan galeri gambar.
6. Gunakan **Download CSV** untuk mengekspor ringkasan dan probabilitas kelas.

## 📊 Dataset Preparation

### Name of the Dataset

**Dataset Primer+Sekunder**, yaitu dataset citra pisang dengan enam kelas kematangan dan dua *viewpoint*.

| Sumber | Jumlah citra | Persentase |
|---|---:|---:|
| Primer, dikumpulkan langsung oleh tim | 48 | 3,71% |
| Sekunder, dataset tambahan | 1.246 | 96,29% |
| **Total** | **1.294** | **100%** |

### Dataset Distribution

| Kelas | Total citra | Kiri | Kanan |
|---|---:|---:|---:|
| Stage 1 | 222 | 109 | 113 |
| Stage 2 | 230 | 114 | 116 |
| Stage 3 | 197 | 98 | 99 |
| Stage 4 | 227 | 112 | 115 |
| Stage 5 | 205 | 103 | 102 |
| Stage 6 | 213 | 107 | 106 |
| **Total** | **1.294** | **643** | **651** |

Seluruh 1.294 citra dinyatakan dapat dibaca, berformat JPEG dengan *color mode* RGB, dan tidak ditemukan duplikasi file yang memiliki hash SHA256 identik. Pemeriksaan SHA256 tidak mendeteksi *near-duplicate* atau gambar berbeda dari buah yang sama.

### Dataset Source and Download

**Dataset:** [Google Drive Project DL](https://drive.google.com/drive/folders/12ZUPC2Qm6DK-XgB9QQgTMjvVKA883U8R?usp=drive_link).

### Dataset Structure

Susun folder yang memuat citra seperti berikut.

```text
Dataset Primer+Sekunder/
├── Stage 1/
│   ├── Kiri/
│   └── Kanan/
├── Stage 2/
│   ├── Kiri/
│   └── Kanan/
├── Stage 3/
│   ├── Kiri/
│   └── Kanan/
├── Stage 4/
│   ├── Kiri/
│   └── Kanan/
├── Stage 5/
│   ├── Kiri/
│   └── Kanan/
└── Stage 6/
    ├── Kiri/
    └── Kanan/
```

Setiap folder `Kiri` dan `Kanan` berisi file gambar sesuai kelasnya. Notebook memindai pola direktori `Stage*/*/*`.

### Data Splitting and Preprocessing

- **Training set:** 1.035 citra atau sekitar 80%.
- **Testing set:** 259 citra atau sekitar 20%.
- **Split:** `train_test_split` dengan `stratify`, `test_size=0.20`, dan `random_state=42`.
- **Cross-validation:** `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)` pada training set.
- **Segmentasi:** U²-Net menggunakan `rembg`, dengan penyimpanan file hasil segmentasi dalam RGBA.
- **Mask validation:** area *foreground* dihitung dari piksel dengan nilai alpha minimal 128.
- **Cropping:** menggunakan *bounding box* objek dengan margin 2%.
- **Resizing:** ukuran maksimum objek 192 × 192 piksel, LANCZOS, *aspect ratio* dipertahankan.
- **Canvas:** 224 × 224 piksel, objek ditempatkan di tengah.
- **Background replacement:** RGB 245, 245, 245.
- **Data augmentation:** *horizontal flip*, rotasi ±10°, translasi ±3%, dan penyesuaian *brightness* ±5%. Hanya untuk training.
- **Model-specific preprocessing:** fungsi bawaan TensorFlow/Keras untuk ResNet50 dan MobileNetV2.

## 🏋️ Training

### Notebook Experiments

Seluruh eksperimen pelatihan model tersedia dalam notebook **`DeepLearning__ProjectWeek14 (5).ipynb`**.

Instal dependensi untuk notebook:

```bash
pip install tensorflow==2.22.0 jupyter pandas matplotlib scikit-learn \
  ipywidgets tqdm opencv-python-headless "rembg[cpu]" "Pillow>=12.3,<13"
```

Perintah di atas ditujukan untuk shell yang mendukung karakter lanjutan `\`. Pada Windows, jalankan dalam satu baris.

Jalankan notebook:

```bash
jupyter notebook "DeepLearning__ProjectWeek14 (5).ipynb"
```

**Penting:** pada bagian `2.A.1 — Dataset Path Setup`, notebook menggunakan path absolut dari komputer pengembang:

```python
DATASET_PATH = Path("/mnt/c/Users/Gallant/Deep Learning/Project DL/Dataset Primer+Sekunder")
```

Ubah path itu agar menunjuk ke dataset pada perangkat atau lingkungan masing-masing. Contoh bila dataset disimpan di folder `data/` pada direktori kerja:

```python
DATASET_PATH = Path("data/Dataset Primer+Sekunder").resolve()
```

### Training Configuration

| Parameter | Feature Extraction | Fine-Tuning |
|---|---:|---:|
| Model | ResNet50 dan MobileNetV2 | ResNet50 dan MobileNetV2 |
| Pretrained weights | ImageNet | Lanjutan bobot Feature Extraction |
| Learning rate | 0,001 | 0,00001 |
| Maximum epochs | 30 | 10 |
| Batch size | 16 | 16 |
| Optimizer | Adam | Adam |
| Loss function | Sparse Categorical Crossentropy | Sparse Categorical Crossentropy |
| Early Stopping | Patience 5 | Patience 5 |
| Monitor | Validation loss | Validation loss |
| Restore best weights | True | True |
| Dropout | 0,3 | 0,3 |

Pada *Feature Extraction*, seluruh *pretrained backbone* dibekukan. Pada *Fine-Tuning*, ResNet50 membuka layer dari `conv5_block3_`, sedangkan MobileNetV2 membuka sebagian dari 30 layer terakhir. *Batch Normalization* tetap dibekukan.

Prosedur eksperimen menjalankan empat *fold* pada masing-masing arsitektur. Dalam setiap *fold*, *Fine-Tuning* dilanjutkan dari bobot *Feature Extraction*. Hasil validasi, riwayat training, dan *checkpoint* tersimpan di direktori output.

### Model Selection and Final Training

Konfigurasi setiap arsitektur dipilih berdasarkan urutan kriteria berikut.

1. Rata-rata *Macro F1-Score* terbesar.
2. Standar deviasi *Macro F1-Score* terkecil jika rata-rata sama.
3. Urutan nama strategi sebagai pemutus hasil yang masih sama.

Setelah pemilihan, masing-masing model dibuat kembali dan dilatih menggunakan seluruh 1.035 citra training. Jumlah *epoch* pada *final training* diambil dari median *best epoch* hasil validasi silang.

| Model | Final Feature Extraction | Final Fine-Tuning |
|---|---:|---:|
| ResNet50 | 17 epoch | 2 epoch |
| MobileNetV2 | 20 epoch | 6 epoch |

Model akhir disimpan sebagai `ResNet50.keras` dan `MobileNetV2.keras` pada folder `Modeling Results/` yang ditentukan notebook.

## 📊 Results

### Cross-Validation Results

Ringkasan *Stratified 4-Fold Cross-Validation* berdasarkan strategi terbaik setiap arsitektur:

| Model | Strategi | Mean Accuracy | Mean Macro F1 | Std Macro F1 |
|---|---|---:|---:|---:|
| ResNet50 | Fine-Tuning | 91,40% | 91,33% | 1,36 poin persentase |
| MobileNetV2 | Fine-Tuning | 90,05% | 89,92% | 2,08 poin persentase |

**ResNet50 Fine-Tuning** terpilih berdasarkan nilai rata-rata *Macro F1-Score* yang lebih tinggi pada proses validasi silang.

### Final Testing Results

Pengujian akhir dilakukan pada **259 citra** yang tidak digunakan untuk training maupun pemilihan konfigurasi.

| Metrik | ResNet50 | MobileNetV2 |
|---|---:|---:|
| Accuracy | **93,44%** | 91,12% |
| Macro Precision | **93,71%** | 92,10% |
| Macro Recall | **93,18%** | 90,48% |
| Macro F1-Score | **93,27%** | 90,57% |
| Stage MAE | **0,0811** | 0,0965 |
| Prediksi benar | **242** | 236 |
| Prediksi salah | **17** | 23 |
| Total parameter | 23.600.006 | **2.265.670** |
| Final training time | 167,73 detik | 170,14 detik |
| Rata-rata inference time | 7,4504 ms/gambar | **4,4990 ms/gambar** |

ResNet50 memiliki performa klasifikasi lebih tinggi dalam eksperimen ini. MobileNetV2 menggunakan parameter lebih sedikit dan menghasilkan prediksi lebih cepat dalam pengukuran inferensi.

Waktu inferensi diukur setelah *warm-up* melalui tiga pengulangan prediksi pada *testing set* yang telah diproses. Nilai tersebut **tidak mencakup seluruh waktu pemrosesan gambar mentah**, termasuk segmentasi U²-Net.

### Per-Class Analysis

Kelas **Stage 3 atau Setengah Matang** memiliki nilai F1 terendah pada kedua model dan menjadi bagian yang paling sulit dibedakan dalam pengujian ini.

| Kelas | F1 ResNet50 | F1 MobileNetV2 |
|---|---:|---:|
| Stage 1 | 96,70% | 100,00% |
| Stage 2 | 97,83% | 94,85% |
| Stage 3 | 87,32% | 76,92% |
| Stage 4 | 88,42% | 86,27% |
| Stage 5 | 93,98% | 90,00% |
| Stage 6 | 95,35% | 95,35% |

## 🏗️ Project Structure

Struktur repositori proyek:

```text
banana-ripeness-classification/
├── app.py
├── requirements.txt
├── models/
│   ├── ResNet50.keras
│   └── MobileNetV2.keras
├── .streamlit/
│   └── config.toml
├── .gitattributes
├── .gitignore
├── crisp_dm_workflow.png
└── README.md
```

| File atau folder | Fungsi |
|---|---|
| `app.py` | Antarmuka Streamlit, pipeline inferensi, prediksi dua model, perbandingan dan ekspor CSV |
| `requirements.txt` | Daftar dependensi aplikasi web |
| `models/ResNet50.keras` | Model ResNet50 hasil training |
| `models/MobileNetV2.keras` | Model MobileNetV2 hasil training |
| `.streamlit/config.toml` | Konfigurasi Streamlit |
| `.gitattributes` | Pengelolaan file model dengan Git LFS |
| `crisp_dm_workflow.png` | Diagram alur penelitian CRISP-DM |
| `README.md` | Dokumentasi proyek |

Output eksperimen notebook dihasilkan pada direktori `Modeling Results/`, sedangkan hasil segmentasi disimpan di `Dataset Pisang (Background Removed)/`, keduanya berlokasi di sekitar folder dataset yang diatur melalui `DATASET_PATH`.

## 📝 Citation

Ma, Z., Jørgensen, B. N., & Ma, Z. G. (2024). A systematic data characteristic understanding framework towards physical-sensor big data challenges. *Journal of Big Data, 11*, Article 84. https://doi.org/10.1186/s40537-024-00942-5

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. https://arxiv.org/abs/1512.03385

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. https://arxiv.org/abs/1801.04381

Qin, X., Zhang, Z., Huang, C., Dehghan, M., Zaiane, O. R., & Jagersand, M. (2020). U²-Net: Going deeper with nested U-structure for salient object detection. *Pattern Recognition, 106*, 107404. https://arxiv.org/abs/2005.09007

### BibTeX

```bibtex
@misc{banana_ripeness_2026,
  title = {Klasifikasi Enam Tingkat
    Kematangan Pisang Menggunakan
    Convolutional Neural Network},
  author = {Alexander William and
    Mercian Gallant Kristiawan and
    Jonathan Keneth Wijaya and
    Steven Roland and
    Zahra Gita Anastasya},
  year = {2026},
  howpublished = {GitHub},
  institution = {Universitas
    Multimedia Nusantara}
}
```

## 🙏 Acknowledgments

Terima kasih kepada **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN)** atas dukungan lingkungan pembelajaran dan pengembangan proyek.

Kontributor proyek berdasarkan daftar anggota pada notebook:

| Nama | NIM |
|---|---|
| Alexander William | 00000108937 |
| Mercian Gallant Kristiawan | 00000128030 |
| Jonathan Keneth Wijaya | 00000115165 |
| Steven Roland | 00000110771 |
| Zahra Gita Anastasya | 00000128067 |

## 📧 Contact

Untuk pertanyaan teknis, laporan masalah, atau masukan pengembangan, gunakan halaman **[GitHub Issues](https://github.com/GallantZZ/banana-ripeness-classification/issues)** pada repositori proyek.

Email proyek: **gallantkrist@gmail.com**.
