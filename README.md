# Klasifikasi Kerapian Sepatu

Aplikasi web berbasis Flask untuk mengklasifikasikan gambar sepatu menjadi **rapi** atau **berantakan** menggunakan model **CNN Transfer Learning (MobileNetV2)** dengan TensorFlow/Keras. Gambar input langsung diproses (resize `224×224` RGB) dan dievaluasi oleh model tanpa ekstraksi fitur manual.

## Fitur

- Klasifikasi citra langsung menggunakan **MobileNetV2** (`model/model_mobilenetv2_sepatu.keras`) dengan akurasi uji **93,75%**.
- **Mode Auto YOLO (Deteksi Manusia — Opsi B)**: Menggunakan **YOLOv8n** (`ultralytics`) untuk mendeteksi manusia; saat manusia terdeteksi, deteksi sepatu dijeda (*pause*); saat manusia pergi (~2,5 detik), sistem otomatis capture dan memeriksa kerapian sepatu. Jika berantakan, memutar notifikasi suara **"Perbaiki sepatunya" 3x** dan melakukan cek ulang berkala hingga dirapikan lalu kembali ke `STANDBY`.
- **Kamera HP via QR Code**: Scan QR langsung dari browser HP tanpa aplikasi tambahan (mendukung lokal `python app.py --https` maupun server universitas `https://`).
- Uji gambar melalui kamera live atau upload foto.
- Ambil foto langsung dari **ESP32-CAM ShoeSense** melalui backend Flask.
- Cari ESP32-CAM otomatis melalui UDP port `4210` atau periksa alamat hotspot (`192.168.4.1`) dan mDNS (`shoesense-cam.local`).
- LED ESP32 menyala (`on`) saat probabilitas berantakan mencapai ambang peringatan, dan mati (`off`) saat rapi.
- Kamera belakang menjadi pilihan awal; kamera depan dapat dipilih.
- Ambang peringatan dapat diatur dari 50% sampai 95% (default 70%).
- Peringatan visual, bunyi, dan getaran saat probabilitas berantakan mencapai ambang.
- Antarmuka responsif untuk desktop dan ponsel.

## Ringkasan Data & Model

Dataset di `dataset/raw_images/` berisi **207 gambar sepatu**:

| Kelas | Label | Jumlah Gambar |
| --- | :---: | ---: |
| `BERANTAKAN` | `0` | 110 |
| `RAPI` | `1` | 97 |
| **Total** | | **207** |

### Arsitektur & Pelatihan (`training/train_mobilenetv2.ipynb`)

- **Backbone:** `MobileNetV2` (*pretrained* ImageNet, `include_top=False`)
- **Input:** Gambar RGB `224 × 224` dengan layer `Rescaling(1/127.5, offset=-1.0)` dan *Data Augmentation* (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) tertanam di dalam model.
- **Classifier Head:** `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(1, activation="sigmoid")`.
- **Pembagian Data:** Stratified split **70% Train / 15% Validation / 15% Test** (`SEED = 42`) dengan `class_weight` seimbang.
- **Training 2 Tahap:**
  1. *Feature Extraction* (`lr = 1e-3`, base model dibekukan).
  2. *Fine-Tuning* (`lr = 1e-5`, 30 layer teratas dibuka selain `BatchNormalization`).
- **Hasil Evaluasi Test Set:** Test Accuracy **93,75%** (`test_loss = 0.1829`).

## Struktur Proyek

```text
.
├── dataset/
│   └── raw_images/
│       ├── BERANTAKAN/
│       └── RAPI/
├── model/
│   ├── model_mobilenetv2_sepatu.keras
│   └── model_mobilenetv2_meta.json
├── templates/
│   └── index.html
├── training/
│   └── train_mobilenetv2.ipynb
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

## Instalasi dan Menjalankan

Pastikan Python (disarankan Python 3.10+) sudah terpasang. Buka PowerShell atau terminal di folder `klasifikasi-kerapian-sepatu`, lalu jalankan:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Setelah server berjalan, buka alamat berikut pada browser laptop:

```text
http://127.0.0.1:5000
```

## Melatih Ulang Model (Opsional)

Jika ingin melatih ulang atau melakukan *fine-tuning* dengan foto tambahan (misalnya foto langsung dari kamera ESP32-CAM):

1. Tambahkan foto ke folder `dataset/raw_images/BERANTAKAN/` atau `dataset/raw_images/RAPI/` (bisa dalam subfolder baru seperti `batch_esp32/`).
2. Jalankan seluruh sel pada `training/train_mobilenetv2.ipynb` (di lokal atau Google Colab).
3. Model terbaik dan metadata akan otomatis diperbarui di `model/model_mobilenetv2_sepatu.keras` dan `model/model_mobilenetv2_meta.json`.

## Menggunakan ESP32-CAM ShoeSense

1. Jalankan aplikasi Flask di laptop dengan `python app.py`.
2. Nyalakan ESP32-CAM yang sudah di-flash firmware universal (jangan mengubah/flash ulang kode di ESP32). Hotspot bawaannya bernama `ShoeSense-CAM`, kata sandi `shoesense`, dan alamat tetap `http://192.168.4.1`.
3. Hubungkan laptop ke hotspot tersebut (atau gunakan Wi-Fi kelas 2.4 GHz jika ESP32 sudah dihubungkan ke Wi-Fi yang sama).
4. Buka `http://127.0.0.1:5000`, lalu di bagian **ESP32-CAM** klik **Cari Otomatis** (mencoba UDP port `4210`, `http://192.168.4.1`, dan `http://shoesense-cam.local`).
5. Jika perlu, isi alamat perangkat secara manual (misalnya `http://192.168.4.1`).
6. Klik **Ambil Foto & Prediksi dari ESP32**. Flask mengambil JPEG dari `/capture`, menjalankan inferensi MobileNetV2 di laptop, menampilkan foto serta probabilitas, lalu mengirim `/led?state=on` atau `/led?state=off`.

Jika laptop tidak dapat menjangkau perangkat, pastikan laptop dan ESP32 berada di jaringan yang sama, alamat URL benar, dan Windows Firewall mengizinkan Python pada jaringan privat.

## Akses dari Ponsel

1. Hubungkan laptop dan ponsel ke jaringan Wi-Fi yang sama.
2. Cari alamat IP laptop dengan perintah `ipconfig` di PowerShell.
3. Buka `http://<IP-LAPTOP>:5000` dari browser ponsel, misalnya `http://192.168.1.10:5000`.
4. Jika Windows Firewall meminta izin, izinkan akses pada jaringan privat.

Upload foto dapat digunakan melalui jaringan lokal. Akses kamera live di browser ponsel biasanya memerlukan **HTTPS** atau konteks aman; alamat HTTP dengan IP lokal dapat membuat browser menolak izin kamera.

## Catatan

- `app.py` memuat model `.keras` dan membaca `img_size` serta `class_names` dari `model/model_mobilenetv2_meta.json`.
- Server bawaan Flask ditujukan untuk penggunaan lokal, bukan deployment produksi.
- Berkas referensi ESP32 berada di `bahan praktek psd/` dan `Source Code ESP32/` hanya sebagai referensi, tidak untuk di-flash ulang.
