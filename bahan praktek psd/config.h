#pragma once

// ============================================================================
// ShoeSense — Konfigurasi Universal ESP32-S3 CAM (Flash 1x untuk Semua Kelompok)
//
// Arsitektur Pull Mode:
//   ESP32-S3 bertindak sebagai Camera Server universal.
//   Setiap kelompok TIDAK perlu mengedit atau mengupload ulang kode ini —
//   cukup hubungkan laptop ke Wi-Fi dan klik "Cari Otomatis" di Web UI ShoeSense!
// ============================================================================

// 1. Pilih SALAH SATU model kamera/board (uncomment yang sesuai):
#define CAMERA_MODEL_AI_THINKER      // ESP32-CAM AI-Thinker (modul "ESP32-S" + OV2640/OV3660 + ESP32-CAM-MB)
// #define CAMERA_MODEL_ESP32S3_EYE  // Freenove ESP32-S3-WROOM CAM / ESP32-S3-EYE / ESP32-S3 N16R8 CAM
// #define CAMERA_MODEL_XIAO_ESP32S3 // Seeed Studio XIAO ESP32S3 Sense

// 2. Identitas Perangkat & Hostname mDNS
//    Jika kelas memakai lebih dari 1 unit ESP32 sekaligus, Anda bisa bedakan
//    akhiran nama perangkat, atau biarkan default (suffix MAC otomatis ditambahkan di SSID AP).
#define DEVICE_NAME_PREFIX     "ShoeSense-CAM"
#define MDNS_HOSTNAME          "shoesense-cam"     // Dapat diakses via http://shoesense-cam.local
#define HTTP_SERVER_PORT       80
#define UDP_DISCOVERY_PORT     4210                // Port auto-discovery dari tombol "Cari Otomatis" Web UI

// 3. Wi-Fi Hotspot Bawaan ESP32 (AP Mode — IP SELALU TETAP: 192.168.4.1)
//    Aktif secara default agar kelompok bisa langsung konek ke ESP32 tanpa tergantung Wi-Fi kampus.
#define AP_MODE_ENABLED        true
#define AP_APPEND_MAC_SUFFIX   false               // Ubah true jika ada >1 ESP32 agar SSID unik (mis. ShoeSense-CAM-A1B2)
#define AP_PASSWORD            "shoesense"         // Minimal 8 karakter (kosongkan "" untuk open Wi-Fi)

// 4. Wi-Fi Ruangan/Kelas atau Hotspot HP (STA Mode — wajib 2.4 GHz & ada internet untuk Push Mode)
//    Boleh dikosongkan dan diatur lewat browser di http://192.168.4.1/ (tersimpan permanen di NVS),
//    atau langsung diisi di sini agar otomatis konek begitu power dinyalakan.
#define DEFAULT_STA_SSID       ""
#define DEFAULT_STA_PASSWORD   ""

// 4b. Push Mode ke Server Web/Cloud (otomatis kirim foto ke server begitu Wi-Fi terhubung)
//     URL server & interval bisa diubah kapan saja lewat browser di http://192.168.4.1/
//     tanpa perlu upload ulang lewat Arduino IDE!
#define DEFAULT_PUSH_ENABLED       true
#define DEFAULT_PUSH_URL           "https://citra3b.proyeksainsdata.my.id/esp32/push"
#define DEFAULT_PUSH_INTERVAL_MS   1500            // Kirim foto setiap 1,5 detik (minimal 400 ms)
#define DEFAULT_PUSH_THRESHOLD_PCT 70              // Ambang peringatan berantakan (%)
#define PUSH_HTTP_TIMEOUT_MS       6000            // Timeout kirim ke server (ms)

// 5. Pengaturan Kamera
#define CAMERA_FLIP_VERTICAL   false               // Ubah true jika gambar terbalik atas-bawah
#define CAMERA_MIRROR_HORIZ    false               // Ubah true jika gambar terbalik kiri-kanan

// 6. Indikator Fisik Opsional (atur -1 jika tidak dipakai)
//    - Pada AI-Thinker ESP32-CAM ("ESP32-S"): GPIO 33 adalah LED merah bawaan di belakang board (active LOW).
//      (Jika memakai ESP32-S3 Freenove, ubah ke GPIO 2 dan active HIGH = true)
#define ALERT_LED_PIN          33
#define ALERT_LED_ACTIVE_HIGH  false
//    - Buzzer opsional saat laptop melaporkan kondisi "Berantakan" (-1 = nonaktif)
#define BUZZER_PIN             -1
