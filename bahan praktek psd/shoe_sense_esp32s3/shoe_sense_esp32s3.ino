/*
 * ShoeSense — Firmware Universal ESP32-S3 CAM (Pull Mode / Multi-Kelompok)
 *
 * Cukup di-flash SEKALI ke ESP32-S3 CAM. Setiap kelompok di kelas TIDAK perlu
 * upload ulang firmware — cukup atur di laptop / Web UI ShoeSense!
 *
 * Cara menemukan ESP32 (walaupun IP berubah di hari praktek):
 *   1. Hotspot bawaan ESP32 ("ShoeSense-CAM", pass: "shoesense") -> IP SELALU 192.168.4.1
 *   2. Tombol "Cari Otomatis" di Web UI ShoeSense (UDP Broadcast Discovery port 4210)
 *   3. mDNS Hostname: http://shoesense-cam.local (jika memakai Wi-Fi ruangan yang sama)
 *   4. Halaman pengaturan Wi-Fi di http://192.168.4.1/ (ganti Wi-Fi kelas via browser, tersimpan di NVS)
 *
 * Endpoint HTTP pada ESP32 (port 80):
 *   GET  /            -> Halaman info perangkat, preview kamera, & form ganti Wi-Fi kelas
 *   GET  /status      -> JSON status kamera, IP STA, IP AP, RSSI, hostname
 *   GET  /capture     -> Ambil 1 foto JPEG terbaru (image/jpeg)
 *   GET  /led         -> Kontrol LED/Buzzer (?state=messy|clean|on|off)
 *   POST /wifi        -> Simpan kredensial Wi-Fi kelas ke NVS & langsung hubungkan
 *   POST /wifi/clear  -> Hapus Wi-Fi kelas tersimpan (kembali murni ke Hotspot AP)
 *
 * Tanpa dependensi library pihak ketiga (cukup paket board esp32 resmi Espressif).
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <WiFiUdp.h>
#include <Preferences.h>
#include "esp_camera.h"

#include "config.h"
#include "camera_pins.h"

// ---------------------------------------------------------------------------
// State global
// ---------------------------------------------------------------------------

static WebServer g_server(HTTP_SERVER_PORT);
static WiFiUDP g_udp;
static Preferences g_prefs;

static bool g_cameraReady = false;
static bool g_alertLedOn = false;
static String g_deviceId;
static String g_apSsid;
static String g_staSsid;
static String g_staPass;
static String g_mdnsHost;
static bool g_pushEnabled = DEFAULT_PUSH_ENABLED;
static String g_pushUrl;
static unsigned long g_pushIntervalMs = DEFAULT_PUSH_INTERVAL_MS;
static unsigned long g_captureCount = 0;
static unsigned long g_pushCount = 0;
static int g_lastPushHttpCode = 0;
static String g_lastPushStatus = "Belum mengirim";
static unsigned long g_lastPushMs = 0;
static unsigned long g_lastStaRetryMs = 0;

// ---------------------------------------------------------------------------
// Helper LED & Buzzer
// ---------------------------------------------------------------------------

void setAlertLed(bool on) {
  g_alertLedOn = on;
#if ALERT_LED_PIN >= 0
  digitalWrite(ALERT_LED_PIN, (on == ALERT_LED_ACTIVE_HIGH) ? HIGH : LOW);
#endif
}

void beepBuzzer(uint8_t times, uint16_t durationMs) {
#if BUZZER_PIN >= 0
  for (uint8_t i = 0; i < times; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delay(durationMs);
    digitalWrite(BUZZER_PIN, LOW);
    if (i + 1 < times) delay(90);
  }
#else
  (void)times;
  (void)durationMs;
#endif
}

String escapeJson(const String& raw) {
  String out;
  out.reserve(raw.length() + 8);
  for (size_t i = 0; i < raw.length(); i++) {
    char c = raw[i];
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (c >= 0x20) {
      out += c;
    }
  }
  return out;
}

String getPrimaryIp() {
  if (WiFi.status() == WL_CONNECTED) {
    return WiFi.localIP().toString();
  }
  return WiFi.softAPIP().toString();
}

String buildStatusJson() {
  bool staOk = (WiFi.status() == WL_CONNECTED);
  String staIp = staOk ? WiFi.localIP().toString() : "";
  String apIp = AP_MODE_ENABLED ? WiFi.softAPIP().toString() : "";
  String activeIp = staOk ? staIp : apIp;

  String json = "{";
  json += "\"service\":\"shoesense-esp32\",";
  json += "\"device_id\":\"" + escapeJson(g_deviceId) + "\",";
  json += "\"board\":\"" + escapeJson(BOARD_NAME) + "\",";
  json += "\"camera_ready\":" + String(g_cameraReady ? "true" : "false") + ",";
  json += "\"ip\":\"" + activeIp + "\",";
  json += "\"sta_ip\":\"" + staIp + "\",";
  json += "\"ap_ip\":\"" + apIp + "\",";
  json += "\"ap_ssid\":\"" + escapeJson(g_apSsid) + "\",";
  json += "\"wifi_connected\":" + String(staOk ? "true" : "false") + ",";
  json += "\"ssid\":\"" + escapeJson(staOk ? WiFi.SSID() : g_staSsid) + "\",";
  json += "\"rssi\":" + String(staOk ? WiFi.RSSI() : 0) + ",";
  json += "\"hostname\":\"" + escapeJson(g_mdnsHost + ".local") + "\",";
  json += "\"port\":" + String(HTTP_SERVER_PORT) + ",";
  json += "\"alert_led\":" + String(g_alertLedOn ? "true" : "false") + ",";
  json += "\"capture_count\":" + String(g_captureCount) + ",";
  json += "\"push_enabled\":" + String(g_pushEnabled ? "true" : "false") + ",";
  json += "\"push_url\":\"" + escapeJson(g_pushUrl) + "\",";
  json += "\"push_interval_ms\":" + String(g_pushIntervalMs) + ",";
  json += "\"push_count\":" + String(g_pushCount) + ",";
  json += "\"last_push_code\":" + String(g_lastPushHttpCode) + ",";
  json += "\"psram_free_kb\":" + String(ESP.getFreePsram() / 1024) + ",";
  json += "\"heap_free_kb\":" + String(ESP.getFreeHeap() / 1024);
  json += "}";
  return json;
}

void sendCorsHeaders() {
  g_server.sendHeader("Access-Control-Allow-Origin", "*");
  g_server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  g_server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

// ---------------------------------------------------------------------------
// Inisialisasi Kamera
// ---------------------------------------------------------------------------

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;       // 640x480 — ideal untuk Model 2.0 & cepat dikirim
    config.jpeg_quality = 12;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_LATEST;
    Serial.println("[CAM] PSRAM terdeteksi -> mode VGA (640x480), 2 frame buffer.");
  } else {
    config.frame_size   = FRAMESIZE_QVGA;      // 320x240 fallback jika PSRAM tidak aktif
    config.jpeg_quality = 14;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
    Serial.println("[CAM] PSRAM tidak terdeteksi -> fallback QVGA (320x240). Aktifkan OPI PSRAM di IDE!");
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] Gagal inisialisasi kamera! Error: 0x%x\n", err);
    return false;
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor != nullptr) {
    if (sensor->id.PID == OV3660_PID) {
      Serial.println("[CAM] Sensor terdeteksi: OV3660 (auto-tuning orientasi & warna).");
      // OV3660 bawaannya terbalik secara vertikal & warnanya terlalu pekat di ESP32-CAM
      sensor->set_vflip(sensor, CAMERA_FLIP_VERTICAL ? 0 : 1);
      sensor->set_hmirror(sensor, CAMERA_MIRROR_HORIZ ? 1 : 0);
      sensor->set_brightness(sensor, 1);
      sensor->set_saturation(sensor, -2);
    } else {
      Serial.printf("[CAM] Sensor terdeteksi (PID: 0x%x).\n", sensor->id.PID);
      sensor->set_vflip(sensor, CAMERA_FLIP_VERTICAL ? 1 : 0);
      sensor->set_hmirror(sensor, CAMERA_MIRROR_HORIZ ? 1 : 0);
    }
  }

  // Buang 1 frame awal agar auto-exposure & white-balance stabil
  camera_fb_t* warmup = esp_camera_fb_get();
  if (warmup) {
    esp_camera_fb_return(warmup);
  }

  Serial.println("[CAM] Kamera siap digunakan.");
  return true;
}

// ---------------------------------------------------------------------------
// Pengaturan Wi-Fi (AP + STA + NVS Preferences)
// ---------------------------------------------------------------------------

void loadSavedWiFi() {
  g_prefs.begin("shoesense", true);
  g_staSsid = g_prefs.getString("ssid", DEFAULT_STA_SSID);
  g_staPass = g_prefs.getString("pass", DEFAULT_STA_PASSWORD);
  g_pushEnabled = g_prefs.getBool("push_on", DEFAULT_PUSH_ENABLED);
  g_pushUrl = g_prefs.getString("push_url", DEFAULT_PUSH_URL);
  g_pushIntervalMs = g_prefs.getULong("push_ms", DEFAULT_PUSH_INTERVAL_MS);
  g_prefs.end();
  if (g_pushIntervalMs < 400) g_pushIntervalMs = 400;
}

void saveWiFi(const String& ssid, const String& pass) {
  g_staSsid = ssid;
  g_staPass = pass;
  g_prefs.begin("shoesense", false);
  g_prefs.putString("ssid", g_staSsid);
  g_prefs.putString("pass", g_staPass);
  g_prefs.end();
}

void savePushConfig(bool enabled, const String& url, unsigned long intervalMs) {
  g_pushEnabled = enabled;
  g_pushUrl = url;
  g_pushUrl.trim();
  g_pushIntervalMs = (intervalMs < 400) ? 400 : intervalMs;
  g_prefs.begin("shoesense", false);
  g_prefs.putBool("push_on", g_pushEnabled);
  g_prefs.putString("push_url", g_pushUrl);
  g_prefs.putULong("push_ms", g_pushIntervalMs);
  g_prefs.end();
}

void clearSavedWiFi() {
  g_staSsid = "";
  g_staPass = "";
  g_prefs.begin("shoesense", false);
  g_prefs.remove("ssid");
  g_prefs.remove("pass");
  g_prefs.end();
}

void startMdns() {
  MDNS.end();
  if (MDNS.begin(g_mdnsHost.c_str())) {
    MDNS.addService("http", "tcp", HTTP_SERVER_PORT);
    MDNS.addServiceTxt("http", "tcp", "service", "shoesense-esp32");
    MDNS.addServiceTxt("http", "tcp", "device_id", g_deviceId.c_str());
    Serial.printf("[mDNS] Aktif -> http://%s.local\n", g_mdnsHost.c_str());
  }
}

void connectStaIfConfigured(uint32_t timeoutMs = 10000) {
  if (g_staSsid.length() == 0) {
    Serial.println("[WiFi] Belum ada Wi-Fi kelas tersimpan -> beroperasi penuh pada Hotspot AP.");
    return;
  }

  Serial.printf("[WiFi] Menghubungkan ke Wi-Fi kelas '%s' ", g_staSsid.c_str());
  WiFi.begin(g_staSsid.c_str(), g_staPass.c_str());

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start) < timeoutMs) {
    delay(350);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi] Terhubung ke Wi-Fi kelas! IP: %s | RSSI: %d dBm\n",
                  WiFi.localIP().toString().c_str(), WiFi.RSSI());
    startMdns();
  } else {
    Serial.println("[WiFi] Gagal konek ke Wi-Fi kelas. Tenang, Hotspot AP tetap aktif di 192.168.4.1!");
  }
}

void setupNetwork() {
  WiFi.setSleep(false);

#if AP_MODE_ENABLED
  WiFi.mode(WIFI_AP_STA);
  if (strlen(AP_PASSWORD) >= 8) {
    WiFi.softAP(g_apSsid.c_str(), AP_PASSWORD);
  } else {
    WiFi.softAP(g_apSsid.c_str());
  }
  delay(200);
  Serial.printf("[AP]   Hotspot aktif! SSID: %s | Pass: %s | IP Tetap: %s\n",
                g_apSsid.c_str(),
                strlen(AP_PASSWORD) >= 8 ? AP_PASSWORD : "(tanpa password)",
                WiFi.softAPIP().toString().c_str());
#else
  WiFi.mode(WIFI_STA);
#endif

  loadSavedWiFi();
  connectStaIfConfigured(10000);
  startMdns();

  g_udp.begin(UDP_DISCOVERY_PORT);
  Serial.printf("[UDP]  Auto-Discovery aktif di port %d\n", UDP_DISCOVERY_PORT);
}

// ---------------------------------------------------------------------------
// HTTP Handlers (Port 80)
// ---------------------------------------------------------------------------

void handleRoot() {
  bool staOk = (WiFi.status() == WL_CONNECTED);
  String html = "<!doctype html><html lang='id'><head><meta charset='utf-8'>";
  html += "<meta name='viewport' content='width=device-width,initial-scale=1'>";
  html += "<title>ShoeSense ESP32-S3 CAM</title>";
  html += "<style>body{font-family:system-ui,sans-serif;max-width:520px;margin:24px auto;padding:0 16px;color:#0f172a;background:#f8fafc}";
  html += ".card{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:18px;margin-bottom:14px}";
  html += "h1{font-size:1.2rem;margin:0 0 8px}p,li{font-size:.9rem;color:#475569;line-height:1.5}";
  html += "img{width:100%;border-radius:10px;background:#0f172a;margin-top:8px}";
  html += "input,button{width:100%;box-sizing:border-box;padding:10px 12px;margin-top:8px;border-radius:9px;font-size:.92rem}";
  html += "input{border:1px solid #cbd5e1}button{border:0;background:#4f46e5;color:#fff;font-weight:700;cursor:pointer}";
  html += ".btn-alt{background:#e2e8f0;color:#334155}code{background:#eef2ff;padding:2px 6px;border-radius:6px;color:#3730a3}</style></head><body>";

  html += "<div class='card'><h1>ShoeSense — ESP32-S3 CAM Universal</h1>";
  html += "<p>Perangkat: <strong>" + g_deviceId + "</strong> (" + String(BOARD_NAME) + ")</p>";
  html += "<ul>";
  html += "<li>IP Hotspot (Tetap): <code>http://" + WiFi.softAPIP().toString() + "</code></li>";
  html += "<li>IP Wi-Fi Kelas: <code>" + (staOk ? ("http://" + WiFi.localIP().toString()) : String("Belum terhubung")) + "</code></li>";
  html += "<li>Hostname mDNS: <code>http://" + g_mdnsHost + ".local</code></li>";
  html += "<li>Kamera: <strong>" + String(g_cameraReady ? "Siap" : "Gagal Init") + "</strong></li>";
  html += "</ul>";
  html += "<p>Masukkan salah satu alamat di atas pada tab <strong>ESP32-CAM</strong> di Web UI ShoeSense laptop Anda (atau klik <strong>Cari Otomatis</strong>).</p>";
  html += "<img src='/capture?t=" + String(millis()) + "' alt='Preview kamera ESP32'>";
  html += "</div>";

  html += "<div class='card'><h1>Atur Wi-Fi Kelas (Opsional, Tanpa Flash Ulang)</h1>";
  html += "<p>Isi jika ingin ESP32 terhubung ke Wi-Fi ruangan (2.4 GHz) agar semua laptop di Wi-Fi yang sama bisa mengaksesnya.</p>";
  html += "<form method='POST' action='/wifi'>";
  html += "<input name='ssid' placeholder='Nama Wi-Fi (2.4 GHz)' value='" + g_staSsid + "' required>";
  html += "<input name='pass' type='password' placeholder='Password Wi-Fi' value='" + g_staPass + "'>";
  html += "<button type='submit'>Simpan & Hubungkan Wi-Fi</button></form>";
  html += "<form method='POST' action='/wifi/clear'><button class='btn-alt' type='submit'>Hapus Wi-Fi Kelas (Pakai Hotspot Saja)</button></form>";
  html += "</div>";

  html += "<div class='card'><h1>Push Mode — Kirim Otomatis ke Server Web</h1>";
  html += "<p>Saat Wi-Fi terhubung ke internet, ESP32 otomatis mengirim foto ke URL server di bawah ini (bisa diganti kapan saja tanpa upload ulang).</p>";
  html += "<ul>";
  html += "<li>Status Push: <strong>" + String(g_pushEnabled ? "AKTIF" : "NONAKTIF") + "</strong> (" + g_lastPushStatus + ")</li>";
  html += "<li>Total Terkirim: <strong>" + String(g_pushCount) + "</strong> frame</li>";
  html += "</ul>";
  html += "<form method='POST' action='/push'>";
  html += "<input name='url' placeholder='https://citra3b.proyeksainsdata.my.id/esp32/push' value='" + g_pushUrl + "'>";
  html += "<input name='interval' type='number' min='400' max='60000' step='100' placeholder='Interval kirim (ms), misal 1500' value='" + String(g_pushIntervalMs) + "'>";
  html += "<label style='display:flex;align-items:center;gap:8px;margin-top:10px;font-size:.9rem;color:#334155'>";
  html += "<input name='enabled' type='checkbox' value='1' style='width:auto;margin:0'" + String(g_pushEnabled ? " checked" : "") + "> Aktifkan Push Mode Otomatis</label>";
  html += "<button type='submit'>Simpan Pengaturan Server</button></form>";
  html += "</div></body></html>";

  g_server.send(200, "text/html", html);
}

void handleStatus() {
  sendCorsHeaders();
  g_server.sendHeader("Cache-Control", "no-store");
  g_server.send(200, "application/json", buildStatusJson());
}

void handleCapture() {
  sendCorsHeaders();
  if (!g_cameraReady) {
    g_server.send(503, "application/json", "{\"error\":\"Kamera belum siap\"}");
    return;
  }

  // Ambil 1 frame JPEG terbaru (CAMERA_GRAB_LATEST memastikan frame segar)
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    g_server.send(500, "application/json", "{\"error\":\"Gagal menangkap frame JPEG\"}");
    return;
  }

  g_captureCount++;
  Serial.printf("[CAM] /capture #%lu -> %ux%u px | %u bytes\n",
                g_captureCount, fb->width, fb->height, fb->len);

  g_server.sendHeader("Cache-Control", "no-store, no-cache, must-revalidate");
  g_server.sendHeader("X-Device-Id", g_deviceId);
  g_server.setContentLength(fb->len);
  g_server.send(200, "image/jpeg", "");

  WiFiClient client = g_server.client();
  size_t sent = 0;
  while (sent < fb->len && client.connected()) {
    size_t chunk = fb->len - sent;
    if (chunk > 4096) chunk = 4096;
    size_t written = client.write(fb->buf + sent, chunk);
    if (written == 0) {
      delay(2);
      if (!client.connected()) break;
    } else {
      sent += written;
    }
  }

  esp_camera_fb_return(fb);
}

void handleLed() {
  sendCorsHeaders();
  String state = g_server.hasArg("state") ? g_server.arg("state") : "";
  state.toLowerCase();

  if (state == "on" || state == "1" || state == "true" || state == "messy" || state == "berantakan") {
    setAlertLed(true);
    if (state == "messy" || state == "berantakan") {
      beepBuzzer(2, 110);
    }
  } else if (state == "off" || state == "0" || state == "false" || state == "clean" || state == "rapi" || state == "tidak_berantakan") {
    setAlertLed(false);
  }

  g_server.send(200, "application/json",
                String("{\"status\":\"ok\",\"alert_led\":") + (g_alertLedOn ? "true" : "false") + "}");
}

void handleWifiSave() {
  String ssid = g_server.hasArg("ssid") ? g_server.arg("ssid") : "";
  String pass = g_server.hasArg("pass") ? g_server.arg("pass") : "";
  ssid.trim();

  if (ssid.length() == 0) {
    g_server.send(400, "text/plain", "SSID tidak boleh kosong.");
    return;
  }

  saveWiFi(ssid, pass);
  g_server.send(200, "text/html",
                "<!doctype html><html><meta charset='utf-8'><meta http-equiv='refresh' content='5;url=/'>"
                "<body style='font-family:sans-serif;padding:24px'><h2>Menghubungkan ke Wi-Fi...</h2>"
                "<p>SSID <strong>" + ssid + "</strong> tersimpan. Tunggu beberapa detik, halaman akan memuat ulang.</p></body></html>");
  delay(200);
  WiFi.disconnect(false);
  connectStaIfConfigured(10000);
}

void handleWifiClear() {
  clearSavedWiFi();
  WiFi.disconnect(false);
  g_server.sendHeader("Location", "/");
  g_server.send(302, "text/plain", "Wi-Fi dihapus.");
}

void handlePushSave() {
  String url = g_server.hasArg("url") ? g_server.arg("url") : "";
  url.trim();
  bool enabled = g_server.hasArg("enabled");
  unsigned long intervalMs = g_pushIntervalMs;
  if (g_server.hasArg("interval")) {
    long parsed = g_server.arg("interval").toInt();
    if (parsed >= 400 && parsed <= 60000) {
      intervalMs = static_cast<unsigned long>(parsed);
    }
  }
  if (url.length() == 0) {
    enabled = false;
  }
  savePushConfig(enabled, url, intervalMs);
  g_lastPushMs = 0;
  g_lastPushStatus = enabled ? "Siap mengirim ke server baru" : "Dinonaktifkan";
  g_server.sendHeader("Location", "/");
  g_server.send(302, "text/plain", "Pengaturan Push Mode disimpan.");
}

// ---------------------------------------------------------------------------
// Push Mode: Kirim frame JPEG otomatis ke server cloud/kampus (HTTP/HTTPS)
// ---------------------------------------------------------------------------

void pushFrameToServer() {
  if (!g_pushEnabled || !g_cameraReady) return;
  if (g_pushUrl.length() < 10) return;
  if (WiFi.status() != WL_CONNECTED) return;

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    g_lastPushStatus = "Gagal ambil foto kamera";
    return;
  }

  bool isHttps = g_pushUrl.startsWith("https://") || g_pushUrl.startsWith("HTTPS://");
  HTTPClient http;
  WiFiClient plainClient;
  WiFiClientSecure secureClient;
  bool began = false;

  if (isHttps) {
    secureClient.setInsecure();  // Izinkan HTTPS tanpa perlu menanam sertifikat CA
    began = http.begin(secureClient, g_pushUrl);
  } else {
    began = http.begin(plainClient, g_pushUrl);
  }

  if (!began) {
    esp_camera_fb_return(fb);
    g_lastPushHttpCode = -1;
    g_lastPushStatus = "URL server tidak valid";
    return;
  }

  http.setTimeout(PUSH_HTTP_TIMEOUT_MS);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Id", g_deviceId);
  http.addHeader("X-Threshold", String(DEFAULT_PUSH_THRESHOLD_PCT));

  int httpCode = http.POST(fb->buf, fb->len);
  size_t byteLen = fb->len;
  esp_camera_fb_return(fb);

  g_lastPushHttpCode = httpCode;
  if (httpCode >= 200 && httpCode < 300) {
    String body = http.getString();
    g_pushCount++;
    g_captureCount++;

    bool wasLedOn = g_alertLedOn;
    bool ledOn = (body.indexOf("\"led_state\":\"on\"") >= 0)
                 || (body.indexOf("\"led_state\": \"on\"") >= 0)
                 || (body.indexOf("\"warning\":true") >= 0)
                 || (body.indexOf("\"warning\": true") >= 0);
    setAlertLed(ledOn);
    if (ledOn && !wasLedOn) {
      beepBuzzer(2, 110);
    }

    g_lastPushStatus = String("OK (HTTP ") + httpCode + ") • LED " + (ledOn ? "ON" : "OFF");
    Serial.printf("[PUSH] #%lu (%u bytes) -> HTTP %d | LED=%s\n",
                  g_pushCount, (unsigned)byteLen, httpCode, ledOn ? "ON" : "OFF");
  } else {
    g_lastPushStatus = String("Gagal (HTTP ") + httpCode + ")";
    Serial.printf("[PUSH] Gagal kirim ke %s -> HTTP %d (%s)\n",
                  g_pushUrl.c_str(), httpCode, http.errorToString(httpCode).c_str());
  }

  http.end();
}

void handleOptions() {
  sendCorsHeaders();
  g_server.send(204);
}

void setupHttpServer() {
  g_server.on("/", HTTP_GET, handleRoot);
  g_server.on("/status", HTTP_GET, handleStatus);
  g_server.on("/capture", HTTP_GET, handleCapture);
  g_server.on("/led", HTTP_GET, handleLed);
  g_server.on("/led", HTTP_POST, handleLed);
  g_server.on("/wifi", HTTP_POST, handleWifiSave);
  g_server.on("/wifi/clear", HTTP_POST, handleWifiClear);
  g_server.on("/push", HTTP_POST, handlePushSave);
  g_server.onNotFound([]() {
    if (g_server.method() == HTTP_OPTIONS) {
      handleOptions();
    } else {
      g_server.send(404, "application/json", "{\"error\":\"Endpoint tidak ditemukan\"}");
    }
  });
  g_server.begin();
  Serial.printf("[HTTP] Camera Server aktif di port %d\n", HTTP_SERVER_PORT);
}

// ---------------------------------------------------------------------------
// UDP Auto-Discovery Listener (Port 4210)
// ---------------------------------------------------------------------------

void handleUdpDiscovery() {
  int packetSize = g_udp.parsePacket();
  if (packetSize <= 0) return;

  char buf[64];
  int len = g_udp.read(buf, sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = '\0';

  String msg(buf);
  msg.trim();
  if (msg == "SHOESENSE_DISCOVER") {
    String reply = buildStatusJson();
    g_udp.beginPacket(g_udp.remoteIP(), g_udp.remotePort());
    g_udp.print(reply);
    g_udp.endPacket();
    Serial.printf("[UDP] Discovery dibalas ke %s:%u\n",
                  g_udp.remoteIP().toString().c_str(), g_udp.remotePort());
  }
}

// ---------------------------------------------------------------------------
// Serial Monitor Helper ('s' = status, 'w SSID PASS' = set Wi-Fi, 'r' = reset Wi-Fi)
// ---------------------------------------------------------------------------

void printStatusSerial() {
  bool staOk = (WiFi.status() == WL_CONNECTED);
  Serial.println("==================================================");
  Serial.println("   ShoeSense — ESP32-S3 CAM Universal Server      ");
  Serial.println("==================================================");
  Serial.printf("Device ID   : %s\n", g_deviceId.c_str());
  Serial.printf("Board       : %s\n", BOARD_NAME);
  Serial.printf("Kamera      : %s\n", g_cameraReady ? "Siap" : "Gagal Init");
  Serial.printf("Hotspot AP  : %s (Pass: %s) -> http://%s\n",
                g_apSsid.c_str(),
                strlen(AP_PASSWORD) >= 8 ? AP_PASSWORD : "(open)",
                WiFi.softAPIP().toString().c_str());
  if (staOk) {
    Serial.printf("Wi-Fi Kelas : %s (%d dBm) -> http://%s\n",
                  WiFi.SSID().c_str(), WiFi.RSSI(), WiFi.localIP().toString().c_str());
  } else {
    Serial.println("Wi-Fi Kelas : Belum terhubung (gunakan Hotspot AP atau atur di http://192.168.4.1/)");
  }
  Serial.printf("Hostname    : http://%s.local\n", g_mdnsHost.c_str());
  Serial.printf("Push Mode   : %s | URL: %s | Interval: %lu ms\n",
                g_pushEnabled ? "AKTIF" : "NONAKTIF",
                g_pushUrl.length() > 0 ? g_pushUrl.c_str() : "(kosong)",
                g_pushIntervalMs);
  Serial.printf("PSRAM Free  : %u KB | Heap Free: %u KB\n",
                ESP.getFreePsram() / 1024, ESP.getFreeHeap() / 1024);
  Serial.println("Perintah    : 's' = status | 'w SSID PASS' = Wi-Fi | 'p URL' = set Push URL | 'p off' = matikan Push | 'r' = hapus Wi-Fi");
  Serial.println("==================================================");
}

void handleSerialCommands() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  if (line.equalsIgnoreCase("s")) {
    printStatusSerial();
  } else if (line.equalsIgnoreCase("r")) {
    clearSavedWiFi();
    WiFi.disconnect(false);
    Serial.println("[WiFi] Pengaturan Wi-Fi kelas dihapus. Gunakan Hotspot AP 192.168.4.1.");
  } else if (line.startsWith("w ") || line.startsWith("W ")) {
    String rest = line.substring(2);
    rest.trim();
    int sep = rest.indexOf(' ');
    String ssid = (sep > 0) ? rest.substring(0, sep) : rest;
    String pass = (sep > 0) ? rest.substring(sep + 1) : "";
    ssid.trim();
    pass.trim();
    if (ssid.length() > 0) {
      saveWiFi(ssid, pass);
      WiFi.disconnect(false);
      connectStaIfConfigured(10000);
      printStatusSerial();
    }
  } else if (line.startsWith("p ") || line.startsWith("P ")) {
    String url = line.substring(2);
    url.trim();
    if (url.equalsIgnoreCase("off")) {
      savePushConfig(false, g_pushUrl, g_pushIntervalMs);
      Serial.println("[PUSH] Push Mode dinonaktifkan.");
    } else if (url.length() > 0) {
      savePushConfig(true, url, g_pushIntervalMs);
      Serial.printf("[PUSH] URL Push Mode disimpan: %s\n", g_pushUrl.c_str());
    }
    printStatusSerial();
  }
}

// ---------------------------------------------------------------------------
// Setup & Loop
// ---------------------------------------------------------------------------

void setup() {
  Serial.begin(115200);
  delay(1200);

  uint64_t chipMac = ESP.getEfuseMac();
  char macSuffix[5];
  snprintf(macSuffix, sizeof(macSuffix), "%04X", (uint16_t)(chipMac >> 32));

  g_deviceId = String(DEVICE_NAME_PREFIX) + "-" + String(macSuffix);
  g_apSsid = AP_APPEND_MAC_SUFFIX ? g_deviceId : String(DEVICE_NAME_PREFIX);
  g_mdnsHost = String(MDNS_HOSTNAME);

#if ALERT_LED_PIN >= 0
  pinMode(ALERT_LED_PIN, OUTPUT);
  setAlertLed(false);
#endif
#if BUZZER_PIN >= 0
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
#endif

  g_cameraReady = initCamera();
  setupNetwork();
  setupHttpServer();
  printStatusSerial();
}

void loop() {
  g_server.handleClient();
  handleUdpDiscovery();
  handleSerialCommands();

  // Jika Wi-Fi kelas tersimpan tapi terputus, coba reconnect pelan tiap 30 detik (tidak mengganggu AP Mode)
  unsigned long now = millis();
  if (g_staSsid.length() > 0 && WiFi.status() != WL_CONNECTED) {
    if (now - g_lastStaRetryMs >= 30000) {
      g_lastStaRetryMs = now;
      Serial.printf("[WiFi] Mencoba reconnect ke '%s'...\n", g_staSsid.c_str());
      WiFi.begin(g_staSsid.c_str(), g_staPass.c_str());
    }
  }

  // Push Mode: kirim foto otomatis ke server sesuai interval jika Wi-Fi terhubung
  if (g_pushEnabled && g_cameraReady && g_pushUrl.length() >= 10 && WiFi.status() == WL_CONNECTED) {
    if (g_lastPushMs == 0 || (now - g_lastPushMs) >= g_pushIntervalMs) {
      g_lastPushMs = now;
      pushFrameToServer();
    }
  }

  delay(5);
}
