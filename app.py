import base64
import binascii
import io
import json
import socket
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_sepatu_selected_v4.pkl"
EXPECTED_FEATURE_COUNT = 37
ESP32_DEFAULT_URL = "http://192.168.4.1"
ESP32_MDNS_URL = "http://shoesense-cam.local"
ESP32_DISCOVERY_PORT = 4210
ESP32_DISCOVERY_MESSAGE = b"SHOESENSE_DISCOVER"
ESP32_HTTP_TIMEOUT = 5.0
ESP32_STATUS_TIMEOUT = 2.5
MAX_ESP32_IMAGE_BYTES = 10 * 1024 * 1024

_no_proxy_opener = build_opener(ProxyHandler({}))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

_model_bundle = None
_esp32_led_lock = threading.Lock()
_last_esp32_led_states = {}


def _channel_statistics(values):
    values = values.astype(np.float64).ravel()
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "skew": float(np.nan_to_num(skew(values, bias=False))),
    }


def extract_features_from_rgb(rgb_arr):
    """Extract the 37 model features from an RGB image and return them by name."""
    if rgb_arr is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError("Gambar harus berupa array RGB dengan tiga kanal.")

    resized = cv2.resize(rgb_arr, (256, 256), interpolation=cv2.INTER_AREA)
    features = {}

    for channel, name in enumerate(("R", "G", "B")):
        stats = _channel_statistics(resized[:, :, channel])
        features.update({
            name + "_mean": stats["mean"],
            name + "_std": stats["std"],
            name + "_skew": stats["skew"],
        })

    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    for channel, name in enumerate(("H", "S", "V")):
        stats = _channel_statistics(hsv[:, :, channel])
        features.update({
            name + "_mean": stats["mean"],
            name + "_std": stats["std"],
            name + "_skew": stats["skew"],
        })

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(
        gray,
        distances=[1, 4],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    for distance_index, distance_name in enumerate(("d1", "d4")):
        for prop in (
            "contrast",
            "dissimilarity",
            "homogeneity",
            "ASM",
            "energy",
            "correlation",
        ):
            values = graycoprops(glcm, prop)[distance_index]
            features[prop + "_" + distance_name] = float(np.mean(values))

        entropies = []
        for angle_index in range(4):
            probabilities = glcm[:, :, distance_index, angle_index]
            nonzero = probabilities[probabilities > 0]
            entropies.append(-np.sum(nonzero * np.log2(nonzero)))
        features["entropy_" + distance_name] = float(np.mean(entropies))

    edges = cv2.Canny(gray, 80, 180)
    edge_mask = edges > 0
    edge_count = int(np.count_nonzero(edge_mask))
    center_count = int(np.count_nonzero(edge_mask[48:208, 48:208]))
    features["edge_density_total"] = float(np.mean(edge_mask))
    features["edge_center_ratio"] = float(center_count / (edge_count + 1e-6))

    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude, orientation = cv2.cartToPolar(
        grad_x, grad_y, angleInDegrees=True
    )
    magnitude_threshold = np.percentile(magnitude, 75)
    selected = magnitude > magnitude_threshold
    angles = orientation[selected] % 180
    if angles.size == 0:
        orientation_entropy = 0.0
    else:
        histogram, _ = np.histogram(
            angles, bins=8, range=(0, 180), density=True
        )
        histogram = histogram[histogram > 0]
        orientation_entropy = -np.sum(histogram * np.log2(histogram))

    features["edge_orientation_entropy"] = float(orientation_entropy)
    features["gradient_mag_mean"] = float(np.mean(magnitude))
    features["gradient_mag_std"] = float(np.std(magnitude))

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            "Jumlah fitur hasil ekstraksi tidak sesuai: "
            f"{len(features)} (seharusnya {EXPECTED_FEATURE_COUNT})."
        )
    return features


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"File model tidak ditemukan: {MODEL_PATH}"
            )
        bundle = joblib.load(MODEL_PATH)
        required_keys = {"model", "label_encoder", "all_feature_columns"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
            raise ValueError(
                "Bundle model harus memuat 'model', 'label_encoder', "
                "dan 'all_feature_columns'."
            )
        columns = bundle["all_feature_columns"]
        if len(columns) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Model harus memiliki {EXPECTED_FEATURE_COUNT} kolom fitur."
            )
        _model_bundle = bundle
    return _model_bundle


def _decode_image_data_uri(data_uri):
    if not isinstance(data_uri, str) or not data_uri.startswith("data:image/"):
        raise ValueError("Field image harus berisi data URI gambar.")
    try:
        header, encoded = data_uri.split(",", 1)
        if ";base64" not in header:
            raise ValueError("Format gambar harus menggunakan base64.")
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Data gambar base64 tidak valid.") from exc

    return _decode_image_bytes(image_bytes)


def _decode_image_bytes(image_bytes):
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_image:
            rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
            return np.asarray(rgb_image, dtype=np.uint8)
    except (OSError, ValueError) as exc:
        raise ValueError("Data tidak dapat dibaca sebagai gambar.") from exc


def _normalize_esp32_url(raw_url):
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("Alamat ESP32 harus diisi.")

    value = raw_url.strip()
    if value.lower().startswith(("http: ", "https: ")):
        scheme, address = value.split(":", 1)
        value = scheme + "://" + address.strip()
    elif "://" not in value:
        value = "http://" + value

    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Port pada alamat ESP32 tidak valid.") from exc
    if (
        parsed.scheme.lower() != "http"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Alamat ESP32 harus berupa URL HTTP, contoh: http://192.168.4.1."
        )
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Port pada alamat ESP32 tidak valid.")
    return urlunsplit(("http", parsed.netloc, parsed.path.rstrip("/"), "", ""))


def _esp32_get(url, timeout=ESP32_HTTP_TIMEOUT):
    request = Request(url, headers={"Cache-Control": "no-cache"})
    try:
        with _no_proxy_opener.open(request, timeout=timeout) as response:
            return response.headers.get("Content-Type", ""), response.read(
                MAX_ESP32_IMAGE_BYTES + 1
            )
    except HTTPError as exc:
        if exc.code == 503:
            raise ValueError("Kamera ESP32 belum siap (HTTP 503).") from exc
        raise ValueError(f"ESP32 membalas dengan HTTP {exc.code}.") from exc
    except TimeoutError as exc:
        raise ValueError(
            "Timeout menghubungi ESP32. Pastikan terhubung ke ShoeSense-CAM dan tidak dipakai perangkat lain bersamaan."
        ) from exc
    except (URLError, OSError) as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, TimeoutError):
            raise ValueError(
                "Timeout menghubungi ESP32. Pastikan terhubung ke ShoeSense-CAM dan tidak dipakai perangkat lain bersamaan."
            ) from exc
        raise ValueError(
            "Tidak dapat menghubungi ESP32. Pastikan laptop terhubung ke Wi-Fi ShoeSense-CAM (192.168.4.1) atau Wi-Fi kelas yang sama."
        ) from exc


def _esp32_status(base_url):
    content_type, body = _esp32_get(
        base_url + "/status", timeout=ESP32_STATUS_TIMEOUT
    )
    if "application/json" not in content_type.lower():
        raise ValueError("Respons /status ESP32 bukan JSON.")
    try:
        status = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Respons /status ESP32 bukan JSON yang valid.") from exc
    if not isinstance(status, dict) or (
        status.get("service") != "shoesense-esp32"
        and "camera_ready" not in status
    ):
        raise ValueError("Respons /status bukan berasal dari ShoeSense ESP32.")
    return status


def _local_ipv4_addresses():
    addresses = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip_addr = info[4][0]
            if ip_addr and not ip_addr.startswith("127.") and ip_addr not in addresses:
                addresses.append(ip_addr)
    except OSError:
        pass
    return addresses


def _udp_discover_candidates():
    candidates = []
    bind_ips = _local_ipv4_addresses()
    if "" not in bind_ips:
        bind_ips.append("")

    for bind_ip in bind_ips:
        targets = ["255.255.255.255", "192.168.4.255"]
        if bind_ip and bind_ip.count(".") == 3:
            subnet_broadcast = bind_ip.rsplit(".", 1)[0] + ".255"
            if subnet_broadcast not in targets:
                targets.append(subnet_broadcast)

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_socket:
                udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                udp_socket.settimeout(0.45)
                if bind_ip:
                    udp_socket.bind((bind_ip, 0))
                for target_ip in targets:
                    try:
                        udp_socket.sendto(
                            ESP32_DISCOVERY_MESSAGE,
                            (target_ip, ESP32_DISCOVERY_PORT),
                        )
                    except OSError:
                        pass
                try:
                    reply, sender = udp_socket.recvfrom(2048)
                    device_info = json.loads(reply.decode("utf-8"))
                    if (
                        isinstance(device_info, dict)
                        and device_info.get("service") == "shoesense-esp32"
                    ):
                        for address in (device_info.get("ip"), sender[0]):
                            if isinstance(address, str) and address:
                                candidates.append("http://" + address)
                except (socket.timeout, UnicodeDecodeError, json.JSONDecodeError, OSError):
                    pass
        except OSError:
            continue
    return candidates


def _format_esp32_info(base_url, status):
    return {
        "url": base_url,
        "device_id": status.get("device_id"),
        "board": status.get("board"),
        "camera_ready": status.get("camera_ready"),
        "ip": status.get("ip"),
        "sta_ip": status.get("sta_ip"),
        "ap_ip": status.get("ap_ip"),
        "ap_ssid": status.get("ap_ssid"),
        "wifi_connected": status.get("wifi_connected"),
        "ssid": status.get("ssid"),
        "rssi": status.get("rssi"),
        "hostname": status.get("hostname"),
        "alert_led": status.get("alert_led"),
        "capture_count": status.get("capture_count"),
    }


def _discover_esp32():
    candidates = _udp_discover_candidates()
    candidates.extend((ESP32_DEFAULT_URL, ESP32_MDNS_URL))
    checked = set()
    for candidate in candidates:
        try:
            base_url = _normalize_esp32_url(candidate)
        except ValueError:
            continue
        if base_url in checked:
            continue
        checked.add(base_url)
        try:
            status = _esp32_status(base_url)
        except ValueError:
            continue
        return _format_esp32_info(base_url, status)
    return None


def _set_esp32_led(base_url, led_state):
    led_content_type, led_body = _esp32_get(
        base_url + "/led?state=" + led_state, timeout=2.5
    )
    if "application/json" not in led_content_type.lower():
        raise ValueError("Respons kontrol LED ESP32 bukan JSON.")
    try:
        led_response = json.loads(led_body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Respons kontrol LED ESP32 bukan JSON yang valid.") from exc
    if not isinstance(led_response, dict) or led_response.get("status") != "ok":
        raise ValueError("ESP32 tidak mengonfirmasi perubahan LED.")
    with _esp32_led_lock:
        _last_esp32_led_states[base_url] = led_state
    return led_response


def _predict_rgb_image(rgb_image):
    features = extract_features_from_rgb(rgb_image)
    bundle = _get_model_bundle()
    columns = bundle["all_feature_columns"]
    missing = [column for column in columns if column not in features]
    if missing:
        raise ValueError(
            "Kolom fitur model tidak cocok dengan ekstraktor: "
            + ", ".join(missing)
        )

    feature_row = np.asarray(
        [[features[column] for column in columns]], dtype=np.float64
    )
    model = bundle["model"]
    probabilities = model.predict_proba(feature_row)[0]
    encoded_classes = np.asarray(model.classes_, dtype=int)
    decoded_classes = bundle["label_encoder"].inverse_transform(encoded_classes)
    class_probabilities = {
        str(label): float(probability)
        for label, probability in zip(decoded_classes, probabilities)
    }
    if "berantakan" not in class_probabilities or "rapi" not in class_probabilities:
        raise ValueError(
            "Model harus menghasilkan kelas 'berantakan' dan 'rapi'."
        )
    return class_probabilities


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/esp32/discover")
def discover_esp32():
    try:
        device = _discover_esp32()
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 502
    if device is None:
        return jsonify(
            status="error",
            error=(
                "ESP32 tidak ditemukan. Pastikan laptop tersambung ke hotspot "
                "ShoeSense-CAM atau ke Wi-Fi yang sama."
            ),
        ), 404
    return jsonify(status="success", **device)


@app.get("/esp32/status")
def status_esp32():
    raw_url = request.args.get("url", ESP32_DEFAULT_URL)
    try:
        base_url = _normalize_esp32_url(raw_url)
        status = _esp32_status(base_url)
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 502
    return jsonify(status="success", **_format_esp32_info(base_url, status))


@app.post("/esp32/led")
def led_esp32():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(status="error", error="Payload JSON tidak valid."), 400
    raw_state = str(payload.get("state", "")).strip().lower()
    if raw_state not in ("on", "off"):
        return jsonify(status="error", error="State LED harus 'on' atau 'off'."), 400
    try:
        base_url = _normalize_esp32_url(payload.get("url", ESP32_DEFAULT_URL))
        led_response = _set_esp32_led(base_url, raw_state)
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 502
    return jsonify(
        status="success",
        led_state=raw_state,
        alert_led=bool(led_response.get("alert_led", raw_state == "on")),
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify(status="error", error="Payload JSON harus memiliki field 'image'."), 400

    try:
        rgb_image = _decode_image_data_uri(payload["image"])
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 400

    try:
        class_probabilities = _predict_rgb_image(rgb_image)
    except FileNotFoundError as exc:
        return jsonify(status="error", error=str(exc)), 503
    except Exception as exc:
        return jsonify(status="error", error=f"Gagal memproses prediksi: {exc}"), 500

    return jsonify(
        status="success",
        prob_berantakan=class_probabilities["berantakan"],
        prob_rapi=class_probabilities["rapi"],
    )


@app.post("/esp32/capture-predict")
def capture_predict_esp32():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(status="error", error="Payload JSON tidak valid."), 400

    try:
        base_url = _normalize_esp32_url(payload.get("url", ESP32_DEFAULT_URL))
        threshold = float(payload.get("threshold", 70))
        if not 50 <= threshold <= 95:
            raise ValueError("Ambang peringatan harus antara 50% dan 95%.")
        sync_led_on_change = bool(payload.get("sync_led_on_change", False))
    except (TypeError, ValueError) as exc:
        return jsonify(status="error", error=str(exc)), 400

    try:
        content_type, image_bytes = _esp32_get(base_url + "/capture")
        if "image/jpeg" not in content_type.lower():
            raise ValueError("Endpoint /capture ESP32 tidak mengirim JPEG.")
        if len(image_bytes) > MAX_ESP32_IMAGE_BYTES:
            raise ValueError("Ukuran gambar ESP32 melebihi batas 10 MB.")
        rgb_image = _decode_image_bytes(image_bytes)
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 502

    try:
        class_probabilities = _predict_rgb_image(rgb_image)
    except FileNotFoundError as exc:
        return jsonify(status="error", error=str(exc)), 503
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 400
    except Exception as exc:
        return jsonify(status="error", error=f"Gagal memproses prediksi: {exc}"), 500

    prob_berantakan = class_probabilities["berantakan"]
    warning = prob_berantakan >= threshold / 100
    led_state = "on" if warning else "off"
    with _esp32_led_lock:
        previous_led_state = _last_esp32_led_states.get(base_url)
    should_update_led = (not sync_led_on_change) or (previous_led_state != led_state)

    result = {
        "prob_berantakan": prob_berantakan,
        "prob_rapi": class_probabilities["rapi"],
        "warning": warning,
        "led_state": led_state,
        "led_updated": False,
        "image": base64.b64encode(image_bytes).decode("ascii"),
    }
    if should_update_led:
        try:
            _set_esp32_led(base_url, led_state)
            result["led_updated"] = True
        except ValueError as exc:
            return jsonify(
                status="error",
                error=f"Prediksi berhasil, tetapi kontrol LED gagal: {exc}",
                **result,
            ), 502

    return jsonify(status="success", **result)


@app.errorhandler(404)
def handle_not_found(exc):
    if request.path.startswith("/esp32/") or request.path == "/predict":
        return jsonify(
            status="error",
            error=f"Endpoint {request.path} tidak ditemukan.",
        ), 404
    return exc


@app.errorhandler(Exception)
def handle_unexpected_error(exc):
    if request.path.startswith("/esp32/") or request.path == "/predict":
        return jsonify(
            status="error",
            error=f"Kesalahan internal server: {exc}",
        ), 500
    raise exc


def _is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("0.0.0.0", port))
            return False
        except OSError:
            return True


if __name__ == "__main__":
    selected_port = 5000
    if _is_port_in_use(selected_port):
        for candidate_port in range(5050, 5060):
            if not _is_port_in_use(candidate_port):
                selected_port = candidate_port
                break
        print("=" * 68)
        print("PERINGATAN: Port 5000 masih dipakai proses Python/server lama!")
        print(f"Server baru dijalankan di: http://127.0.0.1:{selected_port}")
        print("Atau hentikan proses lama dengan: taskkill /F /IM python.exe")
        print("=" * 68)
    else:
        print("Server ShoeSense ESP32-CAM berjalan di: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=selected_port, threaded=True)
