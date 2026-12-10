import base64
import binascii
import io
import json
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_mobilenetv2_sepatu.keras"
META_PATH = BASE_DIR / "model" / "model_mobilenetv2_meta.json"
YOLO_MODEL_PATH = BASE_DIR / "model" / "yolov8n.pt"
YOLO_PERSON_CONF = 0.35
DEFAULT_IMG_SIZE = (224, 224)
DEFAULT_CLASS_NAMES = ["berantakan", "rapi"]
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
_model_lock = threading.Lock()
_yolo_model = None
_yolo_lock = threading.Lock()
_esp32_led_lock = threading.Lock()
_last_esp32_led_states = {}
_mobile_sessions_lock = threading.Lock()
_mobile_sessions = {}
MOBILE_SESSION_TTL_SECONDS = 3600


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        with _model_lock:
            if _model_bundle is None:
                if not MODEL_PATH.is_file():
                    raise FileNotFoundError(
                        f"File model tidak ditemukan: {MODEL_PATH}"
                    )
                try:
                    import tensorflow as tf
                except ImportError as exc:
                    raise RuntimeError(
                        "TensorFlow belum terpasang. Jalankan: pip install tensorflow"
                    ) from exc

                img_size = DEFAULT_IMG_SIZE
                class_names = list(DEFAULT_CLASS_NAMES)
                if META_PATH.is_file():
                    with open(META_PATH, "r", encoding="utf-8") as meta_file:
                        meta = json.load(meta_file)
                    raw_size = meta.get("img_size")
                    if (
                        isinstance(raw_size, (list, tuple))
                        and len(raw_size) == 2
                    ):
                        img_size = (int(raw_size[0]), int(raw_size[1]))
                    raw_classes = meta.get("class_names")
                    if isinstance(raw_classes, list) and len(raw_classes) == 2:
                        class_names = [str(c).strip().lower() for c in raw_classes]

                model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                _model_bundle = {
                    "model": model,
                    "img_size": img_size,
                    "class_names": class_names,
                }
    return _model_bundle


def _get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        with _yolo_lock:
            if _yolo_model is None:
                try:
                    from ultralytics import YOLO
                except ImportError as exc:
                    raise RuntimeError(
                        "Library 'ultralytics' (YOLOv8) belum terpasang. "
                        "Jalankan: python -m pip install ultralytics"
                    ) from exc
                source = str(YOLO_MODEL_PATH) if YOLO_MODEL_PATH.is_file() else "yolov8n.pt"
                _yolo_model = YOLO(source)
    return _yolo_model


def _detect_person_in_rgb(rgb_image, conf=YOLO_PERSON_CONF):
    yolo_model = _get_yolo_model()
    pil_img = Image.fromarray(rgb_image, mode="RGB")
    with _yolo_lock:
        results = yolo_model.predict(
            source=pil_img,
            classes=[0],
            conf=float(conf),
            imgsz=320,
            verbose=False,
        )
    person_count = 0
    max_conf = 0.0
    boxes = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        xyxyn = results[0].boxes.xyxyn.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy().ravel()
        person_count = int(len(confs))
        max_conf = float(np.max(confs))
        for coords, score in zip(xyxyn, confs):
            boxes.append(
                {
                    "x1": round(float(coords[0]), 4),
                    "y1": round(float(coords[1]), 4),
                    "x2": round(float(coords[2]), 4),
                    "y2": round(float(coords[3]), 4),
                    "conf": round(float(score), 4),
                }
            )
    return {
        "person_detected": person_count > 0,
        "person_count": person_count,
        "max_confidence": round(max_conf, 4),
        "boxes": boxes,
    }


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
    bundle = _get_model_bundle()
    model = bundle["model"]
    img_size = bundle["img_size"]
    class_names = bundle["class_names"]

    resized = Image.fromarray(rgb_image, mode="RGB").resize(
        img_size, Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)

    with _model_lock:
        raw_output = model(batch, training=False).numpy()

    probs = np.asarray(raw_output, dtype=np.float64).ravel()
    if probs.size == 1:
        prob_class_1 = float(np.clip(probs[0], 0.0, 1.0))
        prob_class_0 = 1.0 - prob_class_1
        class_probabilities = {
            class_names[0]: prob_class_0,
            class_names[1]: prob_class_1,
        }
    elif probs.size == 2:
        class_probabilities = {
            class_names[0]: float(np.clip(probs[0], 0.0, 1.0)),
            class_names[1]: float(np.clip(probs[1], 0.0, 1.0)),
        }
    else:
        raise ValueError(
            f"Output model tidak valid: diharapkan 1 atau 2 probabilitas, diterima {probs.size}."
        )

    if "berantakan" not in class_probabilities or "rapi" not in class_probabilities:
        raise ValueError(
            "Model harus menghasilkan kelas 'berantakan' dan 'rapi'."
        )
    return class_probabilities


@app.get("/")
def index():
    return render_template("index.html")


def _cleanup_mobile_sessions_locked(now):
    expired = [
        sid
        for sid, data in _mobile_sessions.items()
        if now - data.get("updated_at", 0) > MOBILE_SESSION_TTL_SECONDS
    ]
    for sid in expired:
        _mobile_sessions.pop(sid, None)


def _get_or_create_mobile_session(session_id):
    now = time.time()
    with _mobile_sessions_lock:
        _cleanup_mobile_sessions_locked(now)
        session = _mobile_sessions.get(session_id)
        if session is None:
            session = {
                "created_at": now,
                "updated_at": now,
                "connected": False,
                "auto_person_mode": False,
                "frame_seq": 0,
                "latest": None,
            }
            _mobile_sessions[session_id] = session
        return session


def _build_mobile_base_url():
    forwarded_proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip()
    scheme = forwarded_proto or request.scheme or "http"
    forwarded_host = request.headers.get("X-Forwarded-Host", "").split(",")[0].strip()
    host = forwarded_host or request.host

    parsed = urlsplit(f"{scheme}://{host}")
    hostname = (parsed.hostname or "").lower()
    port = parsed.port
    local_ips = _local_ipv4_addresses()

    if hostname in ("127.0.0.1", "localhost", "::1") and local_ips:
        lan_ip = local_ips[0]
        if port and not (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ):
            host = f"{lan_ip}:{port}"
        else:
            host = lan_ip

    return f"{scheme}://{host}", scheme == "https", local_ips


@app.post("/mobile-cam/session")
def create_mobile_cam_session():
    session_id = secrets.token_urlsafe(6).replace("-", "").replace("_", "")[:8]
    _get_or_create_mobile_session(session_id)
    base_url, is_https, local_ips = _build_mobile_base_url()
    mobile_url = f"{base_url}/mobile-cam/{session_id}"
    return jsonify(
        status="success",
        session_id=session_id,
        mobile_url=mobile_url,
        is_https=is_https,
        local_ips=local_ips,
    )


@app.get("/mobile-cam/qr.png")
def mobile_cam_qr_png():
    target_url = request.args.get("url", "").strip()
    if not target_url or len(target_url) > 512:
        return jsonify(status="error", error="Parameter 'url' tidak valid."), 400
    try:
        import qrcode
    except ImportError:
        return jsonify(
            status="error",
            error="Library 'qrcode' belum terpasang. Jalankan: pip install qrcode",
        ), 501

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(target_url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return Response(
        buffer.getvalue(),
        mimetype="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/mobile-cam/<session_id>")
def mobile_cam_page(session_id):
    if not session_id or len(session_id) > 32 or not session_id.isalnum():
        return "Sesi kamera HP tidak valid.", 400
    now = time.time()
    with _mobile_sessions_lock:
        _cleanup_mobile_sessions_locked(now)
        session = _mobile_sessions.get(session_id)
        if session is None:
            session = {
                "created_at": now,
                "updated_at": now,
                "connected": True,
                "frame_seq": 0,
                "latest": None,
            }
            _mobile_sessions[session_id] = session
        else:
            session["connected"] = True
            session["updated_at"] = now
    return render_template("mobile_cam.html", session_id=session_id)


@app.post("/mobile-cam/<session_id>/frame")
def mobile_cam_upload_frame(session_id):
    if not session_id or len(session_id) > 32 or not session_id.isalnum():
        return jsonify(status="error", error="ID sesi tidak valid."), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify(
            status="error", error="Payload JSON harus memiliki field 'image'."
        ), 400

    try:
        rgb_image = _decode_image_data_uri(payload["image"])
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 400

    with _mobile_sessions_lock:
        existing_session = _mobile_sessions.get(session_id)
        auto_person_mode = bool(
            existing_session.get("auto_person_mode", False)
            if existing_session
            else False
        )

    if auto_person_mode:
        try:
            person_info = _detect_person_in_rgb(rgb_image)
        except Exception as exc:
            return jsonify(
                status="error", error=f"Gagal mendeteksi manusia (YOLO): {exc}"
            ), 500

        now = time.time()
        with _mobile_sessions_lock:
            _cleanup_mobile_sessions_locked(now)
            session = _mobile_sessions.get(session_id)
            if session is None:
                session = {
                    "created_at": now,
                    "updated_at": now,
                    "connected": True,
                    "auto_person_mode": True,
                    "frame_seq": 0,
                    "latest": None,
                }
                _mobile_sessions[session_id] = session
            session["connected"] = True
            session["updated_at"] = now
            session["frame_seq"] += 1
            frame_seq = session["frame_seq"]
            session["latest"] = {
                "image": payload["image"],
                "auto_person_mode": True,
                "person_detected": person_info["person_detected"],
                "person_count": person_info["person_count"],
                "max_confidence": person_info["max_confidence"],
                "boxes": person_info["boxes"],
                "timestamp": now,
            }

        return jsonify(
            status="success",
            frame_seq=frame_seq,
            auto_person_mode=True,
            person_detected=person_info["person_detected"],
            person_count=person_info["person_count"],
            max_confidence=person_info["max_confidence"],
            boxes=person_info["boxes"],
        )

    try:
        class_probabilities = _predict_rgb_image(rgb_image)
    except FileNotFoundError as exc:
        return jsonify(status="error", error=str(exc)), 503
    except Exception as exc:
        return jsonify(status="error", error=f"Gagal memproses prediksi: {exc}"), 500

    now = time.time()
    with _mobile_sessions_lock:
        _cleanup_mobile_sessions_locked(now)
        session = _mobile_sessions.get(session_id)
        if session is None:
            session = {
                "created_at": now,
                "updated_at": now,
                "connected": True,
                "auto_person_mode": False,
                "frame_seq": 0,
                "latest": None,
            }
            _mobile_sessions[session_id] = session
        session["connected"] = True
        session["updated_at"] = now
        session["frame_seq"] += 1
        frame_seq = session["frame_seq"]
        session["latest"] = {
            "image": payload["image"],
            "auto_person_mode": False,
            "prob_berantakan": class_probabilities["berantakan"],
            "prob_rapi": class_probabilities["rapi"],
            "timestamp": now,
        }

    return jsonify(
        status="success",
        frame_seq=frame_seq,
        auto_person_mode=False,
        prob_berantakan=class_probabilities["berantakan"],
        prob_rapi=class_probabilities["rapi"],
    )


@app.post("/mobile-cam/<session_id>/mode")
def mobile_cam_set_mode(session_id):
    if not session_id or len(session_id) > 32 or not session_id.isalnum():
        return jsonify(status="error", error="ID sesi tidak valid."), 400
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(status="error", error="Payload JSON tidak valid."), 400
    auto_mode = bool(payload.get("auto_person_mode", False))
    session = _get_or_create_mobile_session(session_id)
    with _mobile_sessions_lock:
        session["auto_person_mode"] = auto_mode
        session["updated_at"] = time.time()
    return jsonify(status="success", auto_person_mode=auto_mode)


@app.post("/detect-person")
def detect_person():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify(
            status="error", error="Payload JSON harus memiliki field 'image'."
        ), 400
    try:
        rgb_image = _decode_image_data_uri(payload["image"])
        conf = float(payload.get("conf", YOLO_PERSON_CONF))
        conf = max(0.1, min(0.95, conf))
    except (TypeError, ValueError) as exc:
        return jsonify(status="error", error=str(exc)), 400

    try:
        person_info = _detect_person_in_rgb(rgb_image, conf=conf)
    except Exception as exc:
        return jsonify(
            status="error", error=f"Gagal mendeteksi manusia (YOLO): {exc}"
        ), 500

    return jsonify(status="success", **person_info)


@app.get("/mobile-cam/<session_id>/latest")
def mobile_cam_latest(session_id):
    if not session_id or len(session_id) > 32 or not session_id.isalnum():
        return jsonify(status="error", error="ID sesi tidak valid."), 400

    try:
        after_seq = int(request.args.get("after", "0"))
    except ValueError:
        after_seq = 0

    with _mobile_sessions_lock:
        session = _mobile_sessions.get(session_id)
        if session is None:
            return jsonify(status="error", error="Sesi kamera HP tidak ditemukan."), 404
        connected = bool(session["connected"])
        frame_seq = int(session["frame_seq"])
        has_update = frame_seq > after_seq and session["latest"] is not None
        latest = dict(session["latest"]) if has_update else None

    return jsonify(
        status="success",
        connected=connected,
        frame_seq=frame_seq,
        has_update=has_update,
        latest=latest,
    )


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


@app.post("/esp32/capture-person")
def capture_person_esp32():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(status="error", error="Payload JSON tidak valid."), 400

    try:
        base_url = _normalize_esp32_url(payload.get("url", ESP32_DEFAULT_URL))
    except ValueError as exc:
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
        person_info = _detect_person_in_rgb(rgb_image)
    except Exception as exc:
        return jsonify(
            status="error", error=f"Gagal mendeteksi manusia (YOLO): {exc}"
        ), 500

    return jsonify(
        status="success",
        image=base64.b64encode(image_bytes).decode("ascii"),
        **person_info,
    )


@app.errorhandler(404)
def handle_not_found(exc):
    if (
        request.path.startswith("/esp32/")
        or request.path in ("/predict", "/detect-person")
        or request.path.startswith("/mobile-cam/")
    ):
        return jsonify(
            status="error",
            error=f"Endpoint {request.path} tidak ditemukan.",
        ), 404
    return exc


@app.errorhandler(Exception)
def handle_unexpected_error(exc):
    if (
        request.path.startswith("/esp32/")
        or request.path in ("/predict", "/detect-person")
        or request.path.startswith("/mobile-cam/")
    ):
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


def _ensure_local_https_cert():
    ssl_dir = BASE_DIR / "ssl"
    cert_path = ssl_dir / "cert.pem"
    key_path = ssl_dir / "key.pem"
    if cert_path.is_file() and key_path.is_file():
        return str(cert_path), str(key_path)

    candidates = []
    which_openssl = shutil.which("openssl")
    if which_openssl:
        candidates.append(Path(which_openssl))
    git_openssl = Path(r"C:\Program Files\Git\usr\bin\openssl.exe")
    if git_openssl.is_file() and git_openssl not in candidates:
        candidates.append(git_openssl)

    ssl_dir.mkdir(parents=True, exist_ok=True)
    for openssl_bin in candidates:
        cmd = [
            str(openssl_bin),
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "365",
            "-nodes",
            "-subj",
            "/CN=ShoeSense-Local",
        ]
        for cfg_candidate in (
            openssl_bin.parent / "openssl.cnf",
            openssl_bin.parent.parent / "conf" / "openssl.cnf",
            openssl_bin.parent.parent / "ssl" / "openssl.cnf",
        ):
            if cfg_candidate.is_file():
                cmd.extend(["-config", str(cfg_candidate)])
                break
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and cert_path.is_file() and key_path.is_file():
            return str(cert_path), str(key_path)
    return "adhoc"


def _warmup_models_async():
    def _worker():
        try:
            _get_model_bundle()
            print("[Warmup] MobileNetV2 siap di RAM.")
        except Exception as exc:
            print(f"[Warmup] MobileNetV2 dilewati: {exc}")
        try:
            _get_yolo_model()
            print("[Warmup] YOLOv8n siap di RAM.")
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


if __name__ == "__main__":
    use_https = "--https" in sys.argv[1:]
    selected_port = 5000
    if _is_port_in_use(selected_port):
        for candidate_port in range(5050, 5060):
            if not _is_port_in_use(candidate_port):
                selected_port = candidate_port
                break
        scheme = "https" if use_https else "http"
        print("=" * 68)
        print("PERINGATAN: Port 5000 masih dipakai proses Python/server lama!")
        print(f"Server baru dijalankan di: {scheme}://127.0.0.1:{selected_port}")
        print("Atau hentikan proses lama dengan: taskkill /F /IM python.exe")
        print("=" * 68)
    else:
        scheme = "https" if use_https else "http"
        print(f"Server ShoeSense ESP32-CAM berjalan di: {scheme}://127.0.0.1:5000")

    _warmup_models_async()
    run_kwargs = {"host": "0.0.0.0", "port": selected_port, "threaded": True}
    if use_https:
        run_kwargs["ssl_context"] = _ensure_local_https_cert()
    app.run(**run_kwargs)
