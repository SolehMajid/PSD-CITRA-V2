"""Konversi model MobileNetV2 (.keras) ke format ONNX (.onnx) yang ringan untuk Render & Docker.

Cara menjalankan (di folder klasifikasi-kerapian-sepatu):
    python -m pip install tf2onnx onnxruntime
    python training/convert_to_onnx.py
"""

from pathlib import Path
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
KERAS_PATH = BASE_DIR / "model" / "model_mobilenetv2_sepatu.keras"
ONNX_PATH = BASE_DIR / "model" / "model_mobilenetv2_sepatu.onnx"


def main():
    if not KERAS_PATH.is_file():
        raise FileNotFoundError(f"Model Keras tidak ditemukan: {KERAS_PATH}")

    import tensorflow as tf
    import tf2onnx
    import onnxruntime as ort

    print(f"Memuat model Keras: {KERAS_PATH}")
    model = tf.keras.models.load_model(KERAS_PATH, compile=False)

    input_shape = model.input_shape
    height = int(input_shape[1] or 224)
    width = int(input_shape[2] or 224)
    channels = int(input_shape[3] or 3)

    # Trace dengan training=False agar layer Data Augmentation otomatis tidak ikut di ONNX
    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=(None, height, width, channels),
                dtype=tf.float32,
                name="input_image",
            )
        ]
    )
    def serving_fn(x):
        return model(x, training=False)

    print(f"Mengonversi ke ONNX ({ONNX_PATH})...")
    tf2onnx.convert.from_function(
        serving_fn,
        input_signature=[
            tf.TensorSpec(
                shape=(None, height, width, channels),
                dtype=tf.float32,
                name="input_image",
            )
        ],
        opset=13,
        output_path=str(ONNX_PATH),
    )

    size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"Berhasil disimpan: {ONNX_PATH} ({size_mb:.2f} MB)")

    # Verifikasi konsistensi hasil antara Keras dan ONNX Runtime
    dummy = np.random.uniform(0, 255, size=(1, height, width, channels)).astype(np.float32)
    keras_out = model(dummy, training=False).numpy()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_out = session.run(None, {input_name: dummy})[0]

    max_diff = float(np.max(np.abs(keras_out - onnx_out)))
    print(f"Output Keras : {keras_out.ravel()}")
    print(f"Output ONNX  : {onnx_out.ravel()}")
    print(f"Selisih maks : {max_diff:.6f}")
    if max_diff < 1e-3:
        print("VERIFIKASI OK! Model ONNX identik dengan model Keras.")
    else:
        print("PERINGATAN: Ada selisih output antara Keras dan ONNX, cek kembali.")


if __name__ == "__main__":
    main()
